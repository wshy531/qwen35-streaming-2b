"""Local GGUF reader and bounded, chronological frame memory for the product demo."""

import base64
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
from PIL import Image

BASE = Path.home() / "jetson-vl4b-product-v1"
history_pruner = ContextVar("history_pruner", default=None)


@dataclass
class Frame:
    begin: float
    end: float
    pts: float
    index: int
    jpeg: bytes


class Memory:
    def __init__(self):
        self.history = []
        self.recent = deque()

    def append(self, packet):
        image = BytesIO()
        Image.fromarray(packet.rgb).save(image, format="JPEG", quality=90)
        t = packet.timestamp
        self.recent.append(Frame(t, t, t, packet.frame_id, image.getvalue()))
        if len(self.recent) <= 4:
            return
        self.history.append(self.recent.popleft())
        if len(self.history) > 4:
            i = min(
                range(4), key=lambda n: self.history[n + 1].end - self.history[n].begin
            )
            a, b = self.history[i : i + 2]
            midpoint = (a.begin + b.end) / 2
            keep = min((a, b), key=lambda f: abs(f.pts - midpoint))
            self.history[i : i + 2] = [
                Frame(a.begin, b.end, keep.pts, keep.index, keep.jpeg)
            ]

    def frames(self):
        return self.history + list(self.recent)


@contextmanager
def server(log, model="vl4", *, exchange=None, extra_env=None):
    files = {
        "vl4": ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-F16.gguf"),
        "vl8": ("Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"),
        "q35": ("Qwen3.5-4B-Q4_K_M.gguf", "mmproj-F16.gguf"),
    }
    language, vision = files[model]
    weights = Path.home() / "jetson-vl8b-product-v1" if model == "vl8" else BASE
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        str(BASE / "build/bin/llama-server"),
        "-m",
        str(weights / language),
        "--mmproj",
        str(weights / vision),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "37" if model == "vl8" else "99",
        "-c",
        "1280" if model == "vl8" else "4096",
        "-np",
        "1",
        "-b",
        "256",
        "-ub",
        "128",
        "--no-warmup",
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "0",
    ]
    if model == "vl8":
        cmd.extend(["--fit-target", "1536", "-lv", "4"])
    if model == "q35":
        cmd.extend(["--reasoning", "off", "--chat-template-kwargs", '{"enable_thinking":false}'])
    # Release shared GPU memory even when SSH or the Linux OOM killer removes the player.
    launcher = (
        "import ctypes, os, signal, sys\n"
        "if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0: sys.exit(1)\n"
        "if os.getppid() != int(sys.argv[1]): sys.exit(0)\n"
        "os.execv(sys.argv[2], sys.argv[2:])"
    )
    env = {**os.environ, "GGML_CUDA_DISABLE_GRAPHS": "1"}
    if extra_env: env.update(extra_env)
    if exchange is not None:
        lib = Path.home() / "jetson-4b-readers-v1"
        if not (lib / "libmtmd.so.1").is_file() or model != "vl4":
            raise RuntimeError("4B 帧对读取库未就绪")
        env.update(JETSON_READER_EXCHANGE=str(exchange),
                   LD_LIBRARY_PATH=str(lib)+os.pathsep+env.get("LD_LIBRARY_PATH",""))
    process = subprocess.Popen(
        [sys.executable, "-c", launcher, str(os.getpid()), *cmd],
        stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        env=env,
    )
    try:
        until = time.monotonic() + 120
        while time.monotonic() < until:
            if process.poll() is not None:
                raise RuntimeError(
                        f"{language} 服务退出 {process.returncode}，详见板端 server.log"
                )
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{language} 服务启动超时")
        yield url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class QuestionTooLong(ValueError):
    pass


def ask_demo(url, frames, question, on_text, *, context_limit=None):
    from answer_style import MAX_ANSWER_TOKENS, direct_question

    prompt = direct_question(question)
    result = ask(url, frames, prompt, on_text, max_tokens=MAX_ANSWER_TOKENS, context_limit=context_limit)
    return dict(result, model_prompt=prompt, limit=MAX_ANSWER_TOKENS)


def ask(url, frames, question, on_text, *, max_tokens=48, cache_prompt=None, context_limit=None):
    pruner=history_pruner.get()
    if pruner is not None:
        frames,cache_prompt=pruner.prepare(frames,cache_prompt)
    content = []
    for f in frames:
        content.append(dict(type="text", text=f"{f.pts:.2f} 秒"))
        image = "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode("ascii")
        content.append(dict(type="image_url", image_url=dict(url=image)))
    content.append(dict(type="text", text=question))
    body = dict(
        messages=[
            dict(
                role="system",
                content="根据按时间排列的视频画面，直接用提问所用的语言简短回答。看不清的细节请说明。",
            ),
            dict(role="user", content=content),
        ],
        temperature=0,
        seed=1,
        max_tokens=max_tokens,
        stream=True,
    )
    if cache_prompt is not None:
        body["cache_prompt"] = cache_prompt
    if context_limit is not None:
        count_req = urllib.request.Request(url + "/v1/chat/completions/input_tokens",
            data=json.dumps(dict(messages=body["messages"])).encode(), headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(count_req, timeout=60) as response:
            count = json.load(response)["input_tokens"]
        if count + max_tokens > context_limit:
            raise QuestionTooLong(f"含画面共 {count} Token，请缩短问题，以预留 {max_tokens} Token 作答")
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text = ""
    reason = None
    first = None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            c = chunk["choices"][0]
            token = c.get("delta", {}).get("content")
            if token:
                if first is None:
                    first = time.monotonic() - start
                text += token
                on_text(text)
            reason = c.get("finish_reason") or reason
    if not text.strip() or not reason:
        raise RuntimeError("模型返回的回答不完整")
    return dict(
        text=text,
        first_text_s=first,
        return_s=time.monotonic() - start,
        reason="limit" if reason == "length" else "eos",
    )
