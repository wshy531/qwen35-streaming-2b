"""Use the demo's existing playback clock, queue and streaming event protocol."""

import json
import hashlib
from pathlib import Path
import queue
import threading
from contextlib import ExitStack, contextmanager
from tempfile import TemporaryDirectory
from time import monotonic
from detail_frames import DecodeError, DetailFrames
from demo_source import CausalPairs
from vl4b import Memory, QuestionTooLong, server, ask_demo


def run(args, directory, live):
    media = live.qa.BASE / "videos" / args.video

    def sampler(path, callback):
        return CausalPairs(path, callback, period_s=args.sample_period)

    live.qa.api.V0Pairs = sampler
    compare_history = args.memory == "vl4expanded"
    automatic = args.memory == "vl4auto"
    if automatic:
        from auto_read import focus_current, route
        from order_read import answer_order
        from opening_read import opening_only
        if args.verify_actors:
            from verified_answer import answer_verified, eligible
    if compare_history or automatic:
        from native_bank import NativeHistory
    def new_memory():
        if automatic and args.sample_period == 1:
            class OpeningHistory(NativeHistory):
                def __init__(self):
                    super().__init__()
                    self.opening = []

                def append(self, packet):
                    super().append(packet)
                    if packet.timestamp < 8 and len(self.opening) < 8:
                        self.opening.append(self.raw.recent[-1])
            return OpeningHistory()
        return NativeHistory() if compare_history or automatic else Memory()

    memory = new_memory()

    def commit(a, b, padding):
        if readers is not None:
            readers.commit(a, b, padding)
            return
        memory.append(a)
        if not padding:
            memory.append(b)

    live.emit("loading", directory=directory.name)
    records = []
    committed_pairs = 0
    max_pair_wait_s = 0.0
    model = {"raw35":"q35", "raw8":"vl8"}.get(args.memory, "vl4")
    detail = DetailFrames(media)
    previous_order_window = None
    pruner=None
    if automatic and args.verify_actors and args.sample_period==1:
        from dtd_reader import installed
        pruner=installed(directory)

    def answer(url, frames, prompt, on_text, evidence, on_check=None):
        nonlocal previous_order_window
        if pruner is not None: pruner.question(evidence.get("auto_route"),len(frames))
        previous = previous_order_window
        previous_order_window = None
        if evidence.get("auto_route") == "order":
            window = tuple(zip(evidence["frame_pts"], evidence["jpeg_sha"]))
            # The single slot checks the full text and media sequence itself.
            reuse = previous == window or bool(
                args.sample_period == 1 and args.verify_actors and previous and window and previous[0] == window[0]
            )
            result = answer_order(url, frames, prompt, on_text, context_limit=4096, cache_prompt=reuse)
            previous_order_window = window
            return dict(result, order_prefix_reuse=reuse)
        if automatic and args.verify_actors and args.sample_period == 1 and evidence.get("auto_route") == "history" and eligible(prompt):
            return answer_verified(url, frames, prompt, on_text, on_check)
        if model == "vl8":
            available = next(s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith("MemAvailable:"))
            if int(available.split()[1]) < 160*1024:
                raise RuntimeError("8B 提交前可用内存低于 160 MiB，已结束本次会话")
        if evidence.get("auto_route") == "opening" and any('\u3400' <= c <= '\u9fff' for c in prompt):
            prompt += "\n用一个短语回答；只保留问题询问的属性或动作。"
        limit = 1280 if model == "vl8" else 4096 if compare_history or evidence.get("auto_route") in ("history","opening") else None
        if automatic and evidence.get("auto_route") == "current":
            prompt = focus_current(prompt)
        return ask_demo(url, frames, prompt, on_text, context_limit=limit)
    @contextmanager
    def read(mode, prompt):
        if readers is not None and mode != "vl4auto":
            with readers.read("raw4b" if mode == "vl4detail" else mode) as (frames, evidence):
                if mode == "vl4detail":
                    try:
                        frames = detail.read(frames)
                        evidence = dict(evidence, resolution=[512,384])
                    except (OSError, ValueError, DecodeError) as exc:
                        evidence = dict(evidence, resolution=[384,288], detail_fallback=str(exc))
                if "frame_pts" in evidence:
                    evidence = dict(evidence, jpeg_sha=[hashlib.sha256(f.jpeg).hexdigest() for f in frames])
                yield frames, evidence
        else:
            method = route(prompt) if mode == "vl4auto" else None
            bank = memory.raw if method == "current" or (compare_history and mode == "raw4b") else memory
            frames=bank.frames()
            if method == "history" and args.sample_period == 1 and opening_only(prompt):
                method = "opening"
                frames = memory.opening
            yield frames,dict(frame_pts=[f.pts for f in frames],window=[f.index for f in frames],
                              jpeg_sha=[hashlib.sha256(f.jpeg).hexdigest() for f in frames],
                              last_pts=frames[-1].pts if frames else None,last_frame=frames[-1].index if frames else None,
                              **({"auto_route":method} if method else {}))

    with ExitStack() as stack:
        readers = None
        exchange = stack.enter_context(TemporaryDirectory(dir="/dev/shm", prefix="vl4demo-")) if model=="vl4" and not compare_history else None
        log = stack.enter_context((directory/"server.log").open("wb"))
        if pruner is not None:
            from vl4b import history_pruner
            stack.callback(history_pruner.reset, history_pruner.set(pruner))
        url = stack.enter_context(server(log, model, exchange=exchange, extra_env=pruner.server_env() if pruner else None))
        if exchange is not None:
            from projected_reader import Readers, MODES
            readers = Readers(url, exchange, memory if automatic else None)
        player = live.Player(media, args.seconds)
        player.memory_modes = (*MODES, "vl4detail") if readers is not None else (args.memory,)
        if compare_history:
            player.memory_modes = ("raw4b","vl4expanded")
        elif automatic:
            player.memory_modes = ("vl4auto","raw4b","vl4ls")
        worker = threading.Thread(target=player.produce, daemon=True)
        threading.Thread(target=player.reader, daemon=True).start()
        worker.start()
        live.emit("ready", video=args.video, seconds=args.seconds)
        try:
            while True:
                try:
                    item = player.q.get(timeout=0.25)
                except queue.Empty:
                    if player.error:
                        raise player.error
                    if not worker.is_alive():
                        raise RuntimeError("视频源提前结束")
                    continue
                if item["kind"] == "end":
                    live.emit("playback_ended")
                    break
                if item["kind"] == "pair":
                    commit(*item["payload"])
                    committed_pairs += 1
                    max_pair_wait_s = max(max_pair_wait_s, item["dequeued"] - item["enqueued"])
                    continue
                row = item["row"]
                qid = row["id"]
                mode = row.get("memory",args.memory)
                read_started = monotonic()
                with read(mode, row["prompt"]) as (frames, evidence):
                    read_prepare_s = monotonic() - read_started
                    if not frames:
                        live.emit("rejected", id=qid, reason="等待第一对采样画面")
                    else:
                        assert evidence["last_pts"] <= row["cut"] + 1e-6
                        live.emit("evidence",id=qid,memory=mode,read_prepare_s=read_prepare_s,**evidence)
                        live.emit("qa_start",id=qid)
                        try:
                            ans=answer(url,frames,row["prompt"],lambda text: live.emit("qa_text",id=qid,text=text),evidence,
                                       lambda: live.emit("qa_rechecking",id=qid))
                        except QuestionTooLong as exc:
                            live.emit("rejected", id=qid, reason=str(exc))
                            with player.lock:
                                player.inflight -= 1
                            continue
                        live.emit("generation_end",id=qid,reason=ans["reason"],limit=ans["limit"])
                        review = ans.get("verification")
                        live.emit("answer",id=qid,text=ans["text"],
                                  **({"actor_review": review["decision"]} if review else {}))
                        with player.q.mutex:
                            queued_pairs = sum(x["kind"] == "pair" for x in player.q.queue)
                        records.append(dict(row,**ans,**evidence,evidence=evidence,read_prepare_s=read_prepare_s,
                                            queued_pairs_after_answer=queued_pairs))
                        live.qa.save(directory/"answers.jsonl",records[-1])
                with player.lock:
                    player.inflight -= 1
        finally:
            player.cancel.set()
            worker.join(5)
        if args.verify:
            previous_order_window = None
            if pruner is not None: pruner.reset()
            memory = new_memory()
            if readers is not None:
                readers = Readers(url,exchange,memory if automatic else None)
            driver = sampler(media, commit)
            try:
                for row in records:
                    driver.advance(row["cut"])
                    with read(row.get("memory",args.memory),row["prompt"]) as (frames,evidence):
                        assert evidence==row["evidence"]
                        assert answer(url,frames,row["prompt"],lambda _:None,evidence)["text"]==row["text"]
            finally:
                driver.close()
    info = dict(
        directory=directory.name,
        model={"q35":"Qwen3.5-4B-Q4_K_M", "vl8":"Qwen3-VL-8B-Instruct-Q4_K_M",
               "vl4":"Qwen3-VL-4B-Instruct-Q4_K_M"}[model],
        questions=len(records),
        sample_period=args.sample_period,
        verified=args.verify,
        source_status=player.status, committed_pairs=committed_pairs, max_pair_queue_wait_s=max_pair_wait_s,
        history_pruning="dtd-0.7" if pruner else "full",
    )
    (directory / "complete.json").write_text(json.dumps(info))
    live.emit("complete", **info)
