"""Bounded, single-session Jetson soak. Run from a fresh directory on the board."""
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import threading
import time
from collections import Counter

ROOT = Path.cwd()
HOME = Path.home()
DEMO = HOME / "jetson-demo-20261121"
PLAYER = Path(__file__).resolve().parent / "player_bc304921025aa24dbba699209adc1d472eb4be9a14cb27f41fe30555b67879c5.pyz"
SO = HOME / "jetson-vl4b-product-v1/extensions/dtd-07.so"
MEDIA = HOME / "jetson-model-alignment-20261118/attempt-01"
LIMIT = 12 * 3600
QUESTIONS = ("之前画面里出现过哪些活动？", "现在画面中的人在做什么？")
now = time.monotonic


def save(name, row):
    with (ROOT/name).open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=False), file=f, flush=True)


def sample():
    temperatures = {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        name = (zone/"type").read_text().strip()
        temperatures[name] = int((zone/"temp").read_text())/1000
    if not all(0 < temperatures.get(n, 0) < 120 for n in ("cpu-thermal", "gpu-thermal", "tj-thermal")):
        raise RuntimeError("missing or invalid thermal telemetry")
    mem = {s.split(":")[0]:int(s.split()[1])/1024 for s in Path("/proc/meminfo").read_text().splitlines() if ":" in s}
    vm = dict(s.split() for s in Path("/proc/vmstat").read_text().splitlines())
    rpm_files = list(Path("/sys/class/hwmon").glob("hwmon*/rpm"))
    if len(rpm_files)!=1:
        raise RuntimeError("invalid fan telemetry")
    return dict(temperature=temperatures, peak_c=max(temperatures.values()), fan_rpm=int(rpm_files[0].read_text()),
                available_mib=mem["MemAvailable"], swap_used_mib=mem["SwapTotal"]-mem["SwapFree"],
                swapout_pages=int(vm["pswpout"]), disk_free_mib=shutil.disk_usage(ROOT).free/1048576)


def run():
    assert not (ROOT/"events.jsonl").exists()
    assert hashlib.sha256(PLAYER.read_bytes()).hexdigest() == PLAYER.stem[len("player_"):]
    assert hashlib.sha256(SO.read_bytes()).hexdigest() == "5893d5cea3c58dc2fd54907d65b6735725ff067a590564c220dc1592343b927c"
    subprocess.run(["systemctl","is-active","--quiet","nvfancontrol"],check=True)
    first = sample()
    save("telemetry.jsonl",dict(elapsed=0,**first))
    if first["peak_c"] >= 60 or first["available_mib"] < 4800 or first["disk_free_mib"] < 2048:
        raise RuntimeError("board not ready at idle")
    # Virtual concatenation keeps the video bytes, model and memory alive across boundaries.
    source = ROOT/"source.mp4"
    source.symlink_to(MEDIA/"videos/sample_243_real.mp4")
    playlist = ROOT/"repeat.ffconcat"
    playlist.write_text("ffconcat version 1.0\n"+("file source.mp4\n"*68))
    with (ROOT/"stderr.log").open("w") as err:
        p = subprocess.Popen(["flock","-n","-E","75","-F",str(DEMO/"model.lock"),
                              str(MEDIA/"venv/bin/python"),"-Bu",str(PLAYER),str(playlist),"--seconds",str(LIMIT),
                              "--memory","vl4auto","--sample-period","1","--verify-actors"],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,
                             start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS="1",HF_HUB_OFFLINE="1",
                             TOKENIZERS_PARALLELISM="false"))
        begin=now()
        events=queue.Queue()
        def collect():
            for line in p.stdout:
                events.put((now(),line))
            events.put((now(),None))
        threading.Thread(target=collect,daemon=True).start()
        started=None
        sent=None
        session=None
        last_probe=0
        next_q=24
        n=0
        completed=None
        guarded={}
        reason="unexpected exit"
        def trap(signum, _):
            raise RuntimeError("external stop signal "+str(signum))
        signal.signal(signal.SIGTERM, trap)
        signal.signal(signal.SIGINT, trap)
        try:
            while True:
                t=now()
                if t-last_probe>=2:
                    row=sample()
                    save("telemetry.jsonl",dict(elapsed=t-begin,**row))
                    last_probe=t
                    if row["peak_c"]>=75 or row["available_mib"]<192 or row["disk_free_mib"]<1024:
                        raise RuntimeError("immediate resource stop")
                    for name,flag,seconds in (("high temperature",row["peak_c"]>=70,30),
                                               ("low available memory",row["available_mib"]<512,10),
                                               ("fan not turning",row["peak_c"]>=55 and row["fan_rpm"]<=0,20)):
                        if flag:
                            if t-guarded.setdefault(name,t)>=seconds: raise RuntimeError(name)
                        else: guarded.pop(name,None)
                    if t-begin>LIMIT+150 or (started is None and t-begin>90) or (sent is not None and t-sent>50):
                        raise RuntimeError("runtime or response deadline")
                if started and sent is None and next_q<LIMIT-15 and t-started>=next_q:
                    question=QUESTIONS[n%2]
                    save("events.jsonl",dict(event="sent",elapsed=t-begin,question=question))
                    p.stdin.write(question+"\n")
                    p.stdin.flush()
                    sent=t
                    n+=1
                    next_q+=60
                try: stamp,line=events.get(timeout=.25)
                except queue.Empty: continue
                if line is None: break
                e=json.loads(line)
                save("events.jsonl",dict(e,elapsed=stamp-begin))
                kind=e["event"]
                if kind=="session_dir":
                    session=(PLAYER.parent/e["directory"]).resolve()
                    assert session.parent==PLAYER.parent and session.name.startswith("run-")
                elif kind=="ready": started=stamp
                elif kind=="rejected": raise RuntimeError("question rejected: "+str(e))
                elif kind=="answer": sent=None
                elif kind=="complete": completed=e
            rc=p.wait(timeout=5)
            if rc!=0 or not completed:
                raise RuntimeError(f"player exit {rc}, complete={bool(completed)}")
            reason="duration completed"
        except Exception as exc:
            reason=str(exc)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try: p.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait(timeout=4)
            source.unlink(missing_ok=True)
            if session:
                for name in ("answers.jsonl","complete.json","server.log","ram.log"):
                    path=session/name
                    if path.is_file(): shutil.copyfile(path,ROOT/name)
            summary=dict(reason=reason, elapsed_s=now()-begin, started=started is not None, questions_sent=n,
                         session=str(session),complete=completed,returncode=p.returncode)
            (ROOT/"outcome.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            print(json.dumps(summary,ensure_ascii=False),flush=True)
        return 0 if reason=="duration completed" else 1

if __name__=="__main__":
    raise SystemExit(run())
