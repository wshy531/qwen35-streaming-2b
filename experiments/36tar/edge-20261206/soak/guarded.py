"""Run the published DTD soak only in board profile 4 (40W)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from stats import summarize
import soak


def mode():
    return subprocess.check_output(["nvpmodel", "-q"], text=True).strip().splitlines()


def counters():
    files = sorted(Path("/sys/class/hwmon").glob("hwmon*/oc[123]_event_cnt"))
    values = {f.name: int(f.read_text()) for f in files}
    if len(files) != 3 or set(values) != {"oc1_event_cnt", "oc2_event_cnt", "oc3_event_cnt"}:
        raise RuntimeError("missing or ambiguous OC telemetry")
    return values


def check():
    return {"mode": mode(), "oc": counters(), "sensors": soak.sample()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    entry = check()
    print(json.dumps(entry), flush=True)
    if args.check_only:
        return 0
    if entry["mode"] != ["NV Power Mode: 40W", "4"]:
        raise RuntimeError("profile 4 (40W) must be active")
    if args.baseline:
        ref = json.loads(args.baseline.read_bytes())
        if ref["oc"] != entry["oc"]:
            raise RuntimeError("OC counters changed between sessions")
    Path("entry.json").write_text(json.dumps(entry, indent=2))
    sensor = soak.sample
    def protected_sample():
        values = sensor()
        oc = counters()
        if oc != entry["oc"]:
            record = dict(before=entry["oc"], after=oc, wall=time.time(), sensors=values)
            Path("protection.json").write_text(json.dumps(record, indent=2))
            raise RuntimeError("OC counter changed: "+str(oc))
        return dict(values, oc=oc)
    soak.sample = protected_sample
    rc = soak.run()
    result = summarize(Path.cwd())
    Path("stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if not rc and (not result.get("aligned_pairs") or result["responses"] != soak.LIMIT // 60
        or result["dtd"]["requests_using_reduction"] == 0 or result["dtd"]["failed"]
        or counters() != entry["oc"] or mode() != entry["mode"]):
        raise RuntimeError("incomplete first-stage acceptance; stop further load")
    return rc


if __name__ == "__main__":
    sys.exit(main())
