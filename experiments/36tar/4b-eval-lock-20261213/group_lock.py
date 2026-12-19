"""Optional second pass for the proposed 500 + 500 composition. Python 3.10+."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval_lock import digest, freeze, is_hash, require, rows

SIZE = {"current": 1, "history": 1, "pair": 2, "chain": 3}
QUOTA = {"current": 100, "history": 150, "pair": 100, "chain": 150}


def audit(items, annotations, excluded, prior_frames=()):
    """Checks a label-free sidecar. A frame collision goes to review, never to deletion."""
    items = list(items)
    core = freeze(items, excluded)
    index = {r["id"]: r for r in items}
    frames = set(prior_frames)
    require(all(is_hash(h) for h in frames), "invalid prior frame hash")
    fields = {"id", "kind", "unit", "turn", "evidence_end_ms"}
    counted = defaultdict(Counter)
    units = defaultdict(list)
    images = defaultdict(set)
    clips = defaultdict(set)
    signed = {}
    intervals = defaultdict(Counter)
    for n, tag in enumerate(annotations, 1):
        require(isinstance(tag, dict) and set(tag) == fields, f"sidecar fields at row {n}")
        i = tag["id"]
        require(isinstance(i, str) and i in index and i not in signed, f"sidecar id at row {n}")
        r = index[i]
        kind, unit, turn = tag["kind"], tag["unit"], tag["turn"]
        require(isinstance(kind, str) and kind in SIZE and is_hash(unit), f"unit at row {n}")
        require(type(turn) is int and 1 <= turn <= SIZE[kind], f"turn at row {n}")
        end = tag["evidence_end_ms"]
        split = r["split"]
        if kind == "history":
            require(type(end) is int and 0 <= end < r["cutoff_ms"], f"evidence time at row {n}")
            delay = r["cutoff_ms"] - end
            label = ("under_30" if delay < 30000 else "30_to_lt120" if delay < 120000 else
                     "120_to_lt300" if delay < 300000 else "300_plus")
            intervals[split][label] += 1
        else:
            require(end is None, f"unexpected evidence time at row {n}")
        counted[split][kind] += 1
        units[unit].append((turn, kind, r))
        for h in r["frame_sha"]:
            images[h].add(split)
        clips[tuple(r["frame_sha"])].add(split)
        signed[i] = digest(tag)
    require(len(signed) == len(index), "missing sidecar rows")
    for values in units.values():
        values.sort(key=lambda x: x[0])
        _, kind, first = values[0]
        group = [r for _, _, r in values]
        require([(t, k) for t, k, _ in values] == [(a+1, kind) for a in range(SIZE[kind])],
                "wrong number, order or kind of turns")
        require(all(r["split"] == first["split"] for r in group), "unit crosses splits")
        if kind == "pair":
            require(first["question"] == group[1]["question"], "pair question mismatch")
            # Only this eligibility check ignores order and multiplicity. The lock keeps both.
            require(set(first["frame_sha"]) != set(group[1]["frame_sha"]),
                    "pair has the same distinct frames")
        elif kind == "chain":
            require(len({(r["family"], r["media_sha"]) for r in group}) == 1, "chain source mismatch")
            require(all(a["cutoff_ms"] < b["cutoff_ms"] for a, b in zip(group, group[1:])),
                    "non-increasing chain cutoff")
    for split in ("validation", "test"):
        require(counted[split] == QUOTA, "unexpected composition")
    flags = dict(prior_frame_hits=len(frames.intersection(images)),
                 cross_split_frames=sum(len(s) > 1 for s in images.values()),
                 cross_split_sequences=sum(len(s) > 1 for s in clips.values()))
    return {"lock": {"inputs": core, "sidecar_sha": digest(signed)}, "questions": dict(counted),
            "history_delay_seconds": dict(intervals), "units": len(units),
            "prior_frames_checked": len(frames), "review": flags}


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "sidecar", "excluded", "prior_frames"):
        p.add_argument(name)
    p.add_argument("--expect", help="another run's output, compare only the common lock")
    a = p.parse_args()
    def hashes(path):
        data = Path(path).read_text(encoding="utf-8-sig").split()
        require(data, "missing exclusion or frame hashes")
        return data
    result = audit(rows(a.evaluation), rows(a.sidecar), hashes(a.excluded), hashes(a.prior_frames))
    if a.expect:
        expected = json.loads(Path(a.expect).read_text(encoding="utf-8-sig"))
        require(expected["lock"] == result["lock"], "common inputs or sidecar changed")
    print(json.dumps(result, indent=2, sort_keys=True))
    if any(result["review"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    cli()
