"""Fingerprint two private evaluation splits without publishing questions or labels."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def is_hash(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def freeze(items, excluded, size=500):
    """Inputs are actual request metadata. The local scoring key stays separate."""
    keys = {"id", "split", "family", "media_sha", "cutoff_ms", "pts_ms",
            "frame_sha", "question", "prompt_sha", "protocol_sha"}
    require(size > 0, "empty target")
    held = set(excluded)
    require(all(is_hash(s) for s in held), "invalid exclusion hash")
    by_split = {"validation": {}, "test": {}}
    ids = set()
    seen = {}
    family_count = {s: set() for s in by_split}
    protocols = set()
    inputs = set()
    for n, r in enumerate(items, 1):
        require(isinstance(r, dict) and set(r) == keys, f"fields at row {n}")
        i, s = r["id"], r["split"]
        require(isinstance(i, str) and i.strip() and i not in ids, f"id at row {n}")
        require(s in by_split, f"split at row {n}")
        require(isinstance(r["question"], str) and r["question"].strip(), f"question at row {n}")
        t, frames = r["pts_ms"], r["frame_sha"]
        require(type(r["cutoff_ms"]) is int and isinstance(t, list) and isinstance(frames, list)
                and len(t) == len(frames) > 0 and all(type(v) is int for v in t), f"frames at row {n}")
        require(0 <= t[0] and t == sorted(set(t)) and t[-1] <= r["cutoff_ms"], f"timeline at row {n}")
        require(all(is_hash(v) for v in (r["prompt_sha"], r["protocol_sha"], *frames)), f"hash at row {n}")
        for key in ("family", "media_sha"):
            token = r[key]
            require(is_hash(token) and token not in held, f"excluded or invalid {key} at row {n}")
            require(seen.setdefault(token, s) == s, f"cross-split {key} at row {n}")
        item_key = digest([r["question"], frames, t, r["prompt_sha"]])
        require(item_key not in inputs, f"duplicate request at row {n}")
        inputs.add(item_key)
        ids.add(i)
        family_count[s].add(r["family"])
        protocols.add(r["protocol_sha"])
        by_split[s][i] = digest(r)
    require(len(protocols) == 1, "use one evaluation protocol")
    require(all(len(v) == size for v in by_split.values()), "wrong split size")
    return {"protocol_sha": next(iter(protocols)), "splits": {
        s: {"questions": len(v), "families": len(family_count[s]), "sha256": digest(v)}
        for s, v in by_split.items()
    }}


def compare(grades, expected_ids):
    """Count paired outcomes including unresolved rows, never silently drop a question."""
    expected_ids = list(expected_ids)
    require(len(set(expected_ids)) == len(expected_ids) > 0, "invalid expected ids")
    scores = {}
    for row in grades:
        require(row["id"] not in scores, "duplicate grade")
        bits = (row["base"], row["candidate"])
        require(all(type(x) is bool or x is None for x in bits), "expected bool or null")
        scores[row["id"]] = ("pending" if None in bits else
                             {(True, True): "both", (False, True): "gained",
                              (True, False): "lost", (False, False): "neither"}[bits])
    require(set(scores) == set(expected_ids), "grade coverage mismatch")
    counts = Counter(scores.values())
    net = counts["gained"] - counts["lost"]
    return {k: counts[k] for k in ("both", "neither", "gained", "lost", "pending")} | {
        "n": len(scores), "net_bounds": [net-counts["pending"], net+counts["pending"]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_jsonl")
    parser.add_argument("exclusion_file", help="one lowercase SHA256 per line, training and prior sources")
    parser.add_argument("--expect", help="compare with an existing lock JSON")
    args = parser.parse_args()
    exclusions = Path(args.exclusion_file).read_text(encoding="utf-8-sig").split()
    require(exclusions, "missing private exclusion hashes")
    lock = freeze(rows(args.evaluation_jsonl), exclusions)
    if args.expect:
        require(lock == json.loads(Path(args.expect).read_text(encoding="utf-8-sig")), "lock mismatch")
    print(json.dumps(lock, indent=2, sort_keys=True))
