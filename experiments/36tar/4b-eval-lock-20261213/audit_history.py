"""Offline checks of frame indices and previously generated dialogue in a causal replay."""
from hashlib import sha256
import json


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dialogue(rows, chain, turn):
    """Return previous user/model turns from this chain, excluding interleaved probes."""
    require(len(chain) == 3 and all(type(i) is int and 0 <= i < len(rows) for i in chain),
            "invalid chain indices")
    require(sorted(set(chain)) == chain and turn in chain, "wrong chain order")
    messages = []
    for i in chain[:chain.index(turn)]:
        r = rows[i]
        require(r["cut"] < rows[turn]["cut"], "future answer")
        require(all(isinstance(r[k], str) and r[k].strip() for k in ("prompt", "text")),
                "empty question or answer")
        messages.extend([dict(role="user", content=r["prompt"]),
                         dict(role="assistant", content=r["text"])])
    return messages


def history_digest(messages):
    return sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def check_images(index, committed, cut, selected):
    """index is the sampled stream in display order. Only complete pairs are released."""
    require(type(committed) is int and 0 < committed <= len(index) and committed % 2 == 0,
            "incomplete or impossible committed prefix")
    require(all(type(i) is int and 0 <= i < committed for i in selected),
            "uncommitted frame")
    require(selected and selected == sorted(set(selected)), "duplicate or unordered frames")
    require(0 <= index[committed - 1][1] <= cut, "future evidence")
    require(all(0 <= index[i][1] <= cut for i in selected), "invalid timestamp")
    require(all(index[i][1] < index[j][1] for i, j in zip(selected, selected[1:])),
            "unordered timestamps")
    return [index[i][2] for i in selected]


def interventions(selected, committed, evidence, replacement):
    """For a single sufficient frame. A missing restoration arm means exact reuse."""
    require(type(committed) is int and committed >= 6 and committed % 2 == 0,
            "invalid pair count")
    require(evidence and replacement in evidence and
            all(type(i) is int and 0 <= i < committed for i in evidence),
            "invalid evidence")
    require(all(type(i) is int and 0 <= i < committed for i in selected)
            and selected == sorted(set(selected)), "invalid default")
    recent = list(range(committed - 4, committed))
    require(selected[-4:] == recent, "recent suffix changed")
    conditions = {"default": selected.copy(), "recent": recent}
    if set(selected).isdisjoint(evidence):
        require(len(selected) > 5, "no replaceable historical slot")
        old = min(selected[1:-4], key=lambda i: (abs(i - replacement), i))
        conditions["restored"] = sorted(set(selected).difference([old]) | {replacement})
    return conditions
