"""Recount the development, actor, and paired natural-question results."""
import csv
import json
from collections import Counter
from pathlib import Path


root=Path(__file__).resolve().parent/"evidence"
report=json.loads((root/"sft.json").read_bytes())


def load(name, count):
    with (root/name).open(encoding="utf8",newline="") as f:
        records=list(csv.DictReader(f))
    assert len(records)==count and [int(r["item"]) for r in records]==list(range(1,count+1))
    return records


dev=load("development.csv",228)
actors=load("actor.csv",140)
natural=load("natural.csv",24)
for arm in ("base","A","B","C"):
    for group,expected in report["development"].items():
        assert expected[arm]==sum(int(q[arm]) for q in dev if group=="all" or q["group"]==group)
    for group,counts in report["actor"][arm].items():
        assert counts==dict(Counter(q[arm] for q in actors if q["visibility"]==group))
    for group,stats in report["natural"][arm].items():
        assert stats["joint_correct"]==sum(int(q[arm]) for q in natural if q["group"]==group)
for name,v in report["development_paired"].items():
    new,old=name.split("_vs_")
    gain=sum(q[new]=="1" and q[old]=="0" for q in dev)
    loss=sum(q[new]=="0" and q[old]=="1" for q in dev)
    assert v==dict(gain=gain,loss=loss,net=gain-loss)
print("Verified 228 + 140 + 24 responses for each of four readers and all six development contrasts.")
