"""Summarize durable board-side measurements, including a safety-stop partial run."""
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median


def rows(p):
    out=[]
    if p.exists():
        for line in p.read_text().splitlines():
            if line: out.append(json.loads(line))
    return out


def distribution(values):
    if not values: return {"n":0}
    values=sorted(values)
    return dict(n=len(values),min=values[0],p50=median(values),p95=values[math.ceil(.95*len(values))-1],max=values[-1])


def summarize(root):
    telemetry=rows(root/"telemetry.jsonl")
    events=rows(root/"events.jsonl")
    answers=rows(root/"answers.jsonl")
    outcome=json.loads((root/"outcome.json").read_bytes())
    done=outcome["complete"] or {}
    by_id={r["id"]:r for r in answers}
    first={}
    received={}
    sent=[]
    latency=[]
    for e in events:
        key=e.get("id")
        if e["event"]=="sent": sent.append(e["elapsed"])
        elif e["event"]=="received": received[key]=e["elapsed"]
        elif e["event"]=="qa_text" and e.get("text","").strip(): first.setdefault(key,e["elapsed"])
        elif e["event"]=="answer" and key in first and key in received:
            row=by_id.get(key,{})
            latency.append(dict(id=key,route=row.get("auto_route"),cut=row.get("cut"),
                                first_s=first[key]-received[key],answer_s=e["elapsed"]-received[key],
                                backlog_pairs=row.get("queued_pairs_after_answer"),reason=row.get("reason")))
    def text(name):
        p=root/name
        return p.read_text(errors="replace") if p.exists() else ""
    server=text("server.log")
    physical=[tuple(map(int,m)) for m in re.findall(r"^PHYSICAL_TRIM \S+ (\d+) (\d+) (-?\d+)$",server,re.M)]
    request_trims=[]
    count=0
    for line in server.splitlines():
        m=re.match(r"PHYSICAL_TRIM \S+ (\d+) (\d+) (-?\d+)$",line)
        if m and int(m[3])==0 and int(m[2])<int(m[1]): count+=1
        if "stop processing: n_tokens" in line:
            request_trims.append(count)
            count=0
    ram=text("ram.log")
    watts=[int(x)/1000 for x in re.findall(r"\bVDD_IN (\d+)mW/",ram)]
    gpu=[int(x) for x in re.findall(r"\bGR3D_FREQ (\d+)%",ram)]
    ready=next((e["elapsed"] for e in events if e["event"]=="ready"),None)
    end=next((e["elapsed"] for e in events if e["event"]=="playback_ended"),None)
    result=dict(outcome=outcome,observed_media_wall_s=(end-ready if end is not None and ready is not None else None),
                questions_sent=len(sent),responses=len(answers),latency_from_board_received=latency,
                visible_s=distribution([x["first_s"] for x in latency]),
                full_answer_s=distribution([x["answer_s"] for x in latency]),
                peak_temp_c=max(t["peak_c"] for t in telemetry),available_mib=distribution([t["available_mib"] for t in telemetry]),
                fan_rpm=distribution([t["fan_rpm"] for t in telemetry]),swap_used_mib=distribution([t["swap_used_mib"] for t in telemetry]),
                power_w=distribution(watts),gpu_busy_pct=distribution(gpu),
                backlog_pairs=distribution([r["queued_pairs_after_answer"] for r in answers]),
                reasons=dict(Counter(r.get("reason") for r in answers)),routes=dict(Counter(r.get("auto_route") for r in answers)),
                dtd=dict(physical_lines=len(physical),fewer_tokens=sum(n<t and rc==0 for t,n,rc in physical),
                         failed=sum(rc!=0 for _,_,rc in physical),saved_tokens=sum(t-n for t,n,rc in physical if rc==0),
                         requests_using_reduction=sum(n>0 for n in request_trims),finished_server_requests=len(request_trims)))
    if done:
        status=done["source_status"]
        result["aligned_pairs"]=done["committed_pairs"]==status["complete_pairs"] and (
            done["committed_pairs"]*2+status["pending_real_samples"]==status["real_samples"]+status["synthetic_samples"])
    return result


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    data=summarize(root)
    (root/"stats.json").write_text(json.dumps(data,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in data.items() if k not in ("latency_from_board_received","outcome")},ensure_ascii=False))
