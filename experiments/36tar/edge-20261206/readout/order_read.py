"""Parse explicit Chinese A/B order questions and locate their events in supplied frames."""
import math
import re
from decimal import Decimal
from time import monotonic

PATTERNS = (
    re.compile(r"^(?:(?P<subject>[^，,。！？?]{0,18})是)?先(.+?)[，,]?还是先(.+)$"),
    re.compile(r"^(.+?)和(.+?)[，,]哪个(?:动作)?在前$"),
)


def parse_question(question):
    text = question.strip().rstrip("？?。 ")
    if re.search(r"[？?。！!\n]",text) or text.count("还是")>1:
        return None
    for pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            subject=match.groupdict().get("subject") or ""
            events = tuple(subject+value.strip(" ，,") for value in match.groups()[-2:])
            if events[0] != events[1] and all(0 < len(v) <= 55 for v in events):
                return events
    return None


def prompt(events):
    a,b = events
    return (f"甲：{a}。乙：{b}。分别找出甲、乙出现在哪一张所给画面。"
            "各抄该图前的秒数；看不到该幕就填无。只按格式回答：甲=秒数或无，乙=秒数或无。")


def displayed_slots(text,pts):
    match=re.fullmatch(r"\s*甲\s*[:：=＝]\s*(.+?)\s*[,，;；、\n]\s*乙\s*[:：=＝]\s*(.+?)\s*[。.！!]?\s*",text,re.S)
    if not match or not pts:
        return None
    indices=[]
    for raw in match.groups():
        if re.fullmatch("无|看不清|看不到|无法判断|没有|未出现|未见|未找到|不确定",raw.strip().rstrip("。.")):
            indices.append(None)
            continue
        number=re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:秒|s)?[。.]?",raw.strip())
        if not number:return None
        t=float(number[1])
        index=min(range(len(pts)),key=lambda i:abs(pts[i]-t))
        if abs(pts[index]-t)>.51:return None
        indices.append(index)
    return indices


TIME = r"([0-9]+(?:\.[0-9]{1,2})?)"
RANGES = re.compile(
    rf"\s*甲\s*[:：=＝]\s*{TIME}\s*-\s*{TIME}\s*[,，]\s*"
    rf"乙\s*[:：=＝]\s*{TIME}\s*-\s*{TIME}\s*[。]?\s*"
)


def strict_range_slots(text, pts, reason):
    """Return inclusive slot pairs only when all four displayed labels match uniquely."""
    match = RANGES.fullmatch(text)
    if reason != "eos" or not match or not pts:
        return None
    if any(not math.isfinite(t) or t < 0 for t in pts):
        return None
    if any(a >= b for a, b in zip(pts, pts[1:])):
        return None
    labels = [Decimal(f"{t:.2f}") for t in pts]
    slots = []
    for endpoint in match.groups():
        label = Decimal(endpoint)
        if labels.count(label) != 1:
            return None
        slots.append(labels.index(label))
    a, b, c, d = slots
    if a < b and c < d and (b < c or d < a):
        return ((a, b), (c, d))
    return None


def answer_order(url,frames,question,on_text,*,context_limit=None,cache_prompt=False):
    """Return None for ordinary questions so the original streaming reader handles them."""
    from answer_style import direct_question, MAX_ANSWER_TOKENS
    from vl4b import ask
    events=parse_question(question)
    if not events:
        return None
    start=monotonic()
    model_prompt=direct_question(prompt(events))
    result=ask(url,frames,model_prompt,lambda _:None,max_tokens=MAX_ANSWER_TOKENS,cache_prompt=cache_prompt,context_limit=context_limit)
    pts = [frame.pts for frame in frames]
    slots = displayed_slots(result["text"], pts)
    ranges = strict_range_slots(result["text"], pts, result["reason"]) if slots is None else None
    order = None
    if result["reason"] == "eos" and slots is not None and None not in slots and slots[0] != slots[1]:
        order = slots[0] < slots[1]
    elif ranges is not None:
        order = ranges[0][1] < ranges[1][0]
    if order is None:
        visible = "从已看到的画面，还不能确认这两个动作的先后。"
    else:
        first, second = events if order else events[::-1]
        visible = f"先{first}，后{second}。"
    if ranges is not None:
        result["order_ranges"] = ranges
    on_text(visible)
    elapsed=monotonic()-start
    return dict(result,text=visible,model_prompt=model_prompt,limit=MAX_ANSWER_TOKENS,first_text_s=elapsed,return_s=elapsed,order_slots=slots,
                localization_text=result["text"],localization_first_s=result["first_text_s"])
