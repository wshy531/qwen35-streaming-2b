"""Choose the live 4B readout from the user's question alone."""
import re

from order_read import parse_question


HISTORY = re.compile(
    r"之前|以前|此前|先前|早些|刚开始|一开始|开头|片头|最初|最早|第一次|最先|起初|"
    r"后来|曾经|先后|先.{0,24}(?:再|后|还是)|顺序|依次|分别|全过程|整个|总结|回顾|"
    r"截至|(?:现在|目前|此刻)为止|出现(?:过|了)|那时|当时|那一刻|那时候|"
    r"(?:刚才|刚刚).{0,10}(?:和|跟|相比|对比).{0,4}现在|从.{1,12}到现在|"
    r"几次|发生过|做过|拿过|穿过|戴过|过什么|一直|第.{0,4}(?:次|秒|分钟)|"
    r"\b(?:before|earlier|previously|beginning|initially|after|first|order|sequence|"
    r"throughout|summary|summari[sz]e|how many times|used to|was wearing|did .+ do)\b", re.I)
CURRENT = re.compile(
    r"手里|手上|画面中|什么颜色|什么字|写着|"
    r"\b(?:now|currently|right now|at the moment|last few seconds|holding|what colou?r|wearing)\b", re.I)
PRESENT = re.compile(r"(?<!出)现在|此刻|当前|目前(?!能|可|看)|眼前|正在|在(?:做|干)(?:什么|啥|嘛)|在忙什么")
RECENT = re.compile(r"刚才|刚刚|前几秒|刚过去")
EVENT_ANCHOR = re.compile(r"的时候|时[，,]|时.{1,15}在(?:做|干)|之后|以后|接着|随后")


def focus_current(question):
    if PRESENT.search(question) and not RECENT.search(question) and len(re.findall(r"[？?]", question)) <= 1:
        return "根据最后几张连续画面判断，只用一句话回答最后画面中的情况。\n" + question
    return question


def route(question):
    if parse_question(question):
        return "order"
    if HISTORY.search(question):
        return "history"
    if RECENT.search(question):
        return "current"
    if EVENT_ANCHOR.search(question):
        return "history"
    if PRESENT.search(question):
        return "current"
    if "哪些" in question or "一共" in question:
        return "history"
    if CURRENT.search(question):
        return "current"
    return "history"
