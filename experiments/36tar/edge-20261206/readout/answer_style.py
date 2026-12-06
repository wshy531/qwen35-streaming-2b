"""Response instructions for the interactive video demo."""
import re

MAX_ANSWER_TOKENS = 48

def direct_question(question):
    if re.search(r"[\u3400-\u9fff]", question):
        parts = [part.strip() for part in re.findall(r"[^？?]+[？?]?",question) if part.strip()]
        if len(parts) > 1 and len(re.findall(r"[？?]",question)) > 1:
            return ("根据同一段画面，按编号分别回答下面每个问题。每项一句；"
                    "看不清就写看不清。\n" + "\n".join(f"{i}. {s}" for i,s in enumerate(parts,1)))
        instruction = ("按要求直接作答。简单问题用一个词或短句，多个问题逐项答。"
                       "只说画面支持的内容，看不清就说看不清。省略开场白。")
    else:
        instruction = ("Answer directly in the requested language and format. Use a word or short phrase for a simple "
                       "question. Address every part. If you cannot tell from the video, say so. Skip the preamble.")
    return instruction + "\n\n" + question
