"""Keep the previous full visual features addressable across an automatic-reader cache hit."""
from hashlib import sha256
from pathlib import Path
import os

LIB = Path.home()/"jetson-vl4b-product-v1/extensions/dtd-07.so"
LIB_SHA = "5893d5cea3c58dc2fd54907d65b6735725ff067a590564c220dc1592343b927c"

class HistoryPruner:
    def __init__(self,directory):
        self.manifest=directory/"dtd-roles.txt"
        self.manifest.write_text("")
        self.previous=[]
        self.automatic=True
        self.fresh=False
        self.eligible=False

    def server_env(self):
        preload=os.environ.get("LD_PRELOAD")
        return dict(LD_PRELOAD=str(LIB)+(":"+preload if preload else ""),
                    QWEN_TRIM_MANIFEST=str(self.manifest),OPENBLAS_NUM_THREADS="1")

    def reset(self):
        self.previous=[]
        self.fresh=True

    def question(self,route,count):
        automatic=route is not None
        if automatic!=self.automatic: self.reset()
        self.automatic=automatic
        self.eligible=route=="history" and count>8

    def prepare(self,frames,cache_prompt):
        from vl4b import Frame
        if self.fresh:
            cache_prompt=False
            self.fresh=False
        if not self.automatic:
            self.manifest.write_text("")
            return frames,cache_prompt
        sent=[];current=[];roles={};shared=True
        for j,f in enumerate(frames):
            raw=sha256(f.jpeg).hexdigest()
            trim=self.eligible and 0<j<len(frames)-4
            shared=shared and j<len(self.previous) and self.previous[j][:2]==(raw,f.pts)
            if shared:
                if not self.previous[j][2]: trim=False
                elif not trim: shared=False
            before=current[-1][0] if trim else "-"
            body=f.jpeg+b"HOT_DTD_07"+before.encode() if trim else f.jpeg
            encoded_id=sha256(body).hexdigest() if trim else raw
            roles[encoded_id]=f"hot:{raw}:{before}"
            sent.append(Frame(f.begin,f.end,f.pts,f.index,body))
            current.append((raw,f.pts,trim))
        self.previous=current
        self.eligible=False
        self.manifest.write_text("".join(f"{key} {value}\n" for key,value in roles.items()))
        return sent,cache_prompt

def installed(directory):
    if LIB.is_file() and sha256(LIB.read_bytes()).hexdigest()==LIB_SHA:
        return HistoryPruner(directory)
    return None
