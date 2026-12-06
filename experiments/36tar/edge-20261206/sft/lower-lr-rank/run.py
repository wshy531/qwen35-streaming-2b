"""Paired 3000-window SFT with a fixed order and different per-window loss weights."""
import json
import os
import random
import time
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile

BASE = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
MANIFEST = "076648d1a02850191fb97a12cb17da7b735565a7361d0208ba631d16d2657a7e"
LATEST = Path("latest.pt")
COUNTS = {"full": 2100, "partial": 600, "unknown": 300}


def inputs():
    from collections import Counter
    recipe=json.loads(Path("recipe.json").read_bytes())
    arm=recipe["arm"]
    assert arm=="equal30_r4_lr5e5" and recipe["learning_rate"]==5e-5 and recipe["rank"]==recipe["alpha"]==4
    assert recipe["model"]=="Qwen/Qwen3-VL-4B-Instruct" and recipe["revision"]==BASE
    assert hash_file(Path("clean.jsonl"))==MANIFEST==recipe["manifest"]
    rows=[json.loads(line) for line in Path("clean.jsonl").read_bytes().splitlines()]
    assert Counter(r["final_bucket"] for r in rows)==COUNTS
    assert all(r["split"]=="train" and len(r["pts"])==len(r["jpeg"]) for r in rows)
    weights={"full":1.0,"partial":1.0,"unknown":1.0}
    assert abs(sum(COUNTS[k]*w for k,w in weights.items())-3000)<1e-8
    assert {rows[i]["final_bucket"] for i in recipe["preflight_indices"]}==set(COUNTS)
    order=list(range(len(rows)))
    random.Random(20261129).shuffle(order)
    groups=[order[i:i+4] for i in range(0,len(rows),4)]
    steps=tuple(recipe["steps"])
    assert steps==(62,750) and len(groups)==750
    return recipe,steps,rows,groups,weights


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    from safetensors.torch import load_file
    import torch
    from train import AutoProcessor, Qwen3VLForConditionalGeneration, attach, encode, save
    recipe,steps,rows,groups,weights=inputs()
    assert "A800" in torch.cuda.get_device_name() and torch.cuda.device_count()==1
    torch.manual_seed(20261129)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark=False
    proc = AutoProcessor.from_pretrained("weights",local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained("weights",dtype=torch.bfloat16,
            local_files_only=True,attn_implementation="sdpa").cuda().train()
    model.config.use_cache=False
    from order_preflight import preflight
    adapters=preflight(model,proc,rows,recipe)
    params=[p for p in model.parameters() if p.requires_grad]
    assert len(adapters)==2*model.config.text_config.num_hidden_layers
    count=sum(p.numel() for p in params)
    expected=sum((m.base.in_features+m.base.out_features)*m.a.out_features for m in adapters.values())
    assert count==expected and (recipe["model"].endswith("8B-Instruct") or count==1474560)
    print("trainable",recipe["model"],len(adapters),count,flush=True)
    opt=torch.optim.AdamW(params,lr=recipe["learning_rate"],weight_decay=0.0)
    assert opt.param_groups[0]["lr"]==5e-5
    print("actual lr/rank/alpha", opt.param_groups[0]["lr"], next(iter(adapters.values())).a.out_features, recipe["alpha"], flush=True)
    fingerprint=sha256(json.dumps(groups).encode()).hexdigest()
    signature=(recipe["arm"],recipe["revision"],recipe["manifest"],fingerprint,sha256(Path("run.py").read_bytes()).hexdigest(),sha256(Path("train.py").read_bytes()).hexdigest(),steps,recipe["model"])
    logs=Path("loss.jsonl")
    def persist(step):
        state=dict(signature=signature,step=step,groups=groups,weights=[p.detach().cpu() for p in params],
            optimizer=opt.state_dict(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            log_size=logs.stat().st_size)
        torch.save(state,"latest.pending")
        os.replace("latest.pending",LATEST)
    def restore():
        state=torch.load(LATEST,map_location="cpu",weights_only=True)
        assert state["signature"]==signature and state["groups"]==groups
        with torch.no_grad():
            for p,v in zip(params,state["weights"],strict=True):p.copy_(v)
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        for p,ref in zip(params,state["weights"],strict=True):
            assert torch.equal(p.detach().cpu(),ref)
        for group in state["optimizer"]["param_groups"]:
            for ident in group["params"]:
                for field,value in state["optimizer"]["state"].get(ident,{}).items():
                    assert torch.equal(opt.state[params[ident]][field].cpu(),value.cpu())
        assert torch.equal(torch.cuda.get_rng_state(),state["cuda_rng"])
        assert logs.stat().st_size>=state["log_size"]
        with logs.open("r+b") as f:f.truncate(state["log_size"])
        return state["step"]
    if LATEST.exists():start=restore()
    else:
        logs.touch(exist_ok=False)
        start=0
        persist(0)
    with ZipFile("train-images.zip") as archive:
        def update(step):
            group=groups[step-1]
            opt.zero_grad(set_to_none=True)
            losses=[]
            for idx in group:
                batch=encode(rows[idx],archive,proc).to("cuda")
                batch["pixel_values"]=batch["pixel_values"].to(torch.bfloat16)
                loss=model(**batch,use_cache=False).loss
                assert torch.isfinite(loss)
                (loss*weights[rows[idx]["final_bucket"]]/len(group)).backward()
                losses.append(float(loss.detach()))
            norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            assert norm>0
            opt.step()
            return losses
        begin=time.monotonic()
        for step in range(start+1,max(steps)+1):
            losses=update(step)
            if step==2:
                expected=[p.detach().cpu().clone() for p in params]
                assert restore()==1
                repeated=update(step)
                delta=max(float((p.detach().cpu()-v).abs().max()) for p,v in zip(params,expected))
                print("resume check",delta,"losses",losses,repeated,flush=True)
                assert delta<=1e-6 and max(abs(x-y) for x,y in zip(losses,repeated))<=1e-5
            with logs.open("a") as f: print(json.dumps(dict(step=step,indices=groups[step-1],loss=losses,weighted_mean=sum(v*weights[rows[i]["final_bucket"]] for i,v in zip(groups[step-1],losses))/len(losses))),file=f)
            if step in steps:
                folder=Path(f"step-{step:03d}")
                save(adapters,folder,base_model_name=recipe["model"])
                path=folder/"adapter_model.safetensors"
                reloaded=load_file(str(path))
                for name,module in adapters.items():
                    for tag,w in [("A",module.a.weight),("B",module.b.weight)]:
                        assert torch.equal(reloaded[f"base_model.model.{name}.lora_{tag}.weight"],w.detach().cpu().half())
                (folder/"identity.json").write_text(json.dumps(dict(arm=recipe["arm"],base=recipe["revision"],manifest=recipe["manifest"],step=step,sha256=sha256(path.read_bytes()).hexdigest())))
            if step%25==0 or step in steps or step==1:persist(step)
            if step%20==0 or step in steps:
                print("update",step,"elapsed",round(time.monotonic()-begin,2),"peak",torch.cuda.max_memory_allocated(),flush=True)

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check-inputs"]:
        recipe,steps,rows,groups,weights=inputs()
        print(json.dumps(dict(arm=recipe["arm"],row_count=len(rows),steps=steps,weights=weights,order_sha256=sha256(json.dumps(groups).encode()).hexdigest())))
    else:
        main()
