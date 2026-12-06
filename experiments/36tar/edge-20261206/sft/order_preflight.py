"""Compare zero-LoRA logits and manually shifted CE on real training examples."""
from zipfile import ZipFile
from pathlib import Path
import json
import torch
from train import attach, encode

@torch.no_grad()
def preflight(model,proc,rows,recipe):
    model.eval()
    observed=[]
    with ZipFile("train-images.zip") as archive:
        def compare(i):
            batch=encode(rows[i],archive,proc).to("cuda")
            batch["pixel_values"]=batch["pixel_values"].to(torch.bfloat16)
            result=model(**batch,use_cache=False)
            mask=batch["labels"][0,1:]!=-100
            logits=result.logits[0,:-1][mask].float()
            labels=batch["labels"][0,1:][mask]
            assert labels[-1].item()==proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
            manual=torch.nn.functional.cross_entropy(logits,labels)
            torch.testing.assert_close(manual,result.loss.float(),rtol=1e-4,atol=1e-4)
            return logits.cpu(),float(manual),len(labels)
        indices=recipe["preflight_indices"]
        assert len(indices)==len(set(indices))==3
        base=[compare(i) for i in indices]
        adapters=attach(model)
        for i,(before,ce,n) in zip(indices,base,strict=True):
            after,ce2,n2=compare(i)
            torch.testing.assert_close(before,after,rtol=0,atol=0)
            assert n==n2
            observed.append(dict(index=i,answer_eos_tokens=n,base_ce=ce,zero_ce=ce2))
    Path("gpu-preflight.json").write_text(json.dumps(observed))
    model.train()
    return adapters
