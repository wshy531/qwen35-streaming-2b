"""One fixed text-attention LoRA. Only clean training rows are opened here."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from PIL import Image
import torch
from torch import nn
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from answer_style import direct_question

RANK=4
SYSTEM='根据按时间排列的视频画面，直接用提问所用的语言简短回答。看不清的细节请说明。'

class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,RANK,bias=False,device=base.weight.device,dtype=torch.float32)
        self.b=nn.Linear(RANK,base.out_features,bias=False,device=base.weight.device,dtype=torch.float32)
        nn.init.zeros_(self.b.weight)

    def forward(self,x):
        return self.base(x)+self.b(self.a(x.float())).to(x.dtype)

def attach(model):
    model.requires_grad_(False)
    adapters={}
    for name,layer in list(model.named_modules()):
        if '.language_model.layers.' in name and name.endswith(('.self_attn.q_proj','.self_attn.v_proj')):
            assert isinstance(layer,nn.Linear)
            parent,child=name.rsplit('.',1)
            wrapped=LowRank(layer)
            setattr(model.get_submodule(parent),child,wrapped)
            adapters[name]=wrapped
    assert len(adapters)==2*model.config.text_config.num_hidden_layers
    return adapters

def save(adapters,folder,zero=False,base_model_name='Qwen/Qwen3-VL-4B-Instruct'):
    folder.mkdir(exist_ok=True)
    tensors={}
    for name,module in adapters.items():
        for role,weight in [('A',module.a.weight),('B',module.b.weight)]:
            key=f'base_model.model.{name}.lora_{role}.weight'
            tensors[key]=torch.zeros(weight.shape,dtype=torch.float16) if zero else weight.detach().cpu().half().contiguous()
            if not zero:
                assert torch.isfinite(tensors[key]).all() and tensors[key].any()
    save_file(tensors,str(folder/'adapter_model.safetensors'))
    (folder/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',base_model_name_or_path=base_model_name,
                    r=RANK,lora_alpha=RANK,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM')))

def encode(row,archive,proc):
    content=[]
    imgs=[]
    for t,h in zip(row['pts'],row['jpeg']):
        data=archive.read(h+'.jpg')
        assert sha256(data).hexdigest()==h
        imgs.append(Image.open(BytesIO(data)).convert('RGB'))
        content.extend([dict(type='text',text=f'{t:.2f} 秒'),dict(type='image')])
    content.append(dict(type='text',text=direct_question(row['question'])))
    conversation=[dict(role='system',content=[dict(type='text',text=SYSTEM)]),dict(role='user',content=content)]
    prefix=proc.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True)
    full=proc.apply_chat_template(conversation+[dict(role='assistant',content=[dict(type='text',text=row['target'])])],
                                  tokenize=False,add_generation_prompt=False)
    assert full.startswith(prefix) and full[len(prefix):]==row['target']+'<|im_end|>\n'
    batch=proc(text=[full.rstrip('\n')],images=imgs,return_tensors='pt')
    reply=proc.tokenizer(row['target']+'<|im_end|>',add_special_tokens=False)['input_ids']
    ids=batch['input_ids']
    assert ids[0,-len(reply):].tolist()==reply and ids.shape[1]<4096
    grid=batch['image_grid_thw']
    assert len(grid)==len(imgs)
    actual=int((ids==proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')).sum())
    assert actual==int(grid.prod(dim=1).sum())//(proc.image_processor.merge_size**2)
    labels=torch.full_like(ids,-100)
    labels[:,-len(reply):]=ids[:,-len(reply):]
    batch['labels']=labels
    return batch

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--base-model-name',choices=('Qwen/Qwen3-VL-4B-Instruct','Qwen/Qwen3-VL-8B-Instruct'),default='Qwen/Qwen3-VL-4B-Instruct')
    p.add_argument('--manifest-sha256',help='Expected SHA256 of a separately frozen clean.jsonl')
    args=p.parse_args()
    manifest=Path('clean.jsonl').read_bytes()
    rows=[json.loads(l) for l in manifest.splitlines()]
    if args.manifest_sha256:
        if not rows or sha256(manifest).hexdigest()!=args.manifest_sha256:
            raise ValueError('Training manifest does not match the frozen dataset')
    else:
        assert len(rows)==31
    assert all(r['split']=='train' for r in rows)
    torch.manual_seed(20261129)
    proc=AutoProcessor.from_pretrained('weights',local_files_only=True)
    config=AutoConfig.from_pretrained('weights',local_files_only=True)
    assert config.model_type=='qwen3_vl'
    if args.preflight:
        with torch.device('meta'):
            model=Qwen3VLForConditionalGeneration(config)
            adapters=attach(model)
        save(adapters,Path('zero'),True,base_model_name=args.base_model_name)
        with ZipFile('train-images.zip') as archive:
            lengths=[encode(r,archive,proc)['input_ids'].shape[1] for r in rows]
        print('preflight',len(rows),len(adapters),min(lengths),max(lengths),flush=True)
        return
    assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0)
    model=Qwen3VLForConditionalGeneration.from_pretrained('weights',dtype=torch.bfloat16,
                    local_files_only=True,attn_implementation='sdpa').to('cuda')
    adapters=attach(model)
    model.train()
    model.config.use_cache=False
    params=[p for p in model.parameters() if p.requires_grad]
    assert len(params)==2*len(adapters)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.0)
    rng=random.Random(20261129)
    with ZipFile('train-images.zip') as archive,open('loss.jsonl','x') as logs:
        for epoch in range(2):
            order=list(range(len(rows)))
            rng.shuffle(order)
            for group_start in range(0,len(order),4):
                group=order[group_start:group_start+4]
                opt.zero_grad(set_to_none=True)
                for idx in group:
                    batch=encode(rows[idx],archive,proc).to('cuda')
                    if 'pixel_values' in batch:
                        batch['pixel_values']=batch['pixel_values'].to(torch.bfloat16)
                    loss=model(**batch,use_cache=False).loss
                    assert torch.isfinite(loss)
                    (loss/len(group)).backward()
                    print(json.dumps(dict(epoch=epoch,index=idx,loss=float(loss.detach()))),file=logs,flush=True)
                norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                assert norm>0
                opt.step()
            print('epoch',epoch+1,'complete',flush=True)
    save(adapters,Path('trained'),base_model_name=args.base_model_name)
    print('peak_allocated_bytes',torch.cuda.max_memory_allocated(),flush=True)

if __name__=='__main__':
    main()
