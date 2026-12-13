import json,torch,random,time,os
from transformers import AutoConfig,AutoTokenizer,Qwen4MoeForConditionalGeneration as Model
from accelerate import init_empty_weights
from peft import LoraConfig,inject_adapter_in_model,get_peft_model_state_dict
from safetensors.torch import save_file
from recover import build,score
from pathlib import Path
torch.manual_seed(42)
base='Qwen/Qwen4-35B-A3B'
cfg=AutoConfig.from_pretrained(base)
tok=AutoTokenizer.from_pretrained(base,subfolder='tokenizer-compat')
with init_empty_weights():
    skeleton=Model(cfg)
devices={'':'cuda:0',**{n:'cpu' for n,m in skeleton.named_modules() if n.endswith('ngram_embedding')}}
assert len(devices)>1
print('loading',devices,flush=True)
del skeleton
model=Model.from_pretrained(base,dtype=torch.bfloat16,device_map="cpu",use_kernels=False,experts_implementation="grouped_mm")
kept={n:model.get_submodule(n) for n in devices if n}
for n in kept: model.set_submodule(n,torch.nn.Identity())
model.to("cuda")
for n,m in kept.items(): model.set_submodule(n,m)
model.requires_grad_(False)
targets=[n for n,m in model.named_modules() if 'language_model' in n and n.endswith(('.q_proj','.v_proj')) and isinstance(m,torch.nn.Linear)]
assert targets, 'missing attention targets'
config=LoraConfig(r=8,lora_alpha=16,target_modules=targets,bias='none',task_type='CAUSAL_LM',base_model_name_or_path=base)
inject_adapter_in_model(config,model)
params=[p for p in model.parameters() if p.requires_grad]
for p in params: p.data=p.data.float()
print('trainable',sum(p.numel() for p in params),flush=True)
def prompt(row):
    return tok.apply_chat_template(row['messages'][:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False,reasoning_effort='off')
def batch(rows):
    ids=[]; labels=[]
    for r in rows:
        x=tok.encode(prompt(r),add_special_tokens=False)
        y=tok.encode(r['messages'][-1]['content'],add_special_tokens=False)+[tok.convert_tokens_to_ids('<|im_end|>')]
        ids.append(x+y); labels.append([-100]*len(x)+y)
    size=max(map(len,ids))
    def pad(seq,value):return torch.tensor([s+[value]*(size-len(s)) for s in seq],device='cuda')
    return dict(input_ids=pad(ids,tok.pad_token_id),labels=pad(labels,-100),attention_mask=pad([[1]*len(x) for x in ids],0))
test=build(True)
@torch.no_grad()
def evaluate(name):
    model.eval()
    pred={}
    tok.padding_side='left'
    for i in range(0,len(test),32):
        rows=test[i:i+32]
        b=tok([prompt(r) for r in rows],padding=True,add_special_tokens=False,return_tensors='pt',return_token_type_ids=False).to('cuda')
        out=model.generate(**b,do_sample=False,max_new_tokens=56,pad_token_id=tok.pad_token_id)
        for r,s in zip(rows,tok.batch_decode(out[:,b.input_ids.shape[1]:],skip_special_tokens=True)):
            pred[r['id']]=s.strip()
    Path(name+'.json').write_text(json.dumps(pred))
    print(name,score(test,pred),flush=True)
def save():
    config.save_pretrained('adapter')
    save_file({k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(model).items()},'adapter/adapter_model.safetensors')
if __name__=="__main__":
    train=build(False)
    opt=torch.optim.AdamW(params,lr=0.0001)
    if not Path('base.json').exists(): evaluate('base')
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    torch.cuda.empty_cache()
    for i in range(0,len(train),8):
        opt.zero_grad()
        loss=model(**batch(train[i:i+8]),use_cache=False).loss
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        opt.step(); print("step",i,loss.item(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if i%40==0:
            print(i,loss.item(),time.time(),flush=True)
            save()
    save()
    evaluate('tuned')
