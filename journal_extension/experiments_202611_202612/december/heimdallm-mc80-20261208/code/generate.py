"""Generate one immutable buffer using the frozen InvisibleInk score and accounting code."""
import argparse
import os
import random
import secrets
import time
from study import *

def prompt(tok,task,label,record):
    names={'1':'World news and international affairs','2':'Sports','3':'Business, finance and markets','4':'Science and technology'}
    if task=='agnews':
        system='You write short English news reports for a four-category news classification dataset.'
        spec=('Write one realistic English news report of about 50 words. The required output category is '+names[label]+
              '. Output only the news report, with no category heading, explanation, or quotation marks.')
        if record:
            context='\nUse the following private example only as a reference for news style and vocabulary. Its category may differ: follow the REQUIRED OUTPUT CATEGORY above. Write a new report rather than repeating the example.\nREFERENCE CATEGORY: '+names[record[1]]+'\nREFERENCE REPORT:\n'
    else:
        system='You write short English film reviews for a binary sentiment classification dataset.'
        spec=('Write one realistic English film review of about 25 words. The required sentiment is '+label+
              '. Output only the review, with no sentiment heading, explanation, or quotation marks.')
        if record:
            context='\nUse the following private example only as a reference for review style and vocabulary. Its sentiment may differ: follow the REQUIRED SENTIMENT above. Write a new review rather than repeating the example.\nREFERENCE SENTIMENT: '+record[1]+'\nREFERENCE REVIEW:\n'
    if record:
        spec+=context+tok.decode(tok.encode(record[0],add_special_tokens=False)[:160],skip_special_tokens=True)
    return tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':spec}],
                                   tokenize=True,add_generation_prompt=True,return_tensors='pt')

def generate(task,arm,rep):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import importlib.util
    method=PARENT/'code/mechanism.py'
    assert sha(method)==read(ROOT/'design.json')['mechanism_sha256']
    spec=importlib.util.spec_from_file_location('published_mechanism',method)
    mech=importlib.util.module_from_spec(spec);spec.loader.exec_module(mech)
    budget=8 if arm.endswith('8') else 4
    cfg=mech.calibration(epsilon=budget)
    private=arm.startswith(('DP','NONPRIVATE'))
    dp=arm.startswith('DP')
    mode='DP_E8' if dp else ('NONPRIVATE' if private else 'PUBLIC')
    loc=folder(task,arm,rep)
    if (loc/'generated.json').exists():
        assert sha(loc/'synthetic.jsonl')==read(loc/'generated.json')['sha256']
        return
    assert torch.cuda.device_count()==1
    model=AutoModelForCausalLM.from_pretrained(str(QWEN),local_files_only=True,torch_dtype=torch.bfloat16,
                                              attn_implementation='eager').to('cuda:0').eval()
    tok=AutoTokenizer.from_pretrained(str(QWEN),local_files_only=True)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    refs=[]
    if private:
        refpath=ROOT/task/'references.json'
        assert sha(refpath)==read(ROOT/'design.json')['tasks'][task]['references_sha256']
        textpath=ROOT/task/'restricted_reference_text.json'
        assert sha(textpath)==read(ROOT/'design.json')['tasks'][task]['restricted_reference_text_sha256']
        refs=read(textpath)
        assert len(refs)==80 and all(len(row)==6 for row in refs)
    seed=70000+rep
    rng=None if dp else random.Random(seed)
    loc.mkdir(parents=True,exist_ok=True)
    with (loc/'started.json').open('x') as started:
        json.dump(dict(task=task,arm=arm,rep=rep,started=time.time(),rho_charged=cfg['rho'] if dp else 0,
                       delta=cfg['delta'],single_release_epsilon=budget if dp else None),started)
        started.flush();os.fsync(started.fileno())
    begin=time.monotonic()
    with torch.inference_mode(),(loc/'synthetic.jsonl').open('x') as out:
        for slot in range(ARTIFACT_SIZE):
            client,within=divmod(slot,2)
            label=LABELS[task][slot%len(LABELS[task])]
            records=refs[client][within*3:within*3+3] if private else []
            batch=[prompt(tok,task,label,r).to('cuda:0') for r in [None]+records]
            cache=[None]*len(batch);ids=[]
            for _ in range(cfg['max_tokens']):
                logits=[]
                for j in range(len(batch)):
                    o=model(input_ids=batch[j],past_key_values=cache[j],use_cache=True)
                    cache[j]=o.past_key_values
                    logits.append(o.logits[0,-1].float().cpu().numpy().astype('float64'))
                    del o
                mask=mech.support(logits[0],100,cfg['clip'],3)
                dist=mech.scores(logits[0],logits[1:],mode,cfg['clip'])
                eligible,p=mech.probabilities(dist,mask,cfg['temperature'])
                u=(secrets.randbits(53)+0.5)/(2**53) if dp else rng.random()
                token=mech.sample(eligible,p,u);ids.append(token)
                if token in eos:break
                batch=[torch.tensor([[token]],device='cuda:0') for _ in batch]
            text=' '.join(tok.decode(ids,skip_special_tokens=True).split())
            if not text:
                text=('A news report discusses recent developments.' if task=='agnews' else 'A film review discusses the movie.')
            out.write(json.dumps({'text':text,'label':label})+'\n');out.flush()
            write(loc/'progress.json',dict(records=slot+1,total=ARTIFACT_SIZE,elapsed_s=round(time.monotonic()-begin,1)))
            del cache,batch
        os.fsync(out.fileno())
    write(loc/'generated.json',dict(sha256=sha(loc/'synthetic.jsonl'),records=ARTIFACT_SIZE,mode=mode,
                                    public_sampling_seed=None if dp else seed,support_budget=budget,
                                    single_release=cfg if dp else None,secret_state_saved=False))
if __name__=='__main__':
    os.umask(0o077)
    generate(sys.argv[1],sys.argv[2],int(sys.argv[3]))

