"""Generate one frozen public and one frozen Non-DP client-related artifact."""
import argparse, json, os, random, time
from collections import Counter
from common import *
from mechanism import calibration, scores, support, probabilities, sample

NAMES={'1':'World news and international affairs','2':'Sports',
       '3':'Business, finance and markets','4':'Science and technology'}
SYSTEM='You write short English news reports for a four-category news classification dataset.'

def prompt(tok, label, record=None):
    instruction=('Write one realistic English news report of about 50 words. The required output category is '
        +NAMES[label]+'. Output only the news report, with no category heading, explanation, or quotation marks.')
    if record is not None:
        ref=tok.decode(tok.encode(record['text'],add_special_tokens=False)[:160],skip_special_tokens=True)
        instruction+=('\nUse the following private example only as a reference for news style and vocabulary. '
            'Its category may differ: follow the REQUIRED OUTPUT CATEGORY above. Write a new report rather than '
            'repeating the example.\nREFERENCE CATEGORY: '+NAMES[str(record['label'])]+'\nREFERENCE REPORT:\n'+ref)
    return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':instruction}],
        tokenize=True,add_generation_prompt=True,return_tensors='pt')

def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(); ap.add_argument('--arm',required=True,choices=list(GENERATED_ARMS)); a=ap.parse_args()
    root=ROOT/'generation'/a.arm
    if root.exists(): raise FileExistsError('Frozen artifact exists: '+str(root))
    check=guard(); root.mkdir(parents=True)
    mode='PUBLIC' if a.arm.startswith('PUBLIC') else 'NONPRIVATE'
    sampling_seed=5710 if mode=='PUBLIC' else 5711
    cfg=calibration(8.0); rng=random.Random(sampling_seed); t0=time.monotonic()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(str(GENMODEL),local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(GENMODEL),local_files_only=True,trust_remote_code=False,
        torch_dtype=torch.bfloat16,attn_implementation='eager').to('cuda:0').eval()
    eos=model.generation_config.eos_token_id; eos=set(eos if isinstance(eos,list) else [eos])
    rows=[]; total_tokens=0; fallback=0
    write(root/'status.json',{'status':'generating','arm':a.arm,'completed':0,'total':64,'gpu_preflight':check})
    with torch.inference_mode(), (root/'synthetic.jsonl').open('x') as out:
        for client in CLIENTS:
            records=None
            if mode=='NONPRIVATE':
                records=[json.loads(s) for s in (ROOT/'cohort/restricted'/f'client_{client}.jsonl').read_text().splitlines()]
                assert len(records)==120
                order=list(range(120)); random.Random(100000+client).shuffle(order); records=[records[i] for i in order]
            for slot in range(8):
                label=str(slot%4+1); prompts=[prompt(tok,label)]
                if records is not None: prompts += [prompt(tok,label,r) for r in records[3*slot:3*slot+3]]
                inputs=[p.to('cuda:0') for p in prompts]; caches=[None]*len(inputs); ids=[]
                for _ in range(cfg['max_tokens']):
                    logits=[]
                    for j in range(len(inputs)):
                        output=model(input_ids=inputs[j],past_key_values=caches[j],use_cache=True)
                        caches[j]=output.past_key_values
                        logits.append(output.logits[0,-1].float().cpu().numpy().astype('float64')); del output
                    mask=support(logits[0],100,cfg['clip'],cfg['references'])
                    merged=scores(logits[0],logits[1:],mode,cfg['clip'])
                    eligible,p=probabilities(merged,mask,cfg['temperature'])
                    token=sample(eligible,p,rng.random()); ids.append(token)
                    if token in eos: break
                    inputs=[torch.tensor([[token]],device='cuda:0') for _ in inputs]
                text=' '.join(tok.decode(ids,skip_special_tokens=True).split())
                if not text: text='A news report discusses recent developments in '+NAMES[label]+'.'; fallback+=1
                row={'text':text,'label':label}; out.write(json.dumps(row,ensure_ascii=True)+'\n'); out.flush(); os.fsync(out.fileno())
                rows.append(row); total_tokens+=len(ids)
                write(root/'status.json',{'status':'generating','arm':a.arm,'completed':len(rows),'total':64,
                    'generated_tokens':total_tokens,'elapsed_seconds':time.monotonic()-t0,
                    'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
    assert len(rows)==64 and Counter(r['label'] for r in rows)==Counter({'1':16,'2':16,'3':16,'4':16})
    result={'status':'complete','arm':a.arm,'mode':mode,'records':64,'tokens':total_tokens,
        'empty_fallback':fallback,'duplicates_retained':64-len({r['text'] for r in rows}),
        'wall_seconds':time.monotonic()-t0,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
        'sha256':digest(root/'synthetic.jsonl'),'privacy':None,'calibration_support_only':cfg,
        'public_sampling_seed':sampling_seed,'clients':list(CLIENTS),'slots_per_client':8,
        'official_test_used':False}
    write(root/'manifest.json',result); write(root/'status.json',result); print(json.dumps(result))

if __name__=='__main__': main()
