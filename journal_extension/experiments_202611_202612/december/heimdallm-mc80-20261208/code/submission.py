"""Coordinate the compact 28-run study on the available A40 devices."""
import collections
import fcntl
import json
import os
import re
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path

from prepare import main as prepare, submission_matrix
from run_queue import await_gpu, ledger, train
from study import ACTIVE, ARMS, GENPY, GPU2_UUID, ROOT, environment, folder, pack, read, sha, write

def state(stage, **details):
    write(ROOT/'status.json',dict(stage=stage,time=time.time(),pid=os.getpid(),clients_per_round=ACTIVE,**details))

def secondary_available():
    if not os.environ.get('HEIMDALLM_GPU2_UUID'):
        return False
    query=['nvidia-smi','--format=csv,noheader,nounits']
    info=subprocess.check_output(query+['-i','2','--query-gpu=uuid,memory.free,utilization.gpu'],text=True)
    uuid,free,usage=info.strip().split(', ')
    apps=subprocess.check_output(query+['--query-compute-apps=gpu_uuid,pid'],text=True)
    pids={int(line.split(', ')[1]) for line in apps.splitlines() if line.startswith(GPU2_UUID)}
    return uuid==GPU2_UUID and int(free)>=16384 and int(usage)<55 and not pids

def round_timing(base):
    result=read(base/'complete.json')
    lines=(base/result['attempt']/'train.log').read_text(errors='replace').splitlines()
    def timestamp(line):
        match=re.search(r'(\d{4}-\d\d-\d\d,\d\d:\d\d:\d\d\.\d+)',line)
        return datetime.strptime(match[1],'%Y-%m-%d,%H:%M:%S.%f').timestamp()
    starts=[timestamp(l) for l in lines if 'HEIMDALLM_LOGICAL_CLIENTS round=' in l]
    end=timestamp(next(l for l in reversed(lines) if 'aggregate time cost' in l))
    assert len(starts)==2
    return dict(round_seconds=(end-starts[0])/2,first_round=starts[0],last_update=end,
                wall_seconds=result['wall_seconds'],updates=result['updates'],queries=result['queries'])

def probe(design,gpu,model):
    out=ROOT/'preflight'/f'fast28_{model}_gpu{gpu}'
    row=dict(task='agnews',arm='PUBLIC4',rep=1,seed=57,model=model)
    train(row,design,preflight=True,gpu=gpu,probe_dir=out)
    return round_timing(out)

def prepare_public_repeats(design):
    # These public buffers are independent of the BERT benchmark and use no private inputs.
    required=dict.fromkeys((r['task'],r['rep']) for r in design['training'] if r['arm']=='PUBLIC4' and r['rep']>1)
    for task,rep in required:
        loc=folder(task,'PUBLIC4',rep)
        if (loc/'packed.json').exists():continue
        if not secondary_available():return
        loc.mkdir(parents=True,exist_ok=True)
        with (loc/'generate.log').open('a') as log:
            subprocess.run([GENPY,ROOT/'code/generate.py',task,'PUBLIC4',str(rep)],env=environment(57,2),
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        assert sha(loc/'synthetic.jsonl')==read(loc/'generated.json')['sha256']
        pack(task,loc,[json.loads(l) for l in (loc/'synthetic.jsonl').read_text().splitlines()])

def qualify(design):
    path=ROOT/'parallel_timing_28.json'
    if path.exists():return read(path)
    baseline=round_timing(ROOT/'preflight'/f'active_{ACTIVE}')
    timings=dict(baseline=baseline,dual=False)
    await_gpu()
    measured=ROOT/'distilbert_timing_28.json'
    if measured.exists():
        timings=read(measured)
    elif secondary_available():
        with ThreadPoolExecutor(max_workers=2) as pool:
            companion=pool.submit(probe,design,2,'distilbert')
            timings['gpu1']=probe(design,1,'distilbert')
            try:timings['gpu2']=companion.result()
            except Exception as exc:timings['gpu2_error']=repr(exc)
        if 'gpu2' in timings:
            a,b=timings['gpu1'],timings['gpu2']
            overlap=max(0,min(a['last_update'],b['last_update'])-max(a['first_round'],b['first_round']))
            speedup=baseline['round_seconds']*(1/a['round_seconds']+1/b['round_seconds'])
            timings.update(overlap_seconds=overlap,throughput_ratio=speedup,
                           dual=overlap>=min(a['round_seconds'],b['round_seconds']) and speedup>=1.5)
    write(measured,timings)
    state('bert_timing',total=28)
    await_gpu()
    with ThreadPoolExecutor(max_workers=1) as pool:
        public=pool.submit(prepare_public_repeats,design) if timings['dual'] else None
        timings['bert_gpu1']=probe(design,1,'bert')
        if public:public.result()
    write(path,timings)
    return timings

def freeze_buffers(rows):
    # Finish every prespecified artifact before the first 50-round fit.
    required=list(dict.fromkeys((r['task'],r['arm'],r['rep']) for r in rows))
    assert len(required)==20 and sum(arm!='REAL' for _,arm,_ in required)==18
    for pos,(task,arm,rep) in enumerate(required,1):
        loc=folder(task,arm,rep)
        if not (loc/'packed.json').exists():
            assert arm!='REAL'
            state('generation',task=task,arm=arm,rep=rep,buffers_total=len(required),position=pos,training_total=len(rows))
            loc.mkdir(parents=True,exist_ok=True)
            if not (loc/'generated.json').exists():
                await_gpu()
                with (loc/'generate.log').open('a') as log:
                    try:
                        subprocess.run([GENPY,ROOT/'code/generate.py',task,arm,str(rep)],env=environment(57),
                                       cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                    finally:ledger()
            assert sha(loc/'synthetic.jsonl')==read(loc/'generated.json')['sha256']
            pack(task,loc,[json.loads(l) for l in (loc/'synthetic.jsonl').read_text().splitlines()])
        proof=read(loc/'packed.json')
        assert proof['records']==160 and sha(loc/'cloud_data.h5')==proof['data_sha256']
        assert sha(loc/'cloud_partition.h5')==proof['partition_sha256']
    ledger()

def completed(row):
    base=ROOT/row['task']/'runs'/row['model']/f"{row['arm']}_r{row['rep']}"/f"seed_{row['seed']}"
    if not (base/'complete.json').is_file():return False
    doc=read(base/'complete.json')
    assert all(doc[k]==v for k,v in row.items()) and doc['clients_per_round']==ACTIVE and doc['rounds']==50
    return True

def execute_matrix(design,dual):
    rows=design['training']
    pending=[(i,r) for i,r in enumerate(rows) if not completed(r)]
    running={}
    finished=len(rows)-len(pending)
    with ThreadPoolExecutor(max_workers=2) as pool:
        while pending or running:
            busy={g for g,_,_ in running.values()}
            for gpu in ((1,2) if dual else (1,)):
                if gpu in busy:continue
                candidates=[(i,r) for i,r in pending if gpu==1 or r['model']=='distilbert']
                if not candidates:continue
                if gpu==2 and not secondary_available():continue
                if gpu==1:
                    # Leave encoder-only DistilBERT jobs available for the shared card.
                    if dual:candidates.sort(key=lambda item:(item[0]>=4,item[1]['rep']!=1,
                                                     item[1]['model']!='bert',item[0]))
                    await_gpu()
                i,row=candidates[0]
                pending.remove((i,row))
                future=pool.submit(train,row,design,gpu=gpu)
                running[future]=(gpu,i,row)
            state('training',total=len(rows),finished=finished,dual=dual,
                  running=[dict(gpu=g,position=i+1,**r) for g,i,r in running.values()])
            if not running:
                time.sleep(10)
                continue
            done,_=wait(running,timeout=30,return_when=FIRST_COMPLETED)
            for future in done:
                gpu,i,row=running.pop(future)
                try:
                    future.result()
                    assert completed(row)
                except Exception as exc:
                    if gpu==1:raise
                    # A shared-card failure is retried against identical inputs on GPU 1.
                    write(ROOT/'gpu2_fallback_28.json',dict(time=time.time(),job=row,error=repr(exc)))
                    dual=False;pending.insert(0,(i,row))
                else:finished+=1
    state('complete',total=len(rows),finished=finished)

def run_submission():
    os.umask(0o077)
    if not os.environ.get('HEIMDALLM_GPU1_UUID'):
        raise ValueError('Set HEIMDALLM_GPU1_UUID to the allocated physical GPU 1 UUID')
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        design=read(ROOT/'design.json')
        assert design['training']==submission_matrix() and design['clients_per_round']==ACTIVE
        assert len(design['schedules'][str(ACTIVE)])==50
        state('parallel_timing',total=28)
        speed=qualify(design)
        freeze_buffers(design['training'])
        execute_matrix(design,speed['dual'] and not (ROOT/'gpu2_fallback_28.json').exists())

