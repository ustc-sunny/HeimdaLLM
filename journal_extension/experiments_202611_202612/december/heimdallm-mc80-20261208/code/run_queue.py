"""Run the frozen partial-participation experiment and keep per-job audit records."""
import collections
import fcntl
import math
import re
import shlex
import socket
import subprocess
import time
from study import *

def await_gpu():
    while True:
        gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        row=next(line.split(', ') for line in gpus.splitlines() if GPU_UUID in line)
        assert row[0]=='1'
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader,nounits'],text=True)
        if GPU_UUID not in apps and int(row[2])>=16000:return
        time.sleep(30)

def ledger():
    from collections import defaultdict
    totals=defaultdict(float);releases=[]
    for task in TASKS:
        for p in sorted((ROOT/task/'guidance').glob('DP*/started.json')):
            rec=read(p);totals[task]+=rec['rho_charged'];releases.append(rec)
    write(ROOT/'release_ledger.json',dict(attempts=releases,delta=1e-5,
          composed_per_dataset={k:{'rho':v,'epsilon':v+2*math.sqrt(v*math.log(1e5))} for k,v in totals.items()},
          scope='new synthesis attempts in this experiment on each fixed set of references; other historical releases require separate composition on overlapping records; excludes nonprivate arms and raw-data FL'))

def train(row,design,preflight=False,gpu=1,probe_dir=None):
    task,model,arm,rep,seed=[row[k] for k in ('task','model','arm','rep','seed')]
    rounds=2 if preflight else ROUNDS
    assert design['clients_per_round']==ACTIVE and design['rounds']==ROUNDS
    base=ROOT/task/'runs'/model/f'{arm}_r{rep}'/f'seed_{seed}'
    if preflight:base=probe_dir or ROOT/'preflight'/f'active_{ACTIVE}'
    if (base/'complete.json').is_file():
        result=read(base/'complete.json')
        assert result['clients_per_round']==ACTIVE and result['rounds']==rounds
        return
    base.mkdir(parents=True,exist_ok=True)
    attempt=base/f'attempt_{1+len(list(base.glob("attempt_*")))}'
    attempt.mkdir()
    cloud=folder(task,arm,rep)
    proof=read(cloud/'packed.json')
    assert sha(cloud/'cloud_data.h5')==proof['data_sha256'] and sha(cloud/'cloud_partition.h5')==proof['partition_sha256']
    fixed=ROOT/task/'partition.h5'
    assert sha(fixed)==design['tasks'][task]['partition_sha256']
    if model=='bert':
        assert (MODELS[model]/'pytorch_model.bin').is_file(),'BERT checkpoint unavailable'
    host=socket.gethostname()
    (attempt/'hosts').write_text(host+' slots=3\n')
    (attempt/'mapping.yaml').write_text('mapping_private_vote:\n  '+host+': [3]\n')
    ref=PARENT/'references'/f'guided_seed{seed}.command.txt'
    cmd=shlex.split(ref.read_text())
    mpi=attempt/'mpi';mpi.mkdir()
    for k,value in {'orte_tmpdir_base':mpi,'--hostfile':attempt/'hosts','--gpu_mapping_file':attempt/'mapping.yaml',
                '--output_dir':attempt/'model_output','--dataset':task,'--cloud_dataset':task,
                '--data_file_path':data_paths(task)[0],'--partition_file_path':fixed,'--partition_method':'mc80',
                '--cloud_data_file_path':cloud/'cloud_data.h5','--cloud_partition_file_path':cloud/'cloud_partition.h5',
                '--manual_seed':seed,'--run_id':seed,'--model_type':model,'--model_name':MODELS[model],
                '--client_num_in_total':80,'--client_num_per_round':ACTIVE,'--comm_round':rounds}.items():
        cmd[cmd.index(k)+1]=str(value)
    cmd[cmd.index('240m')]='30m' if preflight else '480m'
    command=attempt/'command.txt';command.write_text(shlex.join(cmd)+'\n')
    env=environment(seed,gpu);env['HEIMDALLM_STAGE3_RUN_ID']='mc80_'+task+'_'+model+'_'+arm+f'_{rep}_{seed}'
    write(attempt/'execution.json',dict(gpu=gpu,started=time.time(),**row))
    log=attempt/'train.log'
    start=time.monotonic()
    peak_mib=None
    with log.open('x') as out:
        if preflight:
            proc=subprocess.Popen(cmd,cwd=attempt,env=env,stdout=out,stderr=subprocess.STDOUT)
            peak_mib=0
            while proc.poll() is None:
                used=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
                peak_mib=max(peak_mib,int(used.strip()))
                time.sleep(3)
            if proc.returncode:raise subprocess.CalledProcessError(proc.returncode,cmd)
        else:
            subprocess.run(cmd,cwd=attempt,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    elapsed=round(time.monotonic()-start,1)
    raw=log.read_text(errors='replace')
    schedule=[list(map(int,ids.split(','))) for rnd,ids in re.findall(r'HEIMDALLM_LOGICAL_CLIENTS round=(\d+) ids=([\d,]+)',raw)]
    assert schedule==design['schedules'][str(ACTIVE)][:rounds]
    updates=raw.count('aggregate time cost')
    batches=math.ceil(design['tasks'][task]['records_per_client']/8)
    directions=[int(n) for n in re.findall(r'finite differences: nonzero=\d+/(\d+)',raw)]
    assert updates==rounds*batches and directions==[ACTIVE]*updates,(updates,collections.Counter(directions))
    cond='real_matched' if arm=='REAL' else ('public_syn' if arm.startswith('PUBLIC') else 'client_syn')
    summarize=[KDD,REPO/'journal_extension/summarize_fed_pilot.py','--log',log,'--metrics-out',attempt/'metrics.json',
               '--manifest-out',attempt/'manifest.json','--command-file',command,'--condition',cond,'--cloud-source',arm,
               '--evaluation-mode','dev','--stage','private_guidance_mc80','--alpha','0.5','--seed',str(seed),
               '--rounds',str(rounds),'--eval-every','1','--pre-update-eval','--logical-clients','80',
               '--clients-per-round',str(ACTIVE),'--mpi-workers','1','--exit-code','0','--require-complete']
    with (attempt/'validation.log').open('x') as out:
        subprocess.run(summarize,cwd=attempt,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    final=read(attempt/'metrics.json')['evaluations'][-1]
    write(base/'complete.json',dict(**row,attempt=attempt.name,accuracy=final['acc'],macro_f1=final['macro_f1'],
                                    updates=updates,directions=sum(directions),queries=2*sum(directions),guidance_sha256=proof['data_sha256'],
                                    clients_per_round=ACTIVE,rounds=rounds,wall_seconds=elapsed,sampled_gpu_peak_mib=peak_mib,gpu=gpu))

def run():
    from submission import run_submission
    run_submission()

if __name__=='__main__':
    try:run()
    except BlockingIOError:raise
    except Exception as exc:
        last=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
        write(ROOT/'failure.json',dict(last=last,error=repr(exc),timestamp=time.time()))
        raise
