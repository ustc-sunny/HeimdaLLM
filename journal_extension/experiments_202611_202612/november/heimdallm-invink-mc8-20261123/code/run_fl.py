"""Run and validate one eight-client endpoint."""
import json, os, re, shlex, shutil, socket, subprocess, sys, time
from common import *
from commands import build_command

def main():
    os.umask(0o077);arm=sys.argv[1];seed=int(sys.argv[2]);assert arm in ARMS and seed in SEEDS
    assert json.loads((ROOT/'REVIEW_GATE.json').read_text())['status']=='pass'
    fixed=ROOT/'cohort/fixed_partition.h5';cloud=ROOT/'guidance'/arm
    dest=ROOT/'runs'/arm/f'seed_{seed}';scratch=ROOT/'scratch'/arm/f'seed_{seed}'
    if dest.exists() or scratch.exists():raise FileExistsError(str(dest))
    guard();dest.mkdir(parents=True);scratch.mkdir(parents=True)
    host=socket.gethostname();(dest/'mpi_host_file').write_text(host+' slots=3\n')
    (dest/'gpu_mapping.yaml').write_text('mapping_mc8:\n  '+host+': [3]\n')
    ref=shlex.split((ROOT/'references/guided_seed57.command.txt').read_text());cmd=build_command(ref,arm,seed)
    e=env(seed);e.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0',
        PYTHONPATH=':'.join(map(str,[REPO/'experiments/distributed/transformer_exps/run_tc_exps',REPO,REPO/'FedML'])),
        HEIMDALLM_STAGE3_RUN_ID=f'invink_MC8_{arm}_{seed}',HEIMDALLM_FAULTHANDLER='1')
    state={'status':'running','arm':arm,'seed':seed,'rounds':50,'start_time':time.time(),
        'fixed_partition_sha256':digest(fixed),'cloud_data_sha256':digest(cloud/'cloud_data.h5'),
        'logical_clients':8,'clients_per_round':8,'official_test_used':False,'new_dp_release':False}
    write(dest/'run_spec.json',state);(dest/'train.command.txt').write_text(shlex.join(cmd)+'\n')
    with (dest/'train.log').open('x') as log:
        proc=subprocess.Popen(cmd,cwd=REPO/'experiments/distributed/transformer_exps/run_tc_exps',env=e,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(dest/'process.json',{'pid':proc.pid,'pgid':proc.pid,'owner_uid':os.getuid()});code=proc.wait()
    state.update(exit_code=code,wall_seconds=time.time()-state['start_time'],status='train_failed' if code else 'validating');write(dest/'run_spec.json',state)
    if code:raise RuntimeError(f'training exit {code}')
    cp=scratch/'model_output/diagnostic_checkpoints';shutil.copytree(cp,dest/'diagnostic_checkpoints')
    assert len(list((dest/'diagnostic_checkpoints').glob('*.pt')))==4
    text=(dest/'train.log').read_text(errors='replace');updates=text.count('aggregate time cost')
    directions=sum(int(n) for n in re.findall(r'\[ZGR\] finite differences: nonzero=\d+/(\d+)',text))
    assert updates>0 and directions==2*updates,(updates,directions)
    write(dest/'budget_audit.json',{'status':'pass','updates':updates,'directions':directions,'queries':2*directions})
    val=[str(FLPY),str(REPO/'journal_extension/summarize_fed_pilot.py'),'--log',str(dest/'train.log'),
        '--metrics-out',str(dest/'metrics.json'),'--manifest-out',str(dest/'manifest.json'),
        '--command-file',str(dest/'train.command.txt'),'--condition','client_syn','--cloud-source',arm,
        '--evaluation-mode','dev','--stage','invisibleink_mc8_nondp_scale','--alpha','0.5','--seed',str(seed),
        '--rounds','50','--eval-every','1','--pre-update-eval','--logical-clients','8','--clients-per-round','8',
        '--mpi-workers','1','--exit-code','0','--artifact','fixed_partition='+str(fixed),'--require-complete']
    with (dest/'validation.log').open('w') as log:
        v=subprocess.run(val,cwd=REPO,env=e,stdout=log,stderr=subprocess.STDOUT)
    state['status']='complete' if v.returncode==0 else 'validation_failed';write(dest/'run_spec.json',state)
    if v.returncode:raise RuntimeError('validation failed')

if __name__=='__main__':main()
