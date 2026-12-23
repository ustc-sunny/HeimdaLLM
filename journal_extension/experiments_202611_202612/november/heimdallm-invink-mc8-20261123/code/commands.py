"""Build the eight-client command from the audited two-client reference."""
import shlex
from pathlib import Path
from common import *

def opt(cmd,key,value):
    assert cmd.count(key)==1,key;cmd[cmd.index(key)+1]=str(value)

def build_command(reference,arm,seed):
    assert arm in ARMS and seed in SEEDS
    cmd=list(reference);dest=ROOT/'runs'/arm/f'seed_{seed}';scratch=ROOT/'scratch'/arm/f'seed_{seed}'
    cloud=ROOT/'guidance'/arm
    values={'orte_tmpdir_base':scratch/'mpi','--hostfile':dest/'mpi_host_file',
      '--gpu_mapping_file':dest/'gpu_mapping.yaml','--output_dir':scratch/'model_output',
      '--manual_seed':seed,'--run_id':seed,'--cloud_data_file_path':cloud/'cloud_data.h5',
      '--cloud_partition_file_path':cloud/'cloud_partition.h5','--partition_file_path':ROOT/'cohort/fixed_partition.h5',
      '--partition_method':'pilot_uniform_8','--client_num_in_total':'8','--client_num_per_round':'8'}
    for k,v in values.items():opt(cmd,k,v)
    for k,v in {'--data_file_path':DATA,'--model_name':MODEL,'--comm_round':'50','--worker_num':'1',
      '--alpha':'0.5','--lr':'0.01','--learning_rate':'0.01','--train_batch_size':'8','--epochs':'1',
      '--fd_step':'0.01','--zo_estimator':'legacy','--beta':'1','--pool_size':'1','--max_var_retries':'0','--v_num':'1'}.items():
        assert cmd[cmd.index(k)+1]==str(v),(k,v)
    assert all(flag in cmd for flag in ['--evaluate_before_training','--perturbation_sampling','--var_control'])
    return cmd

def audit(reference_path):
    ref=shlex.split(Path(reference_path).read_text())
    return {'status':'pass','checks':[{'arm':a,'seed':s,'tokens':len(build_command(ref,a,s))} for a in ARMS for s in SEEDS],
            'protocol_changes':['logical clients 2->8','clients per round 2->8','frozen partition pilot_uniform_8'],
            'unchanged':['model','optimizer','rounds','guidance budget','alpha','finite-difference estimator']}
