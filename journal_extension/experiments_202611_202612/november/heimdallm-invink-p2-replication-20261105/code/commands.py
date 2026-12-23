"""Only artifact paths and public FL seed differ from the frozen guided command."""
import shlex
from common import *
PATH_KEYS=['orte_tmpdir_base','--hostfile','--gpu_mapping_file','--output_dir',
 '--cloud_data_file_path','--cloud_partition_file_path','--manual_seed','--run_id']
def opt(cmd,key,value):
 assert cmd.count(key)==1,key
 cmd[cmd.index(key)+1]=str(value)
def normalized(cmd):
 cmd=list(cmd)
 for key in PATH_KEYS:opt(cmd,key,'<'+key+'>')
 return cmd
def build_command(reference,arm,seed):
 assert arm in ARMS and seed in SEEDS
 cmd=list(reference);dest=ROOT/'runs'/arm/('seed_%d'%seed);scratch=ROOT/'scratch'/arm/('seed_%d'%seed)
 cloud=ROOT/'guidance'/arm
 for k,v in {'orte_tmpdir_base':scratch/'mpi','--hostfile':dest/'mpi_host_file',
 '--gpu_mapping_file':dest/'gpu_mapping.yaml','--output_dir':scratch/'model_output',
 '--manual_seed':seed,'--run_id':seed,'--cloud_data_file_path':cloud/'cloud_data.h5',
 '--cloud_partition_file_path':cloud/'cloud_partition.h5'}.items():opt(cmd,k,v)
 assert normalized(cmd)==normalized(reference)
 for k,v in {'--data_file_path':DATA,'--partition_file_path':PILOT/'cohort/fixed_partition.h5',
 '--model_name':MODEL,'--comm_round':'50','--client_num_in_total':'2','--client_num_per_round':'2',
 '--worker_num':'1','--alpha':'0.5','--lr':'0.01','--learning_rate':'0.01','--train_batch_size':'8',
 '--epochs':'1','--fd_step':'0.01','--zo_estimator':'legacy','--beta':'1','--pool_size':'1',
 '--max_var_retries':'0','--v_num':'1'}.items():assert cmd[cmd.index(k)+1]==str(v),(k,v)
 assert cmd[cmd.index('-m')-1]==str(FLPY)
 assert all(f in cmd for f in ['--evaluate_before_training','--perturbation_sampling','--var_control'])
 return cmd
def audit_reference_commands(reference_dir):
 ref=shlex.split((Path(reference_dir)/'guided_seed57.command.txt').read_text())
 return {'status':'pass','checks':[{'arm':a,'seed':s,'tokens':len(build_command(ref,a,s))} for a in ARMS for s in SEEDS],
 'only_changes':'artifact paths, output paths, public FL seed/run_id'}
