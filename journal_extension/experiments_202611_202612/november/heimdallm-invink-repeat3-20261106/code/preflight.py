"""Repetition CPU/source/privacy review and bounded CUDA mapping, no model execution."""
import ast,subprocess
from common import *
from commands import audit_reference_commands
def main():
 os.umask(0o077)
 scope=json.loads((ROOT/'SCOPE.json').read_text());auth=json.loads((ROOT/'RESOURCE_AUTHORIZATION.json').read_text())
 assert scope['active_new_arms']==list(ARMS) and scope['maximum_new_endpoints']==14
 assert scope['new_generation_artifacts']==7 and scope['new_DP_releases']==2
 assert json.loads((ROOT/'ARTIFACT_CONFIGS.json').read_text())==ARTIFACT_CONFIGS
 assert auth['authorized'] and auth['physical_gpu']==0 and auth['uuid']==GPU
 check=guard()
 for name in ['PROCESS_GUARD_TESTS.json','RUNTIME_POLICY_TESTS.json','CPU_TESTS.json','REPETITION_TESTS.json']:
  assert json.loads((ROOT/'code'/name).read_text())['status']=='pass'
 tests=json.loads((ROOT/'code/CPU_TESTS.json').read_text())
 assert tests['total_cases']==1000 and {r['calibration']['epsilon'] for r in tests['per_budget']}=={4.,8.}
 gate=json.loads((ROOT/'references/DOWNSTREAM_SOURCE_GATE.json').read_text())
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==gate['base_commit']
 for rel,h in gate['sha256'].items():assert digest(REPO/rel)==h,rel
 assert digest(DATA)==EXPECTED_DATA
 fixed=PILOT/'cohort/fixed_partition.h5';assert digest(fixed)==EXPECTED_PARTITION
 assert digest(ROOT/'code/mechanism.py')==digest(PILOT/'code/mechanism.py')
 # Numerical token-generation logic is unchanged except the explicit public-only
 # score/reference branch. Prompts are AST-identical to the frozen pilot.
 def fn(path,name):
  return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name))
 assert fn(ROOT/'code/generate.py','prompt')==fn(PILOT/'code/generate.py','prompt')
 text=(ROOT/'code/generate.py').read_text()
 assert "if a.arm in PRIVATE_ARMS:\n                records=" in text
 assert "scores(pub,logits[1:],artifact['mode'],cfg['clip'])" in text
 assert 'secrets.randbits(53)' in text and "rng=random.Random(artifact['sampling_seed'])" in text
 assert set(PRIVATE_ARMS)==set(DP_ARMS)|{'NONPRIVATE_R2','NONPRIVATE_R3'}
 reused=json.loads((ROOT/'references/REUSED_ENDPOINTS.json').read_text())
 assert len(reused['rows'])==16
 points=0
 for row in reused['rows']:
  for name,h in row['source_file_sha256'].items():
   assert digest(ROOT/row['audit_relative_path']/name)==h
   assert digest(Path(row['source_path'])/name)==h,(row['source_path'],name)
  m=json.loads((ROOT/row['audit_relative_path']/'metrics.json').read_text())
  assert len(m['evaluations'])==51
  for e in m['evaluations']:
   cm=e['confusion_matrix'];assert len(cm)==4 and sum(map(sum,cm))==512
   acc=sum(cm[i][i] for i in range(4))/512
   f1=sum(2*cm[i][i]/(sum(cm[i])+sum(x[i] for x in cm)) if sum(cm[i])+sum(x[i] for x in cm) else 0 for i in range(4))/4
   assert abs(acc-e['acc'])<1e-12 and abs(f1-e['macro_f1'])<1e-12
   points+=1
 assert points==816
 write(ROOT/'REUSE_AUDIT.json',{'status':'pass','endpoints':16,'recomputed_points':816,'historical_exit_unobserved_endpoints':1})
 models=json.loads((ROOT/'references/MODEL_HASH_REFERENCE.json').read_text())
 for row in models['checks']:
  f=OLD/'models'/row['model']/row['file']
  assert f.stat().st_size==row['bytes'] and digest(f)==row['sha256'],str(f)
 write(ROOT/'MODEL_HASH_AUDIT.json',{'status':'pass','checked_files':len(models['checks']),'time':time.time()})
 refhash={}
 for client in (100,101):
  p=PILOT/'cohort/restricted'/('client_%d.jsonl'%client)
  assert len(p.read_text().splitlines())==120
  refhash[str(client)]=digest(p)
 import h5py
 with h5py.File(fixed,'r') as f:
  m=f['pilot_uniform_2'];assert list(map(int,json.loads(m.attrs['source_client_ids_json'])))==[100,101]
  g=m['partition_data'];train=[];dev=[]
  assert set(g)=={'0','1','2'}
  for k,x in g.items():
   tr=list(map(int,x['train'][()]));dv=list(map(int,x['test'][()]))
   assert len(tr)==(120 if k in ('0','1') else 0)
   train+=tr;dev+=dv
  assert len(set(train))==240 and len(set(dev))==512 and not set(train)&set(dev)
 write(ROOT/'COMMAND_AUDIT.json',audit_reference_commands(ROOT/'references'))
 e=env();e.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES='0')
 v=json.loads(subprocess.check_output([str(GENPY),'-c',"import torch,json;print(json.dumps({'count':torch.cuda.device_count(),'uuid':str(torch.cuda.get_device_properties(0).uuid)}))"],env=e,text=True,timeout=60).strip().splitlines()[-1])
 assert v['count']==1 and v['uuid'].removeprefix('GPU-')==GPU.removeprefix('GPU-')
 assert subprocess.check_output([str(FLPY),'-c','import torch;print(torch.cuda.device_count())'],env=e,text=True,timeout=60).strip()=='1'
 write(ROOT/'GPU0_MAPPING_GATE.json',{'status':'pass','uuid':GPU,'numeric_index':0})
 write(ROOT/'PRIVACY_GATE.json',{'status':'reviewed_research_pilot','new_dp_arms':list(DP_ARMS),
 'mechanism_unchanged':True,'prompt_unchanged':True,'public_controls_no_private_reference':True,
 'replacement_adjacent_record_including_label':True,'reference_file_hashes':refhash,
 'scope':'Ideal categorical sampling theorem only; floating point limitations retained; synthetic release only'})
 write(ROOT/'REVIEW_GATE.json',{'status':'pass','time':time.time(),'gpu':check,'source_hashes_pass':True,
 'new_generation_artifacts':7,'new_endpoints':14,'reused_endpoints':16,'test_access':False})
 print(json.dumps({'status':'pass','new_artifacts':7,'new_endpoints':14,'GPU':GPU}))
if __name__=='__main__':main()
