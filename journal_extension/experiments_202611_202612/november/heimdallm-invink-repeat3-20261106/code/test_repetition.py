"""CPU checks of mode routing, independence labels and generation-unit summaries."""
import ast, json
from pathlib import Path
import numpy as np
from common import ARMS, ARTIFACT_CONFIGS, DP_ARMS, PRIVATE_ARMS
from mechanism import calibration, scores, support
from report import summaries
root=Path(__file__).resolve().parent
assert len(ARMS)==7 and len(DP_ARMS)==2
assert {ARTIFACT_CONFIGS[a]['calibration_epsilon'] for a in DP_ARMS}=={4.,8.}
assert {a for a in PRIVATE_ARMS if a not in DP_ARMS}=={'NONPRIVATE_R2','NONPRIVATE_R3'}
for a,c in ARTIFACT_CONFIGS.items():
    assert (c['sampling_seed'] is None)==(a in DP_ARMS)
    if a not in DP_ARMS: assert c['sampling_seed']==5702+c['generation_repetition']
pub=np.linspace(-1,1,120);private=np.stack([pub+1,pub+2,pub-1])
for a,c in ARTIFACT_CONFIGS.items():
    cfg=calibration(c['calibration_epsilon'])
    result=scores(pub,private if a in PRIVATE_ARMS else [],c['mode'],cfg['clip'])
    if c['mode']=='PUBLIC':assert np.array_equal(result,pub)
    if c['mode']=='NONPRIVATE':assert np.allclose(result,private.mean(axis=0))
    assert support(pub,100,cfg['clip'],3).sum()>=100
def fn(path,name):
    return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name))
assert fn(root/'generate.py','prompt')==fn(root.parent/'references/PILOT_GENERATE.py','prompt')
rows=[{'condition':'NONPRIVATE_C8','generation_repetition':r,'artifact_id':'N%d'%r,
       'seed':s,'dev_accuracy':v,'macro_f1':v,'dev_ce':1-v} for r,v in [(1,.4),(2,.6),(3,.8)] for s in [57,58]]
a,stats,c=summaries(rows)
assert len(a)==3 and abs(stats['NONPRIVATE_C8']['mean_accuracy']-.6)<1e-12
assert abs(stats['NONPRIVATE_C8']['sd_across_generation_means']-.2)<1e-12
a,stats,c=summaries(rows[:-1]);assert len(a)==2 and not stats['NONPRIVATE_C8']['target_reached']
out={'status':'pass','checks':['seven immutable configurations','no DP public seed','original unclipped NONPRIVATE branch',
    'public support retained','AST-identical prompts','artifact-level means and SD','incomplete seed pair excluded']}
(root/'REPETITION_TESTS.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
