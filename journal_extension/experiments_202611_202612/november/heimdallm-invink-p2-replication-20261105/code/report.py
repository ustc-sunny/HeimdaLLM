"""Report all P2 outcomes without replacing original artifacts or selecting winners."""
import csv,math,statistics
from common import *
def main():
 rows=[];curves=[]
 for arm in ARMS:
  for seed in SEEDS:
   d=ROOT/'runs'/arm/('seed_%d'%seed)
   if not endpoint_complete(d):continue
   m=json.loads((d/'metrics.json').read_text());s=json.loads((d/'run_spec.json').read_text());e=m['evaluations']
   assert len(e)==51 and json.loads((d/'budget_audit.json').read_text())=={'status':'pass','updates':750,'directions':1500,'queries':3000}
   rows.append({'arm':arm,'epsilon':CALIBRATION_EPS[arm] if arm in DP_ARMS else None,
    'support_calibration_epsilon':CALIBRATION_EPS[arm],'generation_repetition':2,'seed':seed,
    'dev_accuracy':e[-1]['acc'],'macro_f1':e[-1]['macro_f1'],'dev_ce':e[-1]['eval_loss'],
    'last10_accuracy':statistics.mean(x['acc'] for x in e[-10:]),'rounds':50,'evaluation_points':51,
    'source_path':str(d),'wall_seconds':s['wall_seconds'],'completion_status':'complete','exit_code':0})
   for r,x in enumerate(e):curves.append({'arm':arm,'seed':seed,'round':r,'accuracy':x['acc'],'macro_f1':x['macro_f1'],'cross_entropy':x['eval_loss']})
 paired=[]
 for seed in SEEDS:
  by={r['arm']:r for r in rows if r['seed']==seed}
  for e in [4,8]:
   a='DP_E%d_R2'%e;b='PUBLIC_MATCH_C%d_R2'%e
   if a in by and b in by:paired.append({'arm':a,'reference':b,'seed':seed,'accuracy_difference_pp':100*(by[a]['dev_accuracy']-by[b]['dev_accuracy'])})
 prior=json.loads((ROOT/'references/P1_RESULTS.json').read_text())
 old={r['arm']+'_'+str(r['seed']):r for r in prior['rows']}
 repeated=[]
 for r in rows:
  if r['arm'] in DP_ARMS:
   previous=old[r['arm'].replace('_R2','')+'_'+str(r['seed'])]
   repeated.append({'arm':r['arm'],'seed':r['seed'],'original_accuracy':previous['dev_accuracy'],
    'repeated_accuracy':r['dev_accuracy'],'difference_pp':100*(r['dev_accuracy']-previous['dev_accuracy'])})
 write(ROOT/'RESULTS.json',{'time':time.time(),'complete_endpoints':len(rows),'planned_endpoints':8,
  'rows':rows,'matched_public_pairs':paired,'generation_repetition_comparison':repeated,
  'scope':'512-record development set; two FL seeds per artifact; original18 endpoints preserved separately'})
 for name,data in [('metrics.csv',rows),('paired.csv',paired),('curves.csv',curves),('generation_repetition.csv',repeated)]:
  if data:
   with (ROOT/name).open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
 previous=json.loads((ROOT/'references/PRIOR_RELEASE_ACCOUNTING.json').read_text())
 rho=previous['including_historical_partial16_conservatively']['rho'];attempts=[]
 for arm in DP_ARMS:
  p=ROOT/'generation'/arm
  if p.exists():
   cfg={'rho':(math.sqrt(math.log(1e5)+CALIBRATION_EPS[arm])-math.sqrt(math.log(1e5)))**2};rho+=cfg['rho']
   complete=(p/'manifest.json').exists()
   attempts.append({'arm':arm,'rho_charged':cfg['rho'],'complete':complete,'charge':'full release bound even if interrupted'})
 write(ROOT/'ACTUAL_RELEASE_ACCOUNTING.json',{'delta':1e-5,'attempts':attempts,'rho_total_conservative':rho,
  'epsilon_total_conservative':rho+2*math.sqrt(rho*math.log(1e5)),
  'scope':'Ideal joint DP synthetic artifacts only; research archive, nonprivate artifacts and FL not protected'})
 lines=['# P2 独立生成与匹配公开对照','',f'已完成 {len(rows)}/8 个50轮终点。',
 '| 条件 | seed57 | seed58 | 平均开发集accuracy |','|---|---:|---:|---:|']
 for arm in ARMS:
  vals={r['seed']:r['dev_accuracy'] for r in rows if r['arm']==arm}
  lines.append('| %s | %s | %s | %s |'%(arm,*[('%.2f%%'%(100*vals[s])) if s in vals else '待完成' for s in SEEDS],('%.2f%%'%(100*statistics.mean(vals.values()))) if len(vals)==2 else '待完成'))
 lines+=['','全部旧结果保留，新数据不按精度筛选；PUBLIC_MATCH_Cx仅匹配公开支持集，不访问私有参考、不消耗DP预算。',
 '每份新数据64条、四类各16；两个FL seed共用。当前只是一次独立生成复核，不证明等效性、单调性或最优预算。',
 '生成模型冻结，未更换提示、私有分组、top-k、温度、训练协议或指导预算。没有访问官方测试集。',
 '新的私有生成重复与既有发布顺序组合计账；复用合成缓冲区无需新增合成发布，但真实数据FL仍在保护边界之外。']
 (ROOT/'P2_REPORT_CN.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
