"""All three-generation outcomes, with generation and FL variability separate."""
import csv, math, statistics
from common import *

CONDITIONS=('PUBLIC_C4','PUBLIC_C8','NONPRIVATE_C8','DP_E4','DP_E8')
COMPARISONS=(('NONPRIVATE_C8','PUBLIC_C8'),('DP_E4','PUBLIC_C4'),
             ('DP_E8','PUBLIC_C8'),('DP_E8','NONPRIVATE_C8'))

def summaries(rows):
    artifacts=[]
    for cond in CONDITIONS:
        reps=sorted({r['generation_repetition'] for r in rows if r['condition']==cond})
        for rep in reps:
            pair=[r for r in rows if r['condition']==cond and r['generation_repetition']==rep]
            if len(pair)!=2:continue
            assert {r['seed'] for r in pair}=={57,58}
            artifacts.append({'condition':cond,'generation_repetition':rep,'artifact_id':pair[0]['artifact_id'],
                'seed57_accuracy':next(r['dev_accuracy'] for r in pair if r['seed']==57),
                'seed58_accuracy':next(r['dev_accuracy'] for r in pair if r['seed']==58),
                'mean_accuracy':statistics.mean(r['dev_accuracy'] for r in pair),
                'mean_macro_f1':statistics.mean(r['macro_f1'] for r in pair),
                'mean_cross_entropy':statistics.mean(r['dev_ce'] for r in pair),
                'historical_exit_unobserved':any(r.get('historical_exit_unobserved',False) for r in pair)})
    stats={}
    for cond in CONDITIONS:
        vals=[a['mean_accuracy'] for a in artifacts if a['condition']==cond]
        if vals:stats[cond]={'complete_generation_artifacts':len(vals),'mean_accuracy':statistics.mean(vals),
            'sd_across_generation_means':statistics.stdev(vals) if len(vals)>1 else None,
            'min_artifact_mean':min(vals),'max_artifact_mean':max(vals),'target_reached':len(vals)==3}
    contrasts=[]
    for a,b in COMPARISONS:
        if a in stats and b in stats:
            contrasts.append({'condition':a,'reference':b,'difference_pp':100*(stats[a]['mean_accuracy']-stats[b]['mean_accuracy']),
                'artifacts_in_condition':stats[a]['complete_generation_artifacts'],
                'artifacts_in_reference':stats[b]['complete_generation_artifacts'],
                'all_three_artifacts_complete':stats[a]['target_reached'] and stats[b]['target_reached'],
                'inference':'descriptive; not equivalence, noninferiority or optimal-budget certification'})
    return artifacts,stats,contrasts

def main():
    reused=json.loads((ROOT/'references/REUSED_ENDPOINTS.json').read_text())['rows']
    rows=[dict(r) for r in reused];curves=[];new=[]
    for r in reused:
        m=json.loads((ROOT/r['audit_relative_path']/'metrics.json').read_text())
        for j,e in enumerate(m['evaluations']):
            curves.append({'condition':r['condition'],'artifact_id':r['artifact_id'],'seed':r['seed'],
                'round':j,'accuracy':e['acc'],'macro_f1':e['macro_f1'],'cross_entropy':e['eval_loss']})
    for arm in ARMS:
        cfg=ARTIFACT_CONFIGS[arm]
        for seed in SEEDS:
            d=ROOT/'runs'/arm/('seed_%d'%seed)
            if not endpoint_complete(d):continue
            m=json.loads((d/'metrics.json').read_text());s=json.loads((d/'run_spec.json').read_text());ev=m['evaluations']
            assert json.loads((d/'budget_audit.json').read_text())=={'status':'pass','updates':750,'directions':1500,'queries':3000}
            r={'arm':arm,'condition':cfg['condition'],'artifact_id':arm,'generation_repetition':cfg['generation_repetition'],
               'epsilon':cfg['calibration_epsilon'] if arm in DP_ARMS else None,
               'support_calibration_epsilon':cfg['calibration_epsilon'],'seed':seed,
               'dev_accuracy':ev[-1]['acc'],'macro_f1':ev[-1]['macro_f1'],'dev_ce':ev[-1]['eval_loss'],
               'last10_accuracy':statistics.mean(e['acc'] for e in ev[-10:]),'rounds':50,'evaluation_points':51,
               'source_path':str(d),'wall_seconds':s['wall_seconds'],'exit_code_observed':0,
               'completion_status':'complete','reused':False,'historical_exit_unobserved':False}
            rows.append(r);new.append(r)
            for j,e in enumerate(ev):curves.append({'condition':r['condition'],'artifact_id':arm,'seed':seed,
                'round':j,'accuracy':e['acc'],'macro_f1':e['macro_f1'],'cross_entropy':e['eval_loss']})
    artifacts,stats,contrasts=summaries(rows)
    seedpairs=[]
    for a,b in COMPARISONS:
        for seed in SEEDS:
            aa=[r['dev_accuracy'] for r in rows if r['condition']==a and r['seed']==seed]
            bb=[r['dev_accuracy'] for r in rows if r['condition']==b and r['seed']==seed]
            if aa and bb:seedpairs.append({'condition':a,'reference':b,'seed':seed,
                'difference_of_generation_means_pp':100*(statistics.mean(aa)-statistics.mean(bb)),
                'condition_generations':len(aa),'reference_generations':len(bb)})
    limits=[
        'Two FL seeds share each artifact; independent generation count is three per condition, not six.',
        'C4 public repetitions are 2/3/4; DP4 repetitions are 1/2/3. Grand means can be contrasted but missing repetition1 public is not imputed or falsely paired.',
        'NONPRIVATE support matches C8. DP4 minus NONPRIVATE_C8 compares whole configurations, not isolated clipping.',
        'One historical DP4 seed57 teardown exit is unobserved; all new endpoints require clean exit0.',
        'No automatic noninferiority, significance, monotonicity or optimal epsilon claim.',
        'Two clients, AG News, DistilBERT, fixed512-record development set; official test unused.',
        'Ideal record-level synthetic-release privacy only; NONPRIVATE and full research/FL transcript excluded.'
    ]
    result={'time':time.time(),'new_complete_endpoints':len(new),'planned_new_endpoints':14,
        'focused_complete_endpoints':len(rows),'focused_planned_endpoints':30,'rows':rows,
        'generation_means':artifacts,'condition_summaries':stats,'contrasts':contrasts,
        'paired_training_seed_contrasts':seedpairs,'limitations':limits}
    write(ROOT/'RESULTS.json',result)
    fields=['arm','condition','artifact_id','generation_repetition','seed','dev_accuracy','macro_f1','dev_ce',
            'rounds','evaluation_points','source_path','wall_seconds','reused','historical_exit_unobserved']
    for name,data,columns in [('metrics.csv',rows,fields),('generation_means.csv',artifacts,None),
        ('contrasts.csv',contrasts,None),('paired.csv',seedpairs,None),('curves.csv',curves,None)]:
        if data:
            with (ROOT/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=columns or list(data[0]),extrasaction='ignore',lineterminator='\n')
                w.writeheader();w.writerows(data)
    prior=json.loads((ROOT/'references/PRIOR_RELEASE_ACCOUNTING.json').read_text())
    rho=prior['rho_total_conservative'];attempts=[]
    for arm in DP_ARMS:
        p=ROOT/'generation'/arm
        if p.exists():
            cost=(math.sqrt(math.log(1e5)+CALIBRATION_EPS[arm])-math.sqrt(math.log(1e5)))**2
            rho+=cost;attempts.append({'arm':arm,'rho_charged':cost,'complete':(p/'manifest.json').exists(),
                'charge':'full release bound, including interrupted attempt'})
    write(ROOT/'ACTUAL_RELEASE_ACCOUNTING.json',{'delta':1e-5,'previous_rho':prior['rho_total_conservative'],
        'attempts':attempts,'rho_total_conservative':rho,'epsilon_total_conservative':rho+2*math.sqrt(rho*math.log(1e5)),
        'scope':'Ideal joint DP artifacts only. NONPRIVATE and full research/FL outputs excluded.'})
    lines=['# 两客户端三次生成重复验证','',f'新增训练完成 {len(new)}/14；连同复用结果共 {len(rows)}/30 个终点。',
        '每个终点50轮；先对同一生成工件的两个FL seed取平均，再报告工件之间的波动。',
        '', '| 条件 | 完整生成工件数 | 平均开发集准确率 | 生成工件均值的标准差 | 工件均值范围 |',
        '|---|---:|---:|---:|---:|']
    for c in CONDITIONS:
        if c not in stats:continue
        v=stats[c];sd='待重复' if v['sd_across_generation_means'] is None else '%.2f pp'%(100*v['sd_across_generation_means'])
        lines.append('| %s | %d/3 | %.2f%% | %s | %.2f%%–%.2f%% |'%(c,v['complete_generation_artifacts'],100*v['mean_accuracy'],sd,100*v['min_artifact_mean'],100*v['max_artifact_mean']))
    lines+=['','## 预设比较','']
    for c in contrasts:
        lines.append('%s 相对 %s：%+.2f 个百分点；双方三份工件是否齐备：%s。'%(c['condition'],c['reference'],c['difference_pp'],c['all_three_artifacts_complete']))
    lines+=['','## 边界','',
        '严格公开基线差值（Δ=0）用于描述，不自动判定统计非劣或选择部署预算。三份重复不保证统计功效。',
        'PUBLIC_C4使用重复2/3/4，DP4使用1/2/3；不伪造缺失的C4重复1配对。NONPRIVATE固定C8，不能把DP4与它的差值全部归于裁剪。',
        '旧DP4 seed57有训练完成而进程退出码未观测的历史例外；本轮14个新终点全部要求退出码0。',
        '没有增加客户端、模型、数据集、ε档或官方测试访问。全部正负结果保留。',
        '本轮只新发布ε4/8各一份DP工件，与历史同记录发布组合计账；NONPRIVATE、真实数据FL与开发指标不受该发布保证保护。',
        '完成后停止，由作者判断是否扩大规模。']
    (ROOT/'REPEAT3_REPORT_CN.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
