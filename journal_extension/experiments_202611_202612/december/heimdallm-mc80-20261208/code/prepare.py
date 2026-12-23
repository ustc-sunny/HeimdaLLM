"""Freeze partitions, held-out public controls, schedules and experiment matrix."""
import os
import random
from collections import Counter
import h5py
import numpy as np
from study import *

def ordered_ids(groups, clients):
    return [int(i) for client in clients for i in groups[str(client)]['train'][()]]

def prepare_task(task):
    dest=ROOT/task
    dest.mkdir(exist_ok=True)
    data,partition=data_paths(task)
    keys=LABELS[task]
    with h5py.File(data,'r') as d, h5py.File(partition,'r') as p:
        attrs=json.loads(d['attributes'][()])
        universe=set(attrs['train_index_list'])
        label=lambda i:d['Y'][str(i)][()].decode()
        text=lambda i:d['X'][str(i)][()].decode()
        if task=='agnews':
            groups=p['uniform_client_1000/partition_data']
            with h5py.File(PILOT/'cohort/fixed_partition.h5','r') as f:
                old=f['pilot_uniform_2/partition_data']
                dev=[int(i) for g in old.values() for i in g['test'][()]]
                previous={int(i) for g in old.values() for i in g['train'][()]}
            public=ordered_ids(groups,range(800,808))
            possible=range(110,800)
            per_client=120
        else:
            groups=p['uniform/partition_data']
            candidates=ordered_ids(groups,range(90,99))
            rng=random.Random(35791)
            dev=[i for k in keys for i in rng.sample([j for j in candidates if label(j)==k],256)]
            public=ordered_ids(groups,range(80,88))
            previous=set()
            possible=range(80)
            per_client=64
        private, rows=[],[]
        exclude=set(dev)|set(public)|previous
        for client in possible:
            ids=ordered_ids(groups,[client])[:per_client]
            if len(ids)==per_client and set(ids).isdisjoint(exclude):
                private.append(client)
                rows.append(ids)
            if len(rows)==80:break
        flat=[i for row in rows for i in row]
        assert len(rows)==80 and len(flat)==len(set(flat))
        assert set(flat)|set(public)|set(dev)<=universe
        assert not (set(public)&set(dev)) and len(set(dev))==len(dev)==512
        refs=[r[:6] for r in rows]
        assert len({i for row in refs for i in row})==480
        tmp=dest/'partition.tmp'
        with h5py.File(tmp,'w') as f:
            method=f.create_group('mc80')
            method.create_dataset('n_clients',data=100)
            pdata=method.create_group('partition_data')
            for i,chunk in enumerate(np.array_split(np.array(dev,dtype='int64'),100)):
                g=pdata.create_group(str(i))
                g.create_dataset('train',data=np.array(rows[i] if i<80 else [],dtype='int64'))
                g.create_dataset('test',data=chunk)
        os.replace(tmp,dest/'partition.h5')
        write(dest/'references.json',refs)
        write(dest/'restricted_reference_text.json',[[[text(i),label(i)] for i in client] for client in refs])
        buckets={k:[i for i in public if label(i)==k] for k in keys}
        for rep in REPS:
            rng=random.Random(82800+rep)
            by_class=[rng.sample(buckets[k],160//len(keys)) for k in keys]
            selected=[i for group in zip(*by_class) for i in group]
            loc=folder(task,'REAL',rep)
            pack(task,loc,[{'text':text(i),'label':label(i)} for i in selected])
            write(loc/'source.json',{'heldout_indices':selected,'seed':82800+rep})
        return dict(source_clients=private,records_per_client=per_client,train=len(flat),dev=len(dev),
                    heldout_pool=len(public),partition_sha256=sha(dest/'partition.h5'),
                    references_sha256=sha(dest/'references.json'),source_h5_sha256=sha(data),
                    restricted_reference_text_sha256=sha(dest/'restricted_reference_text.json'),
                    reference_slots='two disjoint consecutive groups of three per client; reused across arms and replicates',
                    private_public_dev_index_overlaps=0,official_test_used=False)

def submission_matrix():
    """Freeze all comparisons before accessing formal training outcomes."""
    rows=[]
    core=('DP4','PUBLIC4','NONPRIVATE4','REAL')
    for task in TASKS:
        for model in MODELS:
            arms=core+('DP8','PUBLIC8') if model=='distilbert' else core
            for arm in arms:
                rows.append(dict(task=task,model=model,arm=arm,seed=57,rep=1))
    for rep in (2,3):
        for task in TASKS:
            for arm in ('DP4','PUBLIC4'):
                rows.append(dict(task=task,model='distilbert',arm=arm,seed=57,rep=rep))
    assert len(rows)==28 and len({tuple(sorted(r.items())) for r in rows})==28
    return rows

def main():
    os.umask(0o077)
    if (ROOT/'design.json').exists():return
    downstream=read(PARENT/'references/DOWNSTREAM_SOURCE_GATE.json')['sha256']
    for path,h in downstream.items():assert sha(REPO/path)==h,path
    prep={task:prepare_task(task) for task in TASKS}
    schedules={k:[np.random.RandomState(i).choice(80,k,replace=False).tolist() for i in range(ROUNDS)] for k in (ACTIVE,)}
    matrix=submission_matrix()
    write(ROOT/'design.json',dict(tasks=prep,training=matrix,schedules=schedules,
          rounds=ROUNDS,logical_clients=80,clients_per_round=ACTIVE,primary_metric='final-round held-out development accuracy',
          primary_contrasts=['DP minus matched PUBLIC at each budget','DP4 minus NONPRIVATE4','DP4 minus held-out REAL'],
          downstream_sha256=downstream,mechanism_sha256=sha(PARENT/'code/mechanism.py'),
          generation=dict(generator=str(QWEN),records=160,repetitions=3,delta=1e-5,epsilons=[4,8],
                          max_tokens=96,references_per_output=3,source_scope='record replacement; synthetic release only',
                          accounting='charge each new started DP artifact; compose repeats on same reference slots'),
          cloud_guidance_frozen_before_training=True,official_test_used=False))
if __name__=='__main__':main()

