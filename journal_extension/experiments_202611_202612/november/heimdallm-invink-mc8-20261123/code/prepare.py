"""Create the frozen eight-client cohort and 64-record matched-real oracle."""
import json, os, shutil, subprocess
from collections import Counter
import h5py, numpy as np
from common import *

def scalar(x):
    if isinstance(x, bytes): return x.decode()
    if hasattr(x, 'item'): return scalar(x.item())
    return str(x)

def main():
    os.umask(0o077)
    assert digest(DATA) == EXPECTED_DATA and digest(PART) == EXPECTED_PART
    assert json.loads((ROOT / 'SCOPE.json').read_text())['source_clients'] == list(CLIENTS)
    cohort = ROOT / 'cohort'
    if cohort.exists(): raise FileExistsError(str(cohort))
    cohort.mkdir(); restricted = cohort / 'restricted'; restricted.mkdir(mode=0o700)
    old_fixed = PILOT / 'cohort/fixed_partition.h5'
    indices, rows = {}, {}
    with h5py.File(DATA, 'r') as data, h5py.File(PART, 'r') as part, h5py.File(old_fixed, 'r') as old:
        attrs = json.loads(scalar(data['attributes'][()])); train_universe = set(attrs['train_index_list'])
        source = part['uniform_client_1000']['partition_data']
        oldg = old['pilot_uniform_2']['partition_data']
        dev = [int(i) for key in sorted(oldg, key=int) for i in oldg[key]['test'][()]]
        assert len(dev) == 512 and len(set(dev)) == 512
        for client in CLIENTS:
            ids = list(map(int, source[str(client)]['train'][()])); assert len(ids) == len(set(ids)) == 120
            assert set(ids) <= train_universe and not set(ids) & set(dev)
            records = [{'text': scalar(data['X'][str(i)][()]), 'label': scalar(data['Y'][str(i)][()])} for i in ids]
            counts = Counter(r['label'] for r in records)
            assert set(counts) == {'1','2','3','4'} and min(counts.values()) >= 2
            indices[client] = ids; rows[client] = records
            (restricted / f'client_{client}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=True)+'\n' for r in records))
        assert len(set().union(*(set(v) for v in indices.values()))) == 960
    fixed = cohort / 'fixed_partition.h5'; shutil.copy2(old_fixed, fixed)
    with h5py.File(fixed, 'r+') as f:
        f.copy('pilot_uniform_2', 'pilot_uniform_8'); del f['pilot_uniform_2']
        method = f['pilot_uniform_8']; method['n_clients'][...] = 10
        method.attrs['source_client_ids_json'] = json.dumps([str(c) for c in CLIENTS])
        pdata = method['partition_data']
        for key in list(pdata): del pdata[key]
        dev_parts = np.array_split(np.array(dev, dtype=np.int64), 10)
        for logical in range(10):
            group = pdata.create_group(str(logical))
            train = np.array(indices[CLIENTS[logical]], dtype=np.int64) if logical < 8 else np.array([], dtype=np.int64)
            group.create_dataset('train', data=train); group.create_dataset('test', data=dev_parts[logical])
    # Two records per class per client: 8/client and 64 total, fixed by source order.
    real = []
    for client in CLIENTS:
        for label in ('1','2','3','4'):
            chosen = [r for r in rows[client] if r['label'] == label][:2]
            assert len(chosen) == 2
            real.extend({'text': r['text'], 'label': label} for r in chosen)
    assert len(real) == 64 and Counter(r['label'] for r in real) == Counter({'1':16,'2':16,'3':16,'4':16})
    real_jsonl = restricted / 'real_matched.jsonl'
    real_jsonl.write_text(''.join(json.dumps(r, ensure_ascii=True)+'\n' for r in real))
    dest = ROOT / 'guidance' / 'REAL_MATCHED_MC8'; dest.mkdir(parents=True)
    cmd = [str(FLPY), str(REPO/'journal_extension/pack_synthetic_h5.py'), '--jsonl', str(real_jsonl),
           '--source-data-file', str(DATA), '--data-out', str(dest/'cloud_data.h5'),
           '--partition-out', str(dest/'cloud_partition.h5'), '--partition-method', 'synthetic_cloud',
           '--cloud-clients', '1', '--manifest-out', str(dest/'pack_manifest.json'), '--require-equal-label-counts']
    subprocess.run(cmd, cwd=REPO, env=env(), check=True)
    audit = {'status':'pass','clients':list(CLIENTS),'per_client_records':120,'train_records':960,
             'dev_records':512,'guidance_records':64,'label_counts':dict(Counter(r['label'] for r in real)),
             'fixed_partition_sha256':digest(fixed),'official_test_used':False,'new_dp_release':False}
    write(cohort/'AUDIT.json', audit); print(json.dumps(audit))

if __name__ == '__main__': main()
