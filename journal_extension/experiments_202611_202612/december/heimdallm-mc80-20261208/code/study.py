"""Shared settings for the 80-client partial-participation study."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get('HEIMDALLM_STUDIES', ROOT.parent)).resolve()
PARENT = Path(os.environ.get('HEIMDALLM_REPEAT3', BASE / 'heimdallm-invink-repeat3-20261106')).resolve()
PILOT = BASE / 'heimdallm-invink-pilot-20261103'
REPO = Path(os.environ.get('HEIMDALLM_REPO', PILOT / 'HeimdaLLM')).resolve()
OLD = Path(os.environ.get('HEIMDALLM_RESOURCES', BASE / 'resources')).resolve()
KDD = Path(os.environ.get('HEIMDALLM_TRAIN_PYTHON', OLD / 'envs/kdd/bin/python'))
GENPY = Path(os.environ.get('HEIMDALLM_GENERATE_PYTHON', OLD / 'envs/vllm/bin/python'))
QWEN = OLD / 'models/Qwen2.5-3B-Instruct'
GPU_UUID = os.environ.get('HEIMDALLM_GPU1_UUID', 'GPU-UNCONFIGURED-PRIMARY')
GPU2_UUID = os.environ.get('HEIMDALLM_GPU2_UUID', 'GPU-UNCONFIGURED-SECONDARY')
TASKS = ('agnews', 'sst_2')
MODELS = {'distilbert': OLD/'models/distilbert-base-uncased', 'bert': ROOT/'models/bert-base-uncased'}
LABELS = {'agnews': ('1','2','3','4'), 'sst_2': ('negative','positive')}
ARMS = ('REAL','PUBLIC4','NONPRIVATE4','DP4','PUBLIC8','DP8')
SEEDS = (57,58)
REPS = (1,2,3)
ROUNDS = 50
ACTIVE = 32
ARTIFACT_SIZE = 160
def data_paths(task):
    base = (OLD/'data/fednlp_data' if task=='agnews' else Path(os.environ.get('HEIMDALLM_SST2_DATA', OLD/'data/fednlp_data')))
    return base/'data_files'/(task+'_data.h5'), base/'partition_files'/(task+'_partition.h5')
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()
def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')
    os.replace(tmp,path)
def read(path):
    return json.loads(Path(path).read_text())
def folder(task,arm,rep):
    return ROOT/task/'guidance'/f'{arm}_r{rep}'
def environment(seed,gpu=1):
    env=os.environ.copy()
    module_dirs=[ROOT/'code/diagnostics', REPO/'experiments/distributed/transformer_exps/run_tc_exps', REPO, REPO/'FedML']
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),
               PYTHONNOUSERSITE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONHASHSEED=str(seed),
               TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               WANDB_MODE='disabled',WANDB_SILENT='true',OMPI_MCA_btl_vader_single_copy_mechanism='none',
               PYTHONPATH=':'.join(map(str,module_dirs)))
    return env
def pack(task, dest, rows):
    import h5py
    import numpy as np
    from collections import Counter
    sys.path.insert(0,str(REPO/'journal_extension'))
    import pack_synthetic_h5 as writer
    assert Counter(r['label'] for r in rows)==dict.fromkeys(LABELS[task],ARTIFACT_SIZE//len(LABELS[task]))
    with h5py.File(data_paths(task)[0],'r') as f: meta=json.loads(f['attributes'][()])
    ids=list(range(ARTIFACT_SIZE))
    attributes=dict(index_list=ids,train_index_list=ids,test_index_list=[],label_vocab=meta['label_vocab'],
                    num_labels=len(LABELS[task]),task_type=meta.get('task_type','text_classification'))
    dest.mkdir(parents=True,exist_ok=True)
    d,p=dest/'cloud_data.h5',dest/'cloud_partition.h5'
    writer.write_data_h5(h5py,d,rows,attributes)
    writer.write_partition_h5(h5py,np,p,'synthetic_cloud',[ids])
    writer.verify_outputs(h5py,d,p,'synthetic_cloud',ARTIFACT_SIZE,meta['label_vocab'])
    write(dest/'packed.json',{'records':len(rows),'data_sha256':sha(d),'partition_sha256':sha(p)})

