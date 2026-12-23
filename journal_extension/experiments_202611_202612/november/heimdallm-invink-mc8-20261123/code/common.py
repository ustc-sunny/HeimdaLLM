"""Common constants and owner-scoped GPU guard for the eight-client experiment."""
import hashlib, json, os, pwd, subprocess, time
from pathlib import Path

ROOT = Path('@RUNS@/heimdallm-invink-mc8-20261123')
PILOT = Path('@RUNS@/heimdallm-invink-pilot-20261103')
REPEAT = Path('@RUNS@/heimdallm-invink-repeat3-20261106')
OLD = Path('@ASSETS@')
REPO = PILOT / 'HeimdaLLM'
DATA = OLD / 'data/fednlp_data/data_files/agnews_data.h5'
PART = OLD / 'data/fednlp_data/partition_files/agnews_partition.h5'
MODEL = OLD / 'models/distilbert-base-uncased'
GENMODEL = OLD / 'models/Qwen2.5-3B-Instruct'
GENPY = Path('@GENPY@')
FLPY = OLD / 'envs/kdd/bin/python'
GPU = '@GPU0@'
MARKER = 'HEIMDALLM_INVINK_MC8=20261123'
CLIENTS = tuple(range(102, 110))
ARMS = ('PUBLIC_C8_MC8', 'NONPRIVATE_C8_MC8', 'REAL_MATCHED_MC8')
GENERATED_ARMS = ARMS[:2]
SEEDS = (57, 58)
EXPECTED_DATA = '1474dd264d535b50ad2a7b1cf714bf11e182c2fe5b07f5e982feb31a9b114616'
EXPECTED_PART = 'fd6196bc2518457856365ec8f8207b1eb4b278d165a829320fc5b9fdd0a67f12'
EXPECTED_BASE = '04cb83d5ebb5cfb05e1851629d2578855f2f3906'

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.chmod(tmp, 0o600); tmp.replace(path)

def process_identity(pid):
    p = Path('/proc') / str(pid)
    try:
        fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'uid': p.stat().st_uid, 'state': fields[0], 'start_ticks': int(fields[19])}
    except (FileNotFoundError, PermissionError, ValueError, IndexError):
        return None

def ours(pid):
    ident = process_identity(pid)
    if ident is None or ident['uid'] != os.getuid() or ident['state'] in ('Z', 'X', 'x'):
        return False
    try:
        return MARKER.encode() in (Path('/proc') / str(pid) / 'environ').read_bytes()
    except (FileNotFoundError, PermissionError):
        return False

def env(seed=58):
    e = os.environ.copy()
    e.update(CUDA_VISIBLE_DEVICES=GPU, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
             TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1', HEIMDALLM_INVINK_MC8='20261123', WANDB_MODE='disabled',
             WANDB_SILENT='true', PYTHONHASHSEED=str(seed),
             OMPI_MCA_btl_vader_single_copy_mechanism='none')
    return e

def gpu_state():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    row = next(x.split(',') for x in raw.splitlines() if GPU in x)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    own, foreign, processes = [], [], []
    for line in apps.splitlines():
        if GPU not in line: continue
        pid = int(line.split(',')[1]); mine = ours(pid)
        (own if mine else foreign).append(pid)
        ident = process_identity(pid) or {}
        record = {'pid': pid, 'classification': 'owned' if mine else 'foreign',
                  'gpu_memory_mib': line.split(',')[2].strip(), **ident}
        if 'uid' in ident:
            try: record['username'] = pwd.getpwuid(ident['uid']).pw_name
            except KeyError: record['username'] = str(ident['uid'])
        processes.append(record)
    return {'time': time.time(), 'physical_index': int(row[0]), 'uuid': GPU,
            'free_mib': int(row[2]), 'used_mib': int(row[3]), 'utilization': int(row[4]),
            'owned_pids': own, 'foreign_pids': foreign, 'processes': processes}

def guard(idle=True, min_free=16000):
    for attempt in range(11):
        state = gpu_state()
        if state['foreign_pids']:
            raise RuntimeError('GPU0 foreign process; stop ' + str(state['foreign_pids']))
        if idle and state['owned_pids']:
            raise RuntimeError('Own GPU0 task already running')
        if state['free_mib'] < min_free:
            raise RuntimeError('GPU0 insufficient free memory')
        if state['owned_pids'] or state['utilization'] <= 20:
            return state
        if attempt < 10: time.sleep(2)
    raise RuntimeError('GPU0 unexplained utilization after settling')

def endpoint_complete(directory):
    d = Path(directory)
    if not (d / 'metrics.json').exists() or not (d / 'run_spec.json').exists(): return False
    spec = json.loads((d / 'run_spec.json').read_text())
    metrics = json.loads((d / 'metrics.json').read_text())
    return spec.get('status') == 'complete' and spec.get('exit_code') == 0 and \
        len(metrics.get('evaluations', [])) == 51 and all(metrics['checks'].values())
