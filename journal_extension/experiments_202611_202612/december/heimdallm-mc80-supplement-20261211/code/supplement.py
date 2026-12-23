"""Run the four registered follow-ups with the corrected mask on the A40 host."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import psutil

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
PARENT = ROOT.parent / "heimdallm-mc80-20261208"
sys.path.insert(0, str(PARENT / "code"))
import study

DESIGN_SHA = "31cc23d8f2a84b5945e8d69dc0cb394d5de8bf699d8d42d3eec9bb1a84702276"
TASKS = [("sst_2","NO_CLOUD",57), ("agnews","NO_CLOUD",57),
         ("agnews","PUBLIC4",58), ("agnews","DP4",58)]
CONTROLS = [("agnews","PUBLIC4",57), ("agnews","DP4",57), ("sst_2","DP4",57)]
OVERLAY = ROOT / "overlay"
read, write, sha = study.read, study.write, study.sha
KDD = str(study.KDD)
PEAK_MIB = 10624  # measured for the identical 80/32 DistilBERT configuration
SHARED_FREE_MIB = PEAK_MIB + 2048

def job_key(row):
    return "_".join(map(str, row))

def runs(row, root=ROOT):
    task, arm, seed = row
    return root / task / "runs" / "distilbert" / (arm+"_r1") / ("seed_"+str(seed))

def registered():
    return TASKS + (CONTROLS if (ROOT / "matched_controls.json").is_file() else [])

def environment(seed, gpu):
    env = study.environment(seed, gpu)
    env["PYTHONPATH"] = str(OVERLAY) + os.pathsep + env["PYTHONPATH"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("DISPLAY", None)
    return env

def prepare():
    assert sha(PARENT/"design.json") == DESIGN_SHA
    parent = read(PARENT/"design.json")
    assert (parent["logical_clients"], parent["clients_per_round"], parent["rounds"]) == (80,32,50)
    for rel, expected in parent["downstream_sha256"].items():
        assert sha(study.REPO/rel) == expected, rel
    patch_hashes = {p.name:sha(p) for p in CODE.glob("*.patch")}
    if not OVERLAY.is_dir():
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            tmp = Path(work) / "overlay"
            shutil.copytree(study.REPO / "forward_training", tmp / "forward_training",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (tmp / "forward_training" / "__init__.py").touch(exist_ok=True)
            shutil.copy2(PARENT / "code/run_queue.py", tmp / "training_runner.py")
            for name in ("attention_mask.patch","experiment_runner.patch"):
                subprocess.run(["patch","--batch","--fuzz=0","-p1","-i",str(CODE/name)],cwd=tmp,check=True)
            tmp.rename(OVERLAY)
    changes = ["forward_training/tc_transformer_trainer_distribute.py",
               "forward_training/utils/fwdgrad_utils.py", "training_runner.py"]
    files = {k:sha(OVERLAY/k) for k in changes}
    env = environment(57, "")
    probe = subprocess.check_output([KDD,"-B",str(CODE/"check_mask.py")],cwd=ROOT,env=env,text=True)
    mask_test = json.loads(probe.strip().splitlines()[-1])
    checks = {}
    for task in ("agnews","sst_2"):
        assert sha(PARENT/task/"partition.h5") == parent["tasks"][task]["partition_sha256"]
        checks[task] = {"partition_sha256":parent["tasks"][task]["partition_sha256"]}
        for arm in ("PUBLIC4","DP4"):
            folder = study.folder(task,arm,1)
            proof = read(folder/"packed.json")
            assert proof["records"] == 160 and sha(folder/"cloud_data.h5") == proof["data_sha256"]
            assert sha(folder/"cloud_partition.h5") == proof["partition_sha256"]
            checks[task][arm] = proof["data_sha256"]
    design = dict(parent_design_sha256=DESIGN_SHA, mode="masked client queries, cloud BP and evaluation",
                  original_registered_runs=TASKS, inputs=checks, overlay_hashes=files,
                  patch_hashes=patch_hashes, mask_path_test=mask_test, new_synthetic_releases=0,
                  clients=80, per_round=32, rounds=50, heldout_examples=512,
                  estimator="legacy paired ablation, same query radius and learning rates",
                  seed_effect="paired FL seeds use the same prespecified participation schedule")
    if (ROOT/"design.json").exists():
        assert read(ROOT/"design.json") == json.loads(json.dumps(design))
    else:
        write(ROOT/"design.json",design)
    return design

def worker(row, gpu):
    sys.path.insert(0,str(OVERLAY))
    import training_runner
    study_design = read(PARENT/"design.json")
    task,arm,seed = row
    target = runs(row)
    target.mkdir(parents=True,exist_ok=True)
    with (target/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        item = dict(task=task,arm=arm,seed=seed,model="distilbert",rep=1)
        training_runner.train(item,study_design,gpu=gpu)
        result = read(target/"complete.json")
        assert all(result[k]==v for k,v in item.items()) and result["attention_mask"]
        assert result["updates"] == (750 if task=="agnews" else 400)
        assert result["queries"] == result["updates"]*32*2
        path = target/result["attempt"]
        metrics = read(path/"metrics.json")
        assert metrics["status"] == "complete" and all(metrics["checks"].values())
        assert len(metrics["evaluations"])==51 and metrics["evaluations"][-1]["acc"]==result["accuracy"]
        ckpt = path/"model_output/diagnostic_checkpoints"
        first, last = (read(ckpt/n) for n in ("round_00.json","round_50.json"))
        a,b = first["trainable_sha256"],last["trainable_sha256"]
        assert a!=b and first["seed"]==last["seed"]==seed
        if seed == 57:
            ref = runs((task,"PUBLIC4",57),PARENT)
            old = ref/read(ref/"complete.json")["attempt"]/"model_output/diagnostic_checkpoints/round_00.json"
            assert read(old)["trainable_sha256"] == a
        schema = read(ROOT/"design.json")
        expect = None if arm=="NO_CLOUD" else schema["inputs"][task][arm]
        assert result["guidance_sha256"] == expect
        write(target/"verified.json",dict(**result,initial_sha256=a,final_sha256=b,
                                         overlay_hashes=schema["overlay_hashes"]))

def available_cards():
    def query(flag):
        cmd = ["nvidia-smi","--format=csv,noheader,nounits",flag]
        return [list(map(str.strip,line.split(","))) for line in subprocess.check_output(cmd,text=True).splitlines() if line.strip()]
    cards = {int(i):dict(uuid=u,free=int(f),usage=int(v),pids=[]) for i,u,f,v in
             query("--query-gpu=index,uuid,memory.free,utilization.gpu")}
    by_uuid = {v["uuid"]:v for v in cards.values()}
    for u,pid in query("--query-compute-apps=gpu_uuid,pid"):
        if u in by_uuid:
            by_uuid[u]["pids"].append(int(pid))
    for c in cards.values():
        c["pids"].sort()
    allowed = {int(idx) for idx in os.environ["HEIMDALLM_MC80_GPUS"].split(",")}
    if not allowed or not allowed.issubset(cards):
        raise ValueError("HEIMDALLM_MC80_GPUS must list allocated physical GPU indices")
    return {idx: cards[idx] for idx in allowed}

def eligible(history, reserved, idle_only):
    if len(history) < history.maxlen:
        return []
    candidates = []
    for gpu,card in history[-1].items():
        if gpu in reserved:
            continue
        samples = [h[gpu] for h in history]
        free = min(c["free"] for c in samples)
        usage = statistics.mean(c["usage"] for c in samples)
        empty = all(not c["pids"] for c in samples)
        if empty and free >= PEAK_MIB+1024:
            candidates.append((0,usage,-free,gpu))
        elif (not idle_only and gpu != 0 and free >= SHARED_FREE_MIB and usage <= 55
              and all(c["pids"]==card["pids"] for c in samples)):
            candidates.append((1,usage,-free,gpu))
    return [x[-1] for x in sorted(candidates)]

def stop_own_job(process):
    if process.poll() is not None:
        return
    try:
        supervisor = psutil.Process(process.pid)
        owned = supervisor.children(recursive=True) + [supervisor]
    except psutil.NoSuchProcess:
        return
    for child in owned:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, still = psutil.wait_procs(owned, timeout=8)
    for child in still:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=20)

def run():
    prepare()
    history = collections.deque(maxlen=4)
    active, failed, retry_idle = {}, {}, set()
    logs=ROOT/"logs"; logs.mkdir(exist_ok=True)
    while True:
        now = time.time()
        rows = registered()
        done = {row:read(runs(row)/"verified.json") for row in rows if (runs(row)/"verified.json").is_file()}
        for task,arm,seed in done:
            for other in done:
                if other!= (task,arm,seed) and (other[0],other[2])==(task,seed):
                    assert done[other]["initial_sha256"] == done[task,arm,seed]["initial_sha256"]
        try:
            cards=available_cards()
        except (ValueError,subprocess.SubprocessError) as exc:
            write(ROOT/"gpu_query_error.json",dict(time=now,error=str(exc)))
            time.sleep(10)
            continue
        history.append(cards)
        for row,(job,gpu,shared) in list(active.items()):
            rc=job.poll()
            if rc is None and shared and cards[gpu]["free"] < 1024:
                stop_own_job(job)
                retry_idle.add(row)
            rc=job.poll()
            if rc is None:
                continue
            del active[row]
            if rc and row not in retry_idle:
                outputs = sorted(runs(row).glob("attempt_*/train.log"),key=lambda p:p.stat().st_mtime)
                tail=""
                if outputs:
                    with outputs[-1].open("rb") as f:
                        f.seek(max(0,outputs[-1].stat().st_size-65536));tail=f.read().decode(errors="replace")
                if shared and "out of memory" in tail.lower():
                    retry_idle.add(row)
                else:
                    failed[row]=rc
            elif rc and not shared:
                failed[row]=rc
        for row in rows:
            if len(active)>=2:
                break
            if row in done or row in active or row in failed or (runs(row)/"verified.json").is_file():
                continue
            choices=eligible(history,{v[1] for v in active.values()},row in retry_idle)
            if not choices:
                continue
            gpu=choices[0]
            shared=bool(cards[gpu]["pids"])
            with (logs/(job_key(row)+".log")).open("a") as out:
                proc=subprocess.Popen([KDD,"-B",__file__,"worker",*map(str,row),str(gpu)],
                                      cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL,start_new_session=True)
            active[row]=(proc,gpu,shared)
            print(time.strftime("%F %T"),"start",row,"GPU",gpu,"shared",shared,flush=True)
        complete = len(done)+len(failed)==len(rows) and not active
        stage=("failed" if failed else "complete") if complete else ("training" if active else "waiting_for_gpu")
        write(ROOT/"status.json",dict(stage=stage,time=now,pid=os.getpid(),finished=len(done),total=len(rows),
              active=[dict(task=r[0],arm=r[1],seed=r[2],pid=p.pid,gpu=g,shared=s) for r,(p,g,s) in active.items()],
              pending=[job_key(r) for r in rows if r not in done and r not in active and r not in failed],
              failed={job_key(r):v for r,v in failed.items()},cards=cards,results=list(done.values())))
        if complete:
            return 1 if failed else 0
        time.sleep(12)

if __name__=="__main__":
    os.umask(0o077)
    action = sys.argv[1]
    if action=="worker":
        task,arm,seed,gpu = sys.argv[2:]
        row=(task,arm,int(seed));assert row in registered()
        worker(row,int(gpu))
    elif action=="prepare":
        print(json.dumps(prepare(),indent=2))
    elif action=="run":
        with (ROOT/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            sys.exit(run())
    else:
        raise ValueError(action)

