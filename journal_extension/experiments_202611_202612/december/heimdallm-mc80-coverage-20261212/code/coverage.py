"""Run and verify the 12 masked 80-client comparisons using existing guidance buffers."""
import ast
import collections
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent / "heimdallm-mc80-20261208"
PREVIOUS = ROOT.parent / "heimdallm-mc80-supplement-20261211"
OVERLAY = ROOT / "overlay"
sys.path.insert(0, str(PREVIOUS / "code"))
import supplement as previous
from study import KDD, read, sha, write

DESIGN_SHA = "31cc23d8f2a84b5945e8d69dc0cb394d5de8bf699d8d42d3eec9bb1a84702276"
MASK_FILES = ("forward_training/tc_transformer_trainer_distribute.py",
              "forward_training/utils/fwdgrad_utils.py")
# The two primary fixtures come first. Every synthetic arm reuses original buffer 1.
class Job(NamedTuple):
    task: str
    model: str
    arm: str
    seed: int

    def path(self, base=ROOT):
        return base / self.task / "runs" / self.model / (self.arm + "_r1") / ("seed_" + str(self.seed))

    def label(self):
        return "_".join(map(str, self))

JOBS = [Job("agnews", "distilbert", arm, 58) for arm in ("NONPRIVATE4", "REAL")]
JOBS += [Job(task, "distilbert", arm, 57) for task in ("agnews", "sst_2") for arm in ("DP4", "PUBLIC4")]
JOBS += [Job(task, "bert", arm, 57) for task in ("agnews", "sst_2") for arm in ("DP4", "PUBLIC4")]
JOBS += [Job("agnews", "distilbert", arm, 58) for arm in ("DP8", "PUBLIC8")]
assert len(set(JOBS)) == len(JOBS) == 12
SOURCE = {"REAL": ("real_matched", "heldout_same_domain_real"),
          "NONPRIVATE4": ("client_syn", "client_synthetic_nonprivate"),
          "DP4": ("client_syn", "client_synthetic_record_dp"),
          "DP8": ("client_syn", "client_synthetic_record_dp"),
          "PUBLIC4": ("public_syn", "public_only_generation"),
          "PUBLIC8": ("public_syn", "public_only_generation")}

def install_runner():
    """Reuse the audited training code. Only condition and stage labels differ."""
    prior = PREVIOUS / "overlay"
    hashes = read(PREVIOUS / "design.json")["overlay_hashes"]
    for name, expected in hashes.items():
        assert sha(prior / name) == expected, name
    text = (prior / "training_runner.py").read_text()
    changes = {
        '        cond = "public_syn" if arm.startswith("PUBLIC") else "client_syn"':
            '        cond = ("real_matched" if arm == "REAL" else\n'
            '                "public_syn" if arm.startswith("PUBLIC") else "client_syn")',
        "'none' if no_cloud else arm": repr({arm: tags[1] for arm, tags in SOURCE.items()}) + "[arm]",
        "'masked_mc80_supplement'": "'masked_mc80_coverage'",
    }
    for before, after in changes.items():
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    compile(text, "training_runner.py", "exec")
    if not OVERLAY.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            target = Path(tmp) / "overlay"
            target.mkdir()
            (target / "forward_training").symlink_to(prior / "forward_training", target_is_directory=True)
            (target / "training_runner.py").write_text(text)
            target.rename(OVERLAY)
    assert (OVERLAY / "training_runner.py").read_text() == text
    assert all(sha(OVERLAY / name) == hashes[name] for name in MASK_FILES)

def prepare():
    study = previous.study
    assert sha(PARENT / "design.json") == DESIGN_SHA
    parent = read(PARENT / "design.json")
    for name, digest in parent["downstream_sha256"].items():
        assert sha(study.REPO / name) == digest
    install_runner()
    env = study.environment(57, "")
    env["PYTHONPATH"] = str(OVERLAY) + os.pathsep + env["PYTHONPATH"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("DISPLAY", None)
    probe = subprocess.check_output([str(KDD), "-B", str(PREVIOUS / "code/check_mask.py")],
                                    env=env, cwd=ROOT, text=True)
    inputs, starts, partitions = {}, {}, {}
    for job in JOBS:
        if job.task not in partitions:
            partitions[job.task] = sha(PARENT / job.task / "partition.h5")
            meta = parent["tasks"][job.task]
            assert partitions[job.task] == meta["partition_sha256"]
            assert sha(study.data_paths(job.task)[0]) == meta["source_h5_sha256"]
            assert meta["dev"] == 512 and meta["private_public_dev_index_overlaps"] == 0
        key = job.task + "/" + job.arm
        if key not in inputs:
            folder = study.folder(job.task, job.arm, 1)
            proof = read(folder / "packed.json")
            original = Job(job.task, "distilbert", job.arm, 57).path(PARENT)
            assert proof["records"] == 160
            assert sha(folder / "cloud_data.h5") == proof["data_sha256"] == read(original / "complete.json")["guidance_sha256"]
            assert sha(folder / "cloud_partition.h5") == proof["partition_sha256"]
            inputs[key] = dict(proof, arm=job.arm, source=SOURCE[job.arm][1])
            if job.arm != "REAL":
                gen = read(folder / "generated.json")
                assert gen["support_budget"] == int(job.arm[-1]) and gen["records"] == 160
                assert sha(folder / "synthetic.jsonl") == gen["sha256"]
                inputs[key]["support_budget"] = gen["support_budget"]
                if job.arm.startswith("DP"):
                    release = read(folder / "started.json")
                    assert release["single_release_epsilon"] == int(job.arm[-1]) and release["delta"] == 1e-5
                    inputs[key]["frozen_release_epsilon"] = release["single_release_epsilon"]
        key = f"{job.task}/{job.model}/{job.seed}"
        if key not in starts:
            if job.model == "bert":
                ref = Job(job.task, job.model, "PUBLIC4", 57).path(PARENT)
            else:
                arm = "NO_CLOUD" if job.seed == 57 else "DP4"
                ref = Job(job.task, job.model, arm, job.seed).path(PREVIOUS)
            old = read(ref / "complete.json")
            ck = ref / old["attempt"] / "model_output/diagnostic_checkpoints/round_00.json"
            starts[key] = read(ck)["trainable_sha256"]
    peaks = {}
    for model in ("distilbert","bert"):
        timing = read(PARENT / "preflight" / f"fast28_{model}_gpu1" / "complete.json")
        assert timing["model"] == model and timing["clients_per_round"] == 32 and timing["sampled_gpu_peak_mib"] > 0
        peaks[model] = timing["sampled_gpu_peak_mib"]
    design = dict(jobs=[j._asdict() for j in JOBS], original_design_sha256=DESIGN_SHA,
                  corrected_design_sha256=sha(PREVIOUS/"design.json"), inputs=inputs, partition_sha256=partitions,
                  initial_trainable_sha256=starts, model_peak_mib=peaks, rounds=50, clients=80, per_round=32,
                  development_examples=512, records_per_guided_arm=160, buffer=1, new_synthetic_releases=0,
                  primary_endpoint="Round-50 held-out development accuracy.",
                  mask_checks=json.loads(probe.strip().splitlines()[-1]),
                  overlay_sha256={name:sha(OVERLAY/name) for name in (*MASK_FILES,"training_runner.py")})
    dest = ROOT / "design.json"
    if dest.exists():
        assert read(dest) == design
    else:
        write(dest, design)
    return design

def worker(job, device):
    design = read(ROOT / "design.json")
    for name, expect in design["overlay_sha256"].items():
        assert sha(OVERLAY / name) == expect, name
    sys.path.insert(0, str(OVERLAY))
    import training_runner
    target = job.path()
    target.mkdir(parents=True, exist_ok=True)
    with (target / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (target / "verified.json").is_file():
            return
        item = dict(job._asdict(), rep=1)
        training_runner.train(item, read(PARENT / "design.json"), gpu=device)
        result = read(target / "complete.json")
        assert all(result[k] == v for k, v in item.items())
        assert result["alpha"] == 0.5 and result["rounds"] == 50 and result["attention_mask"]
        assert result["updates"] == (750 if job.task == "agnews" else 400)
        assert result["clients_per_round"] == 32 and result["queries"] == 64 * result["updates"]
        run = target / result["attempt"]
        metrics, manifest = read(run/"metrics.json"), read(run/"manifest.json")
        assert manifest["condition"] == SOURCE[job.arm][0] and manifest["cloud_source"] == SOURCE[job.arm][1]
        assert metrics["status"] == "complete" and all(metrics["checks"].values())
        ev = metrics["evaluations"]
        assert len(ev) == 51 and ev[-1]["acc"] == result["accuracy"]
        for m in ev:
            if "confusion_matrix" in m:
                count = sum(map(sum, m["confusion_matrix"]))
            else:
                count = sum(m[k] for k in ("tn","fp","fn","tp"))
            assert count == 512
        ck = run / "model_output/diagnostic_checkpoints"
        first, last = (read(ck / name) for name in ("round_00.json","round_50.json"))
        init = first["trainable_sha256"]
        assert init == design["initial_trainable_sha256"][f"{job.task}/{job.model}/{job.seed}"]
        assert init != last["trainable_sha256"] and first["seed"] == last["seed"] == job.seed
        proof = design["inputs"][job.task+"/"+job.arm]
        assert result["guidance_sha256"] == proof["data_sha256"]
        write(target/"verified.json", dict(**result, initial_sha256=init, final_sha256=last["trainable_sha256"],
              final_correct=round(result["accuracy"]*512), development_examples=512, condition=manifest["condition"],
              cloud_source=manifest["cloud_source"], single_release_epsilon=proof.get("frozen_release_epsilon"),
              round_accuracies=[m["acc"] for m in ev], overlay_sha256=design["overlay_sha256"]))

def candidate(history, reserved, peak, idle_only):
    if len(history) < history.maxlen:
        return None
    options = []
    for i in history[-1]:
        if i in reserved:
            continue
        samples = [h[i] for h in history]
        free = min(x["free"] for x in samples)
        avg = statistics.mean(x["usage"] for x in samples)
        empty = all(not x["pids"] for x in samples)
        if empty and free >= peak + 1024:
            options.append((0, i not in (1,2), avg, -free, i))
        elif (not idle_only and i != 0 and free >= peak+2048 and avg <= 55
              and all(x["pids"] == samples[-1]["pids"] for x in samples)):
            options.append((1, i not in (1,2), avg, -free, i))
    return min(options)[-1] if options else None

def progress(job):
    paths = sorted(job.path().glob("attempt_*/train.log"), key=lambda p:p.stat().st_mtime)
    if not paths:
        return {}
    log = paths[-1]
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 2000000))
        text = f.read().decode(errors="replace")
    marks = list(re.finditer(r"HEIMDALLM_LOGICAL_CLIENTS round=(\d+) ids=([\d,]+)", text))
    info = {"attempt":log.parent.name,"log_bytes":log.stat().st_size}
    if marks:
        last = marks[-1]
        idx = int(last[1])
        info.update(completed_rounds=idx, clients_selected=len(set(last[2].split(","))),
                    aggregate_updates=(15 if job.task=="agnews" else 8)*idx+text[last.end():].count("aggregate time cost"))
    for line in reversed(text.splitlines()):
        match = re.search(r"eval_model\(\):\s*(\{.*\})\s*$",line)
        if match:
            try:
                m=ast.literal_eval(match[1])
                info["latest_logged_accuracy"]=float(m["acc"])
                break
            except (SyntaxError, KeyError, ValueError):
                continue
    return info

def summarize(results):
    reference = read(PREVIOUS / "status.json")["results"]
    rows = {Job(r["task"],r["model"],r["arm"],r["seed"]):r for r in (*reference,*results)}
    comparisons = []
    def difference(task,model,seed,left,right):
        a, b = [rows[Job(task,model,arm,seed)] for arm in (left,right)]
        assert a["initial_sha256"] == b["initial_sha256"] and a["attention_mask"] and b["attention_mask"]
        comparisons.append(dict(task=task,model=model,seed=seed,left=left,right=right,
            left_accuracy=a["accuracy"],right_accuracy=b["accuracy"],
            delta_pp=100*(a["accuracy"]-b["accuracy"])))
    for task in ("agnews","sst_2"):
        for model in ("distilbert","bert"):
            difference(task,model,57,"DP4","PUBLIC4")
        difference(task,"distilbert",57,"DP4","NO_CLOUD")
    for left,right in (("DP4","PUBLIC4"),("NONPRIVATE4","PUBLIC4"),("DP4","NONPRIVATE4"),
                       ("DP4","REAL"),("DP8","PUBLIC8")):
        difference("agnews","distilbert",58,left,right)
    return comparisons

def run(controller_lock):
    design_file = ROOT / "design.json"
    design = read(design_file) if design_file.is_file() else prepare()
    assert design["jobs"] == [j._asdict() for j in JOBS] and sha(PARENT/"design.json") == design["original_design_sha256"]
    assert all(sha(OVERLAY/name) == value for name, value in design["overlay_sha256"].items())
    history = collections.deque(maxlen=4)
    active, failures, idle_retry = {}, {}, set()
    checked_initial = set()
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    while True:
        try:
            cards = previous.available_cards()
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            write(ROOT/"gpu_query_error.json",dict(time=time.time(),error=str(err)))
            time.sleep(12)
            continue
        history.append(cards)
        for job,(proc,device,shared) in list(active.items()):
            if job not in checked_initial and proc.poll() is None:
                first_files = sorted(job.path().glob("attempt_*/model_output/diagnostic_checkpoints/round_00.json"),
                                     key=lambda p:p.stat().st_mtime)
                if first_files:
                    try:
                        initial = read(first_files[-1])
                    except (OSError, json.JSONDecodeError):
                        initial = None
                    if initial:
                        key = f"{job.task}/{job.model}/{job.seed}"
                        if initial["trainable_sha256"] != design["initial_trainable_sha256"][key]:
                            previous.stop_own_job(proc)
                            failures[job] = dict(reason="initial checkpoint differs from matched reference")
                            del active[job]
                            continue
                        checked_initial.add(job)
            if proc.poll() is None and cards[device]["free"] < 1024:
                previous.stop_own_job(proc)
                reason = "low device memory"
            else:
                reason = None
            rc = proc.poll()
            if rc is None:
                continue
            del active[job]
            if rc and not (job.path() / "verified.json").exists():
                paths = sorted(job.path().glob("attempt_*/train.log"), key=lambda p:p.stat().st_mtime)
                tail = ""
                if paths:
                    with paths[-1].open("rb") as f:
                        f.seek(max(0, paths[-1].stat().st_size-100000))
                        tail = f.read().decode(errors="replace").lower()
                if job not in idle_retry and (reason or "out of memory" in tail):
                    idle_retry.add(job)
                    print("Retry on an idle GPU:",job,reason or "out of memory",flush=True)
                else:
                    failures[job] = dict(exit_code=rc,reason=reason or "see worker log")
        done = {j:read(j.path()/"verified.json") for j in JOBS if (j.path()/"verified.json").is_file()}
        for job in JOBS:
            if len(active) >= 2:
                break
            if job in active or job in done or job in failures:
                continue
            device = candidate(history, {v[1] for v in active.values()}, design["model_peak_mib"][job.model], job in idle_retry)
            if device is None:
                continue
            with (logdir/(job.label()+".log")).open("a") as f:
                proc = subprocess.Popen([str(KDD),"-B","-u",__file__,"worker",job.task,job.model,job.arm,str(job.seed),str(device)],
                         cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                         pass_fds=(controller_lock.fileno(),),start_new_session=True)
            checked_initial.discard(job)
            active[job]=(proc,device,bool(cards[device]["pids"]))
            print(time.strftime("%F %T"),"started",job,"GPU",device,flush=True)
        finished = len(done)+len(failures)==len(JOBS) and not active
        state = dict(as_of=time.strftime("%Y-%m-%dT%H:%M:%S%z"),pid=os.getpid(),
              stage=("failed" if failures else "complete") if finished else ("training" if active else "waiting_for_gpu"),
              remote_directory=str(ROOT),finished=len(done),total=len(JOBS),new_synthetic_releases=0,
              pending=[j._asdict() for j in JOBS if j not in active and j not in done and j not in failures],
              active=[dict(**j._asdict(),pid=p.pid,gpu=g,shared=s,initial_state_verified=j in checked_initial,
                           **progress(j)) for j,(p,g,s) in active.items()],
              failed={j.label():v for j,v in failures.items()},gpu=cards,
              results=[{k:v for k,v in record.items() if k!="round_accuracies"} for record in done.values()])
        if finished and not failures:
            report=dict(state, results=list(done.values()), paired_round50=summarize(list(done.values())))
            write(ROOT/"verified_results.json",report)
        write(ROOT/"status.json",state)
        if finished:
            return bool(failures)
        time.sleep(12)

def submit():
    import psutil
    with (ROOT/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (ROOT/"verified_results.json").is_file():
            return {"stage":"complete","total":len(JOBS)}
        receipt = ROOT/"launch.json"
        if receipt.is_file():
            previous_launch = read(receipt)
            try:
                p = psutil.Process(previous_launch["pid"])
                if p.create_time() == previous_launch["process_created"] and p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:
                    return previous_launch
            except psutil.NoSuchProcess:
                pass
        with (ROOT/"controller.log").open("a") as log:
            p = subprocess.Popen([str(KDD),"-B","-u",str(Path(__file__).resolve()),"run"],cwd=ROOT,
                                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record = dict(pid=p.pid, process_created=psutil.Process(p.pid).create_time(), total=len(JOBS),
                      submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), remote_directory=str(ROOT))
        write(receipt,record)
        return record

if __name__ == "__main__":
    os.umask(0o077)
    action = sys.argv[1]
    if action == "prepare":
        print(json.dumps(prepare(),ensure_ascii=False))
    elif action == "submit":
        print(json.dumps(submit()))
    elif action == "worker":
        task, model, arm, seed, gpu = sys.argv[2:]
        row = Job(task,model,arm,int(seed))
        assert row in JOBS
        worker(row,int(gpu))
    elif action == "run":
        with (ROOT/"controller.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            sys.exit(run(lock))
    else:
        raise ValueError(action)

