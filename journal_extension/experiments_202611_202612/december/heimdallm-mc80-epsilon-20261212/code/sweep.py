"""Fixed-support, single-release budget sweep on AG News with DistilBERT."""
import collections
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT.parent / "heimdallm-mc80-20261208"
COVERAGE = ROOT.parent / "heimdallm-mc80-coverage-20261212"
SUPPLEMENT = ROOT.parent / "heimdallm-mc80-supplement-20261211"
sys.path.insert(0, str(SUPPLEMENT / "code"))
import supplement
from study import GENPY, KDD, PARENT, REPO, data_paths, environment, pack, read, sha, write

ORDER = (6, 8, 5, 7)
GENERATOR_HASH = "dfa0fc749e6f80b7423ac28a1a405aa81b0d5ecdf7b5dae3821c9f08ac27bc31"
TRAINER_HASH = "5ab43190f934b86e938a037fcda2b1a2c9e49bc0b9baa71a6586bb1c71308f91"
DESIGN_HASH = "31cc23d8f2a84b5945e8d69dc0cb394d5de8bf699d8d42d3eec9bb1a84702276"
OVERLAY = ROOT / "overlay"


def folder(epsilon):
    return ROOT / "agnews/guidance" / f"DP{epsilon}_r1"


def run_path(base, arm):
    return base / "agnews/runs/distilbert" / (arm + "_r1") / "seed_58"


def calibrated_rho(epsilon):
    return (math.sqrt(math.log(1e5) + epsilon) - math.sqrt(math.log(1e5))) ** 2


def adapt(source, replacements):
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("Unrecognized upstream code: " + old)
        source = source.replace(old, new)
    compile(source, "<study overlay>", "exec")
    return source


def prepare():
    assert sha(ORIGINAL / "design.json") == DESIGN_HASH
    original = read(ORIGINAL / "design.json")
    task = original["tasks"]["agnews"]
    for name, key in (("partition.h5", "partition_sha256"), ("references.json", "references_sha256"),
                      ("restricted_reference_text.json", "restricted_reference_text_sha256")):
        assert sha(ORIGINAL / "agnews" / name) == task[key]
    assert sha(data_paths("agnews")[0]) == task["source_h5_sha256"]
    assert sha(PARENT / "code/mechanism.py") == original["mechanism_sha256"]
    for name, digest in original["downstream_sha256"].items():
        assert sha(REPO / name) == digest
    archived = read(COVERAGE / "design.json")
    for name, digest in archived["overlay_sha256"].items():
        assert sha(COVERAGE / "overlay" / name) == digest
    gen_file = ORIGINAL / "code/generate.py"
    train_file = COVERAGE / "overlay/training_runner.py"
    assert sha(gen_file) == GENERATOR_HASH and sha(train_file) == TRAINER_HASH
    old_map = ("{'REAL': 'heldout_same_domain_real', 'NONPRIVATE4': 'client_synthetic_nonprivate', "
               "'DP4': 'client_synthetic_record_dp', 'DP8': 'client_synthetic_record_dp', "
               "'PUBLIC4': 'public_only_generation', 'PUBLIC8': 'public_only_generation'}[arm]")
    generator = adapt(gen_file.read_text(), [
        ("budget=8 if arm.endswith('8') else 4",
         "budget=int(arm[2:])\n    assert task=='agnews' and rep==1 and arm==f'DP{budget}' and budget in (5,6,7,8)"),
        ("cfg=mech.calibration(epsilon=budget)",
         "cfg=mech.calibration(epsilon=budget)\n    support_clip=mech.calibration(epsilon=4)['clip']"),
        ("loc=folder(task,arm,rep)", "loc=Path(__file__).resolve().parents[1]/task/'guidance'/f'{arm}_r{rep}'"),
        ("mask=mech.support(logits[0],100,cfg['clip'],3)", "mask=mech.support(logits[0],100,support_clip,3)"),
        ("support_budget=budget,", "support_budget=4, support_clip=support_clip,"),
    ])
    trainer = adapt(train_file.read_text(), [
        ("cloud=folder(task,arm,rep)", "cloud=SUPPLEMENT/task/'guidance'/f'{arm}_r{rep}'"),
        (old_map, "'client_synthetic_record_dp'"),
        ("'masked_mc80_coverage'", "'mc80_fixed_support_epsilon'"),
    ])
    if not OVERLAY.exists():
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            staging = Path(tmp) / "overlay"
            staging.mkdir()
            (staging / "forward_training").symlink_to(COVERAGE / "overlay/forward_training", target_is_directory=True)
            (staging / "generate_fixed.py").write_text(generator)
            (staging / "training_runner.py").write_text(trainer)
            staging.rename(OVERLAY)
    assert (OVERLAY / "generate_fixed.py").read_text() == generator
    assert (OVERLAY / "training_runner.py").read_text() == trainer
    for name, digest in archived["overlay_sha256"].items():
        if name.startswith("forward_training/"):
            assert sha(OVERLAY / name) == digest
    anchors = {}
    for base, arm in ((SUPPLEMENT, "DP4"), (COVERAGE, "NONPRIVATE4")):
        run = run_path(base, arm)
        record = read(run / "verified.json")
        buffer = ORIGINAL / "agnews/guidance" / (arm + "_r1")
        generated = read(buffer / "generated.json")
        assert record["attention_mask"] and record["seed"] == 58 and record["rounds"] == 50
        assert record["guidance_sha256"] == sha(buffer / "cloud_data.h5")
        assert generated["support_budget"] == 4 and generated["records"] == 160
        if arm == "DP4":
            assert generated["single_release"]["epsilon"] == 4 and generated["single_release"]["delta"] == 1e-5
            support_clip = generated["single_release"]["clip"]
        metrics = read(run / record["attempt"] / "metrics.json")
        assert metrics["status"] == "complete" and all(metrics["checks"].values())
        assert len(metrics["evaluations"]) == record["rounds"] + 1
        final_accuracy = metrics["evaluations"][-1]["acc"]
        count = round(final_accuracy * 512)
        assert 0 <= count <= 512 and record["accuracy"] == final_accuracy == count / 512
        anchors[arm] = dict(correct=count, n=512, initial_sha256=record["initial_sha256"],
                            accuracy=count / 512, guidance_sha256=record["guidance_sha256"])
    assert anchors["DP4"]["initial_sha256"] == anchors["NONPRIVATE4"]["initial_sha256"]
    design = dict(task="agnews", model="distilbert", seed=58, clients=80, per_round=32, rounds=50,
                  n=512, records=160, delta=1e-5, epsilons=[4,5,6,7,8], new_budgets=list(ORDER),
                  support_budget=4, support_clip=support_clip, temperature=1.0, max_tokens=96, references=3,
                  primary_metric="Round-50 accuracy on the fixed held-out development set",
                  partition_sha256=task["partition_sha256"], references_sha256=task["references_sha256"],
                  anchors=anchors, generator_sha256=sha(OVERLAY / "generate_fixed.py"),
                  trainer_sha256=sha(OVERLAY / "training_runner.py"), upstream_design_sha256=DESIGN_HASH,
                  mask_sha256={k:v for k,v in archived["overlay_sha256"].items() if k.startswith("forward_training/")})
    if (ROOT / "design.json").exists():
        assert read(ROOT / "design.json") == design
    else:
        write(ROOT / "design.json", design)
    return design


def check_release(epsilon, design):
    dest = folder(epsilon)
    gen, start = read(dest / "generated.json"), read(dest / "started.json")
    cfg = gen["single_release"]
    assert start["single_release_epsilon"] == cfg["epsilon"] == epsilon and start["delta"] == cfg["delta"] == design["delta"]
    assert math.isclose(start["rho_charged"], calibrated_rho(epsilon), rel_tol=1e-10)
    assert gen["support_budget"] == 4 and gen["support_clip"] == design["support_clip"]
    assert math.isclose(cfg["clip"], 3 * math.sqrt(calibrated_rho(epsilon) / 192))
    assert (cfg["temperature"], cfg["max_tokens"], cfg["references"]) == (1.0, 96, 3)
    assert gen["public_sampling_seed"] is None and not gen["secret_state_saved"] and gen["records"] == 160
    assert sha(dest / "synthetic.jsonl") == gen["sha256"]
    return gen


def worker(stage, epsilon, gpu):
    assert epsilon in ORDER and stage in ("generate", "train")
    design = read(ROOT / "design.json")
    assert sha(OVERLAY / "generate_fixed.py") == design["generator_sha256"]
    assert sha(OVERLAY / "training_runner.py") == design["trainer_sha256"]
    assert all(sha(OVERLAY / name) == h for name,h in design["mask_sha256"].items())
    dest = folder(epsilon)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage == "generate":
            if not (dest / "generated.json").exists():
                if (dest / "started.json").exists():
                    raise RuntimeError("Incomplete charged release; refusing to draw the same buffer again.")
                env = environment(58, gpu)
                env["PYTHONPATH"] = str(ORIGINAL / "code") + os.pathsep + env["PYTHONPATH"]
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                subprocess.run([str(GENPY), "-B", str(OVERLAY / "generate_fixed.py"), "agnews", f"DP{epsilon}", "1"],
                               cwd=ROOT, env=env, check=True)
            check_release(epsilon, design)
            if not (dest / "packed.json").exists():
                rows = [json.loads(l) for l in (dest / "synthetic.jsonl").read_text().splitlines()]
                with tempfile.TemporaryDirectory(dir=dest) as tmp:
                    pack("agnews", Path(tmp), rows)
                    for file in ("cloud_data.h5", "cloud_partition.h5", "packed.json"):
                        os.replace(Path(tmp) / file, dest / file)
            return
        gen = check_release(epsilon, design)
        packed = read(dest / "packed.json")
        assert packed["records"] == 160 and sha(dest / "cloud_data.h5") == packed["data_sha256"]
        assert sha(dest / "cloud_partition.h5") == packed["partition_sha256"]
        sys.path.insert(0, str(OVERLAY))
        import training_runner
        arm = f"DP{epsilon}"
        row = dict(arm=arm, task="agnews", model="distilbert", seed=58, rep=1)
        training_runner.train(row, read(ORIGINAL / "design.json"), gpu=gpu)
        target = run_path(ROOT, arm)
        rec = read(target / "complete.json")
        assert all(rec[k] == v for k,v in row.items()) and rec["attention_mask"]
        assert (rec["rounds"],rec["clients_per_round"],rec["updates"],rec["queries"],rec["alpha"]) == (50,32,750,48000,0.5)
        assert rec["guidance_sha256"] == packed["data_sha256"]
        attempt = target / rec["attempt"]
        metrics, manifest = read(attempt / "metrics.json"), read(attempt / "manifest.json")
        assert manifest["cloud_source"] == "client_synthetic_record_dp" and manifest["condition"] == "client_syn"
        assert metrics["status"] == "complete" and all(metrics["checks"].values())
        ev = metrics["evaluations"]
        assert [r["round"] for r in ev] == list(range(-1,50))
        for r in ev:
            m = r["confusion_matrix"]
            assert len(m) == 4 and sum(map(sum,m)) == 512 and sum(m[i][i] for i in range(4)) == r["acc"] * 512
        ck = attempt / "model_output/diagnostic_checkpoints"
        initial, final = [read(ck / f"round_{i}.json") for i in ("00","50")]
        assert initial["trainable_sha256"] == design["anchors"]["DP4"]["initial_sha256"] != final["trainable_sha256"]
        assert initial["seed"] == final["seed"] == 58 and ev[-1]["acc"] == rec["accuracy"]
        write(target / "verified.json", dict(epsilon=epsilon, delta=design["delta"], seed=58, round=50,
              n=512, correct=round(rec["accuracy"]*512), accuracy=rec["accuracy"], macro_f1=rec["macro_f1"],
              support_budget=4, clip=gen["single_release"]["clip"], guidance_sha256=rec["guidance_sha256"],
              initial_sha256=initial["trainable_sha256"], wall_seconds=rec["wall_seconds"]))


def ledger():
    entries = []
    for base in (ORIGINAL, ROOT):
        for file in sorted((base / "agnews/guidance").glob("DP*/started.json")):
            try:
                r = read(file)
            except json.JSONDecodeError:
                # The generator creates the charge marker before sampling and fsyncs it.
                # Count even a start observed between the exclusive open and its first write.
                budget = int(file.parent.name.split("_")[0][2:])
                r = dict(single_release_epsilon=budget, rho_charged=calibrated_rho(budget))
            entries.append(dict(study=base.name, buffer=file.parent.name,
                                epsilon=r["single_release_epsilon"], rho=r["rho_charged"]))
    rho = sum(r["rho"] for r in entries)
    return dict(delta=1e-5, rho=rho, composed_epsilon=rho+2*math.sqrt(rho*math.log(1e5)), entries=entries,
                scope="DP buffers in these two studies on the same AG News reference slots. Includes incomplete starts. Reuse has zero extra release cost.")


def choose_card(history, active, core, stage, idle_only):
    if len(history) < history.maxlen:
        return None
    peak = 10624 if stage == "train" else 8000
    warming = {r["gpu"]:15414 if r["model"]=="bert" else 10624 for r in core["active"] if not r.get("initial_state_verified")}
    options = []
    for gpu in history[-1]:
        if gpu in active:
            continue
        samples = [cards[gpu] for cards in history]
        available = min(s["free"] for s in samples) - warming.get(gpu,0)
        empty = all(not s["pids"] for s in samples)
        util = statistics.mean(s["usage"] for s in samples)
        stable = all(s["pids"] == samples[-1]["pids"] for s in samples)
        if available < peak + (2048 if empty else 4096):
            continue
        if empty or (not idle_only and gpu != 0 and stable and util <= 55):
            options.append((not empty, -available, util, gpu))
    return min(options)[-1] if options else None


def controller():
    import psutil
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        design = prepare()
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        history = collections.deque(maxlen=4)
        failures, active, retries = {}, {}, set()
        while True:
            try:
                cards = supplement.available_cards()
            except (OSError,ValueError,subprocess.SubprocessError):
                time.sleep(8)
                continue
            history.append(cards)
            core = read(COVERAGE / "status.json")
            for e,(stage,proc,gpu) in list(active.items()):
                if proc.poll() is None and cards[gpu]["free"] < 1024:
                    supplement.stop_own_job(proc)
                if proc.poll() is None:
                    continue
                del active[e]
                if proc.returncode:
                    charged_incomplete = (folder(e)/"started.json").exists() and not (folder(e)/"generated.json").exists()
                    if (e,stage) not in retries and not charged_incomplete:
                        retries.add((e,stage))
                    else:
                        failures[str(e)] = dict(stage=stage, exit_code=proc.returncode, log=f"logs/DP{e}_{stage}.log")
            results = {}
            for e in ORDER:
                path = run_path(ROOT, f"DP{e}") / "verified.json"
                if path.exists():
                    results[str(e)] = read(path)
            limit = 1 if core["stage"] not in ("complete","failed") else 2
            for e in ORDER:
                if len(active) >= limit:
                    break
                if e in active or str(e) in results or str(e) in failures:
                    continue
                stage = "train" if (folder(e) / "packed.json").exists() else "generate"
                device = choose_card(history,{a[2] for a in active.values()},core,stage,(e,stage) in retries)
                if device is None:
                    continue
                with (logs / f"DP{e}_{stage}.log").open("a") as log:
                    proc=subprocess.Popen([str(KDD),"-B","-u",__file__,"worker",stage,str(e),str(device)],
                        cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),),start_new_session=True)
                active[e]=(stage,proc,device)
            running=[]
            for e,(stage,proc,gpu) in active.items():
                group=folder(e)
                n = read(group/"progress.json")["records"] if (group/"progress.json").exists() else 0
                running.append(dict(epsilon=e,stage=stage,gpu=gpu,pid=proc.pid,generated_records=n,
                                    release_started=(group/"started.json").exists()))
            finished = len(results)+len(failures)==len(ORDER) and not active
            stamp=time.strftime("%Y-%m-%dT%H:%M:%S%z")
            accounts=ledger()
            write(ROOT/"release_ledger.json",accounts)
            state=dict(as_of=stamp,pid=os.getpid(),process_created=psutil.Process().create_time(),
                       stage=("failed" if failures else "complete") if finished else ("running" if active else "waiting_for_gpu"),
                       active=running,failed=failures,results=results,anchors=design["anchors"],total=len(ORDER),
                       generation_order=list(ORDER),support_budget=4,remote_directory=str(ROOT))
            write(ROOT/"status.json",state)
            if finished:
                return int(bool(failures))
            time.sleep(8)


def submit():
    import psutil
    with (ROOT/"submit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=ROOT/"launch.json"
        if receipt.exists():
            rec=read(receipt)
            if (ROOT/"status.json").exists() and read(ROOT/"status.json")["stage"]=="complete":
                return rec
            try:
                proc=psutil.Process(rec["pid"])
                if proc.create_time()==rec["process_created"] and proc.status()!=psutil.STATUS_ZOMBIE:
                    return rec
            except psutil.NoSuchProcess:
                pass
        with (ROOT/"controller.log").open("a") as log:
            proc=subprocess.Popen([str(KDD),"-B","-u",__file__,"run"],cwd=ROOT,start_new_session=True,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        rec=dict(pid=proc.pid,process_created=psutil.Process(proc.pid).create_time(),remote_directory=str(ROOT),
                 submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),new_budgets=list(ORDER))
        write(receipt,rec)
        return rec


if __name__ == "__main__":
    os.umask(0o077)
    action=sys.argv[1]
    if action=="prepare":
        print(json.dumps(prepare()))
    elif action=="worker":
        worker(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    elif action=="submit":
        print(json.dumps(submit()))
    elif action=="run":
        sys.exit(controller())
