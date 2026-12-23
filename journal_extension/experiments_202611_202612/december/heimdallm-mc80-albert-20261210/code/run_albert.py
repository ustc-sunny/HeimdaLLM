"""Run the ALBERT follow-up on GPU 1 after the original queue releases it."""
import fcntl
import os
import re
import statistics
import time
import traceback
from datetime import datetime
from pathlib import Path

from run_queue import await_gpu, train
from study import ROOT, read, write


ORIGINAL = ROOT.parent / "heimdallm-mc80-20261208"
GPU = 1


def result_dir(row):
    return ROOT / row["task"] / "runs" / "albert" / f"{row['arm']}_r{row['rep']}" / f"seed_{row['seed']}"


def status(stage, **fields):
    data = {"stage": stage, "pid": os.getpid(), "time": time.time(), "gpu": GPU, **fields}
    write(ROOT / "status.json", data)
    print(datetime.now().isoformat(timespec="seconds"), stage, fields, flush=True)


def audit(path, design):
    import torch

    result = read(path / "complete.json")
    task, rounds = result["task"], result["rounds"]
    attempt = path / result["attempt"]
    met = read(attempt / "metrics.json")
    assert met["status"] == "complete" and all(met["checks"].values())
    assert len(met["evaluations"]) == rounds + 1 and met["evaluations"][-1]["acc"] == result["accuracy"]
    assert result["guidance_sha256"] == design["resolved_inputs"][task][result["arm"]]["data_sha256"]
    assert result["gpu"] == GPU and result["clients_per_round"] == 32
    assert result["updates"] == rounds * (design["tasks"][task]["records_per_client"] // 8)
    assert result["queries"] == 2 * result["updates"] * result["clients_per_round"]
    checkpoints = attempt / "model_output" / "diagnostic_checkpoints"
    first = torch.load(checkpoints / "round_00.pt", map_location="cpu")
    last = torch.load(checkpoints / f"round_{rounds:02d}.pt", map_location="cpu")
    expected = design["runtime"]["tasks"][task]["trainable_parameters"]
    assert first["metadata"]["trainable_count"] == last["metadata"]["trainable_count"] == expected
    assert first["metadata"]["base_model"] == last["metadata"]["base_model"] == design["model_directory"]
    lhs, rhs = first["trainable_state"], last["trainable_state"]
    assert lhs.keys() == rhs.keys() and all(torch.isfinite(t).all() for t in rhs.values())
    changed = [name for name in lhs if not torch.equal(lhs[name], rhs[name])]
    assert any("adapter" in k for k in changed) and any("classifier" in k for k in changed)
    return {**result, "initial_model_sha256": first["metadata"]["trainable_sha256"],
            "final_model_sha256": last["metadata"]["trainable_sha256"],
            "updated_adapter_tensors": sum("adapter" in k for k in changed),
            "updated_classifier_tensors": sum("classifier" in k for k in changed)}


def probe_timing(path, record):
    with (path / record["attempt"] / "train.log").open(errors="replace") as log:
        starts, last_eval = [], None
        for line in log:
            if "HEIMDALLM_LOGICAL_CLIENTS round=" in line:
                starts.append(log_time(line))
            elif "eval_model(): {" in line and "'acc'" in line:
                last_eval = log_time(line)
    assert len(starts) == 2 and last_eval is not None and last_eval > starts[-1]
    per_round = (last_eval - starts[0]) / 2
    overhead = max(0, record["wall_seconds"] - per_round * 2)
    return {"round_seconds": per_round, "startup_and_exit_seconds": overhead,
            "estimated_50_round_seconds": overhead + 50 * per_round,
            "sampled_peak_mib": record["sampled_gpu_peak_mib"],
            "initial_model_sha256": record["initial_model_sha256"]}


def log_time(line):
    stamp = re.search(r"\d{4}-\d\d-\d\d,\d\d:\d\d:\d\d\.\d+", line).group()
    return datetime.strptime(stamp, "%Y-%m-%d,%H:%M:%S.%f").timestamp()


def wait_for_original():
    previous = None
    while True:
        record = read(ORIGINAL / "status.json")
        if record.get("stage") == "complete" and record.get("finished") == record.get("total") == 28:
            return
        key = (record.get("stage"), record.get("finished"), record.get("pid"))
        if key != previous:
            status("waiting_for_original", parent_stage=key[0], parent_finished=key[1], parent_pid=key[2])
            previous = key
        time.sleep(20)


def wait_and_train(row, design, path, preflight, finished, eta=None):
    if not (path / "complete.json").exists():
        status("waiting_for_gpu", row=row, preflight=preflight, finished=finished, total=8)
        await_gpu()
        status("preflight" if preflight else "training", row=row, finished=finished, total=8,
               estimated_all_end=eta)
        train(row, design, preflight=preflight, gpu=GPU, probe_dir=path if preflight else None)
    result = audit(path, design)
    assert all(result[k] == v for k, v in row.items())
    assert result["rounds"] == (2 if preflight else 50)
    return result


def experiment():
    design = read(ROOT / "design.json")
    rows = design["training"]
    assert len(rows) == 8 and len({(r["task"], r["arm"]) for r in rows}) == 8
    wait_for_original()
    timing = {}
    for row in rows:
        if row["arm"] == "REAL":
            path = ROOT / "preflight" / row["task"]
            result = wait_and_train(row, design, path, True, 0)
            timing[row["task"]] = probe_timing(path, result)
            write(ROOT / "timing.json", timing)

    completed = []
    for i, row in enumerate(rows):
        predicted = {t: timing[t]["estimated_50_round_seconds"] for t in timing}
        for t in predicted:
            measured = [r["wall_seconds"] for r in completed if r["task"] == t]
            if measured:
                predicted[t] = statistics.median(measured)
        eta = time.time() + sum(predicted[r["task"]] for r in rows[i:])
        result = wait_and_train(row, design, result_dir(row), False, len(completed), eta)
        assert result["initial_model_sha256"] == timing[row["task"]]["initial_model_sha256"]
        completed.append(result)
        write(ROOT / "results.json", {"finished": len(completed), "planned": len(rows),
                                      "time": time.time(), "results": completed})
    status("complete", finished=len(completed), total=len(rows))


if __name__ == "__main__":
    os.umask(0o077)
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            experiment()
        except Exception as exc:
            last = read(ROOT / "status.json") if (ROOT / "status.json").exists() else {}
            status("failed", error=repr(exc), last_stage=last.get("stage"), row=last.get("row"))
            traceback.print_exc()
            raise
