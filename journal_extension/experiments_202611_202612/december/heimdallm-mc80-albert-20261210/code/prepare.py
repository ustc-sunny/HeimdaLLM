"""Freeze the ALBERT follow-up against the existing 80-client experiment."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
ORIGINAL = ROOT.parent / "heimdallm-mc80-20261208"
WEIGHTS = Path(os.environ.get("HEIMDALLM_ALBERT", ROOT / "models/albert-base-v2")).resolve()
WHEEL = "adapter_transformers-3.2.1-py3-none-any.whl"
WHEEL_SHA256 = "d1e39365d7a7d8382cdcfb43068cdc4c5dbdd51fc5e82f7f02b6b283c57caab4"
TASKS = ("agnews", "sst_2")
ARMS = ("REAL", "DP4", "PUBLIC4", "NONPRIVATE4")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def freeze(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"A different file already exists at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unrecognized parent source near {before!r}")
    return text.replace(before, after)


def link_input(source, target):
    if target.is_symlink() and target.resolve(strict=True) == source.resolve(strict=True):
        return
    target.symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())


def verify_runtime():
    import torch
    import transformers
    from importlib.metadata import version
    from experiments.distributed.transformer_exps.initializer import create_model

    assert Path(transformers.__file__).resolve().is_relative_to(ROOT / "vendor")
    assert version("adapter-transformers") == "3.2.1"
    report = {"adapter_transformers": version("adapter-transformers"),
              "transformers": transformers.__version__, "torch": str(torch.__version__),
              "tasks": {}}
    transformers.logging.set_verbosity_error()
    for task, labels in zip(TASKS, (4, 2)):
        args = SimpleNamespace(model_type="albert", model_name=str(WEIGHTS),
                               config={"num_labels": labels}, num_labels=labels,
                               do_lower_case=True, peft_method="adapter")
        torch.manual_seed(57)
        with contextlib.redirect_stdout(io.StringIO()):
            _, model, tokenizer = create_model(args)
        model.eval()
        x = tokenizer(["A market report on trade.", "A thoughtful film review."],
                      padding=True, return_tensors="pt")
        trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
        assert all("adapter" in k or "classifier" in k for k in trainable)
        before = {k: v.detach().clone() for k, v in trainable.items()}
        optimizer = torch.optim.SGD(trainable.values(), lr=0.01)
        result = model(**x, labels=torch.tensor([0, labels - 1]))
        assert result.logits.shape == (2, labels) and torch.isfinite(result.loss)
        result.loss.backward()
        optimizer.step()
        changed = [k for k, v in trainable.items() if not torch.equal(before[k], v)]
        counts = {key: sum(key in k for k in changed) for key in ("adapter", "classifier")}
        assert all(counts.values())
        report["tasks"][task] = {"labels": labels, "updated_tensors": counts,
                                 "trainable_parameters": sum(v.numel() for v in trainable.values())}
    freeze(ROOT / "runtime.json", json_bytes(report))


def prepare():
    assert digest(ROOT / "packages" / WHEEL) == WHEEL_SHA256
    parent_code = ORIGINAL / "code"
    shared = (parent_code / "study.py").read_text()
    model_line, = [line for line in shared.splitlines() if line.startswith("MODELS = ")]
    shared = replace_once(shared, model_line, f"MODELS = {{'albert': Path({str(WEIGHTS)!r})}}")
    shared = replace_once(shared, "module_dirs=[ROOT/'code/diagnostics',",
                          "module_dirs=[ROOT/'vendor', ROOT/'code/diagnostics',")
    freeze(CODE / "study.py", shared.encode())
    freeze(CODE / "run_queue.py", (parent_code / "run_queue.py").read_bytes())
    diag = Path("diagnostics/journal_extension/stage3_20261022/checkpoint_capture.py")
    capture = replace_once((parent_code / diag).read_text(), "(0,10,25,50)", "(0,2,10,25,50)")
    freeze(CODE / diag, capture.encode())

    from study import KDD, REPO, data_paths, environment

    parent = json.loads((ORIGINAL / "design.json").read_text())
    assert parent["logical_clients"] == 80 and parent["clients_per_round"] == 32
    assert parent["rounds"] == len(parent["schedules"]["32"]) == 50
    for name, expected in parent["downstream_sha256"].items():
        assert digest(REPO / name) == expected, name
    inputs = {}
    for task in TASKS:
        target = ROOT / task
        target.mkdir(exist_ok=True)
        for name in ("partition.h5", "guidance"):
            link_input(ORIGINAL / task / name, target / name)
        assert digest(target / "partition.h5") == parent["tasks"][task]["partition_sha256"]
        assert digest(data_paths(task)[0]) == parent["tasks"][task]["source_h5_sha256"]
        inputs[task] = {}
        for arm in ARMS:
            cloud = target / "guidance" / f"{arm}_r1"
            packed = json.loads((cloud / "packed.json").read_text())
            assert packed["records"] == 160
            assert digest(cloud / "cloud_data.h5") == packed["data_sha256"]
            assert digest(cloud / "cloud_partition.h5") == packed["partition_sha256"]
            inputs[task][arm] = packed
    env = environment(57, 1)
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    env.pop("DISPLAY", None)
    subprocess.run([KDD, "-B", __file__, "--cpu"], check=True, env=env, cwd=ROOT)

    rows = [dict(task=task, arm=arm, model="albert", rep=1, seed=57)
            for arm in ARMS for task in TASKS]
    design = dict(parent)
    design.update(training=rows, parent_design_sha256=digest(ORIGINAL / "design.json"),
                  model_weights={p: digest(WEIGHTS / p) for p in
                                 ("config.json", "pytorch_model.bin", "spiece.model")},
                  model_directory=str(WEIGHTS), wheel_sha256=WHEEL_SHA256,
                  resolved_inputs=inputs, runtime=json.loads((ROOT / "runtime.json").read_text()),
                  source_hashes={str(p.relative_to(CODE)): digest(p)
                                 for p in [CODE / "study.py", CODE / "run_queue.py", CODE / diag,
                                           CODE / "prepare.py", CODE / "run_albert.py"]},
                  scope="Eight predeclared 50-round endpoints. Two 2-round probes excluded. "
                        "Reuse seed-57, replicate-1 guidance from the parent; zero new releases.")
    freeze(ROOT / "design.json", json_bytes(design))
    print("Prepared eight endpoints and verified both classification heads.", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    if parser.parse_args().cpu:
        verify_runtime()
    else:
        prepare()
