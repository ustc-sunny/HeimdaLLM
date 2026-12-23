"""Replay actual cloud BP and rank-1 GGD on frozen, common model states."""
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
PILOT = Path("@RUNS@/heimdallm-invink-pilot-20261103")
REPEAT = PILOT.with_name("heimdallm-invink-repeat3-20261106")
REPO = PILOT / "HeimdaLLM"
BASE_MODEL = Path("@ASSETS@/models/distilbert-base-uncased")
REFERENCE = "REAL_MATCHED"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit(manifest, guard):
    sha = guard.digest
    gate = manifest["production_gate"]
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip() == gate["base_commit"]
    for filename, expected in gate["sha256"].items():
        assert sha(REPO / filename) == expected, filename
    for filename, expected in manifest["base_model_files"].items():
        assert sha(BASE_MODEL / filename) == expected, filename
    helper = REPO / "journal_extension/stage3_20261022/diagnose_checkpoints.py"
    assert sha(helper) == manifest["replay_helper_sha256"], helper
    pinned = [manifest["command"], *manifest["states"]]
    for artifact in manifest["arms"].values():
        pinned.extend((artifact["data"], artifact["partition"]))
    for item in pinned:
        assert sha(item["path"]) == item["sha256"], item["path"]
    return helper


def initialize(replay, manifest, output):
    command = shlex.split(Path(manifest["command"]["path"]).read_text())
    args = replay.add_federated_args(argparse.ArgumentParser()).parse_args(
        command[command.index("fedavg_main_tc") + 1:])
    assert args.pool_size == 1 and args.epochs == 1
    replay.set_seed(57)
    model_args = replay.ClassificationArgs()
    model_args.model_name = args.model_name
    model_args.model_type = args.model_type
    model_args.load(model_args.model_name)
    label_vocab = replay.BaseDataManager.load_attributes(args.data_file_path)["label_vocab"]
    model_args.num_labels = len(label_vocab)
    keys = (
        "fl_algorithm", "freeze_layers", "epochs", "learning_rate", "gradient_accumulation_steps",
        "do_lower_case", "manual_seed", "max_seq_length", "train_batch_size", "eval_batch_size",
        "evaluate_during_training_steps", "fp16", "data_file_path", "partition_file_path",
        "partition_method", "dataset", "is_debug_mode", "fedprox_mu", "use_adapter",
        "comm_round", "peft_method", "var_control", "perturbation_sampling", "alpha",
    )
    model_args.update_from_dict({key: getattr(args, key) for key in keys})
    model_args.update_from_dict({
        "output_dir": str(output / "cache"),
        "cache_dir": str(output / "cache"),
        "reprocess_input_data": False,
        "overwrite_output_dir": True,
        "evaluate_during_training": False,
    })
    model_args.config["num_labels"] = model_args.num_labels
    _, model, tokenizer = replay.create_model(model_args, formulation="classification")
    trainer = replay.ForwardTextClassificationTrainer(model_args, replay.torch.device("cpu"), model, None, None)
    return args, model_args, trainer.model, tokenizer, label_vocab


def restore(torch, replay, model, state):
    saved = torch.load(state["path"], map_location="cpu", weights_only=True)
    meta = saved["metadata"]
    assert meta["seed"] == state["seed"] and meta["completed_round"] == state["round"]
    params = {key: value for key, value in model.named_parameters() if value.requires_grad}
    buffers = dict(model.named_buffers())
    assert set(params) == set(saved["trainable_state"])
    assert set(buffers) == set(saved["buffers"])
    with torch.no_grad():
        for target, source in [(params, saved["trainable_state"]), (buffers, saved["buffers"])]:
            for name, tensor in target.items():
                assert tensor.shape == source[name].shape
                tensor.copy_(source[name])
    assert replay.model_hash(model) == (meta["trainable_sha256"], 450340)
    return meta["trainable_sha256"]


def measure(replay, setup, artifact_id, artifact, state, checkpoint_hash, output, device):
    torch = replay.torch
    args, base_args, initial, tokenizer, label_vocab = setup
    args = copy.deepcopy(args)
    model_args = copy.deepcopy(base_args)
    args.manual_seed = state["seed"]
    replay.set_seed(state["seed"])
    args.data_file_path = artifact["data"]["path"]
    args.partition_file_path = artifact["partition"]["path"]
    args.partition_method = "synthetic_cloud"
    args.cloud_client_ids = "0"
    args.cloud_client_count = None
    cache = str(output / "cache" / artifact_id)
    args.output_dir = cache
    model_args.update_from_dict({
        "data_file_path": args.data_file_path, "partition_file_path": args.partition_file_path,
        "partition_method": args.partition_method, "manual_seed": args.manual_seed,
        "output_dir": cache, "cache_dir": cache,
    })
    preprocessor = replay.TLMPreprocessor(args=model_args, label_vocab=label_vocab, tokenizer=tokenizer)
    manager = replay.TextClassificationDataManager(args, model_args, preprocessor, 0, args.client_num_per_round)
    count, loader, *_ = manager.load_cloud_server_client_data(process_id=0)
    assert count == len(loader.dataset) == 64
    trainer = replay.ForwardTextClassificationTrainer(model_args, device, copy.deepcopy(initial), None, None)
    assert replay.model_hash(trainer.model)[0] == checkpoint_hash
    trainer.train_dl = loader
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train_model_bp(device=device)
    cloud = replay.FedSGDCloud(None, 0, device, args, None)
    cloud.direction_counter = state["round"]
    cloud.model_pool = [[tensor.detach() for tensor in trainer.grad_bp]]
    direction = cloud.create_perturbation()
    if device.type == "cuda":
        torch.cuda.synchronize()
    parameters = list(trainer.model.parameters())
    assert len(parameters) == len(trainer.grad_bp) == len(direction)
    def flatten(tensors):
        vector = torch.cat([tensor.detach().cpu().flatten() for p, tensor in zip(parameters, tensors)
                            if p.requires_grad]).double()
        assert vector.numel() == 450340 and torch.isfinite(vector).all()
        return vector
    return flatten(trainer.grad_bp), flatten(direction), {
        "records": count, "replay_seconds": time.perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
    }


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--only", help="Run one named checkpoint on all arms")
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    options = cli.parse_args()
    manifest = json.loads((HERE / "inputs.json").read_text())
    guard = load_module("resource_guard", REPEAT / "code/common.py")
    use_cuda = options.device == "cuda"
    os.environ["CUDA_VISIBLE_DEVICES"] = guard.GPU if use_cuda else ""
    gpu = guard.guard() if use_cuda else None
    helper = audit(manifest, guard)
    sys.path.insert(0, str(REPO))
    replay = load_module("production_replay", helper)
    torch = replay.torch
    torch.set_num_threads(1 if use_cuda else 2)
    torch.set_num_interop_threads(1)
    if use_cuda:
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA A40"
    device = torch.device("cuda:0" if use_cuda else "cpu")
    states = [state for state in manifest["states"] if not options.only or options.only == state["id"]]
    assert states, options.only
    options.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    setup = initialize(replay, manifest, options.out)
    for state in states:
        checkpoint_hash = restore(torch, replay, setup[2], state)
        measurements = {}
        reference_gradient, reference_direction, _ = measure(
            replay, setup, REFERENCE, manifest["arms"][REFERENCE], state, checkpoint_hash, options.out, device)
        ref_norm = reference_gradient.norm().item()
        assert ref_norm > 0
        for arm, artifact in manifest["arms"].items():
            if arm == REFERENCE:
                gradient, direction, cost = reference_gradient, reference_direction, {"records": 64}
            else:
                gradient, direction, cost = measure(replay, setup, arm, artifact, state, checkpoint_hash, options.out, device)
            norm, unit = gradient.norm().item(), direction.norm().item()
            cosine = float(gradient @ reference_gradient) / (norm * ref_norm)
            direction_cosine = float(direction @ reference_gradient) / (unit * ref_norm)
            energy = direction_cosine ** 2
            assert math.isclose(unit, 1, rel_tol=1e-5, abs_tol=1e-6)
            assert math.isclose(energy, cosine ** 2, abs_tol=1e-6)
            measurements[arm] = {
                **cost, "condition": artifact["condition"], "bp_cosine": cosine,
                "relative_l2_error": (gradient - reference_gradient).norm().item() / ref_norm,
                "rank1_energy": energy, "ggd_norm": unit, "gradient_norm": norm,
            }
            print(state["id"], arm, f"BP cosine {cosine:.5f}", flush=True)
        guard.write(options.out / f"{state['id']}.json", {
            "state": state, "trainable_checkpoint_sha256": checkpoint_hash,
            "reference": REFERENCE, "measurements": measurements, "gpu_preflight": gpu,
            "device": options.device,
        })
    guard.write(options.out / "DONE.json", {"states": len(states), "arms": len(manifest["arms"]),
                                           "input_sha256": guard.digest(HERE / "inputs.json")})


if __name__ == "__main__":
    main()
