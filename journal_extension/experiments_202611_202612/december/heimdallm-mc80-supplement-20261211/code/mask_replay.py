"""Audit padding-mask sensitivity using the frozen study inputs and round-50 states."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import shlex
import sys
import time
from pathlib import Path

import h5py
import torch

from study import ROOT, REPO, MODELS, data_paths, environment

sys.path[:0] = environment(57)["PYTHONPATH"].split(":")
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor
from experiments.distributed.transformer_exps.initializer import add_federated_args, create_model, set_seed
from forward_training.tc_transformer_trainer_distribute import ForwardTextClassificationTrainer
from model.transformer.model_args import ClassificationArgs
from transformers import logging as hf_logging

hf_logging.set_verbosity_error()
torch.set_num_threads(min(6, len(os.sched_getaffinity(0))))
torch.set_num_interop_threads(1)
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()

def read(path):
    return json.loads(path.read_text())

def run_path(task, model, arm):
    root = ROOT / task / "runs" / model / (arm + "_r1") / "seed_57"
    done = read(root / "complete.json")
    assert done["rounds"] == 50 and done["clients_per_round"] == 32
    return root / done["attempt"]

def init(task, model_type):
    first = run_path(task, model_type, "REAL")
    tokens = shlex.split((first / "command.txt").read_text())
    argv = tokens[tokens.index("fedavg_main_tc") + 1:]
    flags = add_federated_args(argparse.ArgumentParser()).parse_args(argv)
    assert flags.model_type == model_type and flags.manual_seed == 57
    assert Path(flags.model_name).resolve() == MODELS[model_type].resolve()
    assert Path(flags.data_file_path).resolve() == data_paths(task)[0].resolve()
    set_seed(flags.manual_seed)
    with h5py.File(flags.partition_file_path, "r") as f:
        clients = f["mc80/partition_data"]
        ids = [int(i) for cl in sorted(clients, key=int) for i in clients[cl]["test"][()]]
    assert len(ids) == len(set(ids)) == 512
    with h5py.File(flags.data_file_path, "r") as f:
        vocab = json.loads(f["attributes"][()])["label_vocab"]
        labels = [f["Y"][str(i)][()].decode() for i in ids]
        texts = [f["X"][str(i)][()].decode() for i in ids]
    args = ClassificationArgs()
    args.model_name, args.model_type = flags.model_name, flags.model_type
    args.load(args.model_name)
    args.update_from_dict({k:getattr(flags, k) for k in (
        "model_type","model_name","dataset","max_seq_length","manual_seed","do_lower_case",
        "peft_method","freeze_layers","eval_batch_size","partition_method","perturbation_sampling","var_control")})
    args.num_labels = len(vocab)
    args.config["num_labels"] = len(vocab)
    args.no_cache, args.silent, args.use_multiprocessing = True, True, False
    with contextlib.redirect_stdout(io.StringIO()):
        _, model, tokenizer = create_model(args)
        model = ForwardTextClassificationTrainer(args, torch.device("cpu"), model, None, None).model
        pp = TLMPreprocessor(args=args, label_vocab=vocab, tokenizer=tokenizer)
        _, _, dataset = pp.transform(texts, labels, ids, evaluate=True)
    _, input_ids, mask, _, target = dataset.tensors
    assert input_ids.shape == mask.shape == (512, flags.max_seq_length)
    assert torch.equal(mask.bool(), input_ids.ne(tokenizer.pad_token_id))
    assert torch.bincount(target).tolist() == [512 // len(vocab)] * len(vocab)
    partition_hash = hashlib.sha256(Path(flags.partition_file_path).read_bytes()).hexdigest()
    assert read(ROOT/"design.json")["tasks"][task]["partition_sha256"] == partition_hash
    return model.eval(), input_ids, mask, target, flags.eval_batch_size, len(vocab), partition_hash

def restore(model, ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    meta = state["metadata"]
    assert meta["completed_round"] == 50 and meta["seed"] == 57
    trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for dest, src in [(trainable, state["trainable_state"]), (buffers, state["buffers"])]:
            assert dest.keys() == src.keys()
            for name, t in dest.items():
                assert t.shape == src[name].shape and t.dtype == src[name].dtype
                t.copy_(src[name])
    h = hashlib.sha256()
    for name, t in sorted(trainable.items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    assert h.hexdigest() == meta["trainable_sha256"]
    return meta["trainable_sha256"]

def decode(model, x, mask, y, batch, n, use_mask):
    preds = []
    with torch.inference_mode():
        for start in range(0, len(y), batch):
            sl = slice(start, start + batch)
            kw = {"attention_mask":mask[sl]} if use_mask else {}
            logits = model(x[sl], **kw)[0]
            assert torch.isfinite(logits).all()
            preds.append(logits.argmax(1))
    pred = torch.cat(preds)
    cm = torch.bincount(y * n + pred, minlength=n*n).reshape(n,n)
    return pred, {"correct":int(cm.diagonal().sum()), "n":len(y),
                  "accuracy":float(pred.eq(y).double().mean()), "confusion_matrix":cm.tolist(),
                  "predicted_counts":cm.sum(0).tolist()}

def compare(task, model_type, arms):
    model, x, mask, y, batch, n, part_hash = init(task, model_type)
    print("INPUT", task, model_type, "512 held-out examples", flush=True)
    for arm in arms:
        t0 = time.monotonic()
        attempt = run_path(task, model_type, arm)
        ckpt = attempt/"model_output"/"diagnostic_checkpoints"/"round_50.pt"
        sha = restore(model, ckpt)
        ref = read(attempt/"metrics.json")["evaluations"][-1]
        orig_pred, orig = decode(model, x, mask, y, batch, n, False)
        assert orig["accuracy"] == float(ref["acc"]), (task, model_type, arm, orig["accuracy"], ref["acc"])
        cm = orig["confusion_matrix"]
        if "confusion_matrix" in ref:
            assert cm == ref["confusion_matrix"], (cm, ref["confusion_matrix"])
        elif n == 2 and all(k in ref for k in ("tn","fp","fn","tp")):
            assert cm == [[ref["tn"],ref["fp"]],[ref["fn"],ref["tp"]]]
        tp = torch.tensor(cm, dtype=torch.float64).diag()
        den = torch.tensor(cm).sum(0) + torch.tensor(cm).sum(1)
        macro_f1 = float((2 * tp / den.clamp_min(1)).mean())
        assert abs(macro_f1-float(ref["macro_f1"])) < 1e-8
        masked_pred, masked = decode(model, x, mask, y, batch, n, True)
        result = dict(task=task,model=model_type,arm=arm,seed=57,buffer=1,round=50,
                      partition_sha256=part_hash,trainable_sha256=sha,checkpoint=str(ckpt),
                      sequence_length=x.size(1),padding_fraction=float(mask.eq(0).double().mean()),
                      historical_accuracy=float(ref["acc"]),original=orig,masked=masked,
                      changed_predictions=int(orig_pred.ne(masked_pred).sum()),elapsed_s=round(time.monotonic()-t0,1))
        print("RESULT "+json.dumps(result, sort_keys=True), flush=True)

# Check the degenerate model on real guidance and both fixed-budget counterparts.
# Also re-evaluate the AG News primary comparison on the preselected first buffer.
parser = argparse.ArgumentParser()
parser.add_argument("--only", choices=("bert", "distilbert"))
options = parser.parse_args()
if options.only != "distilbert":
    compare("sst_2", "bert", ("REAL","PUBLIC4","DP4"))
if options.only != "bert":
    compare("agnews", "distilbert", ("PUBLIC4","DP4"))
print("AUDIT_COMPLETE", flush=True)

