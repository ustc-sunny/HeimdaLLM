# MC80 experiments, December 2026

These five directories contain the experiment programs for the 80-client study. The parent run trains for 50 rounds with 32 participants per round, 160 guidance examples per buffer, and a 512-example development split. The original parent used the legacy attention path. The supplement contains the correction that passes padding masks through client queries, cloud BP, and evaluation.

| Directory (prefix `heimdallm-mc80-`) | Experiment | Entry point in `code/` |
|---|---|---|
| `20261208` | 28 AG News / SST-2 comparisons with DistilBERT and BERT | `prepare.py`, `run_queue.py` |
| `albert-20261210` | Eight seed-57 ALBERT adapter runs reusing the parent's buffers | `prepare.py`, `run_albert.py` |
| `supplement-20261211` | Masked runs with and without cloud updates, and paired FL seeds | `supplement.py prepare`, then `supplement.py run` |
| `coverage-20261212` | 12 additional masked comparisons | `coverage.py prepare`, then `coverage.py run` |
| `epsilon-20261212` | Fixed-support AG News sweep at four release budgets | `sweep.py prepare`, then `sweep.py run` |

## Workspace layout

Follow the [dataset instructions](../../../README.md#data-preparation) to download AG News and SST-2 into `$HEIMDALLM_RESOURCES/data/fednlp_data/`.

Copy the five sibling directories to a writable research workspace. Run on Linux with the training environment from the HeimdaLLM+ branch (MPI, CUDA PyTorch, h5py, NumPy, adapter-enabled Transformers, psutil and GNU coreutils). Generation uses a separate CUDA PyTorch/Transformers environment with local Qwen2.5-3B-Instruct weights. Keep training outputs and private inputs in the runtime workspace.

- `HEIMDALLM_STUDIES` defaults to the parent of the five directories. The prep code needs the pilot cohort file at `heimdallm-invink-pilot-20261103/cohort/fixed_partition.h5` under this path.
- Set `HEIMDALLM_REPEAT3` to the repeat-3 study containing `code/mechanism.py`, `references/DOWNSTREAM_SOURCE_GATE.json` and the guided seed-57 and seed-58 command templates. See the November code in `../november`. Render those templates for the runtime workspace, including the training interpreter and MPI executable paths.
- Set `HEIMDALLM_REPO` to a **runtime checkout** with the six frozen downstream files in the source gate. The patches to those baseline files are staged as source under `journal_extension/invisibleink_20261105/downstream_overlay/` in this repository. The runtime also needs the repository's data-loader modules, FedML and journal-extension utilities.
- `HEIMDALLM_RESOURCES` defaults to `$HEIMDALLM_STUDIES/resources`. Under it, place `models/Qwen2.5-3B-Instruct`, `models/distilbert-base-uncased`, and `data/fednlp_data/{data_files,partition_files}`. Place the BERT weights at `heimdallm-mc80-20261208/models/bert-base-uncased`. Override the SST-2 FedNLP root with `HEIMDALLM_SST2_DATA` if its two HDF5 files live elsewhere.
- Set `HEIMDALLM_TRAIN_PYTHON` and `HEIMDALLM_GENERATE_PYTHON` to the absolute Python executable paths. For ALBERT also set `HEIMDALLM_ALBERT`, place `adapter_transformers-3.2.1-py3-none-any.whl` in its study's `packages/`, verify the wheel digest in `code/prepare.py`, and install it into that study's `vendor/` before preparation.
- The parent and ALBERT queues address physical GPU 1. Set `HEIMDALLM_GPU1_UUID` to its UUID from `nvidia-smi -L`. A parent queue can optionally use idle GPU 2 with `HEIMDALLM_GPU2_UUID`. For the three later controllers, set `HEIMDALLM_MC80_GPUS` to the comma-separated physical indices allocated to the run. Their scheduling policy can co-locate workers on the listed devices. Checkpoints, generation outputs and runtime configuration live beside each study's `code/`.

## Starting the parent study

To fetch the BERT weights used on the A40, run `python3 code/fetch_bert.py` from `heimdallm-mc80-20261208/`. The script checks each file against `bert_hub_manifest.json` before placing it in `models/bert-base-uncased/`. The manifest pins the five model and tokenizer files to Hugging Face revision `86b5e0934494bd15c9632b12f734a8a67f723594`.

The compact controller expects a completed two-round DistilBERT preflight. If restoring a workspace with that preflight, run `"$HEIMDALLM_TRAIN_PYTHON" code/run_queue.py` from the parent study directory. On a fresh workspace with the prerequisites above, initialize the same preflight first:

```bash
cd heimdallm-mc80-20261208
umask 077
"$HEIMDALLM_TRAIN_PYTHON" code/prepare.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 "$HEIMDALLM_GENERATE_PYTHON" code/generate.py agnews PUBLIC4 1
PYTHONPATH=code "$HEIMDALLM_TRAIN_PYTHON" - <<'PY'
from run_queue import await_gpu, train
from study import ROOT, folder, json, pack, read, sha
loc = folder("agnews", "PUBLIC4", 1)
assert sha(loc/"synthetic.jsonl") == read(loc/"generated.json")["sha256"]
if not (loc/"packed.json").exists():
    pack("agnews", loc, [json.loads(row) for row in (loc/"synthetic.jsonl").read_text().splitlines()])
row = dict(task="agnews", arm="PUBLIC4", rep=1, seed=57, model="distilbert")
await_gpu()
train(row, read(ROOT/"design.json"), preflight=True)
PY
"$HEIMDALLM_TRAIN_PYTHON" code/run_queue.py
```

## Replay of the masked follow-ups

The supplement, coverage and epsilon code check the byte digest of the **original** parent `design.json` (`31cc23d8…702276`). Exact replay requires an authorized copy of that manifest and the matching partitions, frozen buffers and receipts. Coverage also checks the prior per-model GPU preflights and initialization checkpoint receipts. The epsilon experiment additionally checks the original generator, masked runner, and two seed-58 anchors. The published source preserves those checks. A fresh parent run may produce a different design digest and samples a new release for each DP arm. The release ledger charges new DP attempts, including incomplete starts.

The `attention_mask.patch` and `experiment_runner.patch` apply to the frozen downstream baseline and the included parent runner respectively. The coverage stage builds on that overlay; the epsilon stage builds on coverage. The supplementary `matched_controls.json` marker selects the three subsequent matched controls when restoring that stage. A fresh supplement without that marker selects the original four jobs. To include those three controls in a fresh replay, create `matched_controls.json` containing `{}` in the supplement study directory before starting its queue.

The public archive keeps the source code, two patches and configuration interface. Input records, model weights, private partitions, generated/released buffers, run logs and checkpoints must be supplied or generated by the operator.
