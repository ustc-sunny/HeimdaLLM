# HeimdaLLM+ journal extension

This directory contains the journal-extension experiments on top of the KDD
HeimdaLLM code. The Git branch is `HeimdaLLM+`, based on commit
`f5880a1ec78df30e28c3c3ef9ff310aa9b39d945`. The repository's `main` branch is
untouched.

The experiment drivers and reports are isolated in `journal_extension/`. This
branch also carries the small set of FedFwd/FedML integration changes required
by the v3 runner: pre-update evaluation, fixed logical-client schedules,
separate cloud datasets for the six control arms, query accounting, and more
robust MPI shutdown and error handling.

## Follow-up experiment code

- [November studies](experiments_202611_202612/november/README.md) cover P2, independent repetitions, guidance comparisons, and BP gradient diagnostics.
- [December 80-client studies](experiments_202611_202612/december/README.md) cover partial participation on AG News and SST-2, the attention-mask correction, and the fixed-support privacy-budget sweep.

Each directory documents the training entry points and inputs needed to replay the experiments. The December studies reuse the November command templates and the [frozen downstream sources](invisibleink_20261105/downstream_overlay/).

## Current validated result

`results/agnews_nondp_v3/` contains the compact, reviewable outputs for the
AG News Non-DP v3 experiment:

- `REPORT.md`: full experiment report;
- `GPT_ANALYSIS_REPORT.md`: self-contained report intended for external review;
- `METRICS.md` and `summary.json`: final and paired statistics;
- `curves.csv`: all 918 evaluation records from 18 runs;
- `v3_training_curves.pdf` and `.png`: accuracy, macro-F1, loss, and paired-difference curves.

The three-seed raw logs, generated H5 files, and validation manifests are kept
in the local offline backup rather than Git. Model checkpoints, private staging
records, credentials, and server-specific logs are never committed.

The validated v3 result is Non-DP. It does not establish a privacy guarantee.

The record-level DP v1 pipeline is now isolated in
`dp_client_synthetic.py`; its design is fixed in `AGNEWS_DP_V1_PLAN.md`.
`validate_dp_release.py` rejects incomplete accountant metadata and private
diagnostic fields before downstream training.  No DP utility result is claimed
until the locked epsilon grid finishes.

## Fresh Matpool A40 setup

The tested image was Ubuntu 20.04, Python 3.8, PyTorch 1.13.1, CUDA 11.6,
cuDNN 8, and NVCC. On a fresh instance, run:

```bash
git clone --branch 'HeimdaLLM+' --single-branch \
  https://github.com/ustc-sunny/HeimdaLLM.git \
  /root/heimdallm-work/HeimdaLLM

cd /root/heimdallm-work/HeimdaLLM
bash journal_extension/setup_matpool_a40.sh
```

The setup script creates two separate conda environments, downloads the public
FedNLP archive and the two pretrained models, and runs the v3 preflight check.
The two environments must remain separate because the KDD training stack uses
`adapter-transformers==3.1.0`, while the generator uses newer Transformers and
PEFT versions.

If Google Drive is unreachable, the script can restore the two AG News H5 files
from the persistent Matpool archive recorded in `HEIMDALLM_DATA_FALLBACK_ARCHIVE`.
If Hugging Face is unreachable, it downloads the same DistilBERT and DistilGPT2
repositories from ModelScope, then verifies that the required Transformers
files are complete.

The public FedNLP archive is downloaded from the FwdLLM link supplied for these
experiments. It contains AG News, Yelp, and Yahoo. It does not contain the
original SST-2 H5 partition.

## Reproduce AG News Non-DP v3

After setup:

```bash
cd /root/heimdallm-work/HeimdaLLM
mkdir -p /root/heimdallm-work/logs

bash journal_extension/run_matpool_agnews_nondp_v3.sh --preflight-only

nohup bash journal_extension/run_matpool_agnews_nondp_v3.sh \
  > /root/heimdallm-work/logs/agnews-nondp-v3.runner.log 2>&1 < /dev/null &
```

The launcher runs seeds 57, 58, and 59 with 50 FL rounds and six arms:
no guidance, client-LoRA synthetic, public synthetic, same-source real,
held-out real, and shuffled-label synthetic. It evaluates before training and
after every round. No DP mechanism is enabled.

For a new experiment, pass a new `--run-id`; the runner refuses to overwrite an
existing result directory. Use `--phase prepare` and `--phase train` when data
generation and downstream training need to be scheduled separately.

## Main files

- `run_matpool_agnews_nondp_v3.sh`: fixed v3 entry point.
- `run_sst2_nondp_feasibility.sh`: shared multi-arm runner.
- `non_dp_client_synthetic.py`: client-LoRA and pretrained-only generation.
- `validate_public_generator_control.py`: public-generator isolation audit.
- `validate_nondp_smoke.py`: per-arm and cross-arm accounting validation.
- `gradient_subspace_diagnostics.py`: initial-checkpoint gradient diagnostics.
- `summarize_agnews_nondp_v3.py`: three-seed trajectory summary.
- `plot_agnews_nondp_v3.py`: publication-style four-panel figure.
- `AGNEWS_NONDP_V3_PLAN.md`: analysis plan fixed before reading v3 outcomes.

See `MATPOOL_DEPLOYMENT.md` for additional deployment history and limitations.

## Run the AG News DP pipeline

Use a reduced new run ID for deployment validation first.  This example keeps
the two client adapters but reduces their private record count, generation
budget, epochs, and downstream rounds:

```bash
bash journal_extension/run_matpool_agnews_dp_v1.sh \
  --run-id matpool_agnews_dp_runtime_smoke \
  --seeds 57 --rounds 1 --eval-every 1 \
  --sample-limit-per-client 8 --generator-epochs 1 \
  --target-per-label 4
```

The fixed full condition defaults to epsilon 8.  Set
`HEIMDALLM_DP_EPSILON` and a matching `HEIMDALLM_DP_RUN_ID` for the other
locked values 1, 2, and 4.  Each run contains only the DP synthetic arm; it
does not copy same-source private real controls into the result directory.

## USTC GPU 1 continuation (2026-09-28)

The continuation starts from GitHub commit `ff4af05`. Rental DP outputs were
not uploaded before the instance was released, so new run IDs restart the
four-condition grid. The AG News source files on the USTC host have the same
SHA-256 values as the rental experiment.

`setup_ustc_a40.sh` creates isolated Python 3.9 environments with PyTorch
1.13.1+cu116. `run_ustc_agnews_dp_v1.sh` maps generation and all three MPI
ranks to physical GPU 1. `run_ustc_agnews_dp_grid.sh` runs epsilons 8/4/2/1
sequentially, archives each completed condition with SHA-256, and updates a
compact report and full evaluation CSV using `summarize_agnews_dp.py`.

The continuation corrects the earlier DP prototype's public-seed-derived
sampling/noise RNG. DP sampling and noise now use fresh private entropy, while
model initialization and generation retain the public run seed. Only synthetic
generator release privacy is accounted; downstream FL updates remain Non-DP.

On the local computer, `sync_ustc_agnews_results.py --publish --watch` uses an
already authenticated SSH ControlMaster connection to verify and copy completed
condition archives into `../local_backups/agnews_dp_v1_ustc_20260928/`. It pushes
only `REPORT.md`, `summary.json`, and `curves.csv` to the `HeimdaLLM+` branch.
The local computer must remain awake with the VPN connected. Interrupted syncs
retry, and a later invocation can collect archives that finished while offline.
No SSH password or private staging record is included in the published files.

## AG News DP noise bridge (2026-09-30)

`AGNEWS_DP_NOISE_BRIDGE_PLAN.md` fixes a six-run, three-seed comparison of
Poisson-sampled, per-example-clipped generator training with zero Gaussian
noise (explicitly **Non-DP**) and the identical code path with epsilon <=8,
delta=1e-5 Gaussian noise. Both use the same 50-round two-client downstream
protocol. On the USTC host, the seed-57 pilot command is:

```bash
python journal_extension/run_ustc_agnews_matched.py \
  --phase formal --arms zero_noise,dp_eps8 \
  --run-id ustc_agnews_noise_bridge_20260930 --pilot-only
```

After validation, repeat with `--resume` in place of `--pilot-only` to run
the remaining seeds. `run_ustc_agnews_noise_bridge_queue.sh` performs the
pilot checks and continuation automatically; `--follow-existing-pilot` attaches
to a pilot that is already running. The runner
archives each result with SHA-256; `sync_ustc_noise_bridge.py --watch --publish`
verifies the raw archives locally and pushes only summary/curves/report to the
`HeimdaLLM+` branch. Raw unnoised synthetic text is never published to GitHub.

## Stage-1 Qwen guidance continuation (2026-10-15)

The latest fixed-pool audit and partial 15-outcome matrix are in
`results/agnews_guidance_stage1_20261014_c1b238c/`. The public-only replayed
candidate pool and public random/NLI selections are in
`frozen_agnews_qwen_pool_20261013/`. The paper handoff inside the result
directory distinguishes conditional privacy theory, implementation review, and
completed downstream evidence. For a rented single A40, read
`NEW_A40_STAGE1_DEPLOYMENT.md` before using the host-specific USTC scripts.
The read-only `preflight_single_gpu_stage1.py` checks the frozen public inputs,
data and partition hashes, model files, separate Python environments, MPI and
GPU readiness on the new host.
