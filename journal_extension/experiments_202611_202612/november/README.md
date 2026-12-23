# November HeimdaLLM+ experiment sources

These are the AG News journal-extension experiments following the two-client matched-reference study. The source snapshots cover the following comparisons.

| Run directory (prefix `heimdallm-invink-`) | Experiment and entry points |
| --- | --- |
| `p2-replication-20261105` | Independent ε=4 and ε=8 guidance generations and support-matched public controls. `code/generate.py`, `pack.py` and `run_fl.py` implement generation, packing and 50-round training. |
| `repeat3-20261106` | Repeated guidance generation with separate federated training seeds. `code/report.py` pairs training seeds before computing variation across generation replicates. The two MPI reference command templates and downstream source hashes are in `references/`. |
| `bpgd-validation-20261123` | `replay.py` evaluates cloud BP and rank-one guidance on common saved model states. `inputs.json` identifies the checkpoints and guidance artifacts. |
| `length48-20261123` | `bootstrap.py` constructs the 48- and 96-token public and private-generation runners with matched privacy budgets from the repeat3 parent. |
| `mc8-20261123` | `code/prepare.py` builds the eight-client cohort. The generation, packing, training and MPI argument code are alongside it. |
| `nonprivate-c4-20261124` | `bootstrap.py` constructs the unclipped nonprivate C4 support controls for three independent generations. |
| `publicreal-20261124` | `prepare.py` selects balanced, disjoint public AG News samples for three real-text guidance buffers and constructs the matched training pipeline. |

The P2 and repeat3 base sources were verified against their A40 copies. Rebuilding the length, nonprivate C4 and public-real runners from those sources reproduced all 24 deployed Python files before the public-real queue moved to GPU 3. The BP/GD replay corresponds to the deployed `replay_cpu.py`, which also supports CUDA. The eight-client entry documents a frozen study plan and its locally archived implementation.

## Restore the experiment layout

Download the AG News examples and the original 1,000-client partition using the [dataset instructions](../../../README.md#ag-news). Pass the same resource directory to the command below.

Render the sources into a new directory to bind the command templates and Python source to your paths. This operation only writes the source workspace and works on a CPU machine. Use an absolute path without spaces or shell metacharacters for the workspace and resource paths.

```sh
python3 materialize.py /scratch/heimdallm-studies --resources "$HEIMDALLM_RESOURCES"
```

Use `--generator-python` to override the default `resources/envs/vllm/bin/python`. The audited training commands expect a Python interpreter under `resources/envs/kdd/bin/python`, model files under `resources/models`, and AG News HDF5 data and partitions under `resources/data/fednlp_data`. For GPU execution, pass the local `nvidia-smi` UUID for the corresponding physical index via `--gpu0-uuid`, `--gpu1-uuid` or `--gpu3-uuid`. The original CUDA checks expect those physical indices. Default placeholders support CPU inspection and prevent accidental GPU launches. Use the rendered repeat3 references when running the December study. The MC8 reference commands are derived from the two-client MPI templates with the mapping key set to `mapping_mc8`, matching the YAML written by its training runner.

## Replay dependencies

The two-client, eight-client and later experiments share the sibling `heimdallm-invink-pilot-20261103` runtime tree. Its checkout is pinned by `references/DOWNSTREAM_SOURCE_GATE.json`; it also requires the files in the previously released `journal_extension/invisibleink_20261105/downstream_overlay`. The training code uses Linux, PyTorch, Open MPI, transformers, NumPy and h5py. Consult the parent experiment for environment versions. Source-only CPU checks in P2 and repeat3 include `code/test_process_guard.py` and `code/test_runtime_policy.py`. For `test_mechanism.py`, put the pinned upstream source ZIP in `code/upstream.zip` with member `invisibleink-main/src/invink/utils.py`.

Historical queue execution also verifies earlier cohort partitions, generated buffers, model files, release ledgers, reused endpoint evidence, model checkpoints, GPU mapping and run preflight records. Those inputs and machine-specific records must come from a matching authorized run. The length, nonprivate C4 and public-real snapshots are *builders* whose checks require the original completed repeat3 parent and matching source hashes; a newly rendered source workspace alone cannot satisfy that provenance check. The November 24 transfer of an existing public-real queue between physical devices was an operational step. The source here preserves the public-real selection, training and reporting procedure. The archive contains source and selected protocol metadata. Nothing in `materialize.py` starts training or regenerates a release.

The adapted mechanism uses the InvisibleInk implementation at commit `2141ee265094612e85202b9e2745962b548b11b5`. See the bundled `UPSTREAM_LICENSE` and the repository's [InvisibleInk third-party notice](../../invisibleink_20261105/THIRD_PARTY_NOTICES.md).
