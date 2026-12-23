# HeimdaLLM: Efficient Cloud-assisted Federated Fine-tuning with Zeroth-Order Rectification for LLMs

The `HeimdaLLM+` branch includes the [November AG News experiments](journal_extension/experiments_202611_202612/november/README.md) and the [December 80-client AG News and SST-2 experiments](journal_extension/experiments_202611_202612/december/README.md). The experiment directories contain source code and replay configuration. Download the public datasets separately using the instructions below.

## Installation
<!-- http://doc.fedml.ai/#/installation -->
After `git clone`-ing this repository, please run the following command to install our dependencies.

```bash
conda create --name HeimdaLLM python=3.7.15
conda activate HeimdaLLM
pip3 install cpython
pip install -r requirements.txt
conda install mpi4py=3.0.3=py37hf046da1_1
conda install six==1.15.0

cd FedML; git submodule init; git submodule update; cd ../; 
```

## Code Structure of FwdLLM

- `FedML`: a soft repository link generated using `git submodule add https://github.com/FedML-AI/FedML`. We modified it and added the cloud-assisted fine-tuning functions of HeimdaLLM

- `data`: provide data downloading scripts and raw data loader to process original data and generate h5py files. Besides, `data/advanced_partition` offers some practical partition functions to split data for each client.

- `data_preprocessing`: preprocessors, examples and utility functions for each task formulation.

- `data_manager`: data manager is responsible for loading dataset and partition data from h5py files and driving preprocessor to transform data to features.

- `model`: advanced NLP models. You can define your own models in this folder.

- `trainer`: please define your own `trainer.py` by inheriting the base class in `FedML/fedml-core/trainer/fedavg_trainer.py`.
Some tasks can share the same trainer.

- `experiments`: 
    1. `experiments/distributed/transformer_exps` is the entry point for federated training. It contains experiments for different tasks. We start from `experiments/distributed/transformer_exps/run_tc_exps`.

## Data Preparation

The November experiments use AG News. The December experiments also use SST-2. Each dataset needs one HDF5 file containing the examples and another assigning examples to clients. Set the shared resource directory in the shell where you run the download commands.

```bash
export HEIMDALLM_RESOURCES="${HEIMDALLM_RESOURCES:-$HOME/heimdallm-assets}"
export FEDNLP="$HEIMDALLM_RESOURCES/data/fednlp_data"
mkdir -p "$FEDNLP/data_files" "$FEDNLP/partition_files"
```

### AG News

Use the FwdLLM archive for the original `uniform_client_1000` split. The standard FedNLP S3 partition provides 100 clients and a newly generated split assigns different examples to clients. [Upstream download instructions](https://github.com/UbiquitousLearning/FwdLLM#data-preparation) · [Google Drive archive](https://drive.google.com/file/d/10S3Zg9HFmBuDkOusycefkugOCu27s0JT/view)

```bash
python3 -m pip install gdown
gdown 'https://drive.google.com/uc?id=10S3Zg9HFmBuDkOusycefkugOCu27s0JT' \
  -O "$HEIMDALLM_RESOURCES/data/fednlp_data.tar"
tar -xzf "$HEIMDALLM_RESOURCES/data/fednlp_data.tar" -C "$HEIMDALLM_RESOURCES/data" \
  fednlp_data/data_files/agnews_data.h5 fednlp_data/partition_files/agnews_partition.h5
```

Verify the two files against the inputs used in the experiments. On Linux, run the following from the same shell.

```bash
(cd "$FEDNLP" && sha256sum --check <<'SHA256'
1474dd264d535b50ad2a7b1cf714bf11e182c2fe5b07f5e982feb31a9b114616  data_files/agnews_data.h5
fd6196bc2518457856365ec8f8207b1eb4b278d165a829320fc5b9fdd0a67f12  partition_files/agnews_partition.h5
SHA256
)
```

### SST-2

Download the two FedNLP files directly. The 80-client experiment selects its cohort from the `uniform` partition and uses the dataset key `sst_2`. [SST-2 examples](https://fednlp.s3.us-west-1.amazonaws.com/data_files/sst_2_data.h5) · [Client partition](https://fednlp.s3.us-west-1.amazonaws.com/partition_files/sst_2_partition.h5)

```bash
fednlp_url='https://fednlp.s3.us-west-1.amazonaws.com'
curl -fL --retry 3 "$fednlp_url/data_files/sst_2_data.h5" -o "$FEDNLP/data_files/sst_2_data.h5"
curl -fL --retry 3 "$fednlp_url/partition_files/sst_2_partition.h5" -o "$FEDNLP/partition_files/sst_2_partition.h5"
```

For November, pass `--resources "$HEIMDALLM_RESOURCES"` to `materialize.py`. December reads this environment variable directly. If SST-2 lives elsewhere, set `HEIMDALLM_SST2_DATA` to the directory containing its `data_files/` and `partition_files/` folders. Exact replay of the historical AG News runs also requires the frozen pilot cohort; the [December README](journal_extension/experiments_202611_202612/december/README.md#workspace-layout) lists the required artifacts.

## Demo Experiments: AGNEWS for DistilBERT (Discriminative)
<!-- ## HeimdaLLM测试实验，模型: DistilBERT, 数据集: AGNEWS。 -->
```python
conda activate HeimdaLLM
cd experiments/distributed/transformer_exps/run_tc_exps
sh run_text_classification.sh 100 0.01 FedFwd
```
You can modify the run_text_classification.sh and gpu_mapping.yaml files to configure the experiment settings

## Results
The training log will be saved in `FwdFL/experiments/distributed/transformer_exps/run_tc_exps/log/new/`
You can find the the accuracy changes of the model by searching for `acc`.

Alternatively, you can run the following command to print the model's acc:
```bash
grep "'acc':" log/new/test_fedFwd_distilbert_agnews_lr0.01_client_num_100_numerical.log
```
## Citation
Please cite our HeimdaLLM paper if it helps your research (will update the arxiv version).
```bib
@misc{sun2026cooperllm,
      title={CooperLLM: Cloud-Edge-End Cooperative Federated Fine-tuning for LLMs via ZOO-based Gradient Correction}, 
      author={He Sun and Jinrui Zhou and Li Li and Mingjun Xiao},
      year={2026},
      eprint={2601.12917},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2601.12917}, 
}
```

## Acknowledge
We thank anonymous SIGKDD Artifacts reviewers to make this artifact better.
