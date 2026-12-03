# MHCPrime

[![Tests](https://github.com/ntranoslab/MHCPrime/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ntranoslab/MHCPrime/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ntranoslab/MHCPrime/blob/main/notebooks/01_inference_quickstart.ipynb)

MHCPrime is a transformer-based peptide-MHC class I prediction model. This package provides a pretrained default checkpoint, packaged MHC pseudosequences, example datasets, Python inference functions, and a command-line predictor.

![MHCPrime architecture](assets/mhcprime_architecture.png)

## Installation

We recommend installing MHCPrime in a clean Conda environment to avoid modifying packages in an existing Python environment.

```bash
conda create -n mhcprime_env python=3.9 -y
conda activate mhcprime_env
```

Clone the repository and install in editable mode:

```bash
git clone https://github.com/ntranoslab/MHCPrime.git
cd MHCPrime
python -m pip install -e .
```

MHCPrime uses PyTorch for model inference. The installation command above installs the package dependencies defined in pyproject.toml. For GPU inference, run MHCPrime inside an environment with a CUDA-compatible PyTorch installation. If CUDA is not available, MHCPrime will run on CPU.

The default MHCPrime base checkpoint is included with the package and is loaded automatically. No separate checkpoint download is required for standard inference.

## Hardware requirements

MHCPrime can run on CPU for small examples and basic functionality checks. For larger datasets or high-throughput peptide-MHC scoring, a CUDA-capable GPU is recommended.

Recommended hardware:

* Small examples: CPU or any CUDA-capable GPU.
* Larger packaged examples: CUDA GPU with at least 8 GB GPU memory recommended.
* High-throughput inference: modern CUDA GPU with 16 GB or more GPU memory recommended.

Fast cached inference uses bfloat16 mixed precision on CUDA devices by default for efficient scoring. Runtime depends on the available GPU, batch size, dataset size, and data loading performance.

The Colab notebook is intended as a lightweight demonstration of installation, model loading, prediction, ranking, and basic post-scoring summaries. Free Colab GPU availability and GPU type may vary, so large benchmark-scale inference should be run on a local or server GPU when possible.

## Quick command-line prediction

Run MHCPrime on the packaged small example dataset:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/ms_test_data_small_scored.csv.gz
```

The command creates the `outputs/` directory if needed and writes the scored dataframe to:

```text
outputs/ms_test_data_small_scored.csv.gz
```

By default, `mhcprime-predict`:

* loads the packaged MHCPrime base checkpoint,
* preprocesses the input dataframe,
* runs fast cached inference,
* adds an `mhcprime` score column,
* adds an `mhcprime_rank` global percentile-rank column,
* adds an `mhcprime_prediction` label column based on the default 98% threshold,
* removes internal preprocessing columns from the output.

On CUDA devices, fast cached inference uses bfloat16 mixed precision by default for efficient scoring.

If the output file already exists, the command will ask before overwriting. To overwrite without prompting:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/ms_test_data_small_scored.csv.gz \
  --overwrite
```

For the larger packaged example dataset:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_large.csv.gz \
  --output outputs/ms_test_data_large_scored.csv.gz \
  --batch-size 3072 \
  --num-workers 8 \
  --overwrite
```

## Input format

The input file should be a csv/csv.gz or tsv/tsv.gz file with at least:

```text
seq,allele
```

A `label` column is optional. If absent, MHCPrime adds `label=0` internally.

Example:

```text
seq,allele,label
SLYNTVATL,A0201,1
GILGFVFTL,A0201,1
AAAAAAAAA,A0201,0
```

Alleles should be provided in MHCPrime format, for example:

```text
A0201
A0301
B0702
C0702
```

Peptides should be 8–14 amino acids. Optional flank columns can be provided as:

```text
n_flank,c_flank
```

If flank columns are absent, empty flanks are used. __Note: the model is trained without flanks. In order to use flanks, the model must be retrained with them.__

## Output format

The default output is a clean, user-facing dataframe. For a basic input with `seq`, `allele`, and `label`, the output includes:

```text
seq
allele
label
mhcprime
mhcprime_rank
mhcprime_prediction
```

The `mhcprime` column contains the raw model score. The `mhcprime_rank` column contains the global percentile rank against the packaged MHCPrime background score distribution, where higher values indicate higher-ranking peptides. The `mhcprime_prediction` column provides predicted labels based on a traditional 2% threshold (given as 98.0 to the model).

Internal model columns such as `mhc_a_1`, `mhc_b_1`, `mhc_c_1`, and `sa_ma` are removed by default.

## Python usage

```python
import pandas as pd
import torch

from mhcprime import load_example_dataset, load_mhcprime_model, predict_dataframe

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, tokenizer, model_params = load_mhcprime_model(
    device=device,
    eval_mode=True,
)

df = load_example_dataset("small")

scored_df = predict_dataframe(
    model=model,
    df=df,
    tokenizer=tokenizer,
    score_col="mhcprime",
    mode="fast",
    device=device,
    prediction_threshold=98.0,
)

scored_df.head()
```

To load the larger packaged example dataset:

```python
df = load_example_dataset("large")
```

To load the 1:99 positive to negative dataset:

```python
df = load_example_dataset("large_1_99")
```

## Inference notebook

An example inference notebook is provided in the `notebooks/` directory. It demonstrates model loading, example dataset loading, fast cached inference, score/rank inspection, and basic post-scoring summaries.

Recommended workflow:

```bash
jupyter notebook
```

Then open the inference notebook in:

```text
notebooks/
```

Model training is handled through the training script described below rather than through a notebook.

## Common CLI options

Disable percentile-rank calculation and the labels derived from those ranks:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/ms_test_data_small_scored_no_rank.csv.gz \
  --no-rank \
  --overwrite
```

Use a custom score column name:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/ms_test_data_small_scored_custom_col.csv.gz \
  --score-col my_model_score \
  --overwrite
```

Keep internal processed columns in the output:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/ms_test_data_small_scored_processed.csv.gz \
  --return-processed \
  --overwrite
```

Use a custom or fine-tuned checkpoint without percentile ranks:

```bash
mhcprime-predict input.csv \
  --checkpoint path/to/custom_checkpoint.pt \
  --output outputs/custom_checkpoint_scored.csv \
  --score-col mhcprime_custom \
  --no-rank \
  --overwrite
```

### Rank calibration for custom or updated models

The packaged background scores were generated by the packaged base MHCPrime checkpoint. A custom or PepCL-updated checkpoint needs background scores generated by that same checkpoint. Reusing the base-model background can miscalibrate percentile ranks and any labels derived from them; raw model scores are unaffected. The current API does not verify that the background matches the checkpoint.

Until a matching background is available, use `add_rank=False` in Python or `--no-rank` on the command line. This also disables rank-derived prediction labels.

To create a matching reference, score a suitable background dataframe with the updated model and save its scores:

```python
from mhcprime.ranking import save_global_background_scores

custom_model, tokenizer, _ = load_mhcprime_model(
    "path/to/custom_checkpoint.pt", device=device, eval_mode=True,
)
background_df = pd.read_csv("path/to/background.csv")  # seq and allele columns
background_scored = predict_dataframe(
    model=custom_model, df=background_df, tokenizer=tokenizer,
    score_col="mhcprime_custom", device=device, add_rank=False,
)
save_global_background_scores(
    background_scored, score_col="mhcprime_custom",
    out_path="outputs/custom_background_scores.npz",
)
scored_df = predict_dataframe(
    model=custom_model, df=df, tokenizer=tokenizer,
    score_col="mhcprime_custom", device=device,
    rank_background_path="outputs/custom_background_scores.npz",
)
```

For command-line inference with a matching reference, replace `--no-rank` in the custom-checkpoint example with `--rank-background-path outputs/custom_background_scores.npz`.

`predict_with_models` currently uses one background reference for all supplied models; it does not accept a separate reference for each model. When comparing base and updated models, use `add_rank=False`, then calculate each model's ranks separately with its own reference, or call `predict_dataframe` separately for each model. Use the same background peptide-allele population when ranks are intended to be compared across models.

## Device selection

By default, MHCPrime uses CUDA when available and otherwise falls back to CPU. GPU inference requires a CUDA-compatible PyTorch installation. To force a specific device:

```bash
mhcprime-predict input.csv \
  --output outputs/scored.csv \
  --device cuda \
  --overwrite
```

or:

```bash
mhcprime-predict input.csv \
  --output outputs/scored.csv \
  --device cpu \
  --overwrite
```

For environment debugging:

```bash
mhcprime-predict src/mhcprime/data/ms_test_data_small.csv.gz \
  --output outputs/debug_scored.csv.gz \
  --debug-env \
  --overwrite
```

## Training

Full MHCPrime training and test datasets are not stored directly in this GitHub repository because of file size. They can be downloaded from the [MHCPrime training/test data Google Drive folder](https://drive.google.com/drive/folders/1375azHSVJdbXN9qm6U_ht0mbhFbXDJBJ?usp=sharing).

After downloading, place the training/test data under:

```text
train_test_data/
```

For base MHCPrime training, the default expected training file is:

```text
train_test_data/ms_train_data.csv.gz
```

The base model can then be trained with:

```bash
python scripts/train_mhcprime_base.py --gpu 0
```

or, equivalently, with an explicit device:

```bash
python scripts/train_mhcprime_base.py --device cuda:0
```

Training outputs are written to:

```text
model_checkpoints/
```

By default, the training script uses the same base-training settings used for the released model:

```text
n_epochs = 120
batch_size = 3072
num_pos_per_epoch = 200,000
neg_pos_ratio = 1
loss_type = logsmoothap
loss_hp = 10.0
encoder_lr = 2e-4
decoder_lr = 2e-4
optimizer_type = AdamW
seed = 42
```

The default values can be changed from the command line. For example:

```bash
python scripts/train_mhcprime_base.py \
  --train-data train_test_data/ms_train_data.csv.gz \
  --run-name MHCPrime_Base \
  --device cuda:0 \
  --n-epochs 120 \
  --batch-size 3072 \
  --num-pos-per-epoch 200000 \
  --neg-pos-ratio 1 \
  --num-workers 16
```

To initialize training from an existing checkpoint rather than training from scratch:

```bash
python scripts/train_mhcprime_base.py \
  --train-data train_test_data/ms_train_data.csv.gz \
  --init-checkpoint src/mhcprime/checkpoints/mhcprime_base/model_final.pt \
  --run-name MHCPrime_Continued \
  --device cuda:0
```

This initializes model weights from the provided checkpoint and starts a new optimizer/scheduler run. It is not an exact optimizer-state resume.

## Notes

The packaged example datasets are intended for testing installation, inference, and output formatting. They are not intended to replace full benchmark evaluation.

For manuscript-scale benchmarking, users should evaluate on task-specific held-out datasets and background distributions appropriate to the biological application.

## License

This project is released under the MIT License. See the `LICENSE` file for details.

## Citation

```bibtex
@article{Chati2026.07.20.733558,
  author = {Chati, Prathamesh M. and Lashkari, Vishal D. and Salhotra, Ankit and Bruno, Peter M. and Ntranos, Vasilis},
  title = {PepCL: A replay-based continual learning framework for updating peptide-MHC models},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.07.20.733558},
  url = {https://doi.org/10.64898/2026.07.20.733558}
}
```