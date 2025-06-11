# Preference-Based DPO Training on Qwen3-0.6B

**Course:** EPFL MNLP · Spring 2025  
**Author:** *Yasmin Ben Rahhal*  

---

## Project layout

```text
code
├── train_dpo.sh # full pipeline: deps, data prep, merge, train
└── train_dpo
    ├── data
    │   ├── raw                # raw datasets (some manual download)
    │   ├── stack_dpo          # Stack Exchange STEM DPO data
    │   ├── m1_preference_data_dpo.parquet  # EPFL M1 preference data
    │   ├── shp                # Reddit SHP DPO data
    │   ├── stem_dpo           # thewordsmiths/stem_dpo dataset
    │   └── final_dpo_data     # merged and split final DPO dataset
    ├── dpo_m3_model          # trained Qwen-3-0.6B-Base model output
    ├── requirements.txt      # main dependencies (see README for torch install)
    ├── stack_prep.py         # Stack Exchange STEM DPO wrangling
    ├── m1_pref_prep.py       # EPFL M1 JSON → DPO format
    ├── shp_prep.py           # Reddit SHP DPO wrangling
    ├── stem_dpo_prep.py      # thewordsmiths/stem_dpo fetch & format
    ├── merge_dataset.py      # merge all data sources into unified DPO set
    └── train_dpo.py          # trains Qwen DPO model on final set
```


## Quick start

```bash
bash train_dpo.sh
```
This script runs the full pipeline.

Please create a virtual environment before running the script, the script will install all necessary dependencies.

You'll need to include the m1_preference_data.json file in the 'data' directory.

Currently, the script first generates the dataset (this takes some time, please be patient the script isn't stuck), then it trains the model on the generated dataset pulled from HuggingFace.

If you wish to only train the model without re-generating the dataset, you can comment out the dataset generation part in `train_dpo.sh` and run it again.

If you want a custom environment or manual control, see below.

## 1. Environment setup

**Recommended:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **:warning: PyTorch is NOT included in `requirements.txt`.**  
> Install the correct version for your system and GPU from [pytorch.org](https://pytorch.org/get-started/locally/), for example:  
> 
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cu121  # for CUDA 12.1
> ```
> 
> Or follow the official PyTorch website instructions for your CUDA/CPU setup.

## 2. Pipeline steps and scripts

| Script               | What it does                                         | Output                                 |
|----------------------|------------------------------------------------------|----------------------------------------|
| `stack_prep.py`      | Filters and preps StackExchange STEM DPO data            | `data/stack_dpo/`                      |
| `m1_pref_prep.py`    | Converts EPFL M1 preference JSON to DPO format       | `data/m1_preference_data_dpo.parquet`  |
| `shp_prep.py`        | Preps and filters Reddit SHP data for DPO            | `data/shp/train/val/test_dpo_30K`      |
| `stem_dpo_prep.py`   | Downloads and formats thewordsmiths STEM DPO set         | `data/stem_dpo/`                       |
| `merge_dataset.py`   | Merges all datasets, shuffles, splits                | `data/final_dpo_data/`                 |
| `train_dpo.py`       | Trains Qwen-3-0.6B-Base with DPOTrainer              | `dpo_m3_model/`                        |

## 3. Manual run (step-by-step)

If you want to run everything by hand, in order:

```bash
python stack_prep.py
python m1_pref_prep.py
python shp_prep.py
python stem_dpo_prep.py
python merge_dataset.py
python train_dpo.py
```

## 4. Outputs

- All processed datasets are saved under `data/`
- Trained model output is saved to `dpo_m3_model/`

## 5. Licenses

- Qwen-3-0.6B-Base © Qwen Team, Apache-2.0  
- All third-party datasets: original HuggingFace licenses  
- EPFL M1 data: research use only (MNLP 2025)