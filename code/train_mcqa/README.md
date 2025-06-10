
# 📝 Multi-Choice QA Fine-Tuning on Qwen-3-0.6B

Course: EPFL MNLP · Spring 2025  
Author: *<your name>*  


---

## 📦 Project layout

```

.
├── train_mcqa.sh # env + install + launch helper
└── train_mcqa
   ├── dataset_creation_MCQA.ipynb # dataset wrangling notebook
   ├── m1_preference_data.json # EPFL label data (already here)
   ├── train_model.py # fine-tunes Qwen on the merged set
   └── .placeholder

```


---

## ⚡ Quick start (one-liner)

```bash
bash train_mcqa.sh     # sets up env, installs deps, runs training
```

(Needs a GPU; 16 GB VRAM works with smaller batch size.)



---

## 1  Building the unified dataset

1. Open `dataset_creation_MCQA.ipynb`.
2. Run all cells top-to-bottom.  
   *Output:* `train_mcqa/data/final_unified_formatted.json`

### Datasets auto-downloaded from Hugging Face
- OpenBookQA
- Truthful QA (MC)
- MathQA
- AQUA-RAT
- SciQ
- SecQA

### Datasets you must add manually
Get the raw JSONs from  
<https://github.com/LYH-YF/MWPToolkit/tree/master/dataset>  
and drop them into `train_mcqa/data/raw/`:

- AsDiv-A  
- Alg514  
- Dolphin1878

### EPFL preference data
`m1_preference_data.json` is already included and loaded by the notebook.

> **Note**  
> This repo tracks `train_mcqa/m1_preference_data.json` with **Git LFS**.  
> Make sure Git LFS is installed (`brew install git-lfs` or `apt-get install git-lfs`)

---

## 2  Fine-tuning script (`train_model.py`)

Main steps inside the script:

1. (Optional) `huggingface-cli login` unless `SKIP_HF_LOGIN=1`
2. Load `final_unified_formatted.json` as a HF dataset
3. Pull `Qwen/Qwen3-0.6B-Base` + tokenizer
4. Format each example →  
   `Question + options + "Answer:"`
5. Train with TRL’s `SFTTrainer`
6. Save to `qwen_mcqa_finetune_output/`

### Key hyper-params (edit inside the file)

```python
MAX_SEQ      = 2048
MICRO_BATCH  = 2
GRAD_ACC     = 4    
LR           = 2e-5
EPOCHS       = 3
```



---


## 3  Manual pipeline (if you skip the `.sh`)

```bash
# install deps
python -m venv .venv && source .venv/bin/activate
pip install -U transformers>=4.51.0 accelerate datasets trl huggingface_hub     # listed in train_mcqa.sh

# build dataset
jupyter notebook                    # run the .ipynb

# train
python train_mcqa/train_model.py
```


---

## 4  Licences

- Qwen-3-0.6B-Base © Qwen Team, Apache-2.0  
- All third-party datasets keep their original licences (see HF pages or MWPToolkit repo).  
- EPFL preference data: research-only release for MNLP 2025.

