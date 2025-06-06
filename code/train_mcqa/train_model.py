"""
Exact script version of the original Colab notebook that fine-tunes
Qwen/Qwen3-0.6B-Base on the alibenchek/MNLP_M3_mcqa_dataset.

Every hyper-parameter, random seed, and preprocessing step is unchanged.
"""

import os, string, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTConfig, SFTTrainer
from huggingface_hub import notebook_login, HfApi

# ------------------------------------------------------------------
# 1. (Notebook line-for-line) optional login - will prompt only if
#    the user has a browser/token.  Skip it in CI by setting the env
#    SKIP_HF_LOGIN=1.
# ------------------------------------------------------------------
if not os.getenv("SKIP_HF_LOGIN", "").strip():
    try:
        notebook_login()
    except Exception as e:
        print("💡  Hugging Face login skipped:", e)

# ------------------------------------------------------------------
# 2. Dataset loading & preprocessing - identical to notebook
# ------------------------------------------------------------------
print("🔹 Loading dataset …")
raw_dataset = load_dataset("alibenchek/MNLP_M3_mcqa_dataset")
dataset     = raw_dataset["train"]          # same split as notebook

def format_example(example):
    question = example["question"].strip()
    choices  = example["choices"]

    prompt_lines = [f"Question: {question}", "Choices:"]
    if isinstance(choices, dict):
        items = sorted(choices.items())                # A,B,C… order
    else:
        items = [(string.ascii_uppercase[i], txt)      # map list → A,B,C…
                 for i, txt in enumerate(choices)]

    for label, text in items:
        prompt_lines.append(f"{label}. {text}")

    prompt     = "\n".join(prompt_lines) + "\n"
    completion = example["answer"]
    return {"prompt": prompt, "completion": completion}

processed = dataset.map(format_example, remove_columns=dataset.column_names)

MAX_SAMPLES = 50_000                                   # unchanged
processed   = processed.shuffle(seed=42).select(range(MAX_SAMPLES))

split         = processed.train_test_split(test_size=0.1, seed=42)
train_dataset = split["train"]
eval_dataset  = split["test"]

# ------------------------------------------------------------------
# 3. Model & tokenizer (identical dtypes/flags)
# ------------------------------------------------------------------
model_name = "Qwen/Qwen3-0.6B-Base"
tokenizer  = AutoTokenizer.from_pretrained(model_name, use_fast=False)
model      = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

# ------------------------------------------------------------------
# 4. Training arguments  – exact copy
# ------------------------------------------------------------------
MAX_SEQ       = 2048
MICRO_BATCH   = 2
GRAD_ACC      = 4
LR            = 2e-5
EPOCHS        = 3
OUTPUT_DIR    = "qwen_mcqa_finetune_output"

training_args = SFTConfig(
    max_seq_length=MAX_SEQ,
    packing=False,
    per_device_train_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    optim="adamw_torch_fused",
    bf16=True,
    output_dir=OUTPUT_DIR,
    logging_steps=10,
    save_strategy="epoch",
    save_steps=400,
    save_total_limit=1,
    completion_only_loss=True,
    eval_strategy="steps",
    eval_steps=1000,
)

# ------------------------------------------------------------------
# 5. Trainer – note the same (slightly odd) `processing_class`
# ------------------------------------------------------------------
trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
    processing_class=tokenizer      # ← exactly as in Colab cell
)

# ------------------------------------------------------------------
# 6. Train
# ------------------------------------------------------------------
print("🔹 Starting fine-tuning …")
trainer.train()

# ------------------------------------------------------------------
# 7. Save locally
# ------------------------------------------------------------------
print("🔹 Saving model to", OUTPUT_DIR)
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)
