"""
DPO Training Script for Qwen-3B
Author: Yasmin Ben Rahhal
Description: Loads MNLP_M3 DPO dataset, initializes Qwen model and tokenizer, 
             and runs DPOTrainer with specified config.
"""

import torch
from trl import DPOTrainer, DPOConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

# Set precision for better performance on recent hardware (if available)
torch.set_float32_matmul_precision('high')  # (no change)

# ------------------------
# Configurable Constants
# ------------------------
DATASET_NAME = "Yasmineben510/MNLP_M3_dpo_dataset"
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"
OUTPUT_DIR = "dpo-qwen-m3-130K"
FINAL_SAVE_PATH = "dpo_m3_model"

# ------------------------
# Device Assignment
# ------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ------------------------
# Data Loading
# ------------------------
dataset = load_dataset(DATASET_NAME)  # expects DatasetDict with 'train' and 'validation'

# ------------------------
# Tokenizer and Model
# ------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype="auto"
).to(device)

# ------------------------
# DPO Trainer Config
# ------------------------
dpo_config = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    eval_steps=200,
    save_strategy="steps",
    save_steps=1000,
    logging_steps=10,
    num_train_epochs=3,
    lr_scheduler_type="cosine",
    learning_rate=2e-5,
    warmup_steps=200,
    fp16=False,
    bf16=True,
    save_total_limit=4,
    report_to="wandb",
    remove_unused_columns=False,
    push_to_hub=False,
    torch_compile=False,
    # DPO-specific fields:
    beta=0.1,
    max_prompt_length=768,
    max_length=768,
    loss_type="sigmoid"
)

# ------------------------
# DPO Trainer Setup & Run
# ------------------------
trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=dpo_config,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer
)

print('🚀 Training launched...')
trainer.train()
trainer.save_model(FINAL_SAVE_PATH)
print(f"✅ Training complete. Model saved to {FINAL_SAVE_PATH}")
