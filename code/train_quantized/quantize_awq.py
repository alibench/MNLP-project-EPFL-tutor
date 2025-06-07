import os, json, time
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from awq import AutoAWQForCausalLM
import torch
"""
Avant toute chose, assurez-vous d'avoir installé la dernière version d'AutoAWQ (v0.2.9) :
```bash
!pip uninstall -y awq

# Clonage de la dernière version officielle d'AutoAWQ (v0.2.9)
!git clone -b v0.2.9 https://github.com/casper-hansen/AutoAWQ.git
%cd AutoAWQ

# Installation d'AutoAWQ v0.2.9
!pip install .
```
"""
BASE_MODEL = "alibenchek/MNLP_M3_mcqa_model_noRationale_full_AS"
DATASET_REPO = "MayeulCr/MNLP_M3_quantized_dataset"
QUANT_NAME = "4bit_awq_64"
from huggingface_hub import login

if "HF_TOKEN" in os.environ:
    login(token=os.environ["HF_TOKEN"])

def normalize_choice_label(label):
    return label.strip().split(")", 1)[-1].strip() if ")" in label else label.strip()

def format_mcqa(example):
    prompt = "The following are multiple choice questions (with answers) about knowledge and skills in advanced master-level STEM courses.\n\n"
    prompt += example["question"].strip() + "\n"

    # Transformer la liste en dict : ["12", "16", "24"] → {"A": "12", "B": "16", "C": "24"}
    choices_list = example["choices"]
    label_dict = {chr(65 + i): c.strip() for i, c in enumerate(choices_list)}
    
    for letter in sorted(label_dict):
        choice_text = normalize_choice_label(label_dict[letter])
        prompt += f"{letter}. {choice_text}\n"
    
    prompt += "Answer:"

    return {
        "input": prompt,
        "label": example["answer"].strip()
    }

def get_calib_prompts(tokenizer, num_samples=128):
    # Téléchargement depuis Hugging Face
    dataset = load_dataset(DATASET_REPO, split="train")
    formatted = [format_mcqa(ex) for ex in dataset.select(range(num_samples))]
    dataset = Dataset.from_list(formatted)

    tokenized = dataset.map(
        lambda ex: tokenizer(
            ex["input"] + " " + ex["label"],
            truncation=True,
            padding="max_length",
            max_length=512
        ),
        remove_columns=dataset.column_names
    )

    return [ex["input_ids"] for ex in tokenized]

def get_next_model_path(technique, quant_bits):
    base = f"models/{technique}/{quant_bits}bit"
    os.makedirs(base, exist_ok=True)
    existing = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    nums = [int(name.split("_")[-1]) for name in existing if name.startswith(f"{quant_bits}bit_") and name.split("_")[-1].isdigit()]
    next_id = max(nums) + 1 if nums else 0
    return os.path.join(base, f"{quant_bits}bit_{next_id}")

def quantize_awq_gptq(config_name=QUANT_NAME):
    output_dir = get_next_model_path("awq_gptq", "4bit")
    print(f"🚀 Quantizing with AutoAWQ v0.2.9 ({config_name}) → {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(BASE_MODEL)

    quant_config = {
        "zero_point": True,
        "q_group_size": 64,
        "w_bit": 4,
        "version": "GEMM"
    }

    calib_prompts = get_calib_prompts(tokenizer, num_samples=512)

    model.quantize(
        tokenizer=tokenizer,
        quant_config=quant_config,
        calib_data=calib_prompts,
        max_calib_samples=len(calib_prompts)
    )

    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Modèle quantifié sauvegardé dans {output_dir}")

if __name__ == "__main__":
    quantize_awq_gptq()
