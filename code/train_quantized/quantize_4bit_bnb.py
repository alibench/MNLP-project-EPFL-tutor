import os
import json
import time
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login

BASE_MODEL = "alibenchek/MNLP_M3_mcqa_model_noRationale_full_AS"
DATASET_REPO = "MayeulCr/MNLP_M3_quantized_dataset"
QUANT_NAME = "4bit_bnb_default"

if "HF_TOKEN" in os.environ:
    login(token=os.environ["HF_TOKEN"])

def normalize_choice_label(label):
    return label.strip().split(")", 1)[-1].strip() if ")" in label else label.strip()

def format_mcqa(example):
    prompt = "The following are multiple choice questions (with answers) about knowledge and skills in advanced master-level STEM courses.\n\n"
    prompt += example["question"].strip() + "\n"
    choices_list = example["choices"]
    label_dict = {chr(65 + i): c.strip() for i, c in enumerate(choices_list)}
    for letter in sorted(label_dict):
        prompt += f"{letter}. {normalize_choice_label(label_dict[letter])}\n"
    prompt += "Answer:"
    return {"input": prompt, "label": example["answer"].strip()}

def get_calib_prompts(tokenizer, num_samples=128):
    dataset = load_dataset(DATASET_REPO, split="train").select(range(num_samples))
    formatted = [format_mcqa(ex) for ex in dataset]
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

def get_next_model_path(technique="bnb", quant_bits="4bit"):
    base = f"models/{technique}/{quant_bits}"
    os.makedirs(base, exist_ok=True)
    existing = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    nums = [int(name.split("_")[-1]) for name in existing if name.startswith(f"{quant_bits}_") and name.split("_")[-1].isdigit()]
    next_id = max(nums) + 1 if nums else 0
    return os.path.join(base, f"{quant_bits}_{next_id}")

def quantize_model_bnb():
    print("🚧 Chargement du modèle original...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",  # tu peux changer par "fp4" si tu veux tester un autre type
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb_config, device_map="auto", trust_remote_code=True)

    output_dir = get_next_model_path()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Modèle quantifié 4-bit sauvegardé dans : {output_dir}")
    return output_dir

if __name__ == "__main__":
    quantize_model_bnb()
