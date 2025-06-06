"""
Training script for multiple-choice question answering (MCQA) model fine-tuning.
This script loads the dataset, preprocesses it, fine-tunes the Qwen3 0.6B model, and saves the result.
"""
import os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
import torch

# Output directory for the fine-tuned model and tokenizer
OUTPUT_DIR = "trained_mcqa_model"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Define training hyperparameters and configuration
NUM_EPOCHS = 3
BATCH_SIZE = 4
MAX_SEQ_LEN = 512

# Check if GPU with BF16 support (like A100) is available for mixed precision
use_bf16 = False
if torch.cuda.is_available():
    # Check if GPU architecture supports bfloat16 (Ampere or higher)
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        use_bf16 = True

# Prepare the training configuration for SFTTrainer
training_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    max_seq_length=MAX_SEQ_LEN,
    bf16=use_bf16,            # Use BF16 precision if available
    fp16=not use_bf16,        # Otherwise, fall back to FP16 if on GPU
    logging_steps=50,         # Log training progress every 50 steps
    save_strategy="epoch",    # Save the model at the end of each epoch
    eos_token="<|im_end|>"    # Ensure EOS token aligns with Qwen's chat format
)

print("Loading dataset...")
dataset = load_dataset("alibenchek/MNLP_M3_mcqa_dataset")

# Determine if dataset is already split or needs splitting
if isinstance(dataset, dict) or hasattr(dataset, "keys"):
    # If dataset has multiple splits (like train/test), use them; otherwise, split manually
    if "train" in dataset:
        train_data = dataset["train"]
        # Use provided test/validation split if available, else we'll create one
        if "test" in dataset:
            test_data = dataset["test"]
        elif "validation" in dataset:
            test_data = dataset["validation"]
        else:
            # No separate test set provided, split the train data
            split_dataset = train_data.train_test_split(test_size=0.1, seed=42)
            train_data = split_dataset["train"]
            test_data = split_dataset["test"]
    else:
        # Dataset is dict-like but without 'train' key (unlikely), treat entire dataset as train and split
        all_data = next(iter(dataset.values()))
        split_dataset = all_data.train_test_split(test_size=0.1, seed=42)
        train_data = split_dataset["train"]
        test_data = split_dataset["test"]
else:
    # If load_dataset returned a single Dataset object, split it into train/test
    all_data = dataset
    split_dataset = all_data.train_test_split(test_size=0.1, seed=42)
    train_data = split_dataset["train"]
    test_data = split_dataset["test"]

print(f"Dataset loaded. Train size: {len(train_data)}; Test size: {len(test_data)}")

print("Formatting dataset into prompt-completion pairs...")
# Define a formatting function to create prompt and completion fields for training
def format_example(example):
    # Construct the prompt with question and options
    q = example["question"]
    options = example["choices"] if "choices" in example else example.get("options", [])
    # Format options as A., B., C., etc.
    option_lines = []
    for idx, opt in enumerate(options):
        label = chr(65 + idx)  # 65 is 'A' in ASCII
        option_lines.append(f"{label}. {opt}")
    options_text = "\n".join(option_lines)
    prompt = f"Question: {q}\nOptions:\n{options_text}\nAnswer:"
    # The completion is the correct answer letter (prefixed with a space for separation)
    answer = example["answer"].strip() if isinstance(example["answer"], str) else str(example["answer"])
    completion = f" {answer}"
    return {"prompt": prompt, "completion": completion}

# Apply formatting to training and test sets
train_formatted = train_data.map(format_example, remove_columns=[col for col in train_data.column_names if col not in ["prompt", "completion"]])
test_formatted = test_data.map(format_example, remove_columns=[col for col in test_data.column_names if col not in ["prompt", "completion"]])

print("Loading model and tokenizer...")
model_name = "Qwen/Qwen3-0.6B-Base"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)

print("Starting fine-tuning with SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_formatted,
    args=training_config
    # We are not specifying eval_dataset or metrics here; evaluation can be done separately if needed
)
trainer.train()

print("Saving the fine-tuned model and tokenizer to disk...")
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model training complete. Model and tokenizer saved in '{OUTPUT_DIR}'")