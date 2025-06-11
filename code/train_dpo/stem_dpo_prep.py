from datasets import load_dataset
import os

output_dir = "data/stem_dpo"
os.makedirs(os.path.dirname(output_dir), exist_ok=True)

stem_dpo = load_dataset("thewordsmiths/stem_dpo")['train']
def add_stem_id(example, idx):
    example["id"] = f"stem_{idx}"
    return example

stem_dpo = stem_dpo.map(add_stem_id, with_indices=True, desc="Adding stem_id")
stem_dpo.save_to_disk(output_dir)
print(f"✅ Saved: {output_dir}")
