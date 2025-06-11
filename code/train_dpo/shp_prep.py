import polars as pl
from datasets import load_dataset, Dataset, concatenate_datasets
import html
import os

output_dir = "data/shp"
os.makedirs(output_dir, exist_ok=True)

subreddits = ["askphysics", "askscience", "explainlikeimfive"]
train_parts, val_parts, test_parts = [], [], []

for subreddit in subreddits:
    dataset = load_dataset("stanfordnlp/shp", data_dir=subreddit)
    train_parts.append(dataset["train"])
    val_parts.append(dataset["validation"])
    test_parts.append(dataset["test"])

combined_train = concatenate_datasets(train_parts)
combined_val = concatenate_datasets(val_parts)
combined_test = concatenate_datasets(test_parts)

def format_with_post_id(example):
    if example["labels"] == 1:
        chosen = example["human_ref_A"]
        rejected = example["human_ref_B"]
    else:
        chosen = example["human_ref_B"]
        rejected = example["human_ref_A"]
    return {
        "id": f"shp_{example['post_id']}",
        "prompt": "Post: " + html.unescape(example["history"].strip()),
        "chosen": html.unescape(chosen.strip()),
        "rejected": html.unescape(rejected.strip()),
        "metadata": example["domain"],
        "ratio": example['score_ratio']
    }

to_remove = combined_train.column_names
dpo_shp_train = combined_train.map(format_with_post_id, num_proc=8, desc="Formatting train", remove_columns=to_remove)
dpo_shp_val = combined_val.map(format_with_post_id, num_proc=8, desc="Formatting val", remove_columns=to_remove)
dpo_shp_test = combined_test.map(format_with_post_id, num_proc=8, desc="Formatting test", remove_columns=to_remove)

def keep_top_n_per_post(dataset, n=4):
    df = pl.DataFrame(dataset.to_pandas())
    df_filtered = df.sort("ratio", descending=True).group_by("id").head(n)
    return Dataset.from_pandas(df_filtered.to_pandas())

dpo_shp_train = keep_top_n_per_post(dpo_shp_train, n=10)
dpo_shp_val = keep_top_n_per_post(dpo_shp_val, n=5)
dpo_shp_test = keep_top_n_per_post(dpo_shp_test, n=5)

dpo_shp_train = dpo_shp_train.shuffle(seed=42).remove_columns("ratio")
dpo_shp_val = dpo_shp_val.shuffle(seed=42).remove_columns("ratio")
dpo_shp_test = dpo_shp_test.shuffle(seed=42).remove_columns("ratio")

dpo_shp_train.save_to_disk(f"{output_dir}/train_dpo_30K")
dpo_shp_val.save_to_disk(f"{output_dir}/val_dpo_30K")
dpo_shp_test.save_to_disk(f"{output_dir}/test_dpo_30K")
print(f"✅ Saved: {output_dir}/[train|val|test]_dpo_30K")
