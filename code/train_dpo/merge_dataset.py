from datasets import load_dataset, DatasetDict, Features, Value, load_from_disk, concatenate_datasets

shp_train = load_from_disk("data/shp/train_dpo_30K")
shp_val = load_from_disk("data/shp/val_dpo_30K")
shp_test = load_from_disk("data/shp/test_dpo_30K")

stem_dpo = load_from_disk("data/stem_dpo")
m1_data = load_dataset("parquet", data_files="data/m1_preference_data_dpo.parquet")['train']
stack_dpo = load_from_disk("data/stack_dpo")

def ensure_metadata(example):
    if "metadata" not in example:
        example["metadata"] = None
    return example

stem_dpo = stem_dpo.map(ensure_metadata, desc="Fixing metadata for stem_dpo")
m1_data = m1_data.shuffle(seed=42)

def split_dataset(ds):
    train_size = int(0.9 * len(ds))
    val_size = int(0.05 * len(ds))
    test_size = len(ds) - train_size - val_size
    train_ds = ds.select(range(0, train_size))
    val_ds = ds.select(range(train_size, train_size + val_size))
    test_ds = ds.select(range(train_size + val_size, len(ds)))
    return train_ds, val_ds, test_ds

stack_train, stack_val, stack_test = split_dataset(stack_dpo)
m1_train, m1_val, m1_test = split_dataset(m1_data)
stem_train, stem_val, stem_test = split_dataset(stem_dpo)

common_features = Features({
    "id": Value("string"),
    "prompt": Value("string"),
    "chosen": Value("string"),
    "rejected": Value("string"),
    "metadata": Value("string"),
    "dataset": Value("string")
})

dataset_sources = {
    "stem": "thewordsmith/stem_dpo",
    "stack": "HuggingFaceH4/stack-exchange-preferences",
    "shp": "stanfordnlp/shp",
    "m1": "epfl-m1-pref",
}

def cast_and_tag(ds, source_name):
    ds = ds.add_column("dataset", [source_name] * len(ds))
    return ds.cast(common_features, num_proc=8)

datasets_info = [
    ("shp_train", shp_train, "shp"),
    ("m1_train", m1_train, "m1"),
    ("stack_train", stack_train, "stack"),
    ("stem_train", stem_train, "stem"),
    ("shp_val", shp_val, "shp"),
    ("m1_val", m1_val, "m1"),
    ("stack_val", stack_val, "stack"),
    ("stem_val", stem_val, "stem"),
    ("shp_test", shp_test, "shp"),
    ("m1_test", m1_test, "m1"),
    ("stack_test", stack_test, "stack"),
    ("stem_test", stem_test, "stem"),
]

processed_datasets = []
for name, ds, key in datasets_info:
    processed_datasets.append(cast_and_tag(ds, dataset_sources[key]))

(shp_train, m1_train, stack_train, stem_train,
 shp_val, m1_val, stack_val, stem_val,
 shp_test, m1_test, stack_test, stem_test) = processed_datasets

train_dataset = concatenate_datasets([shp_train, m1_train, stack_train, stem_train])
val_dataset   = concatenate_datasets([shp_val, m1_val, stack_val, stem_val])
test_dataset  = concatenate_datasets([shp_test, m1_test, stack_test, stem_test])

train_dataset = train_dataset.shuffle(seed=42)
val_dataset   = val_dataset.shuffle(seed=42)
test_dataset  = test_dataset.shuffle(seed=42)

final_dpo_dataset = DatasetDict({
    "train": train_dataset.shuffle(seed=42),
    "validation": val_dataset.shuffle(seed=42),
    "test": test_dataset.shuffle(seed=42)
})

print(f"✅ Final dataset: {len(train_dataset)} train / {len(val_dataset)} val / {len(test_dataset)} test")
final_dpo_dataset.save_to_disk("data/final_dpo_data")
print("📝 Saved: data/final_dpo_data")
