import random
from collections import defaultdict, Counter
import numpy as np
from datasets import load_dataset, Dataset, Features, Value
import torch
from urllib.parse import urlparse
from html.parser import HTMLParser

# --- Domain list for STEM ---

STEM_DOMAINS = {
    "math.stackexchange.com",
    "physics.stackexchange.com",
    "cs.stackexchange.com",
    "engineering.stackexchange.com",
    "datascience.stackexchange.com"
}
IMPORTANT_DOMAINS = STEM_DOMAINS

class HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reset()
        self.fed = []
    def handle_data(self, d):
        self.fed.append(d)
    def get_data(self):
        return ''.join(self.fed)

def strip_html(text):
    if text is None:
        return None
    s = HTMLStripper()
    s.feed(text)
    return s.get_data()

def extract_dpo_pair(example):
    answers = example["answers"]
    question = example["question"]

    if len(answers) < 2:
        return {"id":None, "prompt": None, "chosen": None, "rejected": None, "metadata":None, "max_score":None, "margin":None}

    scores = torch.tensor([a["pm_score"] for a in answers], device="cuda")
    if torch.unique(scores).numel() < 2:
        return {"id":None, "prompt": None, "chosen": None, "rejected": None, "metadata":None, "max_score":None, "margin":None}

    # Randomly select two answers with different scores
    for _ in range(10):
        a0, a1 = random.sample(answers, 2)
        if a0["pm_score"] != a1["pm_score"]:
            break
    else:
        return {"id":None, "prompt": None, "chosen": None, "rejected": None, "metadata":None, "max_score":None, "margin":None}

    if a0["pm_score"] > a1["pm_score"]:
        chosen_text = a0["text"]
        rejected_text = a1["text"]
    else:
        chosen_text = a1["text"]
        rejected_text = a0["text"]

    domain = next(
        (urlparse(url).netloc.replace("meta.", "").lower()
         for url in example["metadata"]
         if urlparse(url).netloc.replace("meta.", "").lower() in STEM_DOMAINS),
        None
    )
    scores = [a0["pm_score"], a1["pm_score"]]
    return {
        "id": f"stack_{example['qid']}",
        "prompt": strip_html(question.strip()),
        "chosen": strip_html(chosen_text.strip()),
        "rejected": strip_html(rejected_text.strip()),
        "metadata": domain,
        "max_score": max(scores),
        "margin": abs(scores[0] - scores[1]),
    }

def is_stem_example(example):
    for url in example.get("metadata", []):
        domain = urlparse(url).netloc.replace("meta.", "").lower()
        if domain in STEM_DOMAINS:
            return True
    return False

if __name__ == "__main__":
    stack_data = load_dataset("HuggingFaceH4/stack-exchange-preferences")['train']
    stack_data_stem = stack_data.filter(is_stem_example, num_proc=20, desc="Filtering STEM domains")
    print("Filtered STEM dataset size:", len(stack_data_stem))

    features = Features({
        "id":Value("string"),
        "prompt": Value("string"),
        "chosen": Value("string"),
        "rejected": Value("string"),
        "metadata": Value("string"),
        "max_score": Value("float32"),
        "margin":Value("float32")
    })

    old_columns = stack_data_stem.column_names

    # Step 1: Map to DPO format
    raw_dpo_dataset = stack_data_stem.map(
        extract_dpo_pair,
        num_proc=15,
        desc="Generating DPO pairs",
        load_from_cache_file=False,
        features=features,
        remove_columns=old_columns
    )
    print(f"✅ Done! Raw DPO pairs dataset size: {len(raw_dpo_dataset)}")

    dpo_dataset = raw_dpo_dataset.filter(
        lambda x: x["prompt"] is not None,
        num_proc=15,
        desc="Removing empty rows"
    )
    print(f"✅ Done filtering! DPO pairs dataset size: {len(dpo_dataset)}")

    # --- Quota per domain ---
    target_total = 50000
    equal_quota = target_total // len(IMPORTANT_DOMAINS)
    threshold_high = 3
    threshold_low = 1
    high_ratio = 0.6

    filtered_dpo = dpo_dataset

    # Step 2: Partition by domain/margin
    by_domain = defaultdict(list)
    for ex in filtered_dpo:
        by_domain[ex["metadata"]].append(ex)

    subsets = []
    taken = Counter()
    for domain, examples in by_domain.items():
        high_margin = [ex for ex in examples if ex["margin"] >= threshold_high]
        low_margin = [ex for ex in examples if ex["margin"] <= threshold_low]
        n_per_bin = int(equal_quota * high_ratio)
        n_high = min(len(high_margin), n_per_bin)
        n_low = min(len(low_margin), equal_quota - n_high)
        if n_low < (equal_quota - n_high):
            extra = equal_quota - (n_high + n_low)
            if len(high_margin) > n_high:
                n_high = min(len(high_margin), n_high + extra)
            elif len(low_margin) > n_low:
                n_low = min(len(low_margin), n_low + extra)
        np.random.seed(42)
        domain_samples = []
        if n_high > 0 and len(high_margin) >= n_high:
            domain_samples.extend(np.random.choice(high_margin, n_high, replace=False))
        else:
            domain_samples.extend(high_margin)
        if n_low > 0 and len(low_margin) >= n_low:
            domain_samples.extend(np.random.choice(low_margin, n_low, replace=False))
        else:
            domain_samples.extend(low_margin)
        subsets.extend(domain_samples)
        taken[domain] += len(domain_samples)
        print(f"{domain}: {len(domain_samples)} sampled "
              f"({len(high_margin)} high, {len(low_margin)} low, "
              f"requested: {n_high} high, {n_low} low)")

    # Step 3: Shuffle and build final dataset
    print(f"\nCreating final dataset of {len(subsets):,} examples...")
    np.random.shuffle(subsets)
    final_dataset = Dataset.from_list(list(subsets))

    # Step 4: Remove unneeded columns and shuffle
    if "max_score" in final_dataset.column_names:
        final_dataset = final_dataset.remove_columns(["max_score"])
    if "margin" in final_dataset.column_names:
        final_dataset = final_dataset.remove_columns(["margin"])
    final_dataset = final_dataset.shuffle(seed=42)

    print(f"\n✅ Final dataset size: {len(final_dataset):,}")
    print("📊 Domain sample counts:")
    for domain, count in taken.most_common():
        print(f"  - {domain}: {count}")

    final_dataset.save_to_disk("data/stack_dpo")
    print("📝 Saved: data/stack_dpo")
