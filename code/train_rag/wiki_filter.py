from datasets import load_dataset
import pandas as pd

# === CONFIGURATION ===
dataset_name = "wikipedia"  # ou ton dataset custom
lang = "20220301.en"        # pour le dataset HF officiel
target_titles_file = "titles.txt"  # fichier contenant une liste de titres (generer par gpt a partir de la totalité des titres du dataset)

# Charger le dataset Wikipedia
wiki = load_dataset(dataset_name, lang, split="train")

# Charger la liste de titres cibles
with open(target_titles_file, "r", encoding="utf-8") as f:
    target_titles = set([line.strip() for line in f if line.strip()])

# Filtrer selon les titres
filtered_dataset = wiki.filter(lambda example: example["title"] in target_titles)

# Sauvegarder localement ou push
filtered_dataset.save_to_disk("filtered_wiki")

# OU pour push sur HF :
# from huggingface_hub import login
# login(token="hf_...")
# filtered_dataset.push_to_hub("OmarIDK/filtered_wiki_subset")
