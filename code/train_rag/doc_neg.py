from datasets import load_dataset, Dataset
import pandas as pd
import random
from huggingface_hub import login
import os

# ==== CONFIGURATION ====
DATASET_NAME = "OmarIDK/question_doc_final"  # à adapter
OUTPUT_DATASET_NAME = "OmarIDK/question_doc_final_negatif"
HF_TOKEN = os.getenv("HF_TOKEN", "")  # no secret in code

# Connexion à Hugging Face Hub
login(HF_TOKEN)

# Charger le dataset
dataset = load_dataset(DATASET_NAME)["train"]
df = pd.DataFrame(dataset)

# Vérification des colonnes requises

assert "doc" in df.columns and "question" in df.columns, "Le dataset doit contenir les colonnes 'doc' et 'question'."

# Mélange des documents pour créer des docs négatifs
docs = df["doc"].tolist()
shuffled_docs = docs.copy()

# Assurer que doc != doc_negatif (en rebouclant si besoin)
while True:
    random.shuffle(shuffled_docs)
    if all(d1 != d2 for d1, d2 in zip(docs, shuffled_docs)):
        break

df["doc_negatif"] = shuffled_docs

# Reconvertir en dataset Hugging Face
final_dataset = Dataset.from_pandas(df)

# Push sur le Hub
final_dataset.push_to_hub(OUTPUT_DATASET_NAME)

print(f"✅ Dataset poussé avec succès sur {OUTPUT_DATASET_NAME}")
