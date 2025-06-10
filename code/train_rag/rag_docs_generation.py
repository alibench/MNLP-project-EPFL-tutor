from datasets import load_dataset, Dataset, DatasetDict
import pandas as pd
from huggingface_hub import login

# ==== CONFIGURATION ====
original_dataset_name = "OmarIDK/mon_dataset_orig"  # ⚠️ Remplace par ton dataset HF
new_dataset_name = "OmarIDK/math_deepseek_format"   # ⚠️ Nom du dataset pushé
nb_samples = 12000
source_label = "" # ⚠️ Label source

# Connexion à Hugging Face
login(token="hf_votre_token_ici")  # ⚠️ Remplace par ton token HF

# Charger le dataset HF
dataset = load_dataset(original_dataset_name, split="train")

# Convertir en DataFrame pour tirage aléatoire
df = dataset.to_pandas()
df_sample = df.sample(n=nb_samples, random_state=42)

# Créer le nouveau DataFrame avec les colonnes souhaitées
new_df = pd.DataFrame({
    "text": df_sample[""].values, # ⚠️ Remplace par la colonne contenant le texte
    "source": source_label
})

# Convertir en dataset HF
new_dataset = Dataset.from_pandas(new_df)

# Push sur le Hub
DatasetDict({"train": new_dataset}).push_to_hub(new_dataset_name)

print(f"✅ Nouveau dataset de {len(new_dataset)} lignes pushé vers '{new_dataset_name}'")
