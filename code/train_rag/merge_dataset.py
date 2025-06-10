from datasets import load_dataset, Dataset, concatenate_datasets
import pandas as pd
from huggingface_hub import login

# === CONFIGURATION ===
# Remplace par tes vrais noms
dataset_names = [
    "OmarIDK/Math_12000_chunk",  # contient 'text', 'source'
    "OmarIDK/pref_pair_base_with_id",  # contient 'answer'
    "OmarIDK/jsrd_12000_chunk",  # contient 'text', 'source'
    "OmarIDK/RAG_wiki_fil_ID"   # contient 'text', 'source'
]
new_dataset_name = "OmarIDK/M3_RAG_doc"
hf_token = "hf_"  # remplace par ton token HF

# Connexion
login(token=hf_token)

# Fonction de chargement et transformation
def transform_dataset(ds, source_col=None, text_col="text", source_value=None):
    df = pd.DataFrame(ds)
    df_new = pd.DataFrame()
    df_new["text"] = df[text_col]
    if source_col:
        df_new["source"] = df[source_col]
    else:
        df_new["source"] = source_value
    return Dataset.from_pandas(df_new)

# Charger et convertir les datasets
ds1 = load_dataset(dataset_names[0])["train"]
ds2 = load_dataset(dataset_names[1])["train"]
ds3 = load_dataset(dataset_names[2])["train"]
ds4 = load_dataset(dataset_names[3])["train"]

ds1_formatted = transform_dataset(ds1, source_col="source", text_col="text")
ds2_formatted = transform_dataset(ds2, source_col=None, text_col="answer", source_value="Preference Pairs")
ds3_formatted = transform_dataset(ds3, source_col="source", text_col="text")
ds4_formatted = transform_dataset(ds4, source_col="source", text_col="text")

# Fusionner
merged = concatenate_datasets([ds1_formatted, ds2_formatted, ds3_formatted, ds4_formatted])

# Pousser sur HF
merged.push_to_hub(new_dataset_name)
