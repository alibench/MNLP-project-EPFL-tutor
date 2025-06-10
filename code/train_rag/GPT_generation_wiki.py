import gpt_wrapper

# Configuration de l'API
gpt_wrapper.api_base = "http://mnlp-backend-lb-1062233132.eu-central-1.elb.amazonaws.com"
gpt_wrapper.api_key = ""

from gpt_wrapper.chat import Chat
from datasets import load_dataset
import json
import math

# ==== CONFIGURATION ====
DATASET_NAME = "OmarIDK/RAG_wiki_fil_ID_500"
SPLIT = "train"
BATCH_SIZE = 50
OUTPUT_FILE = "generated_questions_from_titles.json"

# Charger le dataset
dataset = load_dataset(DATASET_NAME)[SPLIT]
dataset = dataset.filter(lambda x: x["page_title"] is not None)

# Nouvelle session GPT
chat = Chat.create("STEM MCQA question gen")

instruction = (
    "You are helping train a RAG model for STEM MCQA questions. "
    "Given the following article titles with their IDs, generate a question for each that the article could help answer (not too obvious). "
    "Output format(json):\n\n"
    '[\n  {"id": 0, "page_title": "...", "question": "..."},\n  {"id": 1, "page_title": "...", "question": "..."},\n  ...\n]'
    "we are going to use (parsed = json.loads(response.content)) on the result so dont put json in front "
)

# Préparer les données
data = [{"id": row["id"], "page_title": row["page_title"]} for row in dataset]
n_batches = math.ceil(len(data) / BATCH_SIZE)
results = []

for i in range(n_batches):
    batch = data[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
    titles_text = "\n".join(f"{item['id']}. {item['page_title']}" for item in batch)
    prompt = f"{instruction}\n\nTitles:\n{titles_text}"

    try:
        response = chat.ask(prompt)
        print(response)
        parsed = json.loads(response.content)
        results.extend(parsed)

        budget_info = Chat.budget()
        used = budget_info["usage"]
        limit = budget_info["limit"]
        remaining = limit - used
        percent = used / limit * 100

        print(f"🧾 Budget utilisé : {used:,} / {limit:,} tokens ({percent:.2f}%)")
        print(f"🧮 Tokens restants : {remaining:,}")

        usage = response.to_dict().get("usage", {})
        print(f"✅ Batch {i+1}/{n_batches} | Tokens utilisés: {usage.get('total_tokens', 'N/A')}")

    except Exception as e:
        print(f"❌ Erreur au batch {i+1}: {e}")
        continue

# Sauvegarde finale
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"✅ {len(results)} questions générées et sauvegardées dans '{OUTPUT_FILE}'")
