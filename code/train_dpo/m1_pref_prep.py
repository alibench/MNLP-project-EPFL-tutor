import polars as pl
import json
import os

data_path = "data/m1_preference_data.json"
output_path = "data/m1_preference_data_dpo.parquet"

# Make sure output directory exists
os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(data_path, 'r') as f:
    data = json.load(f)

rows = []
for entry in data:
    qid = entry["question_id"]
    prompt = entry["question_body"]

    if "question_options" in entry:
        options = entry["question_options"]
        if isinstance(options, list):
            prompt += "\nOptions:\n" + "\n".join([f"- {opt}" for opt in options])

    for i, pref in enumerate(entry.get("preferences", [])):
        criteria = pref.get("ranking_criteria", {})
        correctness = criteria.get("correctness", None)
        if correctness is None or not all(k in pref for k in ["A", "B"]):
            continue
        overall = criteria.get("overall")
        if overall not in ["A", "B"]:
            continue
        chosen = pref[overall]
        rejected = pref["B"] if overall == "A" else pref["A"]
        rows.append({
            "id": f"epfl_{qid}_{i}",
            "prompt": prompt.strip(),
            "chosen": chosen.strip(),
            "rejected": rejected.strip(),
            "metadata": json.dumps(criteria)
        })

df_dpo = pl.DataFrame(rows)
df_dpo.write_parquet(output_path)
print(f"✅ Saved: {output_path}")
