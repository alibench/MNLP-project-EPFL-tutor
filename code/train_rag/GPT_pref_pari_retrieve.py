import json
import random

# === Charger le JSON ===
with open("ton_fichier.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# === Extraire les triples désirés ===
result = []
for item in data:
    preferences = item.get("preferences", [])
    if not preferences:
        continue  # ignorer s'il n'y a pas de preferences

    chosen_pref = random.choice(preferences)
    overall = chosen_pref.get("ranking_criteria", {}).get("overall", "")
    
    if overall == "A":
        final_answer = chosen_pref.get("A", "")
    elif overall == "B":
        final_answer = chosen_pref.get("B", "")
    else:
        continue  # on ignore si le choix est ambigu ou manquant

    result.append({
        "question_body": item.get("question_body", ""),
        "question_answer": item.get("question_answer", ""),
        "answer": final_answer
    })

# === Sauvegarder le résultat ===
with open("preference_pairs_processed.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print(f"✅ Fichier généré avec {len(result)} paires de préférences.")
