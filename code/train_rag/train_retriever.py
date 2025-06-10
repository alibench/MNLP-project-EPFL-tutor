
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from huggingface_hub import login

# === CONFIGURATION ===
HF_TOKEN = ""  # Remplace par ton token HuggingFace
DATASET_NAME = "OmarIDK/question_doc_final_negatif"
OUTPUT_DIR = ""
PUSH_NAME = ""

# === Connexion Hugging Face
login(token=HF_TOKEN)

# === Charger le dataset
dataset = load_dataset(DATASET_NAME)
train_data = dataset["train"]

# === Transformer en liste d'exemples pour TripletLoss
train_examples = [
    InputExample(texts=[ex["question"], ex["doc"], ex["doc_negatif"]])
    for ex in train_data
]

# === Charger le modèle SentenceTransformer
model = SentenceTransformer("thenlper/gte-small")

# === Préparer le DataLoader et la Loss
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)
train_loss = losses.TripletLoss(model=model)

# === Entraînement
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=3,
    warmup_steps=10,
    output_path=OUTPUT_DIR
)

print(f"✅ Modèle entraîné sauvegardé dans : {OUTPUT_DIR}")

# === Push vers Hugging Face Hub
model.push_to_hub(PUSH_NAME)
print(f"📤 Modèle pushé sur Hugging Face : {PUSH_NAME}")
