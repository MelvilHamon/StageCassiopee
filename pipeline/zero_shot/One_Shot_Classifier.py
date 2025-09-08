from transformers import pipeline
import pandas as pd
from tqdm import tqdm

# Charger les données
df = pd.read_csv("sample_100.csv")
df["label"] = ""

# Initialiser le pipeline zero-shot
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# Liste des thèmes
candidate_labels = [
    "Vie politique et institutions",
    "Société, identités et débats culturels",
    "Économie et politiques économiques",
    "Justice, affaires et éthique publique",
    "Relations internationales et diplomatie",
    "Sécurité, terrorisme et défense",
    "Migrations et frontières",
    "Environnement et transition écologique",
    "Éducation, recherche, santé publique",
    "Culture, médias et société civile",
    "Résultats sportifs et compétitions",
]

# Boucle de classification
results = []
for i, row in tqdm(df.iterrows(), total=len(df)):
    # Utiliser description, ou fallback vers début du contenu
    if pd.isna(row["description"]) or len(str(row["description"]).strip()) < 10:
        text = str(row["content"])[:512]
    else:
        text = str(row["description"])[:512]

    # Appliquer la classification
    # Je sais pas si tu veuux plusieurs labels par articles
    output = classifier(text, candidate_labels, multi_label=True)

    # Garder les labels au-dessus d'un seuil (ex. 0.5)
    selected_labels = [label for label, score in zip(output["labels"], output["scores"]) if score > 0.5]

    df.at[i, "label"] = "; ".join(selected_labels)

# Sauvegarde du résultat
df.to_csv("articles_oneshot_description.csv", index=False)
print("✅ Fichier sauvegardé dans articles_oneshot_description.csv")
