import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from pathlib import Path

# === CONFIGURATION ===
EMBEDDING_MODEL = "sentence-transformers/LaBSE"
OUTPUT_FOLDER = "output/embeddings"
EMBEDDING_CACHE = os.path.join(OUTPUT_FOLDER, "embeddings_{journal}.npy")

def load_csv(path, lang):
    df = pd.read_csv(path)
    df["journal"] = Path(path).stem
    df["lang"] = lang
    return df

class CustomEmbedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, journal):
        path = EMBEDDING_CACHE.format(journal=journal)
        if os.path.exists(path):
            print(f"✅ Embeddings déjà présents pour {journal} ({path})")
            return
        print(f"⚙️ Génération des embeddings pour {journal}")
        embeddings = self.model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
        np.save(path, embeddings)
        print(f"✅ Embeddings sauvegardés dans {path}")

def main(csv_infos):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    embedder = CustomEmbedder()

    for path, lang in csv_infos:
        df = load_csv(path, lang)
        journal = df["journal"].iloc[0]
        texts = df["content"].fillna("").astype(str).tolist()
        embedder.encode(texts, journal)

if __name__ == "__main__":
    csv_infos = [
        ("./ProjetCassiope/csvfile/articles/LesEchos2015-2025_recalé.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/articles_monde_formatted_cleaned.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/article_20min_cleaned_renamed.csv", "fr"),
      
    ]
    main(csv_infos)
