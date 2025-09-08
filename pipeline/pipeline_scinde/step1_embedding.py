import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/LaBSE"
OUTPUT_FOLDER = "output"
EMBEDDING_CACHE = os.path.join(OUTPUT_FOLDER, "embeddings_{lang}.npy")

class CustomEmbeddingModel:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, lang):
        path = EMBEDDING_CACHE.format(lang=lang)
        if os.path.exists(path):
            print(f"✅ Embeddings déjà générés : {path}")
            return
        print(f"⚙️ Génération des embeddings pour langue : {lang}")
        embeddings = self.model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
        np.save(path, embeddings)
        print(f"✅ Embeddings sauvegardés dans {path}")

def load_and_concat_csv(csv_infos):
    dfs = []
    for path, lang in tqdm(csv_infos, desc="📁 Chargement des fichiers CSV"):
        df = pd.read_csv(path)
        df["journal"] = Path(path).stem
        df["lang"] = lang
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def main(csv_infos):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    df = load_and_concat_csv(csv_infos)
    df.to_csv(os.path.join(OUTPUT_FOLDER, "articles_all.csv"), index=False)
    for lang, subdf in df.groupby("lang"):
        embedder = CustomEmbeddingModel()
        texts = subdf["content"].fillna("").astype(str).tolist()
        embedder.encode(texts, lang)
        subdf.to_csv(os.path.join(OUTPUT_FOLDER, f"articles_{lang}.csv"), index=False)

if __name__ == "__main__":
    csv_infos = [
        ("./ProjetCassiope/csvfile/articles/LesEchos2015-2025_recalé.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/articles_monde_formatted_cleaned.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/article_20min_cleaned.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/article_daily_cleaned.csv", "en"),
        ("./ProjetCassiope/csvfile/articles/article_nyt_cleaned.csv", "en"),
    ]
    main(csv_infos)
