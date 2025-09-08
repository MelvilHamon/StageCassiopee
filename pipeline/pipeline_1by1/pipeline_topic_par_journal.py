import os
import pandas as pd
import numpy as np
from bertopic import BERTopic
from umap import UMAP
import hdbscan
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict

# === CONFIG ===
EMBEDDING_MODEL = "sentence-transformers/LaBSE"
EMBEDDING_CACHE = "output/embeddings/embeddings_{journal}.npy"
OUTPUT_FOLDER = "output"
MIN_ARTICLES_TOPIC = 30
MIN_SAMPLES_HDBSCAN = 10

# === CHARGEMENT DES DONNÉES ===
def load_csv_by_journal(csv_infos):
    dataframes = {}
    for path, lang in csv_infos:
        df = pd.read_csv(path)
        df["lang"] = lang
        journal = Path(path).stem
        df["journal"] = journal
        dataframes[journal] = df
    return dataframes

# === EMBEDDINGS ===
class CustomEmbedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts, journal):
        path = EMBEDDING_CACHE.format(journal=journal)
        if os.path.exists(path):
            print(f"✅ Embeddings chargés depuis {path}")
            return np.load(path)
        print(f"⚙️ Génération des embeddings pour {journal}")
        embeddings = self.model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
        np.save(path, embeddings)
        return embeddings

# === TOPIC MODELING ===
def apply_bertopic(df, embeddings, journal):
    print(f"🧠 Topic modeling pour {journal}")
    umap_model = UMAP(n_neighbors=15, n_components=3, metric="cosine")
    hdbscan_model = hdbscan.HDBSCAN(min_cluster_size=MIN_ARTICLES_TOPIC, min_samples=MIN_SAMPLES_HDBSCAN)
    topic_model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model, verbose=True)
    topics, _ = topic_model.fit_transform(df["content"].astype(str).tolist(), embeddings)

    topic_names = {
        tid: ", ".join([w for w, _ in topic_model.get_topic(tid)])
        for tid in topic_model.get_topics() if tid != -1
    }

    df["group_id"] = topics
    df["topic_name"] = df["group_id"].map(topic_names)
    df = df[df["group_id"] != -1].reset_index(drop=True)

    topic_model.save(os.path.join(OUTPUT_FOLDER, f"BERTopic_model_{journal}.zip"))
    df.to_csv(os.path.join(OUTPUT_FOLDER, f"articles_with_topics_{journal}.csv"), index=False)
    print(f"✅ Topics sauvegardés pour {journal} ({len(df)} articles)")
    return df, topic_model

# === COMPARAISON INTER-JOURNAUX ===
def compare_topics_between_journals(models_by_journal):
    print("\n📊 Comparaison inter-journaux (cosine similarity entre centroids de topics)")
    comparisons = []
    journals = list(models_by_journal.keys())
    for i in range(len(journals)):
        for j in range(i+1, len(journals)):
            j1, j2 = journals[i], journals[j]
            tm1, tm2 = models_by_journal[j1], models_by_journal[j2]
            for tid1 in tm1.get_topics():
                if tid1 == -1 or not tm1.get_topic(tid1): continue
                emb1 = tm1.topic_embeddings_[tid1]
                for tid2 in tm2.get_topics():
                    if tid2 == -1 or not tm2.get_topic(tid2): continue
                    emb2 = tm2.topic_embeddings_[tid2]
                    sim = cos_sim(emb1, emb2).item()
                    comparisons.append({
                        "journal1": j1, "topic1": tid1,
                        "journal2": j2, "topic2": tid2,
                        "similarity": sim
                    })
    comp_df = pd.DataFrame(comparisons)
    comp_df.to_csv(os.path.join(OUTPUT_FOLDER, "interjournal_topic_similarities.csv"), index=False)
    print("✅ Fichier de comparaison sauvegardé.")

# === PIPELINE ===
def main(csv_infos):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    dfs_by_journal = load_csv_by_journal(csv_infos)
    embedder = CustomEmbedder()

    models_by_journal = {}
    for journal, df in dfs_by_journal.items():
        texts = df["content"].fillna("").astype(str).tolist()
        embeddings = embedder.encode(texts, journal)
        df_topics, model = apply_bertopic(df, embeddings, journal)
        models_by_journal[journal] = model

    compare_topics_between_journals(models_by_journal)

if __name__ == "__main__":
    csv_infos = [
        ("./ProjetCassiope/csvfile/articles/LesEchos2015-2025_recalé.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/articles_monde_formatted_cleaned.csv", "fr"),
        ("./ProjetCassiope/csvfile/articles/article_20min_cleaned_renamed.csv", "fr"),
    ]
    main(csv_infos)
