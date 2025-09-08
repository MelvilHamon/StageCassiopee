import os
import pandas as pd
import numpy as np
from bertopic import BERTopic
from umap import UMAP
import hdbscan

OUTPUT_FOLDER = "output"
EMBEDDING_CACHE = os.path.join(OUTPUT_FOLDER, "embeddings_{lang}.npy")

# Hyperparamètres pour BERTopic
# Ces valeurs peuvent être ajustées en fonction de la taille et de la nature des données
MIN_ARTICLES_TOPIC = 50
MIN_SAMPLES_HDBSCAN = 10

def apply_topic_model(df, embeddings, lang):
    print(f"🧠 Entraînement de BERTopic pour {lang}...")
    umap_model = UMAP(n_neighbors=15, n_components=3, metric='cosine')
    hdbscan_model = hdbscan.HDBSCAN(min_cluster_size=MIN_ARTICLES_TOPIC, min_samples=MIN_SAMPLES_HDBSCAN)
    topic_model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model, verbose=True)
    topics, _ = topic_model.fit_transform(df["content"].fillna("").astype(str).tolist(), embeddings)

    topic_names = {
        tid: ", ".join([w for w, _ in topic_model.get_topic(tid)])
        for tid in topic_model.get_topics() if tid != -1
    }

    df["group_id"] = topics
    df["topic_name"] = df["group_id"].map(topic_names)

    model_path = os.path.join(OUTPUT_FOLDER, f"BERTopic_model_{lang}.zip")
    topic_model.save(model_path)
    print(f"✅ Modèle BERTopic sauvegardé dans {model_path}")

    df_filtered = df[df["group_id"] != -1].reset_index(drop=True)
    print(f"📦 Articles conservés après filtrage des outliers : {len(df_filtered)}")
    df_filtered.to_csv(os.path.join(OUTPUT_FOLDER, f"articles_with_topics_{lang}.csv"), index=False)

def main():
    for file in os.listdir(OUTPUT_FOLDER):
        if file.startswith("articles_") and file.endswith(".csv") and "with_topics" not in file:
            lang = file.split("_")[1].split(".")[0]
            df = pd.read_csv(os.path.join(OUTPUT_FOLDER, file))
            emb_path = EMBEDDING_CACHE.format(lang=lang)
            if not os.path.exists(emb_path):
                print(f"❌ Embedding non trouvé pour {lang}, saute...")
                continue
            embeddings = np.load(emb_path)
            apply_topic_model(df, embeddings, lang)

if __name__ == "__main__":
    main()
