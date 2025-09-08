from sentence_transformers import SentenceTransformer
import pandas as pd
from bertopic import BERTopic
from umap import UMAP
import hdbscan
import numpy as np
import os

# 1. Wrapper embedding model
class CustomEmbeddingModel:
    def __init__(self, model_name="sentence-transformers/LaBSE"):
        self.model = SentenceTransformer(model_name)

    def encode(self, documents, **kwargs):
        return self.model.encode(
            documents,
            show_progress_bar=True,
            convert_to_numpy=True,
            **kwargs
        )

# 2. Chargement des données
df = pd.read_csv("./ProjetCassiope/csvfile/LesEchos2015-2025_recalé.csv")
texts = df["content"].fillna("").astype(str).tolist()

# 3. Génération (ou chargement) des embeddings
embedding_file = "embeddings_LaBSE_echos.npy"
embedding_model = CustomEmbeddingModel()

if os.path.exists(embedding_file):
    print(f"Chargement des embeddings depuis {embedding_file}")
    embeddings = np.load(embedding_file)
else:
    print("Génération des embeddings...")
    embeddings = embedding_model.encode(texts, batch_size=64)  # batch_size optionnel mais utile
    np.save(embedding_file, embeddings)
    print(f"Embeddings sauvegardés dans {embedding_file}")

# 4. UMAP & HDBSCAN configs
umap_model = UMAP(n_neighbors=15, n_components=5, metric='cosine')
hdbscan_model = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=10, metric='euclidean')

# 5. Entraînement BERTopic
topic_model = BERTopic(
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    verbose=True
)

topics, probs = topic_model.fit_transform(texts, embeddings=embeddings)

# 6. Récupération des noms de topics
topic_info = topic_model.get_topic_info()
print(topic_info.head())

topic_names = {
    topic_id: ", ".join([word for word, _ in topic_model.get_topic(topic_id)])
    for topic_id in topic_model.get_topics().keys()
    if topic_id != -1
}

df["group_id"] = topics
df["topic_name"] = df["group_id"].map(topic_names)

# 7. Sauvegarde des résultats
df.to_csv("Bertopic_Echos.csv", index=False)
topic_model.save("Bertopic_model_echos")
print("Résultats et modèle sauvegardés avec succès.")
