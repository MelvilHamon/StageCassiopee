import os
import pandas as pd
from FlagEmbedding import BGEM3FlagModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# === CONFIGURATION ===
TOPIC_FILES = [
    "output/journal_topic/articles_with_topics_LesEchos.csv",
    "output/journal_topic/articles_with_topics_Monde.csv",
    "output/journal_topic/articles_with_topics_20min.csv",
]
OUTPUT_FILE = "output/journal_topic/interjournal_topic_similarities_semantic.csv"
SIMILARITY_THRESHOLD = 0.85

# === ÉTAPE 1 : CONSTRUIRE LES TEXTES REPRÉSENTATIFS DE CHAQUE TOPIC ===
topic_entries = []  # (journal, group_id, phrase)

for path in TOPIC_FILES:
    df = pd.read_csv(path)
    journal = df["journal"].iloc[0]

    # phrase représentative = concaténation de 3 titres
    topic_texts = df.groupby("group_id")["title"].apply(lambda x: ". ".join(x.dropna()[:3]))
    for group_id, phrase in topic_texts.items():
        if not isinstance(phrase, str) or len(phrase.strip()) < 10:
            continue
        topic_entries.append((journal, group_id, phrase))

# === ÉTAPE 2 : EMBEDDING GLOBAL DES PHRASES DE TOPIC ===
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
texts = [text for (_, _, text) in topic_entries]
embeddings = model.encode(texts, return_dense=True)


# Convert embeddings to numpy array if they are in a different format
if isinstance(embeddings, list) and isinstance(embeddings[0], dict) and "dense_vec" in embeddings[0]:
    embeddings = np.array([e["dense_vec"] for e in embeddings])
else:
    embeddings = np.array(embeddings)

# Robust conversion to 2D float array
if isinstance(embeddings, list):
    if len(embeddings) == 0:
        raise ValueError("Embeddings list is empty!")
    # Si embeddings est une liste de dicts avec 'dense_vec'
    if isinstance(embeddings[0], dict) and "dense_vec" in embeddings[0]:
        embeddings = np.stack([np.array(e["dense_vec"], dtype=np.float32) for e in embeddings])
    # Si embeddings est une liste de listes/np.ndarray
    elif isinstance(embeddings[0], (list, np.ndarray)):
        embeddings = np.stack([np.array(e, dtype=np.float32) for e in embeddings])
    else:
        raise ValueError(f"Unexpected element type in embeddings: {type(embeddings[0])}")
elif isinstance(embeddings, np.ndarray):
    if embeddings.ndim == 0 or embeddings.shape == ():
        raise ValueError("Embeddings array is 0-dimensional!")
    embeddings = embeddings.astype(np.float32)
else:
    raise ValueError(f"Unexpected embeddings type: {type(embeddings)}")

print("Type of embeddings:", type(embeddings))
print("Dtype of embeddings:", embeddings.dtype)
print("Shape of embeddings:", embeddings.shape)
print("First element:", embeddings[0])

# === ÉTAPE 3 : COMPARAISON COSINE ENTRE TOUS LES TOPICS ===
sim_matrix = cosine_similarity(embeddings)
rows = []

for i in range(len(topic_entries)):
    for j in range(i + 1, len(topic_entries)):
        journal1, tid1, _ = topic_entries[i]
        journal2, tid2, _ = topic_entries[j]
        if journal1 == journal2:
            continue  # on veut uniquement l'inter-journal
        score = sim_matrix[i, j]
        if score >= SIMILARITY_THRESHOLD:
            rows.append({
                "journal1": journal1,
                "topic1": tid1,
                "journal2": journal2,
                "topic2": tid2,
                "similarity": score
            })

# === SAUVEGARDE ===
df_sim = pd.DataFrame(rows)
df_sim.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Sauvegardé dans {OUTPUT_FILE} ({len(df_sim)} paires similaires)")
