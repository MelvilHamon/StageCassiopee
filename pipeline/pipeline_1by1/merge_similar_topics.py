import os
import pandas as pd
from collections import defaultdict
import networkx as nx

# === CONFIGURATION ===
SIMILARITY_FILE = "output/journal_topic/interjournal_topic_similarities.csv"
TOPIC_FILES = [
    "output/journal_topic/articles_with_topics_LesEchos.csv",
    "output/journal_topic/articles_with_topics_Monde.csv",
    "output/journal_topic/articles_with_topics_20min.csv",
]
OUTPUT_FILE = "output/journal_topic/articles_with_merged_topics.csv"
SIMILARITY_THRESHOLD = 0.75 # à ajuster selon les observations

# === ÉTAPE 1 : CONSTRUIRE LES GROUPES DE TOPICS SIMILAIRES ===
sim_df = pd.read_csv(SIMILARITY_FILE)
sim_df = sim_df[sim_df["similarity"] >= SIMILARITY_THRESHOLD]

# Graphe de connexité entre topics (journal, topic_id)
G = nx.Graph()
for _, row in sim_df.iterrows():
    n1 = (row["journal1"], row["topic1"])
    n2 = (row["journal2"], row["topic2"])
    G.add_edge(n1, n2)

# Identifier les composantes connexes (topics similaires)
components = list(nx.connected_components(G))
topic_cluster_map = {}
for cluster_id, comp in enumerate(components):
    for node in comp:
        topic_cluster_map[node] = cluster_id

# === ÉTAPE 2 : CHARGER LES ARTICLES ET ATTRIBUER topic_global_id ===
all_articles = []
for path in TOPIC_FILES:
    df = pd.read_csv(path)
    journal = df["journal"].iloc[0]
    df["topic_global_id"] = df["group_id"].apply(
        lambda tid: topic_cluster_map.get((journal, tid), f"{journal}#{tid}")
    )
    all_articles.append(df)

merged_df = pd.concat(all_articles, ignore_index=True)

# === ÉTAPE 3 : SAUVEGARDE FINALE ===
merged_df.to_csv(OUTPUT_FILE, index=False)
print(f"✅ Fichier fusionné sauvegardé : {OUTPUT_FILE}")
print("Colonnes : topic_global_id, journal, topic_name, content, date, etc.")
