import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === CONFIGURATION ===
csv_path = "output/cos_sim_moyen_inter_jounaux_en.csv"  # Remplace par ton vrai chemin si besoin
max_topics = 2                     # Limite au top 10 topic_id

# === CHARGEMENT DES DONNÉES ===
df = pd.read_csv(csv_path)

# Calcul de la moyenne de similarité par topic et trimestre
agg_df = df.groupby(["topic_id", "quarter"])["similarity"].mean().reset_index()

# Ajout d’un ordre temporel pour trier les trimestres
agg_df["quarter_order"] = agg_df["quarter"].apply(
    lambda x: int(x.split("-")[1]) * 4 + int(x[1]) if "-" in x else -1
)

# Limitation aux N premiers topic_id triés
top_topics = agg_df["topic_id"].sort_values().unique()[:max_topics]
agg_df = agg_df[agg_df["topic_id"].isin(top_topics)]

# Tri final
agg_df = agg_df.sort_values(["topic_id", "quarter_order"])

# === PLOT ===
plt.figure(figsize=(14, 6))
sns.set(style="whitegrid")

for topic in top_topics:
    topic_data = agg_df[agg_df["topic_id"] == topic]
    plt.plot(topic_data["quarter"], topic_data["similarity"], marker='o', label=f"Topic {topic}")

plt.title("Évolution de la similarité inter-journaux (Top 10 topics)")
plt.xlabel("Trimestre")
plt.ylabel("Similarité moyenne")
plt.xticks(rotation=45)
plt.legend(title="Topic", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

# === SAUVEGARDE ===
plt.savefig("results/evolution_similarite_Daily_NYT_top5.png")
plt.show()
