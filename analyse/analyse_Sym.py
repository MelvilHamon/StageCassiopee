import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import defaultdict

df = pd.read_csv("Bertopic_Echos_with_similarity.csv")

# === Préparation pour visualisation ===
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"])
df = df[df["group_id"].between(1,5)]
df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()

grouped = df.groupby(["month", "group_id"])["similarity_mean"].mean().reset_index()

# === Tracé de la courbe ===
plt.figure(figsize=(14, 6))
sns.lineplot(data=grouped, x="month", y="similarity_mean", hue="group_id", palette="tab10")
plt.title("Évolution de la similarité moyenne intra-topic dans le temps (topics 1 à 15)")
plt.xlabel("Date")
plt.ylabel("Similarité moyenne (cohérence du discours)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("similarity_evolution_Echos.png")




