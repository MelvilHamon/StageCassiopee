import pandas as pd

# === CONFIGURATION ===
csv_path = "output/articles_with_topics_fr.csv"  # à adapter si besoin

# === CHARGEMENT DES DONNÉES ===
df = pd.read_csv(csv_path)

# Ajout de la colonne quarter si absente
if "quarter" not in df.columns:
    def get_quarter(date_str):
        try:
            date = pd.to_datetime(date_str, errors="coerce")
            if pd.isna(date):
                return None
            return f"Q{(date.month-1)//3 + 1}-{date.year}"
        except:
            return None
    df["quarter"] = df["date"].map(get_quarter)

# Filtrage (on enlève les outliers si ce n'est pas déjà fait)
df = df[df["group_id"] != -1]

# === STATISTIQUES ===

# 1. Nombre d'articles par topic et journal
topic_journal_count = df.groupby(["group_id", "journal"]).size().reset_index(name="n_articles")

# 2. Nombre d'articles par topic et trimestre
topic_quarter_count = df.groupby(["group_id", "quarter"]).size().reset_index(name="n_articles")

# 3. Nombre moyen de topics par trimestre
topics_per_quarter = df.groupby("quarter")["group_id"].nunique().reset_index(name="n_topics")

# 4. Nombre de journaux par topic
journaux_par_topic = df.groupby("group_id")["journal"].nunique().reset_index(name="n_journaux")

# === AFFICHAGE ===
print("\n📊 Nombre d'articles par topic et journal :")
print(topic_journal_count.sort_values(by="n_articles", ascending=False).head(10))

print("\n📈 Nombre d'articles par topic et trimestre :")
print(topic_quarter_count.sort_values(by="n_articles", ascending=False).head(10))

print("\n📅 Nombre moyen de topics par trimestre :")
print(topics_per_quarter)

print("\n📰 Nombre de journaux impliqués par topic :")
print(journaux_par_topic.sort_values(by="n_journaux", ascending=False))
