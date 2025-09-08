import pandas as pd

def sample_csv(file_path, n=100, output_path=None, random_state=42):
    df = pd.read_csv(file_path)
    sample_df = df.sample(n=n, random_state=random_state)

    if output_path:
        sample_df.to_csv(output_path, index=False)
        print(f"Échantillon sauvegardé dans {output_path}")
    
    return sample_df


# Exemple d’utilisation
#sample = sample_csv("./ProjetCassiope/csvfile/LesEchos2015-2025_recalé.csv", n=100, output_path="sample_100.csv")





# Lire le CSV sans tenir compte des noms de colonnes existants
merged_df = pd.read_csv("/home/hamon/Documents/Melvil/projet/Cassiopée/output/journal_topic/articles_with_merged_topics.csv", header=0)

      
'''print("Colonnes du DataFrame fusionné :", df.columns)

print("Exemple de données :")
print(df[["topic_global_id", "group_id", "topic_name"]].head(5))

print("Nombre total de lignes :", len(df))
print("Nombre de topic uniques :", df['topic_global_id'].nunique())'''


from collections import defaultdict

def analyser_topics(merged_df, topic_global_id_inspect=None):
    # 1. Répartition des topics globaux par nombre de journaux
    topic_journal_map = merged_df.groupby("topic_global_id")["journal"].nunique()
    
    # Comptage
    counts = topic_journal_map.value_counts().sort_index()
    print("📊 Répartition des topics globaux selon le nombre de journaux impliqués :")
    for n_journaux, count in counts.items():
        print(f"  • {count} topics dans {n_journaux} journal(s)")

    print(f"\n🔎 Nombre total de topics globaux : {topic_journal_map.shape[0]}")
    
    # 2. Détail sur un topic global spécifique
    if topic_global_id_inspect is not None:
        print(f"\n=== Détail du topic_global_id = {topic_global_id_inspect} ===")
        df_topic = merged_df[merged_df["topic_global_id"] == topic_global_id_inspect]

        groupings = df_topic.groupby(["journal", "group_id", "topic_name"]).size().reset_index(name="nb_articles")
        for _, row in groupings.iterrows():
            print(f"• [{row['journal']}] group_id {row['group_id']} → {row['topic_name']}({row['nb_articles']} articles)")

import matplotlib.pyplot as plt

def plot_topic_journal_distribution(merged_df):
    topic_journal_map = merged_df.groupby("topic_global_id")["journal"].nunique()
    counts = topic_journal_map.value_counts().sort_index()

    counts.plot(kind='bar')
    plt.title("Nombre de topics par nombre de journaux couverts")
    plt.xlabel("Nombre de journaux")
    plt.ylabel("Nombre de topics globaux")
    plt.show()


# Utilisation sur ton fichier final
analyser_topics(merged_df)

# Pour inspecter en détail le topic_global_id = 1
#analyser_topics(merged_df, topic_global_id_inspect=1)
