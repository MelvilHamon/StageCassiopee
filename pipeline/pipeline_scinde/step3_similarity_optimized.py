import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from sentence_transformers.util import cos_sim

OUTPUT_FOLDER = "output"
EMBEDDING_CACHE = os.path.join(OUTPUT_FOLDER, "embeddings_{lang}.npy")

def get_quarter(date_str):
    try:
        date = pd.to_datetime(date_str, errors="coerce")
        if pd.isna(date):
            return None
        return f"Q{(date.month-1)//3 + 1}-{date.year}"
    except:
        return None

def compute_groupwise_similarity(df, embeddings, lang):
    print(f"📊 Calcul des similarités inter-journaux (agrégées) pour {lang}...")
    df["quarter"] = df["date"].map(get_quarter)
    df = df.dropna(subset=["quarter", "group_id"])

    sim_rows = []
    grouped = df.groupby(["group_id", "quarter"])

    for (topic_id, quarter), subdf in tqdm(grouped, desc="🔍 Similarité (moyenne embeddings par journal)"):
        indices_by_journal = defaultdict(list)

        for idx, journal in zip(subdf.index, subdf["journal"]):
            indices_by_journal[journal].append(idx)

        journals = list(indices_by_journal.keys())
        for i in range(len(journals)):
            for j in range(i+1, len(journals)):
                j1, j2 = journals[i], journals[j]
                idxs1 = indices_by_journal[j1]
                idxs2 = indices_by_journal[j2]

                # Limiter à 10 articles centrés sur la médiane temporelle
                dates1 = pd.to_datetime(df.loc[idxs1, "date"], errors="coerce")
                dates2 = pd.to_datetime(df.loc[idxs2, "date"], errors="coerce")
                center_date1 = dates1.median()
                center_date2 = dates2.median()
                idxs1 = [idx for idx in idxs1 if abs((pd.to_datetime(df.at[idx, "date"]) - center_date1).days) <= 15][:10]
                idxs2 = [idx for idx in idxs2 if abs((pd.to_datetime(df.at[idx, "date"]) - center_date2).days) <= 15][:10]

                if not idxs1 or not idxs2:
                    continue

                emb1 = embeddings[idxs1].mean(axis=0)
                emb2 = embeddings[idxs2].mean(axis=0)
                sim = cos_sim(emb1, emb2).item()

                sim_rows.append({
                    "topic_id": topic_id,
                    "quarter": quarter,
                    "journal1": j1,
                    "journal2": j2,
                    "similarity": sim
                })

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(os.path.join(OUTPUT_FOLDER, f"cos_sim_moyen_inter_jounaux_{lang}.csv"), index=False)
    print(f"✅ Similarités sauvegardées dans cos_sim_{lang}.csv")

def main():
    for file in os.listdir(OUTPUT_FOLDER):
        if file.startswith("articles_with_topics_") and file.endswith(".csv"):
            lang = file.split("_")[-1].split(".")[0]
            df = pd.read_csv(os.path.join(OUTPUT_FOLDER, file))
            emb_path = EMBEDDING_CACHE.format(lang=lang)
            if not os.path.exists(emb_path):
                print(f"❌ Embedding non trouvé pour {lang}, saute...")
                continue
            embeddings = np.load(emb_path)
            compute_groupwise_similarity(df, embeddings, lang)

if __name__ == "__main__":
    main()
