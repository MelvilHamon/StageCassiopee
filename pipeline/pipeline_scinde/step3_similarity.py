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

def compute_similarity(df, embeddings, lang):
    print(f"📊 Calcul des similarités pour {lang}...")
    df["quarter"] = df["date"].map(get_quarter)
    df = df.dropna(subset=["quarter", "group_id"])
    
    sim_rows = []
    grouped = df.groupby(["group_id", "quarter"])

    for (topic_id, quarter), subdf in tqdm(grouped, desc="🔍 Similarité intra-topic/quarter"):
        indices_by_journal = defaultdict(list)
        for idx, journal in zip(subdf.index, subdf["journal"]):
            indices_by_journal[journal].append(idx)

        journals = list(indices_by_journal.keys())
        for j1 in journals:
            for j2 in journals:
                if j1 > j2: continue 
                for idx1 in indices_by_journal[j1]:
                    for idx2 in indices_by_journal[j2]:
                        date1 = pd.to_datetime(df.at[idx1, "date"], errors="coerce")
                        date2 = pd.to_datetime(df.at[idx2, "date"], errors="coerce")
                        if pd.isna(date1) or pd.isna(date2) or abs((date1 - date2).days) > 15:
                            continue
                        sim = cos_sim(embeddings[idx1], embeddings[idx2]).item()
                        sim_rows.append({
                            "topic_id": topic_id,
                            "quarter": quarter,
                            "idx1": idx1,
                            "idx2": idx2,
                            "journal1": j1,
                            "journal2": j2,
                            "similarity": sim
                        })

    sim_df = pd.DataFrame(sim_rows)
    sim_df.to_csv(os.path.join(OUTPUT_FOLDER, f"cos_sim_{lang}.csv"), index=False)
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
            compute_similarity(df, embeddings, lang)

if __name__ == "__main__":c
    main()
