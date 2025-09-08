from FlagEmbedding import BGEM3FlagModel
import numpy as np

# 1. Charger le modèle
model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)

# 2. Préparer les deux articles à comparer
article1 = "Le gouvernement a publié un rapport sur la réforme du travail."
article2 = "Un document officiel du gouvernement détaille les changements de la politique du travail."

# 3. Générer les embeddings et scores de similarité
res = model.similarity(
    [article1],
    [article2],
    return_dense=True,
    return_sparse=True,
    return_colbert=True
)

# 4. Récupération des scores
dense_score = res['dense'][0, 0].item()
sparse_score = res['sparse'][0, 0].item()
colbert_score = res['colbert'][0, 0].item()

print("Scores de similarité entre article1 et article2 :")
print(f"• Dense (sémantique)        : {dense_score:.4f}")
print(f"• Sparse (lexical learned) : {sparse_score:.4f}")
print(f"• Multi-vecteurs (ColBERT): {colbert_score:.4f}")

# 5. Score combiné (hybride)
hybrid_score = dense_score * 0.5 + sparse_score * 0.3 + colbert_score * 0.2
print(f"• Score hybride pondéré     : {hybrid_score:.4f}")
