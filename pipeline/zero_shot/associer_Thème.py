import pandas as pd

# Charger le fichier
df = pd.read_csv("sample_100.csv")
df["label"] = ""

# Liste des thèmes
themes = [
    "Vie politique et institutions",
    "Société, identités et débats culturels",
    "Économie et politiques économiques",
    "Justice, affaires et éthique publique",
    "Relations internationales et diplomatie",
    "Sécurité, terrorisme et défense",
    "Migrations et frontières",
    "Environnement et transition écologique",
    "Éducation, recherche, santé publique",
    "Culture, médias et société civile"
]

# Mapping des thèmes pour saisie rapide
theme_map = {str(i+1): theme for i, theme in enumerate(themes)}

# Afficher les options
def show_options():
    print("\nChoisis un thème :")
    for k, v in theme_map.items():
        print(f"{k}. {v}")

# Boucle de labellisation
n = 20  # Nombre d’articles à labelliser
for i in range(n):
    print("\n" + "="*50)
    print(f"Article {i+1}")
    print("Titre :", df.iloc[i]["title"])
    print("Description :", df.iloc[i]["description"])
    print("Contenu :", df.iloc[i]["content"][:500], "...")  # Tronqué pour lisibilité
    show_options()

    choice = input("Numéro du thème : ")
    while choice not in theme_map:
        print("Choix invalide.")
        choice = input("Numéro du thème : ")

    df.at[i, "label"] = theme_map[choice]

# Sauvegarder le fichier labellisé
df[:n].to_csv("articles_theme.csv", index=False)
print("\n✅ Sauvegardé dans 'articles_theme.csv'")
