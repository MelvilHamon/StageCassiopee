Projet réalisé lors de mon stage de recherche de 2ème année d'école d'ingé. 
Suite du projet Cassiopée (se référer au readme de l'autre projet pour en apprendre plus sur l'entièreté de notre démarche sur github cassiopée)

Je vais expliquer notre démarche et les difficultés rencontré. 

Après le scraping on a déterminé un score de polarisation sur le spectre politique. Mais ce score n'était pas suffisant, on voulait quelque chose de moins biaisé. On voulait alors calculer un score de similarité entre article et le plot au cours du temps pour voir s' il y avait un changement dans les données. Une polarisation dans le langage employé, un glissement dans la sémantique ou le vocabulaire utilisé pourrait être révélateur.

Cependant on ne peut pas comparer des articles qui n'ont rien à voir. On voulait alors associer à chaque article un topic pour ensuite ne comparer uniquement les articles d'un même topic.

On a alors pensé à utiliser un zéro-shot classifier avec une dizaine de topics. Mais c'était trop large et ne donnait pas grand chose avec beaucoup d'articles mal classés.

On s'est alors dirigé ver BERTopic embedding + UMAP + HDBSCAN pour sortir des clusters et récupérer des topics de cette manière.

J'ai d'abord essayé d'utiliser cette méthode seulement sur les Echos j'ai réussi à avoir des résultats. Les résultats étaient difficilement interprétables. Mon csv n'était pas assez fourni entre 2020 et 2025. Donc beaucoup de bruit dans cette période là et le reste n'y avait pas de tendance particulière comme on peut le voir dans results.

Ensuite j'ai essayé sur une plus grosse base de données en ajoutant les articles du Monde et du 20 min. J'ai aussi réalisé le même processus pour des articles de journaux anglais. En me disant qu'avec plus de données j'allais avoir moins de bruit et de meilleurs résultats.

Mais le problème que l'on a rencontré est que nos articles comme les scripts analyse nous en ont fait part. Les clusters n'arrivaient pas à réunir les trois journaux français sur lesquels je travaillais. Le 20 min était laissé sur le côté. peut être à cause de la syntaxe des articles ou le manque de vocabulaire. Ca c'est la partie pipeline scindé.

J'ai donc essayé une autre méthode qui consiste à embedder journal par journal pour appliquer BERTopic sur chaque journal donc espace d'embedding différents. Ensuite j'aimerai comparer les topics sortis entre les journaux . Ce que j'ai fait : comparer le centroïde des topics des Echos avec ceux du journal le monde. Si le score de similarités entre les deux centroïdes étaient suffisamment important un treshold de 0.8 ou 0.7 alors j'associe les deux topics.

Le problème rencontré ici est qu'un treshold de 0.8 isolé les journaux dans leur topics je réussissais à sortir que deux topics avec 2 journaux différents sinon les journaux étaient isolés dans leur topics. Un threshold trop bas regroupait des articles avec des thème diamétralement différents et donc allait fausser les données.

J’ai voulu alors appliquer BERTopic directement sur le nom du thème...

J’ai fait un requirements.txt c’est pour télécharger les dépendances : 
pip install -r requirements.txt
Il y a un environnement virtuel cassiope.venv 
commande : source cassiope.venv/bin/activate 
Si vous voulez un environnement virtuel qui soit adapté à ce projet. 

