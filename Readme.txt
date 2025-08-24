Introduction au projet : NLP Sentiment Analysis sur IMDb

Dans ce projet, je souhaite construire un modèle de Natural Language Processing (NLP) capable de prédire le sentiment des critiques de films. L’objectif est de classer chaque critique comme positive ou négative.

J’ai choisi ce projet pour plusieurs raisons :

Montrer que je maîtrise les techniques de NLP classiques, comme le prétraitement du texte, la vectorisation et l’entraînement de modèles.

Créer un pipeline complet, depuis les données brutes jusqu’aux prédictions sur de nouvelles phrases.

Démontrer ma capacité à analyser, visualiser et modéliser des données textuelles de manière professionnelle.

Le dataset que j’utilise est celui des IMDb Movie Reviews fourni par Stanford :

Les données sont organisées en dossiers train et test, chacun contenant les sous-dossiers pos et neg.

Chaque fichier texte correspond à une critique de film.

Comme les fichiers ne contiennent pas directement de label numérique, j’ai créé un DataFrame avec trois colonnes :

review : le texte de la critique

sentiment : "pos" ou "neg"

label : 1 pour positif, 0 pour négatif

Voici le pipeline que j’ai mis en place pour ce projet :

Préparation des données : lecture des fichiers et création des DataFrames train et test.

Analyse exploratoire : visualisation de la répartition des classes, longueur des critiques, nuage de mots.

Prétraitement du texte : mise en minuscules, suppression des stopwords, nettoyage du texte.

Vectorisation : transformation des textes en vecteurs numériques avec TF-IDF.

Entraînement du modèle : Naive Bayes (et éventuellement d’autres modèles).

Évaluation : mesure de la précision, matrice de confusion et classification report.

Prédiction sur de nouvelles phrases : tester le modèle sur des exemples personnalisés.

Sauvegarde du modèle : pour pouvoir le réutiliser dans d’autres projets ou applications.