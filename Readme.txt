NLP Sentiment Analysis - IMDb Movie Reviews
Description

Dans ce projet, j’ai construit un modèle de Natural Language Processing (NLP) pour effectuer une analyse de sentiment sur les critiques de films IMDb.
L’objectif était de prédire si une critique est positive ou négative, en utilisant un modèle de Naive Bayes avec un prétraitement complet du texte.

Objectifs

Prétraiter et nettoyer les données textuelles (tokenization, suppression des stopwords, stemming).

Convertir les textes en matrice de caractéristiques avec CountVectorizer.

Entraîner un modèle de classification Naive Bayes.

Évaluer le modèle sur le jeu de test avec précision, rappel, f1-score et accuracy.

Tester le modèle sur des phrases écrites manuellement.

Visualiser les données et le vocabulaire important.

Structure du projet
nlp-sentiment-analysis/
│
├─ data/               # Dataset IMDb
│  └─ aclImdb/
│
├─ models/             # Modèles sauvegardés
├─ images/             # Plots et visualisations
├─ src/                # Scripts Python
├─ README.md           # Ce fichier

Résultats
Aperçu des données
review	sentiment	label
Bromwell High is a cartoon comedy...	pos	1
Homelessness (or Houselessness...)	pos	1
Brilliant over-acting by Lesley Ann Warren...	pos	1

Distribution des classes :

Positives : 12 500

Négatives : 12 500

Modèle et performance

Modèle utilisé : Naive Bayes

Taille du vocabulaire : 5000

Accuracy sur le test : 84,2%

Classification report :

              precision    recall  f1-score   support
           0       0.83      0.86      0.84     12500
           1       0.85      0.83      0.84     12500

Tests manuels
Texte	Sentiment prédit
I absolutely loved this movie! The acting was amazing...	Positif
This was the worst film I have ever seen. Totally boring...	Négatif
The movie had some good moments, but overall it was disappointing.	Négatif
Visualisations

Nuages de mots pour les critiques positives et négatives

Histogrammes de distribution des sentiments

Exemple de tokenisation et nettoyage du texte

(Les images sont disponibles dans le dossier images/)




Instructions pour utiliser le projet

Cloner le dépôt :

git clone https://github.com/Oussama-Sahli/nlp-sentiment-analysis.git


Installer les dépendances :

pip install -r requirements.txt


Exécuter le script principal :

python src/main.py


Tester le modèle avec vos propres phrases :

from src.predict import predict_sentiment
predict_sentiment("Votre phrase ici")

Comment j’ai mis le projet sur GitHub via Anaconda Prompt

Aller dans le dossier du projet :

cd "C:\Users\osahl\Documents\Git_hub_Oussama\nlp-sentiment-analysis"


Initialiser Git et configurer l’utilisateur :

git init
git config --global user.name "Oussama-Sahli"
git config --global user.email "oussama.sahli.personal@gmail.com"


Ajouter le dépôt distant :

git remote add origin https://github.com/Oussama-Sahli/nlp-sentiment-analysis.git
git remote -v  # Vérifier le remote


Ajouter tous les fichiers et faire un commit :

git add .
git commit -m "Premier projet NLP : analyse de sentiment IMDb avec Naive Bayes"


Pousser sur GitHub :

git branch -M main
git push -u origin main


Git a ouvert le navigateur pour authentification ou demandé le token GitHub.
Après ça, le projet était en ligne et visible sur mon compte GitHub.
