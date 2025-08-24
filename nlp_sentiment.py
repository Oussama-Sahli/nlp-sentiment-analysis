# -*- coding: utf-8 -*-


#https://ai.stanford.edu/~amaas/data/sentiment/


import os
import pandas as pd

def load_imdb_data(path):
    """
    Charge les fichiers texte d'un dossier IMDb et crée un DataFrame.
    
    Args:
        path (str): chemin vers le dossier 'train' ou 'test'
    
    Returns:
        pd.DataFrame: DataFrame avec colonnes 'review', 'sentiment', 'label'
    """
    data = []
    for sentiment in ['pos', 'neg']:
        folder = os.path.join(path, sentiment)
        label = 1 if sentiment == 'pos' else 0
        # Vérifier que le dossier existe
        if not os.path.exists(folder):
            print(f"Erreur : le dossier {folder} n'existe pas !")
            continue
        for filename in os.listdir(folder):
            if filename.endswith(".txt"):
                with open(os.path.join(folder, filename), 'r', encoding='utf-8') as f:
                    text = f.read()
                    data.append([text, sentiment, label])
    return pd.DataFrame(data, columns=['review', 'sentiment', 'label'])

# -------------------------------
# Chemins complets pour Windows
# -------------------------------
train_path = r"C:\Users\osahl\Documents\Git_hub_Oussama\nlp-sentiment-analysis\data\aclImdb\train"
test_path  = r"C:\Users\osahl\Documents\Git_hub_Oussama\nlp-sentiment-analysis\data\aclImdb\test"

df_train = load_imdb_data(train_path)
df_test  = load_imdb_data(test_path)

# -------------------------------
# Vérifications
# -------------------------------
print("Aperçu des données d'entraînement :")
print(df_train.head())
print("\nDistribution des classes (train) :")
print(df_train['sentiment'].value_counts())
print(df_train['label'].value_counts())

print("\nAperçu des données de test :")
print(df_test.head())
print("\nDistribution des classes (test) :")
print(df_test['sentiment'].value_counts())



#-----------------------------------------------------------------------------#
#Répartition des classes : 
    
    
import matplotlib.pyplot as plt
import seaborn as sns

# Train
plt.figure(figsize=(6,4))
sns.countplot(x='sentiment', data=df_train)
plt.title("Répartition des sentiments (Train)")
plt.show()

# Test
plt.figure(figsize=(6,4))
sns.countplot(x='sentiment', data=df_test)
plt.title("Répartition des sentiments (Test)")
plt.show()
    
    

#-----------------------------------------------------------------------------#
#Longueur des critiques : 

# Ajouter une colonne 'review_length' : nombre de mots
df_train['review_length'] = df_train['review'].apply(lambda x: len(x.split()))
df_test['review_length']  = df_test['review'].apply(lambda x: len(x.split()))

# Histogramme des longueurs (train)
plt.figure(figsize=(8,4))
sns.histplot(df_train['review_length'], bins=50, kde=True)
plt.title("Distribution de la longueur des critiques (Train)")
plt.xlabel("Nombre de mots")
plt.show()



#-----------------------------------------------------------------------------#
#Longueur moyenne par classe : 

    
# Train
print("Longueur moyenne des critiques par sentiment (Train) :")
print(df_train.groupby('sentiment')['review_length'].mean())

# Test
print("Longueur moyenne des critiques par sentiment (Test) :")
print(df_test.groupby('sentiment')['review_length'].mean())



#-----------------------------------------------------------------------------#
#Nuage de mots  : 
    
    
from wordcloud import WordCloud

# Nuage de mots pour critiques positives
text_pos = " ".join(df_train[df_train['sentiment']=='pos']['review'])
wordcloud_pos = WordCloud(width=800, height=400, background_color='white').generate(text_pos)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud_pos, interpolation='bilinear')
plt.axis('off')
plt.title("Nuage de mots - critiques positives")
plt.show()

# Nuage de mots pour critiques négatives
text_neg = " ".join(df_train[df_train['sentiment']=='neg']['review'])
wordcloud_neg = WordCloud(width=800, height=400, background_color='white').generate(text_neg)

plt.figure(figsize=(10,5))
plt.imshow(wordcloud_neg, interpolation='bilinear')
plt.axis('off')
plt.title("Nuage de mots - critiques négatives")
plt.show()

    



#-----------------------------------------------------------------------------#
#Prétraitement du texte


import nltk
from nltk.corpus import stopwords
import re

# Télécharger les stopwords anglais si ce n'est pas déjà fait
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Fonction de nettoyage
def preprocess(text):
    """
    Nettoie une critique de film.
    - Met en minuscules
    - Supprime la ponctuation et caractères spéciaux
    - Supprime les stopwords
    """
    text = text.lower()  # minuscules
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # supprimer ponctuation et chiffres
    words = text.split()
    words = [word for word in words if word not in stop_words]  # retirer stopwords
    return " ".join(words)

# Appliquer le prétraitement sur les datasets
df_train['cleaned_review'] = df_train['review'].apply(preprocess)
df_test['cleaned_review']  = df_test['review'].apply(preprocess)

# Vérification
print(df_train[['review', 'cleaned_review']].head())




#-----------------------------------------------------------------------------#
#Vectorisation (TF-IDF)
    

from sklearn.feature_extraction.text import TfidfVectorizer

# Initialisation du vectorizer
tfidf = TfidfVectorizer(max_features=5000)  # on limite à 5000 mots pour réduire la dimension

# Appliquer sur train et test
X_train = tfidf.fit_transform(df_train['cleaned_review']).toarray()
X_test  = tfidf.transform(df_test['cleaned_review']).toarray()

y_train = df_train['label'].values
y_test  = df_test['label'].values

print("Taille du vocabulaire :", len(tfidf.get_feature_names_out()))
print("Dimensions X_train :", X_train.shape)
print("Dimensions X_test :", X_test.shape)


#-----------------------------------------------------------------------------#
#Entraînement du modèle NLP (Naive Bayes)

"""
Pour commencer simple mais efficace, on peut utiliser Multinomial 
Naive Bayes, qui fonctionne très bien sur du texte vectorisé avec TF-IDF.
"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Initialiser le modèle
nb_model = MultinomialNB()

# Entraîner le modèle
nb_model.fit(X_train, y_train)

# Prédictions sur le test
y_pred = nb_model.predict(X_test)

# Évaluation
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy sur le test : {accuracy:.4f}\n")

print("Classification report :\n")
print(classification_report(y_test, y_pred))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['Neg','Pos'], yticklabels=['Neg','Pos'])
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.title("Matrice de confusion - Naive Bayes")
plt.show()



#-----------------------------------------------------------------------------#
#phrases personnalisées

def predict_sentiment(text):
    """
    Prédit le sentiment d'une critique saisie manuellement.
    """
    # Prétraitement comme pour le dataset
    cleaned = preprocess(text)
    
    # Vectorisation
    vector = tfidf.transform([cleaned]).toarray()
    
    # Prédiction
    pred_label = nb_model.predict(vector)[0]
    
    # Retour du résultat
    sentiment = "Positif" if pred_label == 1 else "Négatif"
    return sentiment

# -----------------------------
# Exemples de test
# -----------------------------
examples = [
    "I absolutely loved this movie! The acting was amazing and the story was thrilling.",
    "This was the worst film I have ever seen. Totally boring and predictable.",
    "The movie had some good moments, but overall it was disappointing."
]

for text in examples:
    print(f"Texte : {text}")
    print("Sentiment prédit :", predict_sentiment(text))
    print("-"*50)



#-----------------------------------------------------------------------------#
#phrases personnalisées

#Sauvegarder le modèle et le vectorizer

import pickle

# Sauvegarder le modèle
with open("nb_model.pkl", "wb") as f:
    pickle.dump(nb_model, f)

# Sauvegarder le TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)






