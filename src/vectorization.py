# src/vectorization.py
from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize_text(df, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(df["clean_text"]).toarray()
    y = df["label"]
    return X, y, vectorizer
