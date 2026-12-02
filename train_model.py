"""
train_model.py
Trains a Fake News Detection model using NLP preprocessing, TF-IDF vectorization,
Logistic Regression, and Multinomial Naive Bayes for comparison.
Saves model.pkl, vectorizer.pkl, and metrics.json for the Flask web app.
"""

import json
import os
import pickle
import re
import string

import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Built-in fallback English stop words in case NLTK corpus download is unavailable offline
FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "they", "their", "them", "she", "his", "her", "or",
    "not", "but", "what", "which", "who", "whom", "can", "could", "would", "should",
    "have", "had", "do", "does", "did", "been", "being", "if", "into", "about",
    "over", "after", "before", "between", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "more", "most", "other", "some", "such", "no", "nor", "only", "own", "same",
    "so", "than", "too", "very", "just", "now", "you", "your", "we", "our",
}


def get_stopwords():
    """Load NLTK English stop words if available locally, else use built-in fallback."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return FALLBACK_STOPWORDS


STOP_WORDS = get_stopwords()


def clean_text(text: str) -> str:
    """
    Clean and preprocess news text:
    1. Convert to lowercase
    2. Remove URLs and HTML tags
    3. Remove numbers and punctuation
    4. Remove stop words
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)


def load_dataset() -> pd.DataFrame:
    """
    Load labeled dataset.
    Supports either Kaggle's True.csv + Fake.csv in dataset/ OR dataset/news_dataset.csv.
    """
    true_path = os.path.join(DATASET_DIR, "True.csv")
    fake_path = os.path.join(DATASET_DIR, "Fake.csv")
    sample_path = os.path.join(DATASET_DIR, "news_dataset.csv")

    if os.path.exists(true_path) and os.path.exists(fake_path):
        print("Loading Kaggle True.csv and Fake.csv...")
        true_df = pd.read_csv(true_path)
        fake_df = pd.read_csv(fake_path)
        true_df["label"] = "REAL"
        fake_df["label"] = "FAKE"
        df = pd.concat([true_df, fake_df], ignore_index=True)
        df["combined"] = df.get("title", "").fillna("") + " " + df.get("text", "").fillna("")
    elif os.path.exists(sample_path):
        print(f"Loading labeled dataset: {sample_path}")
        df = pd.read_csv(sample_path)
        df["combined"] = df.get("title", "").fillna("") + " " + df.get("text", "").fillna("")
    else:
        raise FileNotFoundError(
            "No dataset found in dataset/. Place news_dataset.csv or True.csv & Fake.csv there."
        )

    df["label"] = df["label"].astype(str).str.upper().str.strip()
    df = df[df["label"].isin(["REAL", "FAKE"])].copy()
    df["clean_text"] = df["combined"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    return df


def train_and_evaluate():
    df = load_dataset()
    print(f"Total samples: {len(df)} (REAL={(df['label'] == 'REAL').sum()}, FAKE={(df['label'] == 'FAKE').sum()})")

    X = df["clean_text"]
    y = df["label"].map({"FAKE": 0, "REAL": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 1. Logistic Regression (Primary Model)
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_tfidf, y_train)
    lr_preds = lr_model.predict(X_test_tfidf)

    lr_metrics = {
        "accuracy": round(float(accuracy_score(y_test, lr_preds)) * 100, 2),
        "precision": round(float(precision_score(y_test, lr_preds, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, lr_preds, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, lr_preds, zero_division=0)) * 100, 2),
    }

    # 2. Multinomial Naive Bayes (Comparison Model)
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_preds = nb_model.predict(X_test_tfidf)

    nb_metrics = {
        "accuracy": round(float(accuracy_score(y_test, nb_preds)) * 100, 2),
        "precision": round(float(precision_score(y_test, nb_preds, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, nb_preds, zero_division=0)) * 100, 2),
        "f1_score": round(float(f1_score(y_test, nb_preds, zero_division=0)) * 100, 2),
    }

    print("\n--- Logistic Regression Evaluation ---")
    print(f"Accuracy : {lr_metrics['accuracy']}%")
    print(f"Precision: {lr_metrics['precision']}%")
    print(f"Recall   : {lr_metrics['recall']}%")
    print(f"F1-Score : {lr_metrics['f1_score']}%")
    print(classification_report(y_test, lr_preds, target_names=["FAKE", "REAL"], zero_division=0))

    print("--- Multinomial Naive Bayes Comparison ---")
    print(f"Accuracy : {nb_metrics['accuracy']}% | F1-Score: {nb_metrics['f1_score']}%")

    # Retrain primary model on full dataset? Keeping test split evaluation honest;
    # we save the trained Logistic Regression model & TF-IDF vectorizer.
    model_path = os.path.join(BASE_DIR, "model.pkl")
    vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")
    metrics_path = os.path.join(BASE_DIR, "metrics.json")

    with open(model_path, "wb") as f:
        pickle.dump(lr_model, f)
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_size": int(len(df)),
                "train_size": int(len(X_train)),
                "test_size": int(len(X_test)),
                "logistic_regression": lr_metrics,
                "naive_bayes": nb_metrics,
            },
            f,
            indent=2,
        )

    print(f"\nSaved model to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")
    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    train_and_evaluate()
