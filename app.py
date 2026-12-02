"""
app.py
Flask Web Application for Fake News Detection Using Machine Learning.
Loads the trained Logistic Regression model (model.pkl) and TF-IDF vectorizer
(vectorizer.pkl), preprocesses user-submitted news text, and predicts REAL or FAKE
with confidence scores.
"""

from datetime import datetime
import json
import os
import pickle
import sqlite3

from flask import Flask, jsonify, render_template, request

from train_model import clean_text

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
DB_PATH = os.path.join(BASE_DIR, "predictions.db")


def load_artifacts():
    """Load saved ML model, TF-IDF vectorizer, and evaluation metrics."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Trained model files not found. Run 'python train_model.py' first."
        )
    with open(MODEL_PATH, "rb") as f:
        loaded_model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        loaded_vectorizer = pickle.load(f)

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return loaded_model, loaded_vectorizer, metrics


model, vectorizer, model_metrics = load_artifacts()


def get_db_connection():
    """Return a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the predictions history table if it does not exist."""
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            news_snippet TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def predict_news(raw_text: str):
    """Preprocess text, vectorize with TF-IDF, and return label + confidence."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        return None, None, "Please enter meaningful news text with words."

    features = vectorizer.transform([cleaned])
    pred_class = int(model.predict(features)[0])
    label = "REAL" if pred_class == 1 else "FAKE"

    confidence = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        confidence = round(float(probs[pred_class]) * 100, 2)

    return label, confidence, None


@app.route("/")
def index():
    """Render the home page with recent predictions."""
    conn = get_db_connection()
    recent = conn.execute(
        "SELECT news_snippet, prediction, confidence, created_at "
        "FROM prediction_history ORDER BY id DESC LIMIT 5"
    ).fetchall()
    conn.close()
    return render_template("index.html", recent_predictions=[dict(r) for r in recent])


@app.route("/about")
def about():
    """Render the About Project page with model evaluation metrics."""
    return render_template("about.html", metrics=model_metrics)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle news prediction requests via JSON API."""
    data = request.get_json(silent=True) or {}
    news_text = (data.get("news_text") or "").strip()

    if len(news_text) < 10:
        return jsonify({"error": "Please enter at least 10 characters of news text."}), 400

    label, confidence, err = predict_news(news_text)
    if err:
        return jsonify({"error": err}), 400

    snippet = news_text[:90] + ("..." if len(news_text) > 90 else "")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = get_db_connection()
    conn.execute(
        "INSERT INTO prediction_history (news_snippet, prediction, confidence, created_at) "
        "VALUES (?, ?, ?, ?)",
        (snippet, label, confidence if confidence is not None else 0.0, timestamp),
    )
    conn.commit()
    conn.close()

    return jsonify(
        {
            "prediction": label,
            "confidence": confidence,
            "snippet": snippet,
            "timestamp": timestamp,
        }
    )


init_db()

if __name__ == "__main__":
    print("=" * 60)
    print("  Fake News Detection Using Machine Learning - Flask App")
    print("  Open in browser: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(debug=True, host="127.0.0.1", port=5000)
