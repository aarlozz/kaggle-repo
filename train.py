"""
train.py — Train a TF-IDF + Logistic Regression classifier
on the disaster tweet dataset and save artefacts.

Run:  python train.py
"""
#this helps to manage the overall code flow

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import load_and_clean


def train(train_csv: str = "dataset/train.csv") -> None:
    print("=" * 50)
    print("  Disaster Tweet Classifier — Training")
    print("=" * 50)

    # ── 1. Load & clean ───────────────────────────────────
    print("\n[1/4] Loading and cleaning data …")
    df = load_and_clean(train_csv)
    print(f"      Loaded {len(df)} rows")
    print(f"      Class balance:\n{df['target'].value_counts().to_string()}")

    # ── 2. Train / validation split ───────────────────────
    print("\n[2/4] Splitting into train / validation (80 / 20) …")
    X = df["cleaned_text"]
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Val: {len(X_val)}")

    # ── 3. Build pipeline and train ───────────────────────
    print("\n[3/4] Training TF-IDF + Logistic Regression pipeline …")
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=10_000,
                    ngram_range=(1, 2),   # unigrams + bigrams
                    sublinear_tf=True,    # apply log normalization
                    min_df=2,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    # ── 4. Evaluate ───────────────────────────────────────
    print("\n[4/4] Evaluating on validation set …")
    y_pred = pipeline.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\n      Accuracy: {acc:.4f}  ({acc*100:.1f}%)")
    print("\n      Classification report:")
    print(classification_report(y_val, y_pred, target_names=["Not disaster", "Disaster"]))

    # ── Save artefacts ────────────────────────────────────
    joblib.dump(pipeline, "model.pkl")
    print("\nSaved: model.pkl")
    print("Training complete!")


if __name__ == "__main__":
    train()