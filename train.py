"""Train a TF-IDF + Logistic Regression model to detect fraudulent job postings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.features import normalize_text


DEFAULT_DATA_PATH = Path("data/sample_jobs.csv")
DEFAULT_MODEL_DIR = Path("models")


def build_pipeline() -> Pipeline:
    """Create the scikit-learn text classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_text,
                    ngram_range=(1, 2),
                    max_features=3000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def train_model(data_path: Path = DEFAULT_DATA_PATH, output_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    """Train model, evaluate performance, and save artifacts to output_dir."""
    df = pd.read_csv(data_path)
    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns {required_cols}, found {set(df.columns)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)

    X = df["text"].astype(str)
    y = df["label"]

    n_splits = min(5, int(y.value_counts().min()))
    cv_f1 = None
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(build_pipeline(), X, y, cv=cv, scoring="f1")
        cv_f1 = round(float(scores.mean()), 4)

    test_size = 0.25 if len(df) >= 12 else 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics: Dict[str, Any] = {
        "num_samples": int(len(df)),
        "num_fraudulent": int((y == 1).sum()),
        "num_legitimate": int((y == 0).sum()),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "cv_f1_mean": cv_f1,
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }

    if len(y_test.unique()) > 1:
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics["test_roc_auc"] = round(float(roc_auc_score(y_test, y_prob)), 4)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "job_scam_model.joblib"
    metrics_path = output_dir / "metrics.json"

    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraudulent job & internship detector.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV with text,label.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory to save model.")
    args = parser.parse_args()

    metrics = train_model(data_path=args.data, output_dir=args.output_dir)
    print("Training completed successfully.")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
