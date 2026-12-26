from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(os.getenv("PHISHGUARD_DATASET", ROOT / "data" / "Phishing_Email.csv"))
MODEL_PATH = Path(os.getenv("PHISHGUARD_MODEL", ROOT / "data" / "phishguard_models.joblib"))
DATASET_URL = "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv"
DATASET_SHA256 = "18ef4fff1acb8986f0ab01e83ede6025420c829656af5a377560fce17e153b97"
SOURCE = {
    "name": "Phishing Email Dataset (zefang-liu)",
    "url": "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset",
    "file_url": DATASET_URL,
    "license": "LGPL-3.0 (as listed by dataset host)",
    "limitations": "Historical email corpus with repository labels 'Phishing Email' and 'Safe Email'. The phishing class includes unsolicited/spam-like messages and is not a verified modern enterprise-phishing benchmark. Treat outputs as triage signals, not proof.",
}
PHISH = "Phishing Email"
SAFE = "Safe Email"


class ModelUnavailable(RuntimeError):
    pass


def normalize_label(value: Any) -> str | None:
    label = str(value).strip().lower()
    if "phish" in label or label in {"spam", "1", "malicious", "unsafe"}:
        return PHISH
    if "safe" in label or label in {"ham", "0", "legitimate", "legit", "benign"}:
        return SAFE
    return None


def load_dataset(path: Path = DATASET_PATH) -> tuple[list[str], np.ndarray, str]:
    if not path.exists():
        raise ModelUnavailable(f"Dataset is missing: {path}. Download the genuine corpus with `python scripts/download_dataset.py`.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_csv(path, keep_default_na=False, on_bad_lines="skip")
    text_col = next((c for c in df.columns if c.strip().lower() in {"email text", "text", "message", "email", "body"}), None)
    label_col = next((c for c in df.columns if c.strip().lower() in {"email type", "label", "class", "target"}), None)
    if not text_col or not label_col:
        raise ValueError("Dataset must contain text and label columns (expected 'Email Text' and 'Email Type').")
    texts: list[str] = []
    labels: list[str] = []
    for text, label in zip(df[text_col], df[label_col]):
        normalized = normalize_label(label)
        message = str(text).strip()
        if normalized and message:
            texts.append(message)
            labels.append(normalized)
    clean = pd.DataFrame({"text": texts, "label": labels}).drop_duplicates(subset=["text", "label"])
    counts = clean["label"].value_counts()
    if len(counts) != 2 or counts.min() < 10:
        raise ValueError("Dataset must contain at least 10 non-empty examples for both safe and phishing labels.")
    return clean["text"].tolist(), clean["label"].to_numpy(), digest


def _metric_bundle(y_true: np.ndarray, pred: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    labels = [SAFE, PHISH]
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, pos_label=PHISH, zero_division=0)),
        "recall": float(recall_score(y_true, pred, pos_label=PHISH, zero_division=0)),
        "f1": float(f1_score(y_true, pred, pos_label=PHISH, zero_division=0)),
        "roc_auc": float(roc_auc_score((y_true == PHISH).astype(int), score)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_and_save(dataset_path: Path = DATASET_PATH, model_path: Path = MODEL_PATH) -> dict[str, Any]:
    texts, y, digest = load_dataset(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.25, random_state=42, stratify=y
    )
    vectorizer = TfidfVectorizer(max_features=100_000, ngram_range=(1, 2), min_df=2,
                                 max_df=0.98, sublinear_tf=True, strip_accents="unicode",
                                 stop_words="english", dtype=np.float32)
    x_train_v = vectorizer.fit_transform(x_train)
    x_test_v = vectorizer.transform(x_test)
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Naive Bayes": MultinomialNB(alpha=0.5),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
    }
    fitted: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    for name, estimator in estimators.items():
        estimator.fit(x_train_v, y_train)
        prediction = estimator.predict(x_test_v)
        if hasattr(estimator, "predict_proba"):
            classes = list(estimator.classes_)
            positive_idx = classes.index(PHISH)
            score = estimator.predict_proba(x_test_v)[:, positive_idx]
        else:
            score = estimator.decision_function(x_test_v)
            if list(estimator.classes_)[1] != PHISH:
                score = -score
        fitted[name] = estimator
        metrics[name] = _metric_bundle(y_test, prediction, np.asarray(score))
    metadata = {
        "dataset": SOURCE,
        "dataset_sha256": digest,
        "dataset_rows_used": len(texts),
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "random_state": 42,
        "test_size": 0.25,
        "positive_label": PHISH,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "metrics": metrics,
    }
    artifact = {"vectorizer": vectorizer, "models": fitted, "metadata": metadata}
    model_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="phishguard-model-", suffix=".joblib", dir=model_path.parent)
    os.close(fd)
    try:
        joblib.dump(artifact, temporary, compress=3)
        os.replace(temporary, model_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return metadata


class ModelRegistry:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.artifact: dict[str, Any] | None = None
        self.error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.artifact = None
        self.error = None
        if not self.model_path.exists():
            self.error = f"Trained model is not installed at {self.model_path}. Download the dataset and run the training command."
            return
        try:
            artifact = joblib.load(self.model_path)
            if not {"vectorizer", "models", "metadata"}.issubset(artifact):
                raise ValueError("Model artifact is missing required components.")
            self.artifact = artifact
        except Exception as exc:
            self.error = f"Could not load model artifact: {exc}"

    @property
    def available(self) -> bool:
        return self.artifact is not None

    def require(self) -> dict[str, Any]:
        if self.artifact is None:
            raise ModelUnavailable(self.error or "Model is unavailable.")
        return self.artifact

    def predict(self, text: str) -> dict[str, Any]:
        artifact = self.require()
        vector = artifact["vectorizer"].transform([text])
        model = artifact["models"]["Logistic Regression"]
        probabilities = model.predict_proba(vector)[0]
        class_idx = list(model.classes_).index(PHISH)
        phishing_probability = float(probabilities[class_idx])
        verdict = PHISH if phishing_probability >= 0.5 else SAFE
        confidence = max(float(probabilities[0]), float(probabilities[1]))
        features = artifact["vectorizer"].get_feature_names_out()
        weights = model.coef_[0]
        row = vector.tocoo()
        contributions = [(str(features[i]), float(weights[i] * value)) for i, value in zip(row.col, row.data)]
        positive = sorted((x for x in contributions if x[1] > 0), key=lambda x: x[1], reverse=True)[:8]
        negative = sorted((x for x in contributions if x[1] < 0), key=lambda x: x[1])[:5]
        return {"verdict": verdict, "phishing_probability": phishing_probability,
                "confidence": confidence, "positive_terms": positive, "negative_terms": negative}

    def performance(self) -> dict[str, Any]:
        artifact = self.require()
        meta = artifact["metadata"]
        return {"accuracy": meta["metrics"]["Logistic Regression"]["accuracy"],
                "precision": meta["metrics"]["Logistic Regression"]["precision"],
                "recall": meta["metrics"]["Logistic Regression"]["recall"],
                "f1": meta["metrics"]["Logistic Regression"]["f1"],
                "roc_auc": meta["metrics"]["Logistic Regression"]["roc_auc"],
                "confusion_matrix": {"labels": meta["metrics"]["Logistic Regression"]["labels"],
                                     "matrix": meta["metrics"]["Logistic Regression"]["confusion_matrix"]},
                "models": {name: {"accuracy": v["accuracy"], "precision": v["precision"],
                                  "recall": v["recall"], "f1": v["f1"], "roc_auc": v["roc_auc"]}
                           for name, v in meta["metrics"].items()},
                "dataset": meta["dataset"], "dataset_rows_used": meta["dataset_rows_used"],
                "train_rows": meta["train_rows"], "test_rows": meta["test_rows"],
                "test_size": meta["test_size"], "trained_at": meta["trained_at"]}

    def explainability(self) -> dict[str, Any]:
        artifact = self.require()
        model = artifact["models"]["Logistic Regression"]
        features = artifact["vectorizer"].get_feature_names_out()
        weights = model.coef_[0]
        highest = np.argsort(weights)[-15:][::-1]
        lowest = np.argsort(weights)[:15]
        return {"feature_importance": [
            {"feature": str(features[i]), "importance": float(weights[i]), "direction": "phishing"}
            for i in highest
        ] + [
            {"feature": str(features[i]), "importance": float(abs(weights[i])), "direction": "safe"}
            for i in lowest
        ], "shap": None,
            "explanation_method": "Logistic Regression TF-IDF coefficient weights; these are not SHAP values.",
            "dataset": artifact["metadata"]["dataset"]}
