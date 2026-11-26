"""Model retraining script incorporating human reviewer overrides.

Merges human-corrected ground truth from SQLite with the base dataset,
retrains the pipeline, and prints before-and-after confusion matrices.
"""

from __future__ import annotations
import os
import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

import features
import train

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "phishguard.db"
MODEL_PATH = BASE_DIR / "model.joblib"
DATA_PATH = BASE_DIR / "data" / "dataset.csv"


def load_human_reviewed_samples() -> list[dict]:
    """Retrieve human-corrected messages from SQLite to act as high-confidence training feedback."""
    # Why: Human overrides provide real-world corrections for borderline or misclassified threats
    if not DB_PATH.exists():
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    with conn:
        rows = conn.execute(
            "SELECT body, final_decision FROM messages WHERE reviewed_by_human = 1"
        ).fetchall()
    
    samples = []
    for r in rows:
        label = 0 if r["final_decision"] == "allow" else 1
        samples.append({"text": r["body"], "label": label})
    return samples


def display_cm(title: str, cm: np.ndarray, total: int):
    """Print an ASCII confusion matrix comparing actual vs predicted classifications."""
    tn, fp, fn, tp = cm.ravel()
    print(f"\n--- {title} (Total: {total}) ---")
    print(f"{'':<18} | {'Pred Safe (0)':<15} | {'Pred Phish (1)':<15}")
    print(f"{'-'*54}")
    print(f"{'Actual Safe (0)':<18} | {tn:<5} ({tn/total*100:5.1f}%)    | {fp:<5} ({fp/total*100:5.1f}%)")
    print(f"{'Actual Phish (1)':<18} | {fn:<5} ({fn/total*100:5.1f}%)    | {tp:<5} ({tp/total*100:5.1f}%)")


def run_retraining():
    """Execute before-and-after evaluation demonstrating human-in-the-loop improvement."""
    print("Loading base domain splits and existing trained model...")
    train_df, val_df, test_df = train.load_data()
    human_samples = load_human_reviewed_samples()
    print(f"Found {len(human_samples)} human-reviewed messages in SQLite database.")

    old_bundle = joblib.load(MODEL_PATH)
    old_clf, vec = old_bundle["classifier"], old_bundle["vectorizer"]

    # Evaluate BEFORE on test set
    X_te_tab = train._tabular_matrix(test_df["text"].tolist())
    X_te_tf = vec.transform(test_df["text"].tolist())
    X_te = sp.hstack([sp.csr_matrix(X_te_tab), X_te_tf]).tocsr()
    y_te = test_df["label"].values

    preds_before = (old_clf.predict_proba(X_te)[:, 1] >= 0.5).astype(int)
    cm_before = confusion_matrix(y_te, preds_before)
    display_cm("Confusion Matrix BEFORE Retraining", cm_before, len(y_te))

    # Merge human reviewed samples into training set (weighting human feedback 5x)
    combined_texts = train_df["text"].tolist()
    combined_labels = train_df["label"].tolist()
    for s in human_samples:
        for _ in range(5): # Reinforce human corrections
            combined_texts.append(s["text"])
            combined_labels.append(s["label"])

    print(f"\nRetraining model on {len(combined_texts)} total samples (including human feedback)...")
    vec.fit(combined_texts)
    X_tr_tab = train._tabular_matrix(combined_texts)
    X_tr_tf = vec.transform(combined_texts)
    X_tr = sp.hstack([sp.csr_matrix(X_tr_tab), X_tr_tf]).tocsr()

    base_rf = RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42)
    new_calibrated = CalibratedClassifierCV(estimator=base_rf, cv=3)
    new_calibrated.fit(X_tr, np.array(combined_labels))

    # Evaluate AFTER on test set
    X_te_tf_new = vec.transform(test_df["text"].tolist())
    X_te_new = sp.hstack([sp.csr_matrix(X_te_tab), X_te_tf_new]).tocsr()
    preds_after = (new_calibrated.predict_proba(X_te_new)[:, 1] >= 0.5).astype(int)
    cm_after = confusion_matrix(y_te, preds_after)
    display_cm("Confusion Matrix AFTER Retraining", cm_after, len(y_te))

    # Save upgraded bundle
    joblib.dump({"classifier": new_calibrated, "vectorizer": vec, "feature_names": old_bundle["feature_names"]}, MODEL_PATH)
    print("\nModel successfully retrained and updated in model.joblib!")


if __name__ == "__main__":
    run_retraining()
