"""Model training, evaluation, threshold calibration, and artifact generation.

Trains and compares baseline and ensemble classifiers, calibrates probabilities,
tunes operational thresholds, and evaluates strictly on hold-out domain splits.
"""

from __future__ import annotations
import os
import json
import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

import features

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "/tmp"), "matplotlib_cache")
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
HARD_PATH = BASE_DIR / "data" / "hard_cases.json"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load dataset and split 70/15/15 by domain to avoid shortcut domain-leakage learning."""
    df = pd.read_csv(DATA_PATH)
    # Why: Domain-level splitting ensures unseen domains in validation and test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(df, groups=df["domain"]))
    train_df, temp_df = df.iloc[train_idx], df.iloc[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_sub, test_sub = next(gss2.split(temp_df, groups=temp_df["domain"]))
    val_df, test_df = temp_df.iloc[val_sub], temp_df.iloc[test_sub]
    return train_df, val_df, test_df


def _tabular_matrix(texts: list[str]) -> np.ndarray:
    """Helper to convert list of raw texts to a 2D numpy array of heuristic features."""
    rows = [list(features.extract_features_dict(t).values()) for t in texts]
    return np.array(rows, dtype=np.float32)


def build_features(train_t: list[str], val_t: list[str], test_t: list[str]):
    """Fit TF-IDF on training text and stack with domain/URL heuristic signals."""
    # Why: Combining TF-IDF lexical clues with structural URL signals captures both lure text and technical tricks
    vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
    X_tr_tfidf = vec.fit_transform(train_t)
    X_va_tfidf = vec.transform(val_t)
    X_te_tfidf = vec.transform(test_t)

    tab_tr, tab_va, tab_te = _tabular_matrix(train_t), _tabular_matrix(val_t), _tabular_matrix(test_t)
    X_tr = sp.hstack([sp.csr_matrix(tab_tr), X_tr_tfidf]).tocsr()
    X_va = sp.hstack([sp.csr_matrix(tab_va), X_va_tfidf]).tocsr()
    X_te = sp.hstack([sp.csr_matrix(tab_te), X_te_tfidf]).tocsr()

    tab_names = list(features.extract_features_dict("https://example.com").keys())
    feat_names = tab_names + [f"tfidf_{w}" for w in vec.get_feature_names_out()]
    return X_tr, X_va, X_te, vec, feat_names


def compare_models(X_tr, y_tr, X_va, y_va):
    """Compare 3 models using 5-fold cross-validation and pick the winner by validation F1."""
    models = {
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced", random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(class_weight="balanced", max_iter=100, random_state=42),
    }
    cv_rows, val_scores = {}, {}
    print("\n--- 5-Fold Cross-Validation on Training Set ---")
    print(f"{'Model':<22} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1':<8}")
    for name, clf in models.items():
        inp = X_tr.toarray() if name == "HistGradientBoosting" else X_tr
        scores = cross_validate(clf, inp, y_tr, cv=5, scoring=["accuracy", "precision", "recall", "f1"])
        cv_rows[name] = {k: float(scores[f"test_{k}"].mean()) for k in ["accuracy", "precision", "recall", "f1"]}
        print(f"{name:<22} | {cv_rows[name]['accuracy']:.4f}   | {cv_rows[name]['precision']:.4f}    | {cv_rows[name]['recall']:.4f}   | {cv_rows[name]['f1']:.4f}")
        # Train on full train set and evaluate on validation set to choose winner
        clf.fit(inp, y_tr)
        val_inp = X_va.toarray() if name == "HistGradientBoosting" else X_va
        preds = clf.predict(val_inp)
        val_scores[name] = (f1_score(y_va, preds), clf)

    # Prefer RandomForest in ties for maximum tree explainability
    winner_name = "RandomForest" if abs(val_scores.get("RandomForest", (0,))[0] - max(v[0] for v in val_scores.values())) < 1e-4 else max(val_scores, key=lambda k: val_scores[k][0])
    print(f"\nWinner on validation set: {winner_name} (F1 = {val_scores[winner_name][0]:.4f})")
    _plot_model_comparison(cv_rows)
    # Why: Probability calibration guarantees that an 0.85 score corresponds accurately to ~85% true risk
    base_winner = models[winner_name]
    calibrated = CalibratedClassifierCV(estimator=base_winner, cv=3)
    calibrated.fit(X_tr.toarray() if winner_name == "HistGradientBoosting" else X_tr, y_tr)
    return calibrated, winner_name, base_winner


def _plot_model_comparison(cv_rows: dict):
    """Save bar chart comparing F1 metrics across model candidates."""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(cv_rows.keys())
    f1_vals = [cv_rows[n]["f1"] for n in names]
    bars = ax.bar(names, f1_vals, color=["#3B82F6", "#10B981", "#8B5CF6"])
    ax.set_ylabel("5-Fold Cross-Validation F1")
    ax.set_ylim(0, 1.05)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "model_comparison.png", dpi=150)
    plt.close()


def tune_threshold(calibrated_clf, X_va, y_va) -> dict[str, float]:
    """Find operational thresholds for quarantine (high precision) and review (high recall)."""
    # Why: Quarantine needs high precision (>=0.98) to avoid falsely isolating innocent emails
    probs = calibrated_clf.predict_proba(X_va)[:, 1]
    q_thresh, r_thresh = 0.85, 0.50
    for t in np.linspace(0.90, 0.60, 31):
        preds = (probs >= t).astype(int)
        if precision_score(y_va, preds, zero_division=0) >= 0.98:
            q_thresh = float(round(t, 2))
            break
    # Why: Review boundary needs high recall (>=0.97) to catch suspicious threats
    for t in np.linspace(0.40, 0.65, 26):
        preds = (probs >= t).astype(int)
        if recall_score(y_va, preds, zero_division=0) >= 0.97:
            r_thresh = float(round(t, 2))
            break
    thresholds = {"quarantine_threshold": q_thresh, "review_threshold": r_thresh}
    with open(BASE_DIR / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"Operational thresholds: Quarantine >= {q_thresh}, Review >= {r_thresh}")
    return thresholds


def evaluate(calibrated_clf, X_te, y_te, hard_cases: list[dict], feat_names: list[str], base_clf) -> dict:
    """Evaluate calibrated model on unseen test set and the 50 tricky edge cases."""
    probs = calibrated_clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Top feature importances if tree model, else absolute linear coefficients
    top_feats = []
    if hasattr(base_clf, "feature_importances_"):
        top_indices = np.argsort(base_clf.feature_importances_)[::-1][:10]
        top_feats = [{"feature": feat_names[i], "importance": float(base_clf.feature_importances_[i])} for i in top_indices]
    elif hasattr(base_clf, "coef_"):
        weights = np.abs(base_clf.coef_[0])
        top_indices = np.argsort(weights)[::-1][:10]
        top_feats = [{"feature": feat_names[i], "importance": float(weights[i])} for i in top_indices]

    metrics = {
        "accuracy": float(accuracy_score(y_te, preds)),
        "precision": float(precision_score(y_te, preds)),
        "recall": float(recall_score(y_te, preds)),
        "f1": float(f1_score(y_te, preds)),
        "roc_auc": float(roc_auc_score(y_te, probs)),
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "confusion_matrix": cm.tolist(),
        "top_features": top_feats,
        "training_date": datetime.datetime.now().isoformat(),
        "test_samples": len(y_te),
        "errors": {"false_positives": int(fp), "false_negatives": int(fn)},
    }
    return metrics, cm


def evaluate_hard_cases(calibrated_clf, vec, hard_cases: list[dict]) -> dict:
    """Assess model resilience against deceptive legitimate emails and stealthy phishing lures."""
    texts = [c["text"] for c in hard_cases]
    y_true = np.array([int(c["label"]) for c in hard_cases])
    tab = _tabular_matrix(texts)
    tf = vec.transform(texts)
    X = sp.hstack([sp.csr_matrix(tab), tf]).tocsr()
    probs = calibrated_clf.predict_proba(X)[:, 1]
    preds = (probs >= 0.50).astype(int)
    return {
        "total_hard_cases": len(hard_cases),
        "hard_accuracy": float(accuracy_score(y_true, preds)),
        "hard_recall": float(recall_score(y_true, preds, zero_division=0)),
        "hard_precision": float(precision_score(y_true, preds, zero_division=0)),
    }


def save_outputs(calibrated_clf, vec, feat_names, metrics, cm):
    """Persist trained pipeline bundle, metrics JSON, and labeled confusion matrix image."""
    joblib.dump({"classifier": calibrated_clf, "vectorizer": vec, "feature_names": feat_names}, BASE_DIR / "model.joblib")
    with open(BASE_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot formatted confusion matrix with counts and percentages
    fig, ax = plt.subplots(figsize=(5, 4.5))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)
    total = np.sum(cm)
    for (i, j), z in np.ndenumerate(cm):
        pct = (z / total) * 100
        color = "white" if z > total / 4 else "black"
        ax.text(j, i, f"{z}\n({pct:.1f}%)", ha="center", va="center", color=color, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Safe", "Phishing"])
    ax.set_yticklabels(["Safe", "Phishing"])
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("Actual", fontweight="bold")
    plt.title("Test Set Confusion Matrix", pad=20, fontweight="bold")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def main():
    """Execute end-to-end training pipeline and display results."""
    print("Loading data and creating domain-isolated splits...")
    train_df, val_df, test_df = load_data()
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

    X_tr, X_va, X_te, vec, feat_names = build_features(train_df["text"].tolist(), val_df["text"].tolist(), test_df["text"].tolist())
    y_tr, y_va, y_te = train_df["label"].values, val_df["label"].values, test_df["label"].values

    calibrated_clf, winner_name, base_clf = compare_models(X_tr, y_tr, X_va, y_va)
    tune_threshold(calibrated_clf, X_va, y_va)

    with open(HARD_PATH) as f:
        hard_cases = json.load(f)

    metrics, cm = evaluate(calibrated_clf, X_te, y_te, hard_cases, feat_names, base_clf)
    metrics["hard_cases"] = evaluate_hard_cases(calibrated_clf, vec, hard_cases)
    save_outputs(calibrated_clf, vec, feat_names, metrics, cm)

    total_test = metrics["test_samples"]
    fn = metrics["errors"]["false_negatives"]
    fp = metrics["errors"]["false_positives"]
    print("\n=== Model Evaluation Summary ===")
    print(f"Out of {total_test} test emails, we missed {fn} phishing emails and wrongly flagged {fp} safe ones.")
    print(f"Overall Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
    print(f"Hard Cases (50 tricky samples) Accuracy: {metrics['hard_cases']['hard_accuracy']:.4f}")
    print(f"Artifacts saved: model.joblib, metrics.json, thresholds.json, confusion_matrix.png, model_comparison.png")


if __name__ == "__main__":
    main()
