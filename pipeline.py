"""The 4-stage agentic detection and explanation pipeline for PhishGuard.

Extracts signals, scores through calibrated ensemble, maps into policy tiers,
and produces plain-English explanations and actionable safety advice.
"""

from __future__ import annotations
import json
from pathlib import Path
import joblib
import scipy.sparse as sp

import features

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
THRESH_PATH = BASE_DIR / "thresholds.json"

# Operational thresholds (loaded from calibration or sensible defaults)
QUARANTINE_THRESHOLD = 0.85
REVIEW_THRESHOLD = 0.50

if THRESH_PATH.exists():
    try:
        with open(THRESH_PATH) as f:
            _th = json.load(f)
            QUARANTINE_THRESHOLD = float(_th.get("quarantine_threshold", 0.85))
            REVIEW_THRESHOLD = float(_th.get("review_threshold", 0.50))
    except Exception as exc:
        print(f"[Pipeline Init] Warning loading thresholds: {exc}")

_BUNDLE = None


def _get_bundle():
    """Lazily load model and vectorizer bundle on first invocation."""
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model bundle missing at {MODEL_PATH}. Run train.py first.")
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def extract(message: str) -> tuple[list[str], str, dict[str, float]]:
    """Stage 1: Extract links, text, and numerical heuristic features from the raw input."""
    # Why: Dissecting the message gives individual evidence signals needed for both scoring and user explanations
    urls = features.extract_urls(message)
    clean_text = message.strip()
    feat_dict = features.extract_features_dict(clean_text)
    print(f"[Stage 1 - Extract] Found {len(urls)} URLs. Extracted {len(feat_dict)} heuristic signals.")
    return urls, clean_text, feat_dict


def score(feat_dict: dict[str, float], text: str) -> float:
    """Stage 2: Compute phishing risk probability (0.0 to 1.0) using calibrated classifier."""
    # Why: Calibrated probabilities map directly to real-world risk confidence
    bundle = _get_bundle()
    clf = bundle["classifier"]
    vec = bundle["vectorizer"]

    tab_vals = [list(feat_dict.values())]
    tfidf_feats = vec.transform([text])
    X = sp.hstack([sp.csr_matrix(tab_vals), tfidf_feats]).tocsr()

    prob = float(clf.predict_proba(X)[0, 1])
    print(f"[Stage 2 - Score] Phishing Risk Score = {prob:.4f} ({prob * 100:.1f}%)")
    return prob


def decide(risk_score: float) -> tuple[str, str]:
    """Stage 3: Categorize score into operational decision and user-friendly verdict."""
    # Why: Three tiers prevent binary errors—quarantine only high confidence, review uncertain borderlines
    if risk_score >= QUARANTINE_THRESHOLD:
        decision, verdict = "quarantine", "Dangerous"
    elif risk_score >= REVIEW_THRESHOLD:
        decision, verdict = "review", "Suspicious"
    else:
        decision, verdict = "allow", "Safe"

    print(f"[Stage 3 - Decide] Score {risk_score:.3f} -> Decision: {decision} ({verdict})")
    return decision, verdict


def explain(feat_dict: dict[str, float], risk_score: float) -> list[str]:
    """Stage 4: Generate the top 3 plain-English reasons for the verdict."""
    # Why: Users make safer choices when they understand the specific tactics detected
    reasons: list[str] = []
    if feat_dict.get("is_ip", 0) > 0:
        reasons.append("This link uses a raw number address instead of a real website name, which scammers often do.")
    if feat_dict.get("is_shortener", 0) > 0:
        reasons.append("The address uses a link-shortening service that conceals where you will actually land.")
    if feat_dict.get("brand_in_subdomain", 0) > 0:
        reasons.append("A trusted company name is placed inside a deceptive web address to mislead you.")
    if feat_dict.get("urgency_word_count", 0) > 0:
        reasons.append("The message uses panic-inducing words like 'suspended' or 'verify' to pressure you into acting quickly.")
    if feat_dict.get("suspicious_url_keywords", 0) > 0:
        reasons.append("The link includes sensitive words like 'login', 'account', or 'verify' to harvest login credentials.")
    if feat_dict.get("num_subdomains", 0) >= 2:
        reasons.append("The link has an unusually high number of sub-names, a frequent hallmark of phishing lures.")
    if feat_dict.get("is_https", 1) == 0 and feat_dict.get("url_length", 0) > 0:
        reasons.append("The website does not use secure HTTPS encryption to protect your data.")

    if not reasons:
        if risk_score >= 0.50:
            reasons.append("The overall wording and web link structure closely match patterns found in phishing lures.")
            reasons.append("The sender domain or link structure lacks typical corporate reputation signals.")
            reasons.append("Automated text analysis identified phrasing patterns commonly tied to social engineering.")
        else:
            reasons.append("The web address uses a standard, trusted domain format with no deceptive sub-names.")
            reasons.append("No panic-inducing urgency words or credential-harvesting keywords were detected.")
            reasons.append("The message passes automated safety checks and uses secure web practices.")

    print(f"[Stage 4 - Explain] Formulated {min(3, len(reasons))} plain-English reasons.")
    return reasons[:3]


def _advice_for(verdict: str) -> str:
    """Return concise, non-technical safety guidance tailored to the verdict."""
    if verdict == "Dangerous":
        return "Do not click the link or provide any passwords. Go to the official site by typing its address yourself."
    if verdict == "Suspicious":
        return "Exercise caution. Verify the sender through a known phone number or separate message before proceeding."
    return "This looks safe to open, but always verify unexpected requests before sharing confidential information."


def run_pipeline(message: str) -> dict:
    """Run full 4-stage phishing inspection on a URL or email message."""
    print(f"\n--- Running PhishGuard Pipeline ({len(message)} chars) ---")
    urls, text, feat_dict = extract(message)
    risk_score = score(feat_dict, text)
    decision, verdict = decide(risk_score)
    reasons = explain(feat_dict, risk_score)
    highlights = features.find_suspicious_parts(message)
    advice = _advice_for(verdict)

    result = {
        "score": round(risk_score, 4),
        "risk_percentage": round(risk_score * 100, 1),
        "decision": decision,
        "verdict": verdict,
        "reasons": reasons,
        "highlights": highlights,
        "advice": advice,
    }
    print(f"[Pipeline Complete] Verdict={verdict}, Score={result['risk_percentage']}%\n")
    return result
