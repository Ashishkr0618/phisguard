"""FastAPI application for PhishGuard.

Provides 7 clean API endpoints for real-time inspection, database persistence,
human reviewer overrides, live traffic simulation, and confusion matrix metrics.
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import db
import pipeline

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
METRICS_PATH = BASE_DIR / "metrics.json"

app = FastAPI(title="PhishGuard API", version="1.0.0")
db.init_db()

# Mount static folder for plain HTML/JS assets
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CheckRequest(BaseModel):
    text: str


class AnalyzeRequest(BaseModel):
    text: str
    sender: Optional[str] = "user@domain.local"
    subject: Optional[str] = "Manual Scan Submission"
    source: Optional[str] = "user_check"
    user_feedback: Optional[str] = None


class FeedbackRequest(BaseModel):
    feedback: Optional[str] = "User flagged result as inaccurate"


class OverrideRequest(BaseModel):
    decision: str


# Pool of realistic emails for traffic simulation across all three operational queues
SIMULATION_POOL_QUARANTINE = [
    {"sender": "security@chase-support-alert.com", "subject": "Urgent: Account Suspended", "text": "URGENT: Your online banking access is temporarily suspended. Verify your credentials immediately: http://192.168.1.104/chase/login"},
    {"sender": "billing@netflix-member-update.xyz", "subject": "Payment declined - Action required", "text": "We could not process your latest subscription payment. Update your credit card details within 24 hours: https://netflix.account-billing-alert.xyz/confirm"},
    {"sender": "hr-portal@appleid.apple.com.secure-update-acc.org", "subject": "Critical: Verify Direct Deposit", "text": "Action required immediately: Confirm your direct deposit bank details to prevent salary payment delay: https://appleid.apple.com.secure-update-acc.org/payroll"},
    {"sender": "support@wellsfargo-online-secure.cc", "subject": "Unauthorized transaction flagged", "text": "Alert: Unauthorized withdrawal of $850.00 detected. Verify your password now to cancel: http://wellsfargo-online-secure.cc/verify"},
    {"sender": "courier@cutt.ly", "subject": "Package delivery notification", "text": "Your express parcel cannot be delivered due to incomplete address. Confirm address immediately: https://cutt.ly/parcel-redirection-notice"},
]

SIMULATION_POOL_REVIEW = [
    {"sender": "accounts@vendor-billing-center.net", "subject": "Overdue Invoice #INV-88219", "text": "Urgent action required: Your vendor software license is expired. Review invoice and submit payment: http://vendor-billing-center.net/pay/88219", "feedback": "Employee flagged: Unrecognized vendor asking for immediate ACH payment."},
    {"sender": "it-helpdesk@corporate-support.info", "subject": "Mandatory Password Expiration Notice", "text": "Your corporate workstation password will expire in 12 hours. Maintain access: https://corporate-support.info/ad-reset", "feedback": "User reported: Sender email domain is .info instead of our company .com."},
    {"sender": "cfo-office@gmail.com", "subject": "Confidential: Quick task before 3pm", "text": "Are you at your desk? I need an urgent wire transfer initiated for a partner deposit before end of banking day.", "feedback": "Flagged by Finance: Executive impersonation attempt from personal webmail."},
    {"sender": "dave@external-contractor.org", "subject": "Project specifications draft", "text": "Hi team, please find the updated project architecture diagram shared at http://bit.ly/arch-specs-rev4", "feedback": "User flagged: Legitimate contractor using shortened URL link."},
    {"sender": "hr@employee-survey-portal.top", "subject": "Annual Employee Satisfaction Survey", "text": "Please complete your mandatory Q4 employee survey before Friday: https://employee-survey-portal.top/login", "feedback": "Flagged by HR: Phishing simulation or suspicious third-party survey host."},
]

SIMULATION_POOL_ALLOW = [
    {"sender": "notifications@github.com", "subject": "New sign-in from Chrome on macOS", "text": "A new sign-in was detected on your account. If this was you, no action is needed. Review activity: https://github.com/settings/security"},
    {"sender": "calendar-invites@google.com", "subject": "Quarterly Sprint Retrospective", "text": "Hi team, here is the agenda for our retrospective meeting today at 2 PM. Join link: https://meet.google.com/abc-defg-hij"},
    {"sender": "support@stripe.com", "subject": "Your monthly receipt", "text": "Thank you for your business. Your monthly receipt is ready to download at https://billing.stripe.com/invoice/92819"},
    {"sender": "admin@microsoft.com", "subject": "Security patch summary", "text": "The monthly Windows server patch summary is available. Read the bulletin: https://learn.microsoft.com/en-us/security-updates"},
    {"sender": "jira@atlassian.net", "subject": "Sprint 42 completed: 18 issues closed", "text": "Sprint 42 has finished. View sprint burndown chart and release notes at https://id.atlassian.com/jira/reports"},
]


@app.get("/")
def serve_index():
    """Serve the public Quick Check page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/dashboard")
def serve_dashboard():
    """Serve the security analyst reviewer dashboard."""
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.post("/api/check")
def check_text(req: CheckRequest):
    """Run lightweight in-memory live check without touching the database."""
    # Why: Debounced keystroke scans need maximum speed and zero database write overhead
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    result = pipeline.run_pipeline(req.text)
    return result


@app.post("/api/analyze")
def analyze_and_save(req: AnalyzeRequest):
    """Run full pipeline and persist the result into the review queue database."""
    # Why: User-submitted reports and inbox items need persistent IDs for analyst triage
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    res = pipeline.run_pipeline(req.text)
    msg_id = db.insert_message(
        body=req.text,
        score=res["score"],
        auto_decision=res["decision"],
        reasons=res["reasons"],
        sender=req.sender or "user@domain.local",
        subject=req.subject or "Scan Submission",
        source=req.source or "user_check",
        user_feedback=req.user_feedback,
    )
    res["id"] = msg_id
    if req.user_feedback:
        res["decision"] = "review"
    return res


@app.post("/api/feedback/{msg_id}")
def user_feedback(msg_id: int, req: Optional[FeedbackRequest] = None):
    """Record user disagreement and escalate the item into the Needs Review queue."""
    # Why: False positives and false negatives reported by users require prompt analyst verification
    fb_text = req.feedback if req and req.feedback else "User flagged result as inaccurate"
    success = db.record_feedback(msg_id, fb_text)
    if not success:
        raise HTTPException(status_code=404, detail="Message not found.")
    return {"status": "ok", "message": "Feedback recorded and message escalated to review queue."}


@app.get("/api/messages")
def list_messages(status: Optional[str] = None, limit: int = 100):
    """Retrieve message queue filtered by operational status (quarantine, review, allow)."""
    messages = db.get_messages(status=status, limit=limit)
    return {"status": "ok", "count": len(messages), "messages": messages}


@app.post("/api/override/{msg_id}")
def override_message(msg_id: int, req: OverrideRequest):
    """Security reviewer overrides the model decision ('safe' or 'phishing')."""
    # Why: Human analysts possess final authority to correct mistakes and generate ground-truth labels
    if req.decision.lower() not in ("safe", "phishing", "allow", "quarantine"):
        raise HTTPException(status_code=400, detail="Decision must be 'safe' or 'phishing'.")
    success = db.override_decision(msg_id, req.decision)
    if not success:
        raise HTTPException(status_code=404, detail="Message not found.")
    return {"status": "ok", "id": msg_id, "new_decision": req.decision}


@app.get("/api/metrics")
def get_metrics():
    """Return offline test set metrics alongside live-analyst and post-override confusion matrices."""
    # Why: Exposing three matrices contrasts offline benchmarks with real operational human impact
    test_metrics = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            test_metrics = json.load(f)

    live_auto, after_override = db.get_live_confusion_matrices()
    stats = db.get_stats()

    return {
        "status": "ok",
        "stats": stats,
        "matrices": {
            "model_test": {
                "matrix": test_metrics.get("confusion_matrix", [[0, 0], [0, 0]]),
                "accuracy": test_metrics.get("accuracy", 0.0),
                "precision": test_metrics.get("precision", 0.0),
                "recall": test_metrics.get("recall", 0.0),
                "f1": test_metrics.get("f1", 0.0),
                "roc_auc": test_metrics.get("roc_auc", 0.0),
                "total": test_metrics.get("test_samples", 0),
            },
            "live_auto": live_auto,
            "after_override": after_override,
        },
        "top_features": test_metrics.get("top_features", []),
        "hard_cases": test_metrics.get("hard_cases", {}),
    }


@app.post("/api/simulate")
def simulate_traffic():
    """Push 10 balanced emails across Quarantine, Needs Review, and Allowed queues."""
    # Why: Ensures all three operational queues are actively populated with realistic events
    created = []
    # Guarantee 3 Quarantine, 4 Needs Review (user flagged/borderline), 3 Allowed
    selected = (
        random.sample(SIMULATION_POOL_QUARANTINE, 3)
        + random.sample(SIMULATION_POOL_REVIEW, 4)
        + random.sample(SIMULATION_POOL_ALLOW, 3)
    )
    random.shuffle(selected)
    for s in selected:
        res = pipeline.run_pipeline(s["text"])
        msg_id = db.insert_message(
            body=s["text"],
            score=res["score"],
            auto_decision=res["decision"],
            reasons=res["reasons"],
            sender=s["sender"],
            subject=s["subject"],
            source="simulation",
            user_feedback=s.get("feedback"),
        )
        res["id"] = msg_id
        res["sender"] = s["sender"]
        res["subject"] = s["subject"]
        res["feedback"] = s.get("feedback")
        created.append(res)
    return {"status": "ok", "count": len(created), "messages": created}


@app.post("/api/simulate/borderline")
def simulate_borderline():
    """Inject a specific user-flagged borderline email directly into the Needs Review queue."""
    # Why: Allows reviewers to immediately test human triage on an ambiguous, disputed email
    sample = random.choice(SIMULATION_POOL_REVIEW)
    res = pipeline.run_pipeline(sample["text"])
    msg_id = db.insert_message(
        body=sample["text"],
        score=res["score"],
        auto_decision=res["decision"],
        reasons=res["reasons"],
        sender=sample["sender"],
        subject=sample["subject"],
        source="simulation",
        user_feedback=sample.get("feedback"),
    )
    res["id"] = msg_id
    res["sender"] = sample["sender"]
    res["subject"] = sample["subject"]
    res["feedback"] = sample.get("feedback")
    return {"status": "ok", "message": res}
