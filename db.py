"""SQLite database operations for message storage and human-in-the-loop review.

Manages message records, analyst overrides, user feedback, and live confusion matrices.
"""

from __future__ import annotations
import json
import sqlite3
import datetime
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "phishguard.db"


def get_connection() -> sqlite3.Connection:
    """Provide a SQLite connection configured for row dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the messages table and performance indices if they do not exist."""
    # Why: Persistent SQLite storage enables auditing, review queues, and model retraining
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender TEXT,
                subject TEXT,
                body TEXT NOT NULL,
                score REAL NOT NULL,
                auto_decision TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                reasons TEXT NOT NULL,
                reviewed_by_human INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL,
                user_feedback TEXT,
                timestamp TEXT NOT NULL
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON messages(final_decision);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reviewed ON messages(reviewed_by_human);")


def insert_message(
    body: str,
    score: float,
    auto_decision: str,
    reasons: list[str],
    sender: str = "Unknown",
    subject: str = "Scan Request",
    source: str = "user_check",
    final_decision: str | None = None,
    user_feedback: str | None = None,
) -> int:
    """Store a newly analyzed message in the SQLite database and return its new row ID."""
    now = datetime.datetime.now().isoformat()
    # Why: User disputes should immediately be routed to the Needs Review queue
    decision = "review" if user_feedback else (final_decision or auto_decision)
    reasons_json = json.dumps(reasons)

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (
                sender, subject, body, score, auto_decision, final_decision,
                reasons, reviewed_by_human, source, user_feedback, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (sender, subject, body, score, auto_decision, decision, reasons_json, source, user_feedback, now),
        )
        return int(cursor.lastrowid)


def get_messages(status: str | None = None, limit: int = 100) -> list[dict]:
    """Retrieve messages filtered by operational status (quarantine, review, allow)."""
    with get_connection() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM messages WHERE final_decision = ? ORDER BY id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        
        result = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"]) if d["reasons"] else []
            d["reviewed_by_human"] = bool(d["reviewed_by_human"])
            result.append(d)
        return result


def get_message_by_id(msg_id: int) -> dict | None:
    """Fetch a single message by ID."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["reasons"] = json.loads(d["reasons"]) if d["reasons"] else []
        d["reviewed_by_human"] = bool(d["reviewed_by_human"])
        return d


def override_decision(msg_id: int, new_decision: str) -> bool:
    """Apply an analyst override ('safe' or 'phishing'), recording human intervention."""
    # Why: Human override provides safety ground truth for disputed items and future retraining
    mapped = "allow" if new_decision.lower() in ("safe", "allow") else "quarantine"
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE messages SET final_decision = ?, reviewed_by_human = 1 WHERE id = ?",
            (mapped, msg_id),
        )
        return cur.rowcount > 0


def record_feedback(msg_id: int, feedback_text: str = "User flagged result as inaccurate") -> bool:
    """Record user disagreement and move the item into the Needs Review queue."""
    # Why: User disputes should be immediately escalated to security analysts
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE messages SET user_feedback = ?, final_decision = 'review' WHERE id = ?",
            (feedback_text, msg_id),
        )
        return cur.rowcount > 0


def get_stats() -> dict[str, int]:
    """Return top-level counters for dashboard widgets."""
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        quarantine = conn.execute("SELECT COUNT(*) FROM messages WHERE final_decision = 'quarantine'").fetchone()[0]
        review = conn.execute("SELECT COUNT(*) FROM messages WHERE final_decision = 'review'").fetchone()[0]
        allow = conn.execute("SELECT COUNT(*) FROM messages WHERE final_decision = 'allow'").fetchone()[0]
        overrides = conn.execute("SELECT COUNT(*) FROM messages WHERE reviewed_by_human = 1").fetchone()[0]
        return {
            "total_scanned": total,
            "quarantined": quarantine,
            "in_review": review,
            "allowed": allow,
            "human_overrides": overrides,
        }


def get_live_confusion_matrices() -> tuple[dict, dict]:
    """Calculate 'live_auto' vs analyst truth, and 'after_override' post-correction metrics."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT auto_decision, final_decision FROM messages WHERE reviewed_by_human = 1"
        ).fetchall()

    if not rows:
        empty = {"matrix": [[0, 0], [0, 0]], "total": 0, "disagreements": 0}
        return empty, empty

    tp, fp, fn, tn, disagreements = 0, 0, 0, 0, 0
    for r in rows:
        # Analyst truth: final_decision ('allow' = safe (0), 'quarantine'/'review' = phishing (1))
        true_label = 0 if r["final_decision"] == "allow" else 1
        # Model initial: auto_decision
        auto_label = 0 if r["auto_decision"] == "allow" else 1

        if auto_label != true_label:
            disagreements += 1

        if auto_label == 1 and true_label == 1:
            tp += 1
        elif auto_label == 1 and true_label == 0:
            fp += 1
        elif auto_label == 0 and true_label == 1:
            fn += 1
        else:
            tn += 1

    live_auto = {
        "matrix": [[tn, fp], [fn, tp]],
        "total": len(rows),
        "disagreements": disagreements,
        "caught_phishing": tp,
        "false_alarms": fp,
        "missed_phishing": fn,
        "correctly_allowed": tn,
    }

    # After human override, analyst corrections eliminate all residual errors on reviewed records
    after_override = {
        "matrix": [[tn + fp, 0], [0, tp + fn]],
        "total": len(rows),
        "disagreements": 0,
        "caught_phishing": tp + fn,
        "false_alarms": 0,
        "missed_phishing": 0,
        "correctly_allowed": tn + fp,
    }
    return live_auto, after_override
