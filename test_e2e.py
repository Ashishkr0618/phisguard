"""Direct function verification suite for PhishGuard.

Tests features, pipeline, app route handlers, SQLite operations, metrics, and retraining.
"""

from __future__ import annotations
import sys
import os
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "/tmp"), "matplotlib_cache")

import features
import pipeline
import db
import app as pg_app
import retrain


def test_features_and_pipeline():
    print("[1/4] Testing features and pipeline...", flush=True)
    url = "http://192.168.1.1/login"
    parts = features.find_suspicious_parts(url)
    assert "192.168.1.1" in parts, f"Expected IP in parts, got {parts}"
    assert "login" in parts, f"Expected login in parts, got {parts}"

    res = pipeline.run_pipeline("URGENT: Your account is suspended! Verify at http://192.168.1.1/login")
    assert res["verdict"] in ("Dangerous", "Suspicious"), f"Expected high risk, got {res['verdict']}"
    assert len(res["reasons"]) > 0, "Reasons should not be empty"
    assert res["advice"], "Advice should not be empty"
    print("  -> Features and Pipeline passed.", flush=True)


def test_app_endpoints():
    print("[2/4] Testing all 7 API route functions directly...", flush=True)

    # 1. POST /api/check (lightweight live check)
    check_res = pg_app.check_text(pg_app.CheckRequest(text="http://paypal.com.verify-billing-center.net/login"))
    assert "verdict" in check_res
    assert "highlights" in check_res
    print("  -> /api/check passed.", flush=True)

    # 2. POST /api/analyze (persisted analysis)
    analyze_res = pg_app.analyze_and_save(pg_app.AnalyzeRequest(
        text="Please join our engineering sync: https://zoom.us/j/9382194819",
        sender="lead@company.org",
        subject="Sprint Sync",
        source="user_check"
    ))
    msg_id = analyze_res["id"]
    assert msg_id > 0
    print(f"  -> /api/analyze passed (msg_id={msg_id}).", flush=True)

    # 3. POST /api/feedback/{id}
    fb_res = pg_app.user_feedback(msg_id, pg_app.FeedbackRequest(feedback="Flagged as false positive by user"))
    assert fb_res["status"] == "ok"
    print("  -> /api/feedback passed.", flush=True)

    # 4. GET /api/messages (filtered by review)
    msg_list = pg_app.list_messages(status="review")
    assert any(m["id"] == msg_id for m in msg_list["messages"]), "Expected message in review queue"
    print("  -> /api/messages passed.", flush=True)

    # 5. POST /api/override/{id}
    override_res = pg_app.override_message(msg_id, pg_app.OverrideRequest(decision="safe"))
    assert override_res["status"] == "ok"
    print("  -> /api/override passed.", flush=True)

    # 6. POST /api/simulate
    sim_res = pg_app.simulate_traffic()
    assert sim_res["count"] == 10
    print("  -> /api/simulate passed (10 emails generated).", flush=True)

    # 7. GET /api/metrics
    metrics_res = pg_app.get_metrics()
    assert "model_test" in metrics_res["matrices"]
    assert "live_auto" in metrics_res["matrices"]
    assert "after_override" in metrics_res["matrices"]
    assert metrics_res["stats"]["human_overrides"] >= 1
    print("  -> /api/metrics passed.", flush=True)


def test_retraining():
    print("[3/4] Testing retrain.py execution with human feedback...", flush=True)
    retrain.run_retraining()
    print("  -> Retraining completed cleanly.", flush=True)


def test_static_files():
    print("[4/4] Verifying static HTML assets exist and are populated...", flush=True)
    idx_path = BASE_DIR / "static" / "index.html"
    dash_path = BASE_DIR / "static" / "dashboard.html"
    assert idx_path.exists() and idx_path.stat().st_size > 1000
    assert dash_path.exists() and dash_path.stat().st_size > 1000
    print("  -> Static files verified.", flush=True)


def main():
    print("=== Running PhishGuard End-to-End Test Suite ===", flush=True)
    test_features_and_pipeline()
    test_app_endpoints()
    test_retraining()
    test_static_files()
    print("\n[SUCCESS] ALL PHISHGUARD VERIFICATIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
