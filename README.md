# PhishGuard 🛡️

A real-time phishing checker with human override. Built for transparency, speed, and simplicity: no microservices, no external API dependencies, and completely readable Python code.

---

## ⚡ Quickstart (3 Commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model, tune thresholds, and generate artifacts
python train.py

# 3. Start local server
uvicorn app:app --reload
```

Then open your browser at:
- **Normal User Quick Check:** [http://localhost:8000](http://localhost:8000)
- **Reviewer Triage Dashboard:** [http://localhost:8000/dashboard](http://localhost:8000/dashboard)

---

## 📐 Architecture Diagram

```
+--------------------------------------------------------------------------+
|                               PHISHGUARD                                 |
+--------------------------------------------------------------------------+
|                                                                          |
|   [Normal User UI]                 [Security Analyst Dashboard]          |
|   (index.html - Live Check)        (dashboard.html - Live Queues)        |
|             |                                    |                       |
|             | (POST /api/check)                  | (Overrides, Stream)   |
|             v                                    v                       |
|   +-------------------+                +--------------------+            |
|   |   FastAPI App     |<-------------->|   SQLite Database  |            |
|   |     (app.py)      |                |  (phishguard.db)   |            |
|   +---------+---------+                +---------+----------+            |
|             |                                    |                       |
|             v                                    v                       |
|   +---------------------------------------------------------+            |
|   |                  AGENTIC PIPELINE                       |            |
|   |                   (pipeline.py)                         |            |
|   |                                                         |            |
|   |  1. EXTRACT   --> URLs, text length, heuristics         |            |
|   |  2. SCORE     --> Calibrated probability (0.0 - 1.0)    |            |
|   |  3. DECIDE    --> Quarantine | Needs Review | Allow     |            |
|   |  4. EXPLAIN   --> Top 3 plain English reasons & advice  |            |
|   +----------------------------+----------------------------+            |
|                                |                                         |
|                                v                                         |
|   +---------------------------------------------------------+            |
|   |                    MODEL ARTIFACTS                      |            |
|   |  * model.joblib (Calibrated Random Forest + TF-IDF)     |            |
|   |  * thresholds.json (Precision & Recall calibrated)      |            |
|   |  * metrics.json & confusion_matrix.png                  |            |
|   +---------------------------------------------------------+            |
|                                ^                                         |
|                                |                                         |
|   +----------------------------+----------------------------+            |
|   |                  HUMAN RETRAINING LOOP                  |            |
|   |                     (retrain.py)                        |            |
|   |  Pulls analyst-reviewed labels from SQLite to improve    |            |
|   |  future accuracy on tricky edge cases                   |            |
|   +---------------------------------------------------------+            |
+--------------------------------------------------------------------------+
```

---

## 🎯 How Operational Thresholds Work

Instead of naively splitting at `0.50`, PhishGuard uses a three-tier policy calibrated for real-world risk:

1. **Quarantine (`>= 0.90` / Dangerous):**
   - High confidence threat.
   - Tuned on validation data to achieve **&ge; 98% precision** to prevent falsely isolating critical legitimate communications.
2. **Needs Review (`0.40 - 0.90` / Suspicious):**
   - Borderline or ambiguous cases (e.g. urgent invoice reminders or newly registered domains).
   - Tuned to achieve **&ge; 97% recall** so potential threats are safely intercepted and placed in the analyst queue rather than silently admitted.
3. **Allow (`< 0.40` / Safe):**
   - Verified low-risk communications containing authentic domain hierarchies and clean lexical signals.

Thresholds are dynamically persisted in `thresholds.json` during training and read automatically by the live pipeline.

---

## 📊 Confusion Matrix Explained

The test confusion matrix evaluates model performance on an unseen, domain-isolated test partition:

```
                  PREDICTED SAFE       PREDICTED PHISHING
ACTUAL SAFE       [ Correctly Allowed ]    [ False Alarm     ]
ACTUAL PHISHING   [ Missed Phishing   ]    [ Caught Phishing ]
```

- **Caught Phishing (True Positive):** Malicious emails correctly flagged and prevented from reaching users.
- **Missed Phishing (False Negative):** Sneaky phishing emails wrongly classified as safe.
- **False Alarm (False Positive):** Legitimate emails mistakenly flagged as phishing, creating friction.
- **Correctly Allowed (True Negative):** Authentic emails delivered cleanly with zero disruption.

In the Reviewer Dashboard, you can toggle between:
1. **Model on Test Data:** Baseline offline benchmark on unseen domains.
2. **Live (Reviewed):** Comparison between initial model predictions and human expert determinations.
3. **After Human Fix:** Operational state showing 0 residual errors on human-reviewed items.

---

## 🧪 Hard Cases Evaluation

PhishGuard includes 50 hand-crafted edge cases (`data/hard_cases.json`):
- **Tricky Legitimate:** Real emails containing urgency ("Invoice due immediately", "Server outage reported", "Reset password").
- **Stealthy Phishing:** Malicious lures with polite wording and clean HTTPS links ("Team sync notes", "Lunch catering menu").

These hard cases highlight why **human override is critical**: automated models struggle on subtle context clues, and human reviewers bridge the gap.

---

## ⚠️ Limitations & Future Ideas

### Current Limitations
1. **HTML Rendering:** Analyzes raw link text and email bodies; does not execute JavaScript or render DOM layouts.
2. **Zero-Day Shorteners:** Relies on known shortener domains (`bit.ly`, `tinyurl.com`, etc.) rather than recursively expanding redirects.
3. **Domain Age Heuristics:** Evaluates syntactic domain structure rather than live WHOIS registration age.

### 3 Future Ideas
1. **Recursive Link Unfurler:** Follow HTTP 301/302 redirects in an isolated sandbox to inspect the final landing URL and DOM payload.
2. **Automated Active Learning Trigger:** Auto-trigger `retrain.py` whenever analyst overrides cross a threshold (e.g. 25 verified corrections).
3. **Visual Brand Similarity Detection:** Take a headless screenshot of the link and use computer vision embeddings to detect logos on unverified domains.
