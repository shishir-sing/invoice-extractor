# BillFlow AI — Invoice Extractor & Human Review Queue

**Let the model do the typing; keep a person on every total.**

BillFlow AI is an accounts payable (AP) prototype for Indian SMBs that extracts 5 header fields (`vendor_name`, `gstin`, `invoice_number`, `invoice_date`, `total_amount`) plus display-only line items from invoice PDFs and photos using Gemini structured output (`gemini-3.8-flash` with fallback to `gemini-3.5-flash-lite`), then routes uncertain fields and every grand total to a human review queue (**Policy D**).

- **Live Demo & In-App PRD:** [invoice-extractor-u6x3.vercel.app](https://invoice-extractor-u6x3.vercel.app)
- **PRD (Google Doc):** [BillFlow AI PRD](https://docs.google.com/document/d/15b3I9RzsWDm5dojul7JKF511V_57MpO6OhiIqNQRbvE/edit)

---

## What's in This Repo

- `index.html` — Interactive case study, playable Policy A–D review queue, live file upload, heavy-scan ROI simulator, and in-app PRD tab.
- `api/extract.py` — Vercel serverless endpoint (`/api/extract`) with a 4 MB cap (`HTTP 413`), magic-byte MIME validation for PDF/JPG/PNG (`HTTP 400`), warm-instance per-IP rate limiting (`10 req / 10 min` → `HTTP 429`), and automatic Gemini model fallback.
- `degrade.py` & `run_stress.py` — Synthetic scan degradation generator and 36-run evaluation harness.
- `Data/answer_key_stress.csv` — Ground-truth answer key for the degraded-scan stress test.

---

## How to Run Locally

### 1. Prerequisites
- Python 3.10+
- A Google AI Studio API key (`GEMINI_API_KEY`)

### 2. Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Set Your API Key
```powershell
# Windows (PowerShell)
$env:GEMINI_API_KEY="your_api_key_here"
```
```bash
# macOS / Linux
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the Stress Test or Deploy Live
- **Run the degraded-scan evaluation locally:**
  ```bash
  python degrade.py
  python run_stress.py
  ```
- **Deploy the live web app + `/api/extract` endpoint:** Push to Vercel with `GEMINI_API_KEY` configured in your Vercel project environment variables.

---

## Evaluation Results (Synthetic Stress Test)

Tested on **12 base synthetic invoices × 3 quality levels = 36 test runs** (36 degraded variants of 12 base bills, not 36 independent real-world invoices).

### Accuracy by Quality Level
| Quality Level | Runs | Correct Fields | Field Accuracy | Wrong Totals |
| :--- | :---: | :---: | :---: | :---: |
| Mild (light blur / skew) | 12 | 59/60 | 98.3% | 0 |
| Medium (phone photo noise) | 12 | 59/60 | 98.3% | 0 |
| Heavy (severe blur / compression) | 12 | 16/60 | 26.7% | 6 |
| **All Stress-Tested Synthetic Runs** | **36** | **134/180** | **74.4%** | **6** |

### Routing Policy Comparison (n = 36 Runs)
| Policy | Flagging Rule | Doc STR | Field Leaks | Unchecked Wrong Totals | Avg Fields/Doc | Workload Cut |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Policy A** | Review all 5 fields | 0.0% | 0/180 | 0/36 | 5.00 | 0.0% |
| **Policy B** | Low confidence only | 66.7% | 24/180 | 3/36 (8.3%) | 0.83 | 83.3% |
| **Policy C** | Low + Med confidence | 55.6% | 13/180 | 2/36 (5.6%) | 1.14 | 77.2% |
| **Policy D (Default)** | Low + Med + always `total_amount` | 0.0% | 11/180 | **0/36\*** | 2.00 | **60.0%** |

- Policy D still leaves 11/180 field errors unflagged; `[TBD: which fields]`.
- \*Policy D routes 100% of `total_amount` values to a human reviewer, so 0/36 wrong totals pass unchecked; final error prevention assumes the human reviewer catches flagged mistakes (real-world catch rate is unmeasured).
- **Clean-set schema bug:** On the 12 clean base synthetic docs (5 with a field deliberately removed), conflating legitimately absent fields with low confidence false-flagged 41.7% (5/12) of clean bills.

---

## Known Limits & Privacy

- **Synthetic & private-sector scope:** Tested on synthetic private-sector-style invoices; public-sector workflows differ and I have not tested them.
- **Assumed ROI baselines:** Manual entry time (`360s/bill`), review time (`25s/field`), clerk hourly rate (`₹250/hr`), and wrong-total penalty (`₹2,500`) are illustrative assumptions until replaced with an informal `n=2–3` operator timing study.
- **Display-only line items:** Line items are shown for visual context in v1 and excluded from the 5-field accuracy score.
- **Privacy:** Don't upload bills with personal data. Files are sent to Google's Gemini API for extraction. Files are processed in memory by this app and are not stored.

---

## Attribution

Product design, evaluation, and testing by me; code generated with AI tools and reviewed by me.