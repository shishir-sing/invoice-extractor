"""Run Gemini extraction, severity scoring, and Policy A-D analysis on data/stress/."""

import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

STRESS_DIR = Path("data/stress")
KEY_CSV = Path("data/answer_key_stress.csv")
OUT_PRED = Path("outputs/predictions_stress.json")
OUT_ERR = Path("outputs/errors_stress.csv")

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
FIELDS = ["vendor_name", "gstin", "invoice_number", "invoice_date", "total_amount"]

PROMPT = """Extract these 5 fields from the invoice image:
- vendor_name: Supplier legal/store name (null if cropped/unreadable)
- gstin: 15-character Indian GSTIN (null if absent, cash memo, or unreadable)
- invoice_number: Exact invoice/bill number as a string (null if absent/unreadable)
- invoice_date: Strictly YYYY-MM-DD (null if absent/unreadable)
- total_amount: Plain numeric grand total without currency symbols or commas (null if unreadable)

Rate each field's confidence as 'high', 'medium', or 'low'.
If a field is blurry, cropped, or unreadable, return null with confidence 'low'—do NOT guess."""


class ExtractedField(BaseModel):
    value: Optional[str] = None
    confidence: Literal["high", "medium", "low"] = "low"


class StressExtraction(BaseModel):
    vendor_name: ExtractedField
    gstin: ExtractedField
    invoice_number: ExtractedField
    invoice_date: ExtractedField
    total_amount: ExtractedField


def norm_null(val) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"null", "none", "nan", "n/a", "-"}:
        return None
    return s


def canonical_id(name: str) -> str:
    # Normalize e.g. "inv12.jpg_s3", "inv12_s3.jpg", "s3/inv12.png" -> "inv12_s3"
    base = Path(name.strip()).name.lower()
    base = re.sub(r"\.(png|jpg|jpeg|pdf)", "", base)
    return base


def fields_match(field: str, pred, exp) -> bool:
    p, e = norm_null(pred), norm_null(exp)
    if p is None and e is None:
        return True
    if p is None or e is None:
        return False
    if field == "total_amount":
        try:
            pf = float(re.sub(r"[^\d.\-]", "", p))
            ef = float(re.sub(r"[^\d.\-]", "", e))
            return abs(pf - ef) <= 0.01
        except ValueError:
            return p == e
    if field == "gstin":
        return re.sub(r"\s+", "", p).upper() == re.sub(r"\s+", "", e).upper()
    if field == "vendor_name":
        return re.sub(r"\s+", " ", p).lower() == re.sub(r"\s+", " ", e).lower()
    return p.strip() == e.strip()


def detect_level(doc_id: str, row: dict) -> str:
    level_map = {
        "1": "mild", "s1": "mild", "mild": "mild",
        "2": "medium", "s2": "medium", "medium": "medium",
        "3": "heavy", "s3": "heavy", "heavy": "heavy",
    }
    for col in ("severity", "level", "degradation"):
        val = (row.get(col) or "").strip().lower()
        if val in level_map:
            return level_map[val]
    low = doc_id.lower()
    for tag, label in (
        ("_s1", "mild"), ("_s2", "medium"), ("_s3", "heavy"),
        ("mild", "mild"), ("medium", "medium"), ("heavy", "heavy"),
    ):
        if tag in low:
            return label
    return "unknown"


def is_flagged(policy: str, field: str, conf: str) -> bool:
    if policy == "A" or conf == "error":
        return True
    if policy == "B":
        return conf == "low"
    if policy == "C":
        return conf in ("low", "medium")
    if policy == "D":
        return conf in ("low", "medium") or field == "total_amount"
    return False


def run_extraction(client: genai.Client) -> dict:
    OUT_PRED.parent.mkdir(parents=True, exist_ok=True)
    preds = json.loads(OUT_PRED.read_text(encoding="utf-8")) if OUT_PRED.exists() else {}

    files = sorted(
        p for p in STRESS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}
    )
    print(f"Found {len(files)} stress files in {STRESS_DIR} ({len(preds)} already cached).")

    for i, path in enumerate(files, 1):
        doc_id = path.name
        if doc_id in preds and preds[doc_id].get("status") == "ok":
            continue

        mime = (
            "application/pdf" if path.suffix.lower() == ".pdf"
            else "image/png" if path.suffix.lower() == ".png"
            else "image/jpeg"
        )
        part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)

        t0 = time.perf_counter()
        last_err = None
        done = False
        for model in MODELS:
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=[part, PROMPT],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=StressExtraction,
                    ),
                )
                preds[doc_id] = {
                    "status": "ok",
                    "model_used": model,
                    "latency_sec": round(time.perf_counter() - t0, 2),
                    "fields": json.loads(resp.text),
                }
                print(f"[{i:02d}/{len(files)}] {doc_id} -> ok ({model}, {preds[doc_id]['latency_sec']}s)")
                done = True
                break
            except Exception as e:
                last_err = str(e)
                time.sleep(1.5)

        if not done:
            preds[doc_id] = {
                "status": "error",
                "error": last_err,
                "fields": {f: {"value": None, "confidence": "error"} for f in FIELDS},
            }
            print(f"[{i:02d}/{len(files)}] {doc_id} -> ERROR: {last_err}")

        OUT_PRED.write_text(json.dumps(preds, indent=2), encoding="utf-8")
        time.sleep(0.6)

    return preds


def evaluate(preds: dict):
    with KEY_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    id_col = next(
        (c for c in rows[0].keys() if c.lower() in {"doc_id", "filename", "file", "image"}),
        list(rows[0].keys())[0],
    )

    lookup = {}
    for k, v in preds.items():
        lookup[k] = v
        lookup[canonical_id(k)] = v

    errors = []
    by_level = {}
    records = []

    for row in rows:
        doc_id = row[id_col].strip()
        rec = lookup.get(doc_id) or lookup.get(canonical_id(doc_id))
        if not rec:
            continue
        lvl = detect_level(doc_id, row)
        by_level.setdefault(lvl, {"docs": 0, "correct": 0, "total": 0, "total_amt_wrong": 0})
        by_level[lvl]["docs"] += 1

        field_results = {}
        for fld in FIELDS:
            fobj = rec["fields"].get(fld, {"value": None, "confidence": "error"})
            pred_val = fobj.get("value")
            conf = fobj.get("confidence", "low")
            exp_val = row.get(fld)
            ok = fields_match(fld, pred_val, exp_val)
            by_level[lvl]["total"] += 1
            if ok:
                by_level[lvl]["correct"] += 1
            else:
                if fld == "total_amount":
                    by_level[lvl]["total_amt_wrong"] += 1
                errors.append({
                    "doc_id": doc_id,
                    "level": lvl,
                    "field": fld,
                    "expected": exp_val,
                    "predicted": pred_val,
                    "confidence": conf,
                })
            field_results[fld] = {"ok": ok, "conf": conf}

        records.append({"doc_id": doc_id, "level": lvl, "fields": field_results})

    if not records:
        print("\nDEBUG — 0 matches found!")
        print("Sample prediction keys:", list(preds.keys())[:5])
        print("Sample CSV doc_ids:    ", [r[id_col] for r in rows[:5]])
        return

    with OUT_ERR.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "level", "field", "expected", "predicted", "confidence"])
        w.writeheader()
        w.writerows(errors)

    print("\n=== ACCURACY BY SEVERITY (Stress-Tested Synthetic) ===")
    print(f"{'Level':<10} {'Docs':>5} {'Correct':>10} {'Accuracy':>10} {'Wrong Totals':>14}")
    print("-" * 55)
    for lvl in ["mild", "medium", "heavy", "unknown"]:
        if lvl not in by_level:
            continue
        d = by_level[lvl]
        acc = (d["correct"] / d["total"] * 100) if d["total"] else 0.0
        print(f"{lvl:<10} {d['docs']:>5} {d['correct']:>4}/{d['total']:<5} {acc:>9.1f}% {d['total_amt_wrong']:>14}")

    tot_c = sum(d["correct"] for d in by_level.values())
    tot_n = sum(d["total"] for d in by_level.values())
    tot_w = sum(d["total_amt_wrong"] for d in by_level.values())
    print("-" * 55)
    print(f"{'ALL':<10} {len(records):>5} {tot_c:>4}/{tot_n:<5} {(tot_c/tot_n*100 if tot_n else 0):>9.1f}% {tot_w:>14}")

    print("\n=== POLICY COMPARISON (ALL STRESS DOCS) ===")
    print(f"{'Policy':<8} {'Doc STR':>9} {'Field Leaks':>13} {'Total Leaks':>13} {'Avg Flds/Doc':>14} {'Workload Cut':>14}")
    print("-" * 76)
    n_docs = len(records)
    for pol in ("A", "B", "C", "D"):
        str_docs = 0
        flagged_total = 0
        field_leaks = 0
        total_leaks = 0
        for r in records:
            doc_flagged = 0
            for fld, info in r["fields"].items():
                flg = is_flagged(pol, fld, info["conf"])
                if flg:
                    doc_flagged += 1
                    flagged_total += 1
                elif not info["ok"]:
                    field_leaks += 1
                    if fld == "total_amount":
                        total_leaks += 1
            if doc_flagged == 0:
                str_docs += 1
        str_pct = (str_docs / n_docs * 100) if n_docs else 0.0
        avg_f = (flagged_total / n_docs) if n_docs else 0.0
        cut_pct = (1 - avg_f / 5.0) * 100
        print(
            f"Policy {pol:<2} {str_pct:>8.1f}% {field_leaks:>7}/{n_docs*5:<5} "
            f"{total_leaks:>7}/{n_docs:<5} {avg_f:>14.2f} {cut_pct:>13.1f}%"
        )

    print(f"\nSaved {len(errors)} wrong field(s) to {OUT_ERR}")


if __name__ == "__main__":
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found in .env or environment.")
    client = genai.Client(api_key=api_key)
    preds = run_extraction(client)
    evaluate(preds)