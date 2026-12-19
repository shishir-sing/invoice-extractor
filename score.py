"""Evaluate extraction predictions against a hand-checked CSV answer key."""

import json
from pathlib import Path

import pandas as pd

from schema import MONEY_FIELDS, SCORED_FIELDS

PREDICTIONS_PATH = Path("outputs/predictions.json")
ANSWER_KEY_PATH = Path("data/answer_key.csv")
ERRORS_CSV_PATH = Path("outputs/errors.csv")


def clean_value(raw) -> str | None:
    """Convert blank cells, NaN, or None into a consistent Python None."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip()
    return text if text != "" else None


def is_match(field: str, predicted: str | None, expected: str | None) -> bool:
    """Exact match after trimming/lowercasing; money fields match within 0.01."""
    if predicted is None and expected is None:
        return True
    if predicted is None or expected is None:
        return False

    if field in MONEY_FIELDS:
        try:
            # Strip commas in case the answer key CSV has formatted numbers
            pred_num = float(predicted.replace(",", ""))
            exp_num = float(expected.replace(",", ""))
            return abs(pred_num - exp_num) <= 0.01
        except ValueError:
            return False

    return predicted.lower() == expected.lower()


def passes_without_review(extraction: dict | None) -> bool:
    """Return True if a document clears the routing rule without human review."""
    if not extraction:
        return False
    for field in SCORED_FIELDS:
        conf = (extraction.get(field) or {}).get("confidence", "low")
        if conf == "low":
            return False
        if field in MONEY_FIELDS and conf == "medium":
            return False
    return True


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise SystemExit(f"Error: '{PREDICTIONS_PATH}' not found. Run 'python extract.py' first.")
    if not ANSWER_KEY_PATH.exists():
        raise SystemExit(f"Error: '{ANSWER_KEY_PATH}' not found. Create your CSV answer key first.")

    try:
        preds_list = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Error: Could not read '{PREDICTIONS_PATH}': {exc}")

    # Read all CSV cells as plain text so leading zeros in invoice numbers are preserved
    answer_df = pd.read_csv(ANSWER_KEY_PATH, dtype=str, keep_default_na=False)
    answer_df.columns = [c.strip() for c in answer_df.columns]

    required_cols = {"doc_id", *SCORED_FIELDS}
    missing_cols = required_cols - set(answer_df.columns)
    if missing_cols:
        raise SystemExit(f"Error: '{ANSWER_KEY_PATH}' is missing columns: {sorted(missing_cols)}")

    preds_by_id = {row["doc_id"]: row for row in preds_list}
    per_field = {f: {"correct": 0, "total": 0} for f in SCORED_FIELDS}
    calibration = {c: {"correct": 0, "total": 0} for c in ("high", "medium", "low")}
    error_rows = []

    scored_docs = 0
    perfect_docs = 0
    auto_pass_docs = 0
    empty_expected_total = 0
    hallucinations = 0

    for _, row in answer_df.iterrows():
        doc_id = row["doc_id"].strip()
        if not doc_id:
            continue
        pred_record = preds_by_id.get(doc_id)
        if pred_record is None:
            print(f"[WARNING] '{doc_id}' is in answer_key.csv but missing from predictions.json. Skipping.")
            continue

        scored_docs += 1
        extraction = pred_record.get("extraction")
        if passes_without_review(extraction):
            auto_pass_docs += 1

        doc_all_correct = True
        for field in SCORED_FIELDS:
            expected = clean_value(row[field])
            field_obj = (extraction or {}).get(field) or {}
            predicted = clean_value(field_obj.get("value"))
            confidence = field_obj.get("confidence", "low") if extraction else "error"

            if expected is None:
                empty_expected_total += 1
                if predicted is not None:
                    hallucinations += 1

            matched = is_match(field, predicted, expected)
            per_field[field]["total"] += 1
            if confidence in calibration:
                calibration[confidence]["total"] += 1
                if matched:
                    calibration[confidence]["correct"] += 1

            if matched:
                per_field[field]["correct"] += 1
            else:
                doc_all_correct = False
                error_rows.append({
                    "doc_id": doc_id,
                    "field": field,
                    "predicted": predicted if predicted is not None else "",
                    "expected": expected if expected is not None else "",
                    "confidence": confidence,
                })

        if doc_all_correct:
            perfect_docs += 1

    if scored_docs == 0:
        raise SystemExit("Error: No matching doc_id values found between answer_key.csv and predictions.json.")

    # Save detailed error log CSV
    ERRORS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        error_rows, columns=["doc_id", "field", "predicted", "expected", "confidence"]
    ).to_csv(ERRORS_CSV_PATH, index=False)

    # Compute and print summary metrics
    total_fields = sum(v["total"] for v in per_field.values())
    total_correct = sum(v["correct"] for v in per_field.values())
    field_acc = (total_correct / total_fields) * 100
    perfect_doc_pct = (perfect_docs / scored_docs) * 100
    auto_pass_pct = (auto_pass_docs / scored_docs) * 100
    halluc_str = (
        f"{(hallucinations / empty_expected_total) * 100:.1f}% ({hallucinations}/{empty_expected_total})"
        if empty_expected_total > 0
        else "N/A (0 empty fields in answer key)"
    )

    print(f"\n=== Evaluation Summary ({scored_docs} documents) ===")
    print(f"Overall field-level accuracy : {field_acc:.1f}% ({total_correct}/{total_fields})")
    print(f"Hallucination rate           : {halluc_str}")
    print(f"Documents 100% correct       : {perfect_doc_pct:.1f}% ({perfect_docs}/{scored_docs})")
    print(f"Auto-pass (no human review)  : {auto_pass_pct:.1f}% ({auto_pass_docs}/{scored_docs})")

    print("\n=== Per-Field Accuracy ===")
    print(f"{'Field':<16} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("-" * 46)
    for field in SCORED_FIELDS:
        c, t = per_field[field]["correct"], per_field[field]["total"]
        print(f"{field:<16} {c:>8} {t:>8} {(c / t) * 100:>9.1f}%")

    print("\n=== Confidence Calibration ===")
    print(f"{'Confidence':<16} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("-" * 46)
    for level in ("high", "medium", "low"):
        c, t = calibration[level]["correct"], calibration[level]["total"]
        acc = f"{(c / t) * 100:>9.1f}%" if t > 0 else f"{'N/A':>10}"
        print(f"{level:<16} {c:>8} {t:>8} {acc}")

    print(f"\nSaved {len(error_rows)} wrong field(s) to {ERRORS_CSV_PATH}")
if __name__ == "__main__":
    main()    