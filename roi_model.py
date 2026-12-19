"""Monthly ROI, break-even volume, and wrong-total sensitivity model."""

import json
from pathlib import Path

import pandas as pd

from schema import SCORED_FIELDS
from score import clean_value, is_match
from threshold_analysis import needs_review

PREDICTIONS_PATH = Path("outputs/predictions.json")
ANSWER_KEY_PATH = Path("data/answer_key.csv")

# --- Policy to Model ("B", "C", or "D") ---
SELECTED_POLICY = "D"  # Change to the policy you want to evaluate

# --- Cost & Volume Config (OBVIOUS PLACEHOLDERS — replace before citing) ---
MINUTES_MANUAL_PER_INVOICE = 10.0         # ASSUMPTION - replace with measured value
MINUTES_REVIEW_PER_FIELD = 1.0            # ASSUMPTION - replace with measured value
CLERK_COST_PER_HOUR_INR = 100.0           # ASSUMPTION - replace with measured value
INVOICES_PER_MONTH = 100                  # ASSUMPTION - replace with measured value
API_COST_PER_INVOICE_INR = 1.0            # ASSUMPTION - replace with measured value
MONTHLY_FIXED_TOOL_COST_INR = 1000.0      # ASSUMPTION - replace with measured value
WRONG_TOTAL_COST_SCENARIOS_INR = {        # ASSUMPTION - replace with measured value
    "low": 100.0,
    "medium": 1000.0,
    "high": 10000.0,
}


def measure_policy_rates(policy_code: str, answer_df: pd.DataFrame, preds_by_id: dict) -> tuple[int, float, float]:
    """Return (scored_docs, avg_fields_reviewed_per_doc, wrong_total_leak_rate)."""
    scored_docs = 0
    total_reviewed_fields = 0
    leaked_wrong_totals = 0

    for _, row in answer_df.iterrows():
        doc_id = row["doc_id"].strip()
        if not doc_id or doc_id not in preds_by_id:
            continue

        scored_docs += 1
        extraction = preds_by_id[doc_id].get("extraction")
        for field in SCORED_FIELDS:
            expected = clean_value(row[field])
            field_obj = (extraction or {}).get(field) or {}
            predicted = clean_value(field_obj.get("value"))
            confidence = field_obj.get("confidence", "low") if extraction else "error"

            if needs_review(policy_code, field, confidence):
                total_reviewed_fields += 1
            elif field == "total_amount" and not is_match(field, predicted, expected):
                leaked_wrong_totals += 1

    if scored_docs == 0:
        raise SystemExit("Error: No matching doc_id values found between answer_key.csv and predictions.json.")

    return scored_docs, total_reviewed_fields / scored_docs, leaked_wrong_totals / scored_docs


def variable_cost_per_invoice(avg_fields: float, leak_rate: float, wrong_total_cost: float) -> float:
    """Compute variable cost per invoice: API + clerk review time + expected leaked-total loss."""
    cost_per_min = CLERK_COST_PER_HOUR_INR / 60.0
    review_labor = avg_fields * MINUTES_REVIEW_PER_FIELD * cost_per_min
    expected_error_loss = leak_rate * wrong_total_cost
    return API_COST_PER_INVOICE_INR + review_labor + expected_error_loss


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise SystemExit(f"Error: '{PREDICTIONS_PATH}' not found. Run 'python extract.py' first.")
    if not ANSWER_KEY_PATH.exists():
        raise SystemExit(f"Error: '{ANSWER_KEY_PATH}' not found. Create your CSV answer key first.")
    if SELECTED_POLICY not in ("B", "C", "D"):
        raise SystemExit("Error: SELECTED_POLICY must be 'B', 'C', or 'D'.")

    preds_list = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    answer_df = pd.read_csv(ANSWER_KEY_PATH, dtype=str, keep_default_na=False)
    answer_df.columns = [c.strip() for c in answer_df.columns]
    preds_by_id = {row["doc_id"]: row for row in preds_list}

    docs, avg_fields_all, leak_all = measure_policy_rates("A", answer_df, preds_by_id)
    _, avg_fields_sel, leak_sel = measure_policy_rates(SELECTED_POLICY, answer_df, preds_by_id)

    manual_per_doc = (MINUTES_MANUAL_PER_INVOICE / 60.0) * CLERK_COST_PER_HOUR_INR
    manual_monthly = manual_per_doc * INVOICES_PER_MONTH

    print("\n[NOTE] Config uses placeholder assumptions. Replace with measured values before citing.")
    print(f"Measured on {docs} docs | Policy {SELECTED_POLICY}: "
          f"avg_fields={avg_fields_sel:.2f}/doc, wrong_total_leak_rate={leak_sel * 100:.1f}%")
    if leak_sel == 0.0:
        print("Notice: Measured wrong-total leak rate is 0.0%, so wrong-total cost sensitivity will look flat "
              "until tested on harder documents.")

    print(f"\n=== Monthly Cost & Break-Even Sensitivity ({INVOICES_PER_MONTH} invoices/month, INR) ===")
    print(f"{'Scenario':<10} {'Wrong-Total':>12} {'Manual':>12} {'Review All':>12} "
          f"{'Policy ' + SELECTED_POLICY:>12} {'Break-Even (docs/mo)':>22}")
    print("-" * 82)

    for label, wrong_cost in WRONG_TOTAL_COST_SCENARIOS_INR.items():
        var_all = variable_cost_per_invoice(avg_fields_all, leak_all, wrong_cost)
        var_sel = variable_cost_per_invoice(avg_fields_sel, leak_sel, wrong_cost)

        monthly_all = MONTHLY_FIXED_TOOL_COST_INR + (var_all * INVOICES_PER_MONTH)
        monthly_sel = MONTHLY_FIXED_TOOL_COST_INR + (var_sel * INVOICES_PER_MONTH)

        # Break-even volume = fixed monthly tool cost / per-invoice savings over manual
        savings_per_doc = manual_per_doc - var_sel
        be_str = f"{MONTHLY_FIXED_TOOL_COST_INR / savings_per_doc:.0f}" if savings_per_doc > 0 else "Never (costs more)"

        print(f"{label:<10} {wrong_cost:>12.2f} {manual_monthly:>12.2f} {monthly_all:>12.2f} "
              f"{monthly_sel:>12.2f} {be_str:>22}")


if __name__ == "__main__":
    main()