"""Compare human-review routing policies on straight-through rate, error leak, and review load."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from schema import SCORED_FIELDS
from score import clean_value, is_match

PREDICTIONS_PATH = Path("outputs/predictions.json")
ANSWER_KEY_PATH = Path("data/answer_key.csv")
CHART_PATH = Path("outputs/threshold_comparison.png")

POLICIES = [
    ("A: Review all fields", "A"),
    ("B: Low only", "B"),
    ("C: Low + Medium", "C"),
    ("D: Low + Med + Total", "D"),
]


def needs_review(policy_code: str, field: str, confidence: str) -> bool:
    """Return True if the routing policy sends this field to a human reviewer."""
    if policy_code == "A":
        return True
    # Always route failed extractions ("error") to a human reviewer
    if confidence == "error":
        return True
    if policy_code == "B":
        return confidence == "low"
    if policy_code == "C":
        return confidence in ("low", "medium")
    if policy_code == "D":
        return confidence in ("low", "medium") or field == "total_amount"
    raise ValueError(f"Unknown policy: {policy_code}")


def evaluate_policy(policy_code: str, answer_df: pd.DataFrame, preds_by_id: dict) -> dict:
    """Compute straight-through rate, leaked errors, and average reviewed fields for one policy."""
    scored_docs = 0
    straight_through_docs = 0
    leaked_errors = 0
    total_reviewed_fields = 0

    for _, row in answer_df.iterrows():
        doc_id = row["doc_id"].strip()
        if not doc_id or doc_id not in preds_by_id:
            continue

        scored_docs += 1
        extraction = preds_by_id[doc_id].get("extraction")
        doc_reviewed_fields = 0

        for field in SCORED_FIELDS:
            expected = clean_value(row[field])
            field_obj = (extraction or {}).get(field) or {}
            predicted = clean_value(field_obj.get("value"))
            confidence = field_obj.get("confidence", "low") if extraction else "error"

            flagged = needs_review(policy_code, field, confidence)
            if flagged:
                doc_reviewed_fields += 1
            elif not is_match(field, predicted, expected):
                # Wrong value that was NOT sent to a human reviewer
                leaked_errors += 1

        total_reviewed_fields += doc_reviewed_fields
        if doc_reviewed_fields == 0:
            straight_through_docs += 1

    if scored_docs == 0:
        raise SystemExit("Error: No matching doc_id values found between answer_key.csv and predictions.json.")

    return {
        "scored_docs": scored_docs,
        "straight_through_pct": (straight_through_docs / scored_docs) * 100,
        "straight_through_docs": straight_through_docs,
        "error_leak": leaked_errors,
        "avg_fields_reviewed": total_reviewed_fields / scored_docs,
    }


def save_chart(results: list[dict]) -> None:
    """Save a 3-panel comparison chart of all routing policies."""
    labels = [r["code"] for r in results]
    str_rates = [r["straight_through_pct"] for r in results]
    leaks = [r["error_leak"] for r in results]
    avg_fields = [r["avg_fields_reviewed"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(f"Routing Policy Comparison ({results[0]['scored_docs']} documents)", fontsize=12)

    panels = [
        (axes[0], str_rates, "Straight-Through Rate (%)", "%", "#2b7bba"),
        (axes[1], leaks, "Error Leak (Wrong Fields Unreviewed)", "", "#c0392b"),
        (axes[2], avg_fields, "Avg Fields Reviewed / Doc", "", "#2e8b57"),
    ]

    for ax, values, title, suffix, color in panels:
        bars = ax.bar(labels, values, color=color, width=0.55)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Policy")
        top = max(values) if max(values) > 0 else 1
        ax.set_ylim(0, top * 1.25)
        for bar, val in zip(bars, values):
            text = f"{val:.1f}{suffix}" if isinstance(val, float) else f"{val}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + top * 0.03, text, ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHART_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    if not PREDICTIONS_PATH.exists():
        raise SystemExit(f"Error: '{PREDICTIONS_PATH}' not found. Run 'python extract.py' first.")
    if not ANSWER_KEY_PATH.exists():
        raise SystemExit(f"Error: '{ANSWER_KEY_PATH}' not found. Create your CSV answer key first.")

    preds_list = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    answer_df = pd.read_csv(ANSWER_KEY_PATH, dtype=str, keep_default_na=False)
    answer_df.columns = [c.strip() for c in answer_df.columns]
    preds_by_id = {row["doc_id"]: row for row in preds_list}

    results = []
    for label, code in POLICIES:
        metrics = evaluate_policy(code, answer_df, preds_by_id)
        metrics["label"] = label
        metrics["code"] = code
        results.append(metrics)

    print(f"\n=== Routing Policy Comparison ({results[0]['scored_docs']} documents) ===")
    print(f"{'Policy':<24} {'Straight-Through':>18} {'Error Leak':>12} {'Avg Fields/Doc':>16}")
    print("-" * 74)
    for r in results:
        st_str = f"{r['straight_through_pct']:.1f}% ({r['straight_through_docs']}/{r['scored_docs']})"
        print(f"{r['label']:<24} {st_str:>18} {r['error_leak']:>12} {r['avg_fields_reviewed']:>16.2f}")

    save_chart(results)
    print(f"\nSaved comparison chart to {CHART_PATH}")


if __name__ == "__main__":
    main()