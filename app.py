"""Streamlit human-in-the-loop review screen with correction and time logging."""

import csv
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import pymupdf as fitz
import streamlit as st

from schema import SCORED_FIELDS
from score import clean_value, is_match
from threshold_analysis import needs_review

# --- Editable Configuration ---
SELECTED_POLICY = "D"  # Routing policy to highlight: "A", "B", "C", or "D"

PREDICTIONS_PATH = Path("outputs/predictions.json")
ANSWER_KEY_PATH = Path("data/answer_key.csv")
REVIEWED_PATH = Path("outputs/reviewed.json")
REVIEW_LOG_PATH = Path("outputs/review_log.csv")


def load_answer_key() -> dict[str, dict]:
    """Load answer_key.csv if available so edits can be classified as fixes vs unnecessary."""
    if not ANSWER_KEY_PATH.exists():
        return {}
    df = pd.read_csv(ANSWER_KEY_PATH, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return {row["doc_id"].strip(): row.to_dict() for _, row in df.iterrows() if row.get("doc_id", "").strip()}


def load_reviewed() -> dict[str, dict]:
    """Load previously saved human reviews from outputs/reviewed.json."""
    if not REVIEWED_PATH.exists():
        return {}
    try:
        data = json.loads(REVIEWED_PATH.read_text(encoding="utf-8"))
        return {item["doc_id"]: item for item in data.get("documents", [])}
    except (json.JSONDecodeError, AttributeError):
        return {}


def render_document(file_path_str: str) -> None:
    """Display PDF pages or an image file in the left panel."""
    path = Path(file_path_str)
    if not path.exists():
        st.warning(f"Document file not found: {path}")
        return
    try:
        if path.suffix.lower() == ".pdf":
            with fitz.open(path) as doc:
                for i, page in enumerate(doc):
                    img_bytes = page.get_pixmap(dpi=150).tobytes("png")
                    st.image(img_bytes, caption=f"{path.name} — Page {i + 1}", use_container_width=True)
        else:
            st.image(str(path), caption=path.name, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not display document: {exc}")


def save_review(doc_record: dict, edited: dict[str, str], action: str, elapsed_sec: float,
                reviewed_map: dict, answer_key: dict) -> tuple[int, int, int]:
    """Save reviewed values to outputs/reviewed.json and append a row to outputs/review_log.csv."""
    doc_id = doc_record["doc_id"]
    extraction = doc_record.get("extraction") or {}
    expected_row = answer_key.get(doc_id)

    corrected_fields, details = [], []
    fixed_errors, unnecessary = 0, 0
    final_fields = {}

    for field in SCORED_FIELDS:
        orig_val = clean_value((extraction.get(field) or {}).get("value"))
        new_val = clean_value(edited[field])
        final_fields[field] = new_val

        # Count as a human correction only if the value actually changed
        if not is_match(field, new_val, orig_val):
            corrected_fields.append(field)
            if expected_row is not None:
                expected_val = clean_value(expected_row.get(field))
                if is_match(field, orig_val, expected_val):
                    unnecessary += 1
                    details.append(f"{field}:unnecessary")
                elif is_match(field, new_val, expected_val):
                    fixed_errors += 1
                    details.append(f"{field}:fixed_model_error")
                else:
                    details.append(f"{field}:changed_still_wrong")
            else:
                details.append(f"{field}:no_answer_key")

    reviewed_map[doc_id] = {
        "doc_id": doc_id,
        "action": action,
        "policy": SELECTED_POLICY,
        "fields_corrected": len(corrected_fields),
        "corrected_fields": corrected_fields,
        "final_values": final_fields,
    }
    total_corrections = sum(d["fields_corrected"] for d in reviewed_map.values())
    REVIEWED_PATH.parent.mkdir(parents=True, exist_ok=True)
    REVIEWED_PATH.write_text(
        json.dumps({"total_human_corrections": total_corrections, "documents": list(reviewed_map.values())}, indent=2),
        encoding="utf-8",
    )

    # Append review session metrics to outputs/review_log.csv
    write_header = not REVIEW_LOG_PATH.exists()
    with REVIEW_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp", "doc_id", "action", "policy", "time_spent_sec",
                "fields_corrected_count", "corrected_fields", "fixed_model_errors",
                "unnecessary_corrections", "details",
            ])
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"), doc_id, action, SELECTED_POLICY,
            round(elapsed_sec, 2), len(corrected_fields), ";".join(corrected_fields),
            fixed_errors, unnecessary, ";".join(details),
        ])
    return len(corrected_fields), fixed_errors, unnecessary


# --- Streamlit Page Setup & Main UI ---
st.set_page_config(page_title="Invoice Human Review", layout="wide")
st.title("Invoice Extractor — Human Review Queue")

if not PREDICTIONS_PATH.exists():
    st.error(f"'{PREDICTIONS_PATH}' not found. Run 'python extract.py' first.")
    st.stop()

predictions = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
answer_key = load_answer_key()
reviewed_map = load_reviewed()

total_corr = sum(d["fields_corrected"] for d in reviewed_map.values())
st.caption(
    f"Active policy: **Policy {SELECTED_POLICY}** (total_amount always flagged) | "
    f"Reviewed: **{len(reviewed_map)}/{len(predictions)}** | "
    f"Total fields corrected by human: **{total_corr}**"
)

doc_ids = [p["doc_id"] for p in predictions]
selected_id = st.sidebar.selectbox(
    "Select invoice to review",
    doc_ids,
    format_func=lambda d: f"{'✅ ' if d in reviewed_map else '🕒 '}{d}",
)

# Reset the per-document timer whenever the clerk switches to a different invoice
if st.session_state.get("active_doc_id") != selected_id:
    st.session_state["active_doc_id"] = selected_id
    st.session_state["doc_start_time"] = time.perf_counter()

doc_record = next(p for p in predictions if p["doc_id"] == selected_id)
extraction = doc_record.get("extraction") or {}
saved_vals = (reviewed_map.get(selected_id) or {}).get("final_values") or {}

left_col, right_col = st.columns([1.2, 1])
with left_col:
    st.subheader(f"Document: {selected_id}")
    render_document(doc_record.get("file_path", ""))

with right_col:
    st.subheader("Extracted Fields")
    edited_values = {}
    for field in SCORED_FIELDS:
        field_obj = extraction.get(field) or {}
        conf = field_obj.get("confidence", "low") if extraction else "error"
        default_val = saved_vals.get(field) if field in saved_vals else field_obj.get("value")
        flagged = needs_review(SELECTED_POLICY, field, conf) or (field == "total_amount")

        if flagged:
            reason = "always flagged" if field == "total_amount" and conf == "high" else f"confidence: {conf}"
            st.warning(f"REVIEW REQUIRED — **{field}** ({reason})")
        else:
            st.markdown(f"**{field}** *(confidence: {conf})*")

        edited_values[field] = st.text_input(
            label=field,
            value="" if default_val is None else str(default_val),
            key=f"{selected_id}_{field}",
            label_visibility="collapsed",
        )

    btn1, btn2 = st.columns(2)
    if btn1.button("Approve", type="primary", use_container_width=True):
        elapsed = time.perf_counter() - st.session_state["doc_start_time"]
        n_corr, n_fix, n_unn = save_review(doc_record, edited_values, "approve", elapsed, reviewed_map, answer_key)
        st.session_state["doc_start_time"] = time.perf_counter()
        st.success(f"Approved {selected_id} in {elapsed:.1f}s ({n_corr} field(s) changed: {n_fix} fixed, {n_unn} unnecessary).")
        st.rerun()

    if btn2.button("Save corrections", use_container_width=True):
        elapsed = time.perf_counter() - st.session_state["doc_start_time"]
        n_corr, n_fix, n_unn = save_review(doc_record, edited_values, "save_corrections", elapsed, reviewed_map, answer_key)
        st.session_state["doc_start_time"] = time.perf_counter()
        st.success(f"Saved corrections for {selected_id} in {elapsed:.1f}s ({n_corr} field(s) changed: {n_fix} fixed, {n_unn} unnecessary).")
        st.rerun()