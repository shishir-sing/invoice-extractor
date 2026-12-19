"""Batch invoice extractor using the official google-genai SDK with model fallback."""

import json
import os
import time
from pathlib import Path

import pymupdf as fitz
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from schema import InvoiceExtraction

# --- Editable Configuration ---
MODEL_NAME = "gemini-4-hydrogen"  # Primary model (check Google AI Studio for current IDs)
FALLBACK_MODELS = [               # Backup models used automatically on 503 (busy) or 429 (rate limit)
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
INPUT_COST_PER_1M_TOKENS = 0.0    # USD per 1M input tokens (0.0 on Free Tier)
OUTPUT_COST_PER_1M_TOKENS = 0.0   # USD per 1M output tokens (0.0 on Free Tier)
REQUEST_DELAY_SECONDS = 13        # Pause between files to stay under Free Tier per-minute limits

DOCS_DIR = Path("data/docs")
OUTPUT_PATH = Path("outputs/predictions.json")
SUPPORTED_IMAGE_EXTS = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
TRAFFIC_ERRORS = ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")

PROMPT = (
    "Extract the requested invoice fields from this document.\n"
    "Rules:\n"
    "1. If a field is missing, cut off, or unreadable, set value to null and confidence to 'low'. Never guess.\n"
    "2. invoice_date must be formatted as YYYY-MM-DD.\n"
    "3. subtotal, tax_amount, and total_amount must be plain numbers with no currency symbols or commas.\n"
    "4. currency must be a 3-letter ISO code (for example, INR, USD, EUR).\n"
    "5. Set confidence to 'high' only when clearly printed and unambiguous, 'medium' when slightly unclear "
    "or inferred from layout, and 'low' when blurry, handwritten, or absent."
)


def load_document_parts(file_path: Path) -> list[types.Part]:
    """Convert a PDF (all pages) or image file into Gemini Part objects."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        with fitz.open(file_path) as doc:
            if doc.page_count == 0:
                raise ValueError("PDF has 0 pages")
            # 150 DPI keeps small text (like GSTIN) readable without inflating image tokens
            return [
                types.Part.from_bytes(data=page.get_pixmap(dpi=150).tobytes("png"), mime_type="image/png")
                for page in doc
            ]

    if ext in SUPPORTED_IMAGE_EXTS:
        # Open with pymupdf first to catch corrupted/unreadable images before calling the API
        with fitz.open(file_path) as img_doc:
            if img_doc.page_count == 0:
                raise ValueError("Unreadable image file")
        return [types.Part.from_bytes(data=file_path.read_bytes(), mime_type=SUPPORTED_IMAGE_EXTS[ext])]

    raise ValueError(f"Unsupported file type: {ext}")


def extract_one(client: genai.Client, parts: list[types.Part]) -> tuple[dict | None, dict, str | None, str | None]:
    """Call Gemini with structured output; switch to fallback models on high traffic/rate limits."""
    tokens = {"input": 0, "output": 0, "total": 0}
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=InvoiceExtraction,
        temperature=0.0,
    )
    models_to_try = [MODEL_NAME, *FALLBACK_MODELS]
    last_error = None

    for model_id in models_to_try:
        # Up to 2 attempts per model in case of invalid JSON or schema mismatch
        for attempt in range(2):
            try:
                response = client.models.generate_content(model=model_id, contents=[*parts, PROMPT], config=config)
            except Exception as exc:
                err_text = str(exc)
                if any(code in err_text for code in TRAFFIC_ERRORS):
                    print(f"       -> {model_id} busy/rate-limited. Switching to next backup model...")
                    last_error = f"{model_id} traffic error: {exc}"
                    break  # Move immediately to the next model in models_to_try
                return None, tokens, model_id, f"API error ({model_id}): {exc}"

            usage = response.usage_metadata
            if usage:
                tokens["input"] += usage.prompt_token_count or 0
                tokens["output"] += usage.candidates_token_count or 0
                tokens["total"] += usage.total_token_count or 0

            try:
                validated = InvoiceExtraction.model_validate_json(response.text or "")
                return validated.model_dump(), tokens, model_id, None
            except (ValidationError, ValueError) as exc:
                last_error = f"Validation failed on {model_id} (attempt {attempt + 1}): {exc}"

    return None, tokens, None, last_error


def main() -> None:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Error: GEMINI_API_KEY not found in .env or environment.")
    if not DOCS_DIR.exists():
        raise SystemExit(f"Error: Folder '{DOCS_DIR}' does not exist.")

    files = sorted(p for p in DOCS_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
    if not files:
        raise SystemExit(f"No invoice files found in '{DOCS_DIR}'. Add PDFs or images and re-run.")

    client = genai.Client(api_key=api_key)
    results = []
    total_in, total_out = 0, 0

    for idx, file_path in enumerate(files):
        start = time.perf_counter()
        try:
            parts = load_document_parts(file_path)
            extraction, tokens, model_used, error = extract_one(client, parts)
        except Exception as exc:
            extraction, tokens, model_used, error = None, {"input": 0, "output": 0, "total": 0}, None, f"File read error: {exc}"

        latency = round(time.perf_counter() - start, 2)
        total_in += tokens["input"]
        total_out += tokens["output"]
        status = "ok" if error is None else "error"

        print(f"[{status.upper()}] {file_path.name} | {model_used or 'none'} | {latency}s | in={tokens['input']} out={tokens['output']}")
        if error:
            print(f"       -> {error}")

        results.append({
            "doc_id": file_path.name,
            "file_path": str(file_path),
            "model_used": model_used,
            "status": status,
            "error": error,
            "latency_sec": latency,
            "tokens": tokens,
            "extraction": extraction,
        })

        # Pause before the next file so we stay within Free Tier requests-per-minute limits
        if idx < len(files) - 1 and REQUEST_DELAY_SECONDS > 0:
            time.sleep(REQUEST_DELAY_SECONDS)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    est_cost = (total_in / 1_000_000) * INPUT_COST_PER_1M_TOKENS + (total_out / 1_000_000) * OUTPUT_COST_PER_1M_TOKENS
    print(f"\nSaved {len(results)} records to {OUTPUT_PATH}")
    print(f"Total tokens: input={total_in}, output={total_out} | Estimated cost: ${est_cost:.6f}")


if __name__ == "__main__":
    main()