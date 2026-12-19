from collections import deque
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler
import base64
import json
import os
import time
from typing import Optional, Literal
from pydantic import BaseModel
from google import genai
from google.genai import types

MAX_FILE_BYTES = 4 * 1024 * 1024  # 4 MB
ALLOWED_MIMES = {"application/pdf", "image/jpeg", "image/png"}
RATE_LIMIT_MAX_REQ = 10
RATE_LIMIT_WINDOW_SEC = 600  # 10 minutes per warm instance

# Lightweight per-IP limiter (complements Vercel Firewall WAF & Gemini spend cap)
_IP_HITS: dict[str, deque] = {}


class ExtractedField(BaseModel):
    value: Optional[str] = None
    confidence: Literal["high", "medium", "low"] = "low"


class LineItem(BaseModel):
    sn: Optional[str] = None
    item: Optional[str] = None
    qty: Optional[str] = None
    price: Optional[str] = None
    amt: Optional[str] = None


class InvoiceExtraction(BaseModel):
    vendor_name: ExtractedField
    gstin: ExtractedField
    invoice_number: ExtractedField
    invoice_date: ExtractedField
    total_amount: ExtractedField
    line_items: list[LineItem] = []


MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

PROMPT = """Extract these 5 fields from the invoice image/PDF:
- vendor_name: Supplier legal/store name
- gstin: 15-character Indian GSTIN (null if absent, cash memo, or foreign bill)
- invoice_number: Exact invoice/bill number as a string
- invoice_date: Strictly YYYY-MM-DD (null if absent)
- total_amount: Plain numeric grand total without currency symbols or commas

Also extract line_items as an array of objects:
- sn: Serial/row number as a string (null if absent)
- item: Item name/description, keeping any tax label printed on that row (null if absent)
- qty: Quantity as a string (null if absent)
- price: Unit price without currency symbols or commas (null if absent)
- amt: Line total/amount without currency symbols or commas (null if absent)

Rate each header field's confidence as 'high', 'medium', or 'low'. Do NOT invent missing or cropped values—return null."""


def _detect_mime_from_magic(data: bytes) -> Optional[str]:
    if data.startswith(b"%PDF"):
        return "application/pdf"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return None


def _is_rate_limited(ip: str) -> bool:
    now = time.time()
    hits = _IP_HITS.setdefault(ip, deque())
    while hits and now - hits[0] > RATE_LIMIT_WINDOW_SEC:
        hits.popleft()
    if len(hits) >= RATE_LIMIT_MAX_REQ:
        return True
    hits.append(now)
    return False


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._send_json(200, {"status": "ok", "message": "BillFlow AI /api/extract is live"})

    def _get_client_ip(self) -> str:
        xff = self.headers.get("X-Forwarded-For", "")
        if xff:
            return xff.split(",")[0].strip()
        return self.client_address[0] if self.client_address else "unknown"

    def _read_uploaded_file(self):
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            raise ValueError("Empty request body.")
        if content_length > MAX_FILE_BYTES + 256 * 1024:
            raise OverflowError("File exceeds the 4 MB upload limit.")

        raw_body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")

        if "multipart/form-data" in content_type:
            header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
            msg = BytesParser(policy=default).parsebytes(header_bytes + raw_body)
            for part in msg.iter_parts():
                if part.get_filename():
                    file_bytes = part.get_payload(decode=True) or b""
                    claimed_mime = (part.get_content_type() or "").lower()
                    return file_bytes, claimed_mime
            raise ValueError("No file found in multipart/form-data upload.")

        body = json.loads(raw_body.decode("utf-8"))
        file_b64 = body.get("file_base64") or body.get("image") or ""
        if "," in file_b64:
            file_b64 = file_b64.split(",", 1)[1]
        file_bytes = base64.b64decode(file_b64)
        claimed_mime = (body.get("mime_type") or "").lower()
        return file_bytes, claimed_mime

    def do_POST(self):
        try:
            client_ip = self._get_client_ip()
            if _is_rate_limited(client_ip):
                self._send_json(
                    429,
                    {"status": "error", "error": "Rate limit reached (10 uploads per 10 min). Please wait and try again."},
                )
                return

            t0 = time.perf_counter()
            file_bytes, claimed_mime = self._read_uploaded_file()

            if len(file_bytes) == 0:
                self._send_json(400, {"status": "error", "error": "Uploaded file is empty."})
                return

            if len(file_bytes) > MAX_FILE_BYTES:
                self._send_json(413, {"status": "error", "error": "File exceeds the 4 MB limit."})
                return

            detected_mime = _detect_mime_from_magic(file_bytes)
            if detected_mime not in ALLOWED_MIMES:
                self._send_json(
                    400,
                    {"status": "error", "error": "Unsupported or corrupt file. Only valid PDF, JPG, and PNG files are accepted."},
                )
                return

            # Use verified magic-byte MIME type rather than trusting client header
            mime_type = detected_mime

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                self._send_json(500, {"status": "error", "error": "Server misconfigured: GEMINI_API_KEY is not set."})
                return

            client = genai.Client(api_key=api_key)
            part = types.Part.from_bytes(data=file_bytes, mime_type=mime_type)

            last_err = None
            for model in MODELS:
                try:
                    resp = client.models.generate_content(
                        model=model,
                        contents=[part, PROMPT],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=InvoiceExtraction,
                        ),
                    )
                    parsed = json.loads(resp.text)
                    line_items = parsed.pop("line_items", [])
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model_used": model,
                            "latency_sec": round(time.perf_counter() - t0, 1),
                            "fields": parsed,
                            "line_items": line_items,
                        },
                    )
                    return
                except Exception as e:
                    last_err = str(e)
                    continue

            self._send_json(503, {"status": "error", "error": f"Extraction service unavailable. Please retry. ({last_err})"})
        except OverflowError as e:
            self._send_json(413, {"status": "error", "error": str(e)})
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json(400, {"status": "error", "error": f"Invalid upload payload: {e}"})
        except Exception as e:
            self._send_json(500, {"status": "error", "error": f"Unexpected extraction error: {e}"})

    def _send_json(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))