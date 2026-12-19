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


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._send_json(200, {"status": "ok", "message": "BillFlow AI /api/extract is live"})

    def _read_uploaded_file(self):
        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")

        if "multipart/form-data" in content_type:
            header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
            msg = BytesParser(policy=default).parsebytes(header_bytes + raw_body)
            for part in msg.iter_parts():
                if part.get_filename():
                    file_bytes = part.get_payload(decode=True)
                    mime_type = part.get_content_type() or "application/pdf"
                    return file_bytes, mime_type
            raise ValueError("No file found in multipart/form-data upload.")

        body = json.loads(raw_body.decode("utf-8"))
        file_b64 = body.get("file_base64") or body.get("image") or ""
        if "," in file_b64:
            file_b64 = file_b64.split(",", 1)[1]
        file_bytes = base64.b64decode(file_b64)
        mime_type = body.get("mime_type", "image/jpeg")
        return file_bytes, mime_type

    def do_POST(self):
        try:
            t0 = time.perf_counter()
            file_bytes, mime_type = self._read_uploaded_file()

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in Vercel Environment Variables.")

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

            self._send_json(503, {"status": "error", "error": f"All models failed: {last_err}"})
        except Exception as e:
            self._send_json(500, {"status": "error", "error": str(e)})

    def _send_json(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))