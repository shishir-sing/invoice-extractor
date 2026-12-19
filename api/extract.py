from http.server import BaseHTTPRequestHandler
import json
import os
import base64
from typing import Optional, Literal
from pydantic import BaseModel
from google import genai
from google.genai import types

class ExtractedField(BaseModel):
    value: Optional[str] = None
    confidence: Literal["high", "medium", "low"] = "low"

class InvoiceExtraction(BaseModel):
    vendor_name: ExtractedField
    gstin: ExtractedField
    invoice_number: ExtractedField
    invoice_date: ExtractedField
    total_amount: ExtractedField

MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

PROMPT = """Extract these 5 fields from the invoice image/PDF:
- vendor_name: Supplier legal/store name
- gstin: 15-character Indian GSTIN (null if absent, cash memo, or foreign bill)
- invoice_number: Exact invoice/bill number as a string
- invoice_date: Strictly YYYY-MM-DD (null if absent)
- total_amount: Plain numeric grand total without currency symbols or commas

Rate each field's confidence as 'high', 'medium', or 'low'. Do NOT invent missing or cropped values—return null."""

class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self._send_json(200, {"status": "ok", "message": "BillFlow AI /api/extract is live"})
    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(content_length))

            file_b64 = body.get("file_base64") or body.get("image") or ""
            if "," in file_b64:
                file_b64 = file_b64.split(",", 1)[1]
            mime_type = body.get("mime_type", "image/jpeg")

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in Vercel Environment Variables.")

            client = genai.Client(api_key=api_key)
            file_bytes = base64.b64decode(file_b64)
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
                    result = json.loads(resp.text)
                    result["model_used"] = model
                    result["status"] = "ok"
                    self._send_json(200, result)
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