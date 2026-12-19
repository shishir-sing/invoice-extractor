from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler
import base64
import json
import os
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
    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")