"""A stand-in for the vision model, so the queue can be tested at speed. Each photo gets its own invoice number.

Usage: python -m uvicorn loadtest.fake_model:app --port 1235
"""
import asyncio
import hashlib
import json

from fastapi import FastAPI

app = FastAPI()
calls = 0


@app.post("/v1/chat/completions")
async def answer(body: dict):
    global calls
    calls += 1
    await asyncio.sleep(0.15)
    number = hashlib.sha256(json.dumps(body["messages"]).encode()).hexdigest()[:12].upper()
    fields = {
        "supplier_name": "EXAMPLE ENTERPRISE", "supplier_gstin": "19AAAXE1234F1ZW", "buyer_name": "", "buyer_gstin": "19AABXS5678A1Z3",
        "invoice_number": number, "invoice_date": "2026-08-20", "taxable": "2840.60", "cgst": "71.02", "sgst": "71.02", "igst": "",
        "total_tax": "", "total": "2983.00",
    }
    return {"choices": [{"message": {"content": json.dumps(fields)}}]}


@app.get("/calls")
def count():
    return calls
