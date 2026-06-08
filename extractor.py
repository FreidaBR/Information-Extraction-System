import json
import os
import re

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

GENAI_API_KEY = os.getenv("GENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL = None
if genai and GENAI_API_KEY:
    genai.configure(api_key=GENAI_API_KEY)
    MODEL = genai.GenerativeModel("gemini-1.5-flash")

SCHEMA = {
    "invoice_number": None,
    "date": None,
    "vendor_name": None,
    "total_amount": None,
    "tax_amount": None,
    "currency": None,
    "line_items": [],
}

SCHEMA_HELP = (
    "This invoice schema includes the most important fields for a simple invoice extractor. "
    "The system returns null for missing fields and enforces numeric totals."
)

PROMPT = """
You are an intelligent information extraction assistant.

Extract invoice information from the given text and return ONLY valid JSON that matches the schema.

Schema:
{
    "invoice_number": null,
    "date": null,
    "vendor_name": null,
    "total_amount": null,
    "tax_amount": null,
    "currency": null,
    "line_items": []
}

Rules:
1. Return ONLY valid JSON.
2. Do not add any extra keys beyond the schema.
3. If a field is missing, return null.
4. total_amount must be numeric if available.
5. Use the original text exactly for field values when possible.
6. `line_items` must be an array of objects with optional fields: `description`, `quantity`, `unit_price`, `total`.

Example:
Input:
Invoice Number: INV001
Date: 01/01/2025
Vendor: ABC Ltd
Total: $500

Output:
{
    "invoice_number": "INV001",
    "date": "01/01/2025",
    "vendor_name": "ABC Ltd",
    "total_amount": 500,
    "tax_amount": null,
    "currency": "USD",
    "line_items": []
}
"""


def read_pdf(pdf_file):
    if PdfReader is None:
        raise ImportError(
            "PDF support requires pypdf. Install it with: pip install pypdf"
        )

    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def preprocess_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def clean_json_text(raw: str) -> str:
    raw = raw.strip()
    raw = raw.replace("```json", "").replace("```", "")
    # Normalize common non-JSON tokens produced by some LLMs
    # Replace DB-style NULL/None/Null with valid JSON null
    raw = re.sub(r"\bNULL\b", "null", raw)
    raw = re.sub(r"\bNone\b", "null", raw)
    raw = re.sub(r"\bNull\b", "null", raw)

    # Remove trailing commas before closing braces/brackets
    raw = re.sub(r",\s*([}\]])", r"\1", raw)

    raw = raw.strip()
    return raw


def normalize_extracted_values(obj):
    """Recursively normalize extracted values:
    - convert string tokens 'NULL', 'None' (case-insensitive) to Python None
    - convert numeric-looking strings to numbers when unambiguous
    """
    if isinstance(obj, dict):
        return {k: normalize_extracted_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_extracted_values(v) for v in obj]
    if isinstance(obj, str):
        s = obj.strip()
        if s.lower() in ("null", "none"):
            return None
        return s
    return obj


def extract_invoice_via_llm(text: str) -> dict:
    if not MODEL:
        return {"error": "LLM API key not configured"}

    response = MODEL.generate_content(PROMPT + "\n\nDocument:\n" + text)
    result = clean_json_text(response.text)

    try:
        data = json.loads(result)
    except Exception:
        return {
            "error": "LLM JSON parsing failed",
            "raw_response": result
        }

    normalized = {
        "invoice_number": data.get("invoice_number"),
        "date": data.get("date"),
        "vendor_name": data.get("vendor_name"),
        "total_amount": data.get("total_amount"),
    }
    return normalized


def extract_invoice_with_fallback(text: str) -> dict:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    invoice_number = None
    date = None
    vendor_name = None
    total_amount = None

    invoice_patterns = [
        r"Invoice(?: Number| ID)?\s*[:#\-]?\s*(\w[\w-]*)",
        r"Invoice\s*#\s*(\w[\w-]*)",
        r"ID\s*[:\-]?\s*(\w[\w-]*)",
    ]
    for line in lines:
        for pattern in invoice_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                invoice_number = match.group(1).strip()
                break
        if invoice_number:
            break

    date_patterns = [
        r"Date\s*[:\-]?\s*([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})",
        r"Bill Date\s*[:\-]?\s*(.+)$",
        r"Invoice Date\s*[:\-]?\s*(.+)$",
        r"Date\s*[:\-]?\s*(.+)$",
    ]
    for line in lines:
        for pattern in date_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                date = match.group(1).strip()
                break
        if date:
            break

    amount_patterns = [
        r"Total(?: Amount)?\s*[:\-=]?\s*[₹Rs\.\$]*\s*([0-9,]+(?:\.\d{1,2})?)",
        r"Grand Total\s*[:\-=]?\s*[₹Rs\.\$]*\s*([0-9,]+(?:\.\d{1,2})?)",
    ]
    for line in lines:
        for pattern in amount_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                total_amount = match.group(1).replace(",", "").strip()
                break
        if total_amount:
            break

    # Fallback: try to find any numeric amount on lines that mention total or amount
    if total_amount is None:
        for line in lines:
            if re.search(r"total|amount|grand", line, re.IGNORECASE):
                # remove non-digit/., and capture candidate
                cand = re.sub(r"[^0-9,\.]+", "", line)
                if cand:
                    # normalize commas and spaces
                    cand = cand.replace(',', '').replace(' ', '')
                    # if multiple dots, keep last as decimal
                    parts = cand.split('.')
                    if len(parts) > 2:
                        cand = ''.join(parts[:-1]) + '.' + parts[-1]
                    try:
                        total_amount = float(cand)
                        break
                    except Exception:
                        continue

    # Final attempt: scan any line for a standalone number if still missing
    if total_amount is None:
        for line in lines:
            m = re.search(r"([0-9][0-9,\.\s]{0,20}[0-9])", line)
            if m:
                cand = re.sub(r"[^0-9,\.]", "", m.group(1))
                cand = cand.replace(',', '').replace(' ', '')
                parts = cand.split('.')
                if len(parts) > 2:
                    cand = ''.join(parts[:-1]) + '.' + parts[-1]
                try:
                    total_amount = float(cand)
                    break
                except Exception:
                    continue

    vendor_patterns = [
        r"Vendor(?: Name)?\s*[:\-]?\s*(.+)$",
        r"Bill To\s*[:\-]?\s*(.+)$",
        r"From\s*[:\-]?\s*(.+)$",
    ]
    for line in lines:
        for pattern in vendor_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                vendor_name = match.group(1).strip()
                break
        if vendor_name:
            break

    if not vendor_name and lines:
        candidate = lines[0]
        if not re.search(r"invoice|date|total|amount|bill|grand", candidate, re.IGNORECASE):
            vendor_name = candidate

    if total_amount is not None:
        try:
            total_amount = float(total_amount)
        except ValueError:
            total_amount = None

    # tax extraction
    tax_amount = None
    currency = None
    tax_patterns = [
        r"Tax(?: Amount)?\s*[:\-]?\s*[₹Rs\.\$]*\s*([0-9,]+(?:\.\d{1,2})?)",
        r"GST\s*[:\-]?\s*[₹Rs\.\$]*\s*([0-9,]+(?:\.\d{1,2})?)",
        r"VAT\s*[:\-]?\s*[₹Rs\.\$]*\s*([0-9,]+(?:\.\d{1,2})?)",
    ]
    for line in lines:
        for pattern in tax_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                tax_amount = match.group(1).replace(",", "").strip()
                break
        if tax_amount:
            break

    # currency detection from any line or symbols
    if any(re.search(r"₹|Rs\.?|INR", l) for l in lines):
        currency = "INR"
    elif any(re.search(r"\$|USD", l) for l in lines):
        currency = "USD"
    elif any(re.search(r"€|EUR", l) for l in lines):
        currency = "EUR"

    if tax_amount is not None:
        try:
            tax_amount = float(tax_amount)
        except Exception:
            tax_amount = None

    # line items: fallback to empty list (parsing line-items robustly is out of scope)
    line_items = []

    return {
        "invoice_number": invoice_number,
        "date": date,
        "vendor_name": vendor_name,
        "total_amount": total_amount,
        "tax_amount": tax_amount,
        "currency": currency,
        "line_items": line_items,
        "_note": "Fallback extraction used; set GENAI_API_KEY to enable LLM extraction."
    }


def extract_invoice(text: str) -> dict:
    cleaned = preprocess_text(text)
    # Always run fallback to have a reliable baseline
    fallback = extract_invoice_with_fallback(cleaned)

    if MODEL:
        llm_result = extract_invoice_via_llm(cleaned)
        # If LLM failed, return fallback
        if not llm_result or llm_result.get("error") is not None:
            return fallback

        # Merge: prefer LLM values when present/non-null, otherwise use fallback
        merged = {}
        for key in SCHEMA.keys():
            llm_val = llm_result.get(key) if isinstance(llm_result, dict) else None
            fb_val = fallback.get(key)
            # treat empty string or explicit null-like strings as missing
            if llm_val is None or (isinstance(llm_val, str) and llm_val.strip() == ""):
                merged[key] = fb_val
            else:
                merged[key] = llm_val

        # preserve diagnostics if present
        if isinstance(llm_result, dict) and llm_result.get("_note"):
            merged["_note"] = llm_result.get("_note")
        elif fallback.get("_note"):
            merged["_note"] = fallback.get("_note")

        # normalize null-like strings
        merged = normalize_extracted_values(merged)

        # selective numeric coercion for known numeric fields
        for num_field in ("total_amount", "tax_amount"):
            val = merged.get(num_field)
            if isinstance(val, str):
                cand = re.sub(r"[^0-9.\-]", "", val)
                try:
                    merged[num_field] = float(cand) if cand != "" else None
                except Exception:
                    merged[num_field] = None

        # ensure invoice_number is a string when present
        inv = merged.get("invoice_number")
        if inv is not None and not isinstance(inv, str):
            merged["invoice_number"] = str(inv)

        return merged

    fb = normalize_extracted_values(fallback)
    for num_field in ("total_amount", "tax_amount"):
        val = fb.get(num_field)
        if isinstance(val, str):
            cand = re.sub(r"[^0-9.\-]", "", val)
            try:
                fb[num_field] = float(cand) if cand != "" else None
            except Exception:
                fb[num_field] = None

    inv = fb.get("invoice_number")
    if inv is not None and not isinstance(inv, str):
        fb["invoice_number"] = str(inv)

    return fb
