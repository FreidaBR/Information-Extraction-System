import re
from typing import Optional, List
from dateutil.parser import parse as parse_date

from pydantic import BaseModel, ValidationError, validator


class InvoiceModel(BaseModel):
    invoice_number: Optional[str]
    date: Optional[str]
    vendor_name: Optional[str]
    total_amount: Optional[float]
    tax_amount: Optional[float]
    currency: Optional[str]
    line_items: Optional[List[dict]]

    class Config:
        extra = "forbid"

    @validator("date", pre=True)
    def _parse_date(cls, v):
        if v is None:
            return None
        try:
            dt = parse_date(str(v), dayfirst=True)
            return dt.isoformat()
        except Exception:
            raise ValueError("invalid date")

    @validator("total_amount", pre=True)
    def _parse_amount(cls, v):
        if v is None:
            return None
        try:
            s = str(v)
            # strip currency symbols and whitespace
            s = re.sub(r"[^0-9,\.\-]", "", s)
            s = s.replace(",", "").strip()
            parts = s.split('.')
            if len(parts) > 2:
                s = ''.join(parts[:-1]) + '.' + parts[-1]
            return float(s)
        except Exception:
            raise ValueError("invalid amount")


def validate_json(data) -> List[str]:
    errors: List[str] = []

    if not isinstance(data, dict):
        errors.append("Extracted output is not a JSON object.")
        return errors

    if "error" in data:
        errors.append(data.get("error", "LLM parsing failed."))
        if data.get("raw_response"):
            errors.append("Raw response: " + str(data["raw_response"]))
        return errors

    # Filter out internal/diagnostic keys (e.g., keys starting with '_') before validation
    filtered = {k: v for k, v in data.items() if not str(k).startswith("_")}

    # Ensure required keys exist in the filtered payload (may be present with null values)
    required = ["invoice_number", "date", "vendor_name", "total_amount"]
    for key in required:
        if key not in filtered:
            errors.append(f"Missing field: {key}")

    if errors:
        return errors

    try:
        InvoiceModel.parse_obj(filtered)
    except ValidationError as e:
        for err in e.errors():
            loc = ".".join(str(x) for x in err.get("loc", []))
            msg = err.get("msg", "")
            errors.append(f"{loc}: {msg}")

    return errors
