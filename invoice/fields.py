"""The invoice fields, and one way to write each value so two readings can be compared."""
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

NAMES = {
    "supplier_name": "Supplier name",
    "supplier_gstin": "Supplier GSTIN",
    "buyer_gstin": "Buyer GSTIN",
    "invoice_number": "Invoice number",
    "invoice_date": "Invoice date",
    "taxable": "Amount before tax",
    "tax": "Total tax (CGST + SGST + IGST)",
    "total": "Total to pay",
}
FIELDS = tuple(NAMES)
CRITICAL = tuple(f for f in FIELDS if f != "taxable")
MONEY = ("taxable", "tax", "total")
UNREADABLE = "?"  # printed on the paper, but a person cannot read it

DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d-%m-%y", "%d-%b-%Y", "%d-%b-%y", "%d-%B-%Y", "%d-%B-%y",
                "%b-%d-%Y", "%B-%d-%Y")


GSTIN = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]")
CODES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_ok(gstin):
    """Format plus the check character (the last one is worked out from the other 14)."""
    if not GSTIN.fullmatch(gstin):
        return False
    total = 0
    for i, char in enumerate(gstin[:14]):
        product = CODES.index(char) * (1 + i % 2)
        total += product // 36 + product % 36
    return CODES[(36 - total % 36) % 36] == gstin[14]


def repair_gstin(text):
    """Some fonts print 1 and I, or 0 and O, alike. The format says which characters are digits and which are
    letters, and the check digit settles the rest. The text is changed only if that gives a valid number."""
    if gstin_ok(text) or len(text) != 15:
        return text
    digits, letters = str.maketrans("IOSBZL", "105821"), str.maketrans("10582", "IOSBZ")
    fixed = text[:2].translate(digits) + text[2:7].translate(letters) + text[7:11].translate(digits) + text[11].translate(letters)
    ends = {fixed + a + "Z" + b for a in {text[12], text[12].translate(digits)} for b in {text[14], text[14].translate(digits)}}
    good = [e for e in ends if gstin_ok(e)]
    return good[0] if len(good) == 1 else text


def normalise(field, value):
    """Return the value in its standard form, None if absent. Raises ValueError if it makes no sense."""
    text = "" if value is None else str(value).strip().lstrip(":").strip()  # "No. :123"
    if not text or text == UNREADABLE:
        return text or None
    if field in MONEY:
        if re.search(r",\d{1,2}(?![\d,])", text):  # 12,50 is not 1250
            raise ValueError(f"not an amount: {text}")
        cleaned = re.sub(r"(?i)rs\.?|inr|[₹,\s]|/-$", "", text)
        try:
            amount = Decimal(cleaned)
        except InvalidOperation:
            raise ValueError(f"not an amount: {text}") from None
        if not amount.is_finite() or abs(amount) >= 10**12:
            raise ValueError(f"not an amount: {text}")
        return f"{amount:.2f}"
    if field == "invoice_date":
        # Indian invoices put the day first, so 11/12/2025 is 11 December.
        cleaned = re.sub(r"\s+\d{1,2}:\d\d.*", "", text)  # drop a printed time
        cleaned = re.sub(r"(?i)(?<=\d)(st|nd|rd|th)\b", "", cleaned)  # 1st Dec 2025
        cleaned = re.sub(r"(?i)\bsept\b|(?<=\d)sept(?=\d)", "Sep", cleaned)
        cleaned = re.sub(r"(?<=\d)(?=[A-Za-z])|(?<=[A-Za-z])(?=\d)", "-", cleaned)  # 20.Aug2025
        cleaned = re.sub(r"[\s.,/-]+", "-", cleaned).strip("-")
        for fmt in DATE_FORMATS:
            try:
                return datetime.strptime(cleaned, fmt).date().isoformat()
            except ValueError:
                pass
        raise ValueError(f"not a date: {text}")
    if field == "supplier_name":
        name = re.sub(r"[^\w]+", " ", text.upper()).strip()
        name = re.sub(r"^M S ", "", name)
        return re.sub(r"\bPRIVATE\b", "PVT", re.sub(r"\bLIMITED\b", "LTD", name)) or None
    text = re.sub(r"\s+", "", text.upper())
    return repair_gstin(text) if field.endswith("gstin") else text


def normalise_all(values):
    """Standard form of a whole reading. A value that makes no sense is kept as text, so it counts as wrong."""
    out = {"document_title": values["document_title"]} if "document_title" in values else {}
    for field in FIELDS:
        try:
            out[field] = normalise(field, values.get(field))
        except ValueError:
            out[field] = str(values[field]).strip()
    return out
