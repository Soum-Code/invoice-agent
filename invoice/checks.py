"""Plain-code checks on one invoice reading. Each gives "pass", "fail" or "cannot check"."""
import os
import re
from datetime import date
from decimal import Decimal, InvalidOperation

from .fields import CRITICAL, UNREADABLE, gstin_ok

RATES = {Decimal(r) for r in ("0", "0.25", "3", "5", "12", "18", "28", "40")}


def amount(text):
    try:
        return Decimal(text)
    except (InvalidOperation, TypeError):
        return None


def run_checks(inv, today=None):
    """inv: a reading in standard form (fields.normalise_all). Returns [(name, result, reason)]."""
    out = []

    def add(name, ok, reason=""):
        out.append((name, "cannot check" if ok is None else "pass" if ok else "fail", reason))

    if "document_title" in inv:  # what the model saw; a person who types the values sees the paper
        title = inv["document_title"] or ""
        other = re.search(r"(?i)credit|debit|pro\s*-?\s*forma|quotation|estimate", title)
        add("is an invoice", False if other else True if re.search(r"(?i)invoice|bill", title) else None, f"heading: {title or 'none'}")
    missing = [f for f in CRITICAL if inv.get(f) in (None, "", UNREADABLE)]
    add("nothing missing", not missing, "missing: " + ", ".join(missing) if missing else "")

    for field in ("supplier_gstin", "buyer_gstin"):
        value = inv.get(field)
        add(field, gstin_ok(value) if value else None, "" if value else "not on the invoice")
    if inv.get("supplier_gstin"):
        add("two different GSTINs", inv["supplier_gstin"] != inv.get("buyer_gstin"))

    if ours := os.environ.get("OUR_GSTIN"):
        add("addressed to us", inv.get("buyer_gstin") == ours)

    taxable, tax, total = (amount(inv.get(f)) for f in ("taxable", "tax", "total"))
    if None in (taxable, tax, total):
        add("amounts add up", None, "an amount is missing or is not a number")
        add("tax rate is possible", None, "an amount is missing or is not a number")
    else:
        gap = total - taxable - tax
        rounded = total % 1 == 0 and abs(gap) < 1  # a total rounded to whole rupees
        add("amounts add up", abs(gap) <= Decimal("0.02") or rounded, f"total - taxable - tax = {gap}")
        ok = total > 0 and taxable > 0 and 0 <= tax <= taxable * max(RATES) / 100 + 1
        add("tax rate is possible", ok)
    if total is not None and total % 1:  # the sums also agree when the total before round-off was read, so a person looks
        add("total is after round-off", None, "it has paise")

    try:
        day = date.fromisoformat(inv.get("invoice_date") or "")
    except ValueError:
        add("date is sensible", None, "no readable date")
    else:
        age = ((today or date.today()) - day).days
        add("date is sensible", -1 <= age <= 730, f"{age} days old")  # -1: the server's clock is on UTC
    # No code can tell whether these two were read correctly, so say so instead of staying silent.
    add("invoice number", None, "has no check digit")
    return out


def all_pass(checks):
    """The simple rule every later model must beat. "Cannot check" is not a pass, except for the
    invoice number, which code can never check."""
    return all(result == "pass" or name == "invoice number" for name, result, _ in checks)
