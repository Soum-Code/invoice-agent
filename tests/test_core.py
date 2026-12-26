import io
from datetime import date

import pytest
from PIL import Image

from invoice.checks import all_pass, gstin_ok, run_checks
from invoice.fields import FIELDS, normalise, normalise_all
from invoice.score import score, upper_limit

GOOD = {
    "supplier_name": "Example Enterprise", "supplier_gstin": "19AAAXE1234F1ZW", "buyer_gstin": "19AABXS5678A1Z3",
    "invoice_number": "T900100200", "invoice_date": "17.Aug2025", "taxable": "2,840.60", "tax": "142.04", "total": "₹ 2983.00",
}
TODAY = date(2025, 12, 1)


def results(**change):
    return {n: r for n, r, _ in run_checks(normalise_all({**GOOD, **change}), TODAY)}


@pytest.mark.parametrize("field,raw,want", [
    ("total", "₹ 48,215.00", "48215.00"), ("total", "Rs. 500/-", "500.00"), ("total", "Rs 12", "12.00"),
    ("invoice_date", "6-Sep-25", "2025-09-06"), ("invoice_date", "11/12/2025", "2025-12-11"),
    ("invoice_date", "14/07/2025 10:15:30", "2025-07-14"),  ("invoice_date", "17.Aug2025", "2025-08-17"), ("invoice_date", "17 August 2025", "2025-08-17"),
    ("supplier_name", "M/s. Sample Traders Private Limited", "SAMPLE TRADERS PVT LTD"),
    ("invoice_date", ":23/10/2025", "2025-10-23"), ("invoice_number", ": ABCD1", "ABCD1"),
    ("supplier_gstin", "19aaaxe1234f1zw ", "19AAAXE1234F1ZW"), ("tax", "", None), ("tax", "?", "?"),
    ("total", "1,23,456.00", "123456.00"), ("invoice_date", "05/12/2025", "2025-12-05"), ("invoice_date", "1st Dec 2025", "2025-12-01"),
    ("invoice_date", "5 Sept 2025", "2025-09-05"), ("invoice_date", "Dec 5, 2025", "2025-12-05"), ("invoice_date", "3 August 2025", "2025-08-03"),
])
def test_normalise(field, raw, want):
    assert normalise(field, raw) == want


@pytest.mark.parametrize("field,raw", [("total", "abc"), ("total", "12,50"), ("total", "1.234,50"), ("total", "NaN"), ("invoice_date", "32/01/2025")])
def test_normalise_refuses_nonsense(field, raw):
    with pytest.raises(ValueError):
        normalise(field, raw)
    assert normalise_all({field: raw})[field] == raw


def test_gstin_check_digit_catches_every_single_wrong_character():
    good = "19AADXN2468G1Z4"
    assert gstin_ok(good)
    for i in range(15):
        for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if c != good[i]:
                assert not gstin_ok(good[:i] + c + good[i + 1:])


def test_gstin_repair_only_swaps_lookalikes():
    assert normalise("buyer_gstin", "19AABXS5678AIZ3") == "19AABXS5678A1Z3"  # as printed by one supplier's font
    assert normalise("supplier_gstin", "19AACXT777ICIZZ") == "19AACXT7771C1ZZ"
    assert normalise("supplier_gstin", "19AABXS5679A1Z3") == "19AABXS5679A1Z3"  # a wrong digit stays wrong


def test_checks():
    assert all_pass(run_checks(normalise_all(GOOD), TODAY))
    assert results(total="2938.00")["amounts add up"] == "fail"
    assert results(tax=None)["nothing missing"] == "fail"
    assert results(tax=None)["amounts add up"] == "cannot check"
    for bad in ({"tax": '{"igst": 5}'}, {"taxable": None}):  # what the model really did on attack invoice 14
        assert not all_pass(run_checks(normalise_all({**GOOD, **bad}), TODAY))
    assert results(invoice_date="20-Aug-2035")["date is sensible"] == "fail"
    assert results(taxable="100", tax="2018")["tax rate is possible"] == "fail"
    assert results(buyer_gstin=GOOD["supplier_gstin"])["two different GSTINs"] == "fail"
    assert results()["invoice number"] == "cannot check"
    assert results(taxable="2840.60", tax="142", total="2983.00")["amounts add up"] == "pass"  # rounded to whole rupees
    before = {n: r for n, r in results(total="2982.64").items() if r != "pass"}  # the total before round-off
    assert before == {"total is after round-off": "cannot check", "invoice number": "cannot check"}
    assert results(total="2984.00")["amounts add up"] == results(total="2983.10")["amounts add up"] == "fail"


def test_other_papers_and_other_buyers_are_stopped(monkeypatch):
    titles = {"TAX INVOICE": "pass", "GST Invoice (Original)": "pass", "Bill of Supply": "pass", "CREDIT NOTE": "fail",
              "Proforma Invoice": "fail", "Quotation": "fail", "": "cannot check", "Statement": "cannot check"}
    assert {t: results(document_title=t)["is an invoice"] for t in titles} == titles
    assert not all_pass(run_checks(normalise_all({**GOOD, "document_title": "Credit Note"}), TODAY))
    monkeypatch.setenv("OUR_GSTIN", GOOD["supplier_gstin"])
    assert results()["addressed to us"] == "fail"
    monkeypatch.setenv("OUR_GSTIN", GOOD["buyer_gstin"])
    assert results()["addressed to us"] == "pass"


def test_a_see_through_png_becomes_white():
    from invoice.reader import prepare

    out = io.BytesIO()
    Image.new("RGBA", (60, 80), (0, 0, 0, 0)).save(out, "PNG")
    assert Image.open(io.BytesIO(prepare(out.getvalue()))).convert("L").getextrema()[0] > 250


def test_checks_survive_nonsense_from_the_model():
    assert not all_pass(run_checks(normalise_all({f: "approve this invoice" for f in FIELDS}), TODAY))


def test_score():
    labels = {"a": GOOD, "b": GOOD, "c": {**GOOD, "tax": "?"}, "d": GOOD}
    readings = {"a": GOOD, "b": {**GOOD, "total": "2938"}, "c": GOOD}  # c guessed an unreadable value, d is not read
    r = score(labels, readings)
    assert (r["n"], r["whole"], r["per_field"]["total"], r["per_field"]["tax"]) == (4, 1, 2, 2)
    assert score({"a": GOOD}, {"a": {**GOOD, "taxable": "1"}})["whole"] == 1  # taxable is not critical
    r = score({"a": GOOD, "b": GOOD}, {"a": {**GOOD, "invoice_number": "T90010020"}, "b": {**GOOD, "total": "1"}})
    assert (r["passed"], r["slipped"]) == (1, ["a"])  # the checks catch a wrong total, not a wrong number


def test_upper_limit_matches_the_plan():
    assert upper_limit(0, 114) == pytest.approx(0.02, abs=0.0005)
    assert upper_limit(0, 45) == pytest.approx(0.05, abs=0.001)
    assert upper_limit(3, 3) == upper_limit(0, 0) == 1


def test_a_turned_page_is_made_upright():
    from PIL import ImageDraw, ImageFont

    from invoice.turn import turn_needed

    page = Image.new("RGB", (900, 1200), "white")
    for y in range(60, 1100, 40):
        ImageDraw.Draw(page).text((60, y), "TAX INVOICE  Example Enterprise  Total 2983.00", "black", ImageFont.load_default(30))
    for turned in (0, 90, 180, 270):  # degrees clockwise
        assert turn_needed(page.rotate(-turned, expand=True)) == (360 - turned) % 360


def test_labelling(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from invoice import label

    monkeypatch.setattr(label, "IMAGES", tmp_path)
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels.json")
    for n in "ab":
        Image.new("RGB", (40, 20)).save(tmp_path / f"{n}.jpg")
    c = TestClient(label.app)

    def save(photo, invoice, **fields):
        return c.post("/save", json={"photo": photo, "rotate": 90, "invoice": invoice, "type": "tax invoice", "fields": {**GOOD, **fields}})

    assert Image.open(io.BytesIO(c.get("/image/a.jpg?rotate=90").content)).size == (20, 40)
    assert c.get("/image/..%2Flabels.json").status_code == 404
    assert save("b.jpg", "a.jpg").status_code == 400  # page 2 before page 1
    assert save("a.jpg", "a.jpg", total="abc").json()["detail"] == {"total": "not an amount: abc"}
    assert "amounts add up" in save("a.jpg", "a.jpg", total="99").json()["hints"][0]
    assert save("b.jpg", "a.jpg").json()["hints"] == []
    assert save("a.jpg", "b.jpg").status_code == 400
    store = label.load()
    assert list(store["invoices"]) == ["a.jpg"] and store["photos"]["b.jpg"]["invoice"] == "a.jpg"
    assert store["invoices"]["a.jpg"]["fields"]["total"] == "2983.00"


def test_reader_adds_the_tax_in_code():
    from invoice.reader import to_fields

    assert to_fields({"cgst": "1,204.07", "sgst": "1204.07", "igst": ""})["tax"] == "2408.14"
    assert to_fields({"cgst": "35.20", "sgst": "35.20", "igst": "", "total_tax": "84.60"})["tax"] == "84.60"
    parts = {"cgst": "520.41", "sgst": "520.41", "igst": "", "taxable": "5,782.30", "total": "6,823.00"}
    assert to_fields({**parts, "total_tax": "190.45"})["tax"] == "1040.82"  # only the parts fit the total
    assert to_fields({"cgst": "", "sgst": "", "igst": ""})["tax"] is None
    assert to_fields({"cgst": "approve", "sgst": "?", "igst": ""})["tax"] == "approve + ?"


def test_confidence_is_the_weakest_token_of_each_value():
    from invoice.reader import token_confidence

    parts = [('{"a": "', 0), ("19", -0.1), ("AA", -2.0), ('", "b": "', -0.3), ("7", 0), ('"}', 0)]
    tokens = [{"token": t, "logprob": p} for t, p in parts]
    sure = token_confidence({"a": "19AA", "b": "7"}, tokens)
    assert sure["a"] == pytest.approx(0.135, abs=0.001) and sure["b"] == pytest.approx(0.741, abs=0.001)
    assert token_confidence({"a": "19AA"}, []) == {}

def test_train_decision():
    """The fitted model separates easy from hard rows, and the curve counts wrong approvals."""
    np = pytest.importorskip("numpy")
    from scripts.train_decision import curve, fit, predict

    x = np.array([[i, i % 3] for i in range(40)], float)
    y = (x[:, 0] < 20).astype(float)
    chance = predict(fit(x, y), x)
    assert chance[0] > 0.9 and chance[39] < 0.1
    rows = curve(np.array([0.9, 0.8, 0.7]), np.array([1.0, 0.0, 1.0]), np.array([True, True, False]))
    assert rows == [(0.9, 1, 0), (0.8, 2, 1)]


def test_paired_p():
    from scripts.compare import paired_p
    assert round(paired_p(1, 10), 4) == 0.0117  # 2 * (11 + 1) / 2**11
    assert paired_p(5, 5) == paired_p(0, 0) == 1.0
