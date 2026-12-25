"""Needs Postgres: docker compose up -d db. Uses its own database, never the demo's."""
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from PIL import Image

SERVER = os.environ.get("TEST_SERVER", "postgresql://postgres:local-only@127.0.0.1:55432")
os.environ["DATABASE_URL"] = f"{SERVER}/invoice_test"

from invoice import decision, reader, users, worker  # noqa: E402
from invoice.app import app  # noqa: E402
from invoice.db import connect  # noqa: E402

GOOD = {
    "supplier_name": "EXAMPLE ENTERPRISE", "supplier_gstin": "19AAAXE1234F1ZW", "buyer_gstin": "19AABXS5678A1Z3",
    "invoice_number": "T1", "invoice_date": "2026-08-20", "taxable": "2840.60", "tax": "142.04", "total": "2983.00",
}
SURE = dict.fromkeys(GOOD, 0.99)


@pytest.fixture(scope="module")
def client():
    try:
        admin = psycopg.connect(f"{SERVER}/postgres", autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise  # a skip would look like a pass there
        pytest.skip("Postgres is not running")
    admin.execute("drop database if exists invoice_test with (force)")
    admin.execute("create database invoice_test")
    with TestClient(app) as c:
        users.save_user("asha", "a long password")
        assert c.post("/login", json={"name": "asha", "password": "a long password"}).status_code == 200
        yield c


@pytest.fixture(autouse=True)
def empty(client, monkeypatch):
    with connect() as db:
        db.execute("truncate invoice restart identity cascade")
    monkeypatch.setattr(reader, "read", lambda pages: (dict(GOOD), dict(SURE)))


def photo(shade):
    out = io.BytesIO()
    Image.new("RGB", (30, 40), (shade, shade, shade)).save(out, "PNG")
    return out.getvalue()


def add(client, *shades):
    return client.post("/invoices", files=[("files", (f"{s}.png", photo(s))) for s in shades])


def approve(client, id, confirm=False, seen=None, **change):
    return client.post(f"/invoices/{id}/decision", json={"action": "approve", "confirm": confirm, "seen": seen, "fields": {**GOOD, **change}})


def test_photo_to_csv(client):
    assert add(client, 1, 2).json() == {"id": 1, "new": True}
    assert add(client, 1, 2).json() == {"id": 1, "new": False}
    assert worker.work_once() and not worker.work_once()
    d = client.get("/invoices/1").json()
    assert (d["status"], d["pages"], d["reading"]) == ("review", 2, GOOD)
    assert client.get("/invoices/1/pages/1").headers["content-type"] == "image/jpeg"
    assert approve(client, 1, total="abc").status_code == 422
    assert approve(client, 1, supplier_name="=HYPERLINK(1)", total="2983.50", confirm=True).json() == {"status": "approved"}
    assert approve(client, 1).status_code == 409
    row = client.get("/export.csv").text.splitlines()[1]
    assert row.startswith("1,") and "=" not in row.split(",")[1] and row.endswith("2983.50")
    with connect() as db:
        h = db.execute("select detail from history where event = 'approved'").fetchone()["detail"]
    assert h["corrected"]["total"] == ["2983.00", "2983.50"]


def test_formula_text_is_made_harmless(client):
    add(client, 1)
    worker.work_once()
    approve(client, 1, invoice_number="=1+1")
    assert "'=1+1" in client.get("/export.csv").text


def test_same_invoice_photographed_twice(client):
    add(client, 1), add(client, 2)
    worker.work_once(), worker.work_once()
    assert ["not a duplicate", "fail", "same as invoice 1"] in client.get("/invoices/2").json()["checks"]
    assert approve(client, 1).status_code == 409  # asks first, because invoice 2 is the same
    assert approve(client, 1, confirm=True).status_code == 200
    assert approve(client, 2, confirm=True).status_code == 409
    assert client.post("/invoices/2/decision", json={"action": "reject"}).json() == {"status": "rejected"}
    assert approve(client, 2, invoice_number="T2").status_code == 200  # rejected by mistake


def test_bad_uploads(client):
    assert client.post("/invoices", files=[("files", ("x.jpg", b"not a photo"))]).status_code == 400
    assert add(client, *range(5)).status_code == 400
    assert client.post("/invoices/9/decision", json={"action": "reject"}).status_code == 404
    r = client.post("/invoices", files=[("files", ("a.png", photo(1)))], headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403 and client.get("/invoices").json() == []


def test_many_workers_never_share_a_job(client, monkeypatch):
    calls, lock = [], threading.Lock()

    def read(pages):
        with lock:
            calls.append(pages[0])
        return dict(GOOD), dict(SURE)

    monkeypatch.setattr(reader, "read", read)
    for s in range(20):
        add(client, s)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda _: worker.work_once(), range(30)))
    assert len(calls) == 20
    assert {r["status"] for r in client.get("/invoices").json()} == {"review"}


def test_a_dead_worker_loses_nothing(client):
    add(client, 1)
    with connect() as db:
        old = db.execute(worker.CLAIM).fetchone()  # this worker takes the job and dies
    assert not worker.work_once()  # still owned
    with connect() as db:
        db.execute("update invoice set lease = now() - interval '1 second'")
    assert worker.work_once()
    worker.finish(old, "failed", error="late answer")  # it was only slow: its late answer is ignored
    assert client.get("/invoices/1").json()["status"] == "review"


def test_failures(client, monkeypatch):
    def fail(error):
        def read(pages):
            raise error
        monkeypatch.setattr(reader, "read", read)

    add(client, 1)
    fail(httpx.ConnectError("off"))
    for _ in range(5):
        assert not worker.work_once()  # the model being off never uses up the attempts
    assert client.get("/invoices").json()[0]["status"] == "queued"
    fail(httpx.HTTPStatusError("loading", request=None, response=httpx.Response(503)))
    assert not worker.work_once()
    assert client.get("/invoices").json()[0]["status"] == "queued"
    fail(ValueError("bad answer"))
    for _ in range(3):
        assert worker.work_once()
    assert client.get("/invoices").json()[0]["status"] == "failed"
    assert approve(client, 1).status_code == 200  # a person can still type it in


def test_nothing_is_open_without_a_login(client):
    stranger = TestClient(app)
    for path in ("/invoices", "/invoices/1", "/invoices/1/pages/0", "/export.csv", "/stats"):
        assert stranger.get(path).status_code == 401
    assert stranger.post("/invoices", files=[("files", ("a.png", photo(1)))]).status_code == 401
    assert stranger.post("/invoices/1/decision", json={"action": "approve"}).status_code == 401
    assert stranger.get("/").status_code == stranger.get("/health").status_code == 200


def test_login(client):
    other = TestClient(app)
    users.save_user("ravi", "another password")
    assert [other.post("/login", json={"name": "ravi", "password": "x"}).status_code for _ in range(6)] == [401] * 5 + [429]
    assert other.post("/login", json={"name": "ravi", "password": "another password"}).status_code == 429  # locked
    elsewhere = TestClient(app, client=("10.0.0.9", 1))
    assert elsewhere.post("/login", json={"name": "ravi", "password": "another password"}).status_code == 200  # not for others
    with connect() as db:
        db.execute("delete from login_fail")
    assert other.post("/login", json={"name": "ravi", "password": "another password"}).status_code == 200
    assert other.get("/invoices").status_code == 200
    users.save_user("ravi", "a third password")  # a new password ends the old login
    assert other.get("/invoices").status_code == 401
    other.post("/login", json={"name": "ravi", "password": "a third password"})
    other.post("/logout")
    assert other.get("/invoices").status_code == 401


def test_history_names_the_person(client):
    add(client, 1)
    worker.work_once()
    approve(client, 1, total="2983.50", confirm=True)
    h = client.get("/invoices/1").json()["history"]
    assert [(x["who"], x["event"]) for x in h] == [("asha", "uploaded"), ("system", "review"), ("asha", "approved")]
    s = client.get("/stats").json()
    assert (s["approved"], s["approved_without_a_person"], s["corrections"]) == (1, 0, {"total": 1})


def test_automatic_approval(client, monkeypatch):
    monkeypatch.setattr(decision, "model", lambda: {"intercept": 0, "weights": [-1, 0, 0, 0, 0, 0], "mean": [0] * 6, "sd": [1] * 6, "threshold": 0.4})
    add(client, 1)
    worker.work_once()
    assert client.get("/invoices/1").json()["status"] == "review"  # off by default
    monkeypatch.setenv("AUTO_APPROVE", "1")
    monkeypatch.setenv("OUR_GSTIN", GOOD["buyer_gstin"])
    add(client, 2)
    worker.work_once()
    assert client.get("/invoices/2").json()["status"] == "review"  # sure, but a duplicate of invoice 1
    for shade, sure, total, want in ((3, 0.99, "2983.00", "approved"), (4, 0.5, "2983.00", "review"), (5, 0.99, "9.00", "review")):
        reading = {**GOOD, "invoice_number": f"N{shade}", "total": total}
        monkeypatch.setattr(reader, "read", lambda pages, r=reading, s=sure: (dict(r), dict.fromkeys(r, s)))
        id = add(client, shade).json()["id"]
        worker.work_once()
        assert client.get(f"/invoices/{id}").json()["status"] == want
    sure, checks = 0.99, [("amounts add up", "pass", "")]
    assert decision.may_approve(sure, [*checks, ("addressed to us", "pass", "")]) and not decision.may_approve(sure, checks)
    steep = {**decision.model(), "sd": [0.001] * 6}
    monkeypatch.setattr(decision, "model", lambda: steep)
    assert decision.score({}, []) is None and decision.score({"total": 0.01}, []) < 0.01  # no overflow


def test_old_uploads_are_deleted_only_when_asked(client, monkeypatch):
    add(client, 1), add(client, 2)
    with connect() as db:
        db.execute("update invoice set created_at = now() - interval '2 hours' where id = 1")
    worker.delete_old()
    assert len(client.get("/invoices").json()) == 2
    monkeypatch.setenv("DELETE_AFTER_HOURS", "1")
    worker.delete_old()
    assert [r["id"] for r in client.get("/invoices").json()] == [2]


def test_approving_with_a_failed_check_needs_a_second_yes(client):
    add(client, 1)
    worker.work_once()
    r = approve(client, 1, total="29830")
    assert r.status_code == 409 and "amounts add up" in r.json()["detail"]["failing"][0]
    assert client.get("/invoices/1").json()["status"] == "review"
    assert approve(client, 1, total="29830", confirm=True).status_code == 200


def test_two_reviewers_do_not_undo_each_other(client):
    add(client, 1)
    worker.work_once()
    client.post("/invoices/1/decision", json={"action": "reject", "seen": "review"})
    assert approve(client, 1, seen="review").status_code == 409
    assert approve(client, 1, seen="rejected").status_code == 200


def test_invoices_for_a_person_are_listed_first(client):
    add(client, 1)
    worker.work_once()
    with connect() as db:
        db.execute("insert into invoice (file_hash) select 'x' || n from generate_series(1, 250) n")
    rows = client.get("/invoices").json()
    assert len(rows) == 200 and rows[0]["id"] == 1


def test_duplicate_check_needs_a_gstin(client, monkeypatch):
    monkeypatch.setattr(reader, "read", lambda pages: ({**GOOD, "supplier_gstin": None}, dict(SURE)))
    add(client, 1)
    worker.work_once()
    assert ["not a duplicate", "cannot check", "no supplier GSTIN or no number"] in client.get("/invoices/1").json()["checks"]


def test_a_stranger_cannot_send_a_huge_login(client):
    json = {"content-type": "application/json"}
    assert client.post("/login", content=b" " * 10_000, headers=json).status_code == 413
    assert client.post("/login", content=iter([b" "]), headers=json).status_code == 413  # size not given


def test_changing_the_name_does_not_give_more_tries(client):
    guess = lambda c, n: c.post("/login", json={"name": f"guess{n}", "password": "x"}).status_code  # noqa: E731
    stranger, elsewhere = TestClient(app, client=("10.0.0.8", 1)), TestClient(app, client=("10.0.0.7", 1))
    assert [guess(stranger, n) for n in range(users.MAX_FAILS_ADDRESS + 1)] == [401] * users.MAX_FAILS_ADDRESS + [429]
    assert guess(elsewhere, 0) == 401
