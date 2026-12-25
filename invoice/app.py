"""Upload invoices, review what was read, export the approved ones."""
import csv
import hashlib
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from .checks import run_checks
from . import users
from .db import connect, duplicate_check, log, setup
from .fields import FIELDS, MONEY, NAMES, normalise
from .reader import prepare

MAX_PAGES, MAX_BYTES = 4, 15 * 1024 * 1024  # 4 pages is what fits in the model's 8,192-token window


@asynccontextmanager
async def start(app):
    setup()
    yield


app = FastAPI(lifespan=start)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Everything except the page itself, the health check and the login needs a session."""
    if request.method == "POST" and request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
        return JSONResponse({"detail": "Request from another site."}, 403)
    if request.url.path == "/login" and request.method == "POST" and int(request.headers.get("content-length", 10_000)) >= 10_000:
        return JSONResponse({"detail": "Too large."}, 413)  # strangers can call this, and the whole body is kept in memory
    if request.url.path not in ("/", "/health", "/login"):
        request.state.user = await run_in_threadpool(users.user_of, request.cookies.get("session"))
        if not request.state.user:
            return JSONResponse({"detail": "Please log in."}, 401)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    return response


class Login(BaseModel):
    name: str
    password: str


@app.post("/login")
def login(body: Login, request: Request):
    token = users.log_in(body.name, body.password, request.client.host)
    if token == "locked":
        raise HTTPException(429, "Too many wrong tries. Wait 15 minutes.")
    if not token:
        raise HTTPException(401, "Wrong name or password.")
    r = JSONResponse({"name": body.name})
    r.set_cookie("session", token, max_age=users.HOURS * 3600, httponly=True, samesite="strict", secure=os.environ.get("HTTPS") == "1")
    return r


@app.post("/logout")
def logout(request: Request):
    users.log_out(request.cookies.get("session"))
    r = JSONResponse({})
    r.delete_cookie("session")
    return r


class Decision(BaseModel):
    action: Literal["approve", "reject"]
    fields: dict[str, str | None] = {}
    seen: str | None = None  # the status on the reviewer's screen
    confirm: bool = False  # approve although a check fails


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("app.html"))


@app.get("/health")
def health():
    with connect() as db:
        db.execute("select 1")
    return {"ok": True}


@app.post("/invoices")
def upload(files: list[UploadFile], request: Request):
    """All files of one request are the pages of one invoice."""
    if len(files) > MAX_PAGES:
        raise HTTPException(400, f"At most {MAX_PAGES} pages for one invoice.")
    digest, pages = hashlib.sha256(), []
    for f in files:
        data = f.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than 15 MB.")
        try:
            pages.append(prepare(data))
        except Exception:  # Pillow raises many kinds of error on a broken or hostile file
            raise HTTPException(400, f"{f.filename} is not a photo I can open (use JPG or PNG).") from None
        digest.update(hashlib.sha256(data).digest())
    with connect() as db:
        row = db.execute("insert into invoice (file_hash) values (%s) on conflict do nothing returning id", (digest.hexdigest(),)).fetchone()
        if not row:
            row = db.execute("select id from invoice where file_hash = %s", (digest.hexdigest(),)).fetchone()
            return {"id": row["id"], "new": False}
        for n, image in enumerate(pages):
            db.execute("insert into page values (%s, %s, %s)", (row["id"], n, image))
        log(db, row["id"], request.state.user, "uploaded", pages=len(pages))
    return {"id": row["id"], "new": True}


@app.get("/invoices")
def listing():
    with connect() as db:
        return db.execute(
            """select id, status, error, created_at, score, coalesce(final, reading) as fields,
               (select count(*) from jsonb_array_elements(case jsonb_typeof(checks) when 'array' then checks else '[]' end) c
                where c->>1 <> 'pass' and c->>0 <> 'invoice number') as problems
               from invoice order by status in ('review', 'failed') desc, id desc limit 200"""
        ).fetchall()


@app.get("/invoices/{id}")
def detail(id: int):
    with connect() as db:
        row = db.execute(
            """select id, status, error, reading, sure, score, checks, final,
               (select count(*) from page where invoice_id = invoice.id) as pages from invoice where id = %s""", (id,)
        ).fetchone()
        if not row:
            raise HTTPException(404)
        row["history"] = db.execute("select at, who, event, detail->'corrected' as corrected from history where invoice_id = %s order by id", (id,)).fetchall()
    return row | {"names": NAMES}


@app.get("/invoices/{id}/pages/{n}")
def page_image(id: int, n: int):
    with connect() as db:
        row = db.execute("select image from page where invoice_id = %s and n = %s", (id, n)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(bytes(row["image"]), media_type="image/jpeg")


@app.post("/invoices/{id}/decision")
def decide(id: int, decision: Decision, request: Request):
    fields, errors = {}, {}
    for f in FIELDS:
        try:
            fields[f] = normalise(f, decision.fields.get(f))
        except ValueError as e:
            errors[f] = str(e)
    if errors and decision.action == "approve":
        raise HTTPException(422, errors)
    with connect() as db:
        row = db.execute("select status, reading from invoice where id = %s for update", (id,)).fetchone()
        if not row:
            raise HTTPException(404)
        if row["status"] not in ("review", "failed", "rejected"):  # a rejection can be undone
            raise HTTPException(409, f"This invoice is already {row['status']}.")
        if decision.seen not in (None, row["status"]):
            raise HTTPException(409, "Someone else changed this invoice. Open it again.")
        if decision.action == "reject":
            db.execute("update invoice set status = 'rejected', decided_at = now() where id = %s", (id,))
            log(db, id, request.state.user, "rejected")
            return {"status": "rejected"}
        before = row["reading"] or {}
        title = {"document_title": before["document_title"]} if "document_title" in before else {}
        checks = [*run_checks(fields | title), duplicate_check(db, fields, id)]
        failing = [f"{name} ({why})" if why else name for name, result, why in checks if result == "fail"]
        if failing and not decision.confirm:
            raise HTTPException(409, {"failing": failing})
        try:
            db.execute(
                "update invoice set status = 'approved', final = %s, checks = %s, decided_at = now() where id = %s",
                (Jsonb(fields), Jsonb(checks), id),
            )
        except UniqueViolation:
            raise HTTPException(409, "An invoice with this supplier, number and date is already approved.") from None
        log(db, id, request.state.user, "approved", corrected={f: [before.get(f), fields[f]] for f in FIELDS if before.get(f) != fields[f]},
            still_failing=failing)
    return {"status": "approved"}


@app.get("/stats")
def stats():
    """What an operator needs to see: is the queue moving, and how often do people have to correct the model?"""
    with connect() as db:
        row = db.execute(
            """select count(*) filter (where status in ('queued', 'reading')) as waiting,
               count(*) filter (where status = 'review') as needs_you, count(*) filter (where status = 'approved') as approved,
               count(*) filter (where status = 'rejected') as rejected, count(*) filter (where status = 'failed') as failed,
               coalesce(extract(epoch from now() - min(created_at) filter (where status in ('queued', 'reading'))), 0)::int as oldest_wait_seconds,
               round(avg(seconds)::numeric, 1)::float as seconds_per_invoice from invoice"""
        ).fetchone()
        row["approved_without_a_person"] = db.execute(
            "select count(*) as n from history where event = 'approved' and who = 'system'").fetchone()["n"]
        row["corrections"] = {r["f"]: r["n"] for r in db.execute(
            """select f, count(*) as n from history, jsonb_object_keys(detail->'corrected') f
               where event = 'approved' and who <> 'system' group by f order by n desc""")}
    return row


@app.get("/export.csv")
def export():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", *FIELDS])
    with connect() as db:
        for row in db.execute("select id, final from invoice where status = 'approved' order by id"):
            cells = []
            for f in FIELDS:
                v = row["final"].get(f) or ""
                # Excel runs a cell that starts like this as a formula, and this text came from a stranger's paper.
                cells.append("'" + v if f not in MONEY and v[:1] in "=+-@\t\r" and v else v)
            w.writerow([row["id"], *cells])
    return Response("\ufeff" + out.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=invoices.csv"})
