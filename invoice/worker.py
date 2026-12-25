"""Takes queued invoices one at a time: read, check, score, then approve or hand to a person.

Usage: python -m invoice.worker
"""
import logging
import os
import time

import httpx
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from . import decision, reader
from .checks import run_checks
from .db import connect, duplicate_check, log, setup

MAX_ATTEMPTS = 3
LEASE = int(os.environ.get("LEASE_SECONDS", "900"))  # longer than the slowest reading (reader timeout: 600)
CLAIM = f"""
update invoice set status = 'reading', attempts = attempts + 1, lease = clock_timestamp() + interval '{LEASE} seconds'
where id = (
  select id from invoice
  where status = 'queued' or (status = 'reading' and lease < now())  -- its worker died
  order by id for update skip locked limit 1)
returning id, attempts, lease
"""


def finish(job, status, **values):
    """Save a result, but only if this worker still owns the job."""
    with connect() as db:
        mine = db.execute(
            "select 1 from invoice where id = %s and status = 'reading' and lease = %s for update", (job["id"], job["lease"])
        ).fetchone()
        if not mine:
            logging.warning("invoice %s was taken over by another worker", job["id"])
            return
        if status == "review":
            values["checks"].append(duplicate_check(db, values["reading"], job["id"]))
            values["score"] = decision.score(values["sure"], values["checks"])
        db.execute(
            """update invoice set status = %s, reading = %s, sure = %s, checks = %s, score = %s, seconds = %s, error = %s,
               attempts = attempts - %s where id = %s""",
            (status, *(Jsonb(values.get(k)) for k in ("reading", "sure", "checks")), values.get("score"), values.get("seconds"),
             values.get("error"), values.get("refund", 0), job["id"]),
        )
        if not values.get("refund"):  # waiting for the model would add a line every few seconds
            log(db, job["id"], "system", status, **values)
        if status == "review" and decision.may_approve(values["score"], values["checks"]):
            try:
                with db.transaction():
                    db.execute("update invoice set status = 'approved', final = reading, decided_at = now() where id = %s", (job["id"],))
                    log(db, job["id"], "system", "approved", score=values["score"])
            except UniqueViolation:
                pass  # its twin was approved a moment ago, so this one stays with a person


def work_once():
    """Do one job. Returns False if there was nothing to do or the model is not reachable."""
    with connect() as db:
        job = db.execute(CLAIM).fetchone()
        if not job:
            return False
        pages = [bytes(r["image"]) for r in db.execute("select image from page where invoice_id = %s order by n", (job["id"],))]
    if job["attempts"] > MAX_ATTEMPTS:  # it has stopped the worker several times
        finish(job, "failed", error="The worker stopped each time it read this invoice.")
        return True
    try:
        start = time.monotonic()
        reading, sure = reader.read(pages)
    except Exception as e:
        loading = isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 503
        if loading or isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
            finish(job, "queued", error="The model is not running.", refund=1)
            return False
        logging.exception("invoice %s", job["id"])
        finish(job, "queued" if job["attempts"] < MAX_ATTEMPTS else "failed", error=f"{type(e).__name__}: {e}"[:500])
        return True
    finish(job, "review", reading=reading, sure=sure, checks=run_checks(reading), seconds=round(time.monotonic() - start, 1))
    return True


def delete_old():
    """The public demo sets DELETE_AFTER_HOURS, so visitors' uploads do not stay."""
    hours = os.environ.get("DELETE_AFTER_HOURS")
    if hours:
        with connect() as db:
            db.execute("delete from invoice where created_at < now() - make_interval(hours => %s)", (int(hours),))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    setup()
    logging.info("worker ready")
    while True:
        try:
            delete_old()
            if work_once():
                continue
        except Exception:  # for example the database restarting
            logging.exception("worker error")
        time.sleep(3)


if __name__ == "__main__":
    main()
