"""Postgres: the invoices, their photos, the job queue and the history of every decision."""
import os

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

SCHEMA = """
create table if not exists invoice (
  id bigint generated always as identity primary key,
  status text not null default 'queued'
    check (status in ('queued', 'reading', 'review', 'approved', 'rejected', 'failed')),
  file_hash text not null unique,
  attempts int not null default 0,
  lease timestamptz,           -- a worker owns the job until this time
  reading jsonb,               -- what the model read
  sure jsonb,                  -- how sure the model was of each field
  score real,                  -- estimated chance that every critical field is right
  seconds real,
  checks jsonb,
  final jsonb,                 -- what the person approved
  error text,
  created_at timestamptz not null default now(),
  decided_at timestamptz
);
create index if not exists invoice_queue on invoice (id) where status in ('queued', 'reading');
create unique index if not exists invoice_once on invoice
  ((final->>'supplier_gstin'), (final->>'invoice_number'), (final->>'invoice_date')) where status = 'approved';
create table if not exists page (
  invoice_id bigint not null references invoice on delete cascade,
  n int not null,
  image bytea not null,
  primary key (invoice_id, n)
);
create table if not exists history (
  id bigint generated always as identity primary key,
  invoice_id bigint not null references invoice on delete cascade,
  at timestamptz not null default now(),
  who text not null,           -- a reviewer's name, or "system"
  event text not null,
  detail jsonb
);
create table if not exists app_user (name text primary key, password text not null);
create table if not exists session (
  token text primary key,      -- only the hash is kept
  name text not null references app_user on delete cascade,
  expires timestamptz not null
);
create table if not exists login_fail (name text not null, at timestamptz not null default now());
alter table login_fail add column if not exists address text not null default '';
"""


def connect():
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=5)


def setup():
    with connect() as db:
        db.execute("select pg_advisory_xact_lock(1)")  # the app and the worker start together
        db.execute(SCHEMA)


def log(db, invoice_id, who, event, **detail):
    db.execute("insert into history (invoice_id, who, event, detail) values (%s, %s, %s, %s)", (invoice_id, who, event, Jsonb(detail)))


def duplicate_check(db, fields, invoice_id):
    """Is there another live invoice with the same supplier and number? Same form as checks.run_checks."""
    if not (fields["supplier_gstin"] and fields["invoice_number"]):
        return ("not a duplicate", "cannot check", "no supplier GSTIN or no number")
    row = db.execute(
        """select id from invoice where id <> %s and status in ('review', 'approved')
           and coalesce(final, reading)->>'supplier_gstin' = %s
           and coalesce(final, reading)->>'invoice_number' = %s order by id limit 1""",
        (invoice_id, fields["supplier_gstin"], fields["invoice_number"]),
    ).fetchone()
    return ("not a duplicate", "fail" if row else "pass", f"same as invoice {row['id']}" if row else "")
