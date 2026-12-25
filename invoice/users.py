"""Reviewer accounts and login sessions.

Usage: python -m invoice.users NAME     (asks for the password; run it again to change it)
"""
import getpass
import hashlib
import hmac
import os
import secrets
import sys

from .db import connect, setup

HOURS, MAX_FAILS = 12, 5
MAX_FAILS_ADDRESS = 30  # for all names together: each try costs 32 MB and much processor time
FAKE = "00" * 16 + ":" + "00" * 32  # checked for unknown names, so they take as long as real ones


def hash_password(password, salt=None):
    salt = salt or os.urandom(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=2**26, dklen=32)
    return f"{salt.hex()}:{key.hex()}"


def token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def save_user(name, password):
    if len(password) < 10:
        raise ValueError("The password needs at least 10 characters.")
    with connect() as db:
        db.execute(
            "insert into app_user (name, password) values (%s, %s) on conflict (name) do update set password = excluded.password",
            (name, hash_password(password)),
        )
        db.execute("delete from session where name = %s", (name,))  # a new password ends old logins


def log_in(name, password, address=""):
    """Returns a session token, None for a wrong name or password, or "locked" after too many tries.
    Tries are counted per address, so a stranger cannot lock a reviewer out."""
    with connect() as db:
        db.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (name,))  # parallel guesses wait their turn
        fails = db.execute(
            """select count(*) as n, count(*) filter (where name = %s) as this_name from login_fail
               where address = %s and at > now() - interval '15 minutes'""",
            (name[:100], address),
        ).fetchone()
        if fails["this_name"] >= MAX_FAILS or fails["n"] >= MAX_FAILS_ADDRESS:
            return "locked"
        row = db.execute("select password from app_user where name = %s", (name,)).fetchone()
        stored = row["password"] if row else FAKE
        good = hmac.compare_digest(hash_password(password, bytes.fromhex(stored.split(":")[0])), stored)
        if not (row and good):
            db.execute("insert into login_fail (name, address) values (%s, %s)", (name[:100], address))
            return None
        db.execute("delete from login_fail where (name = %s and address = %s) or at < now() - interval '1 day'", (name, address))
        db.execute("delete from session where expires < now()")
        token = secrets.token_urlsafe(32)
        db.execute(
            "insert into session values (%s, %s, now() + make_interval(hours => %s))", (token_hash(token), name, HOURS)
        )
        return token


def user_of(token):
    if not token:
        return None
    with connect() as db:
        row = db.execute("select name from session where token = %s and expires > now()", (token_hash(token),)).fetchone()
    return row and row["name"]


def log_out(token):
    with connect() as db:
        db.execute("delete from session where token = %s", (token_hash(token or ""),))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    setup()
    save_user(sys.argv[1], getpass.getpass("Password (10 characters or more): "))
    print("Saved.")
