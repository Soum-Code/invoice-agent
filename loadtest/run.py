"""Queue 1,000 invoices, kill a worker and restart the database while they are processed, then count.

Usage: python loadtest/run.py [how many]      (needs Docker; uses its own containers, port 8010 and database)
"""
import io
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
HERE = Path(__file__).parent
COMPOSE = ["docker", "compose", "-p", "invoice-loadtest", "-f", str(HERE / "../docker-compose.yml"), "-f", str(HERE / "compose.yml")]
URL = "http://127.0.0.1:8010"


def run(*args, **kw):
    return subprocess.run([*COMPOSE, *args], check=True, capture_output=True, text=True, **kw).stdout


def sql(q):
    return run("exec", "-T", "db", "psql", "-U", "postgres", "-tAc", q).strip()


def photo(i):
    rng = random.Random(i)
    img = Image.effect_noise((300, 400), 40).convert("RGB")
    img.putpixel((0, 0), (rng.randrange(256), i % 256, i // 256))
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def wait_for_app():
    for _ in range(90):
        try:
            if httpx.get(f"{URL}/health", timeout=3).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    sys.exit("The app did not start.")


fake = subprocess.Popen([sys.executable, "-m", "uvicorn", "loadtest.fake_model:app", "--port", "1235", "--log-level", "error"], cwd=HERE.parent)
try:
    run("up", "-d", "--build", "--scale", "worker=3")
    wait_for_app()
    run("exec", "-T", "app", "python", "-c", "from invoice.users import save_user; save_user('load', 'load test only')")
    client = httpx.Client(base_url=URL, timeout=60)
    client.post("/login", json={"name": "load", "password": "load test only"}).raise_for_status()
    start = time.time()
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda i: client.post("/invoices", files=[("files", (f"{i}.png", photo(i)))]).status_code, range(N)))
    uploaded = time.time() - start
    print(f"{codes.count(200)}/{N} uploads accepted in {uploaded:.0f} s ({N / uploaded:.0f} a second)", flush=True)

    while sql("select count(*) from invoice where status = 'reading'") != "3":  # all three workers are busy
        time.sleep(0.1)
    subprocess.run(["docker", "kill", "-s", "KILL", "invoice-loadtest-worker-2"], check=True, capture_output=True)
    print("Worker 2 killed.", flush=True)
    time.sleep(3)
    run("restart", "-t", "0", "db")
    print("Database restarted.", flush=True)
    while True:
        time.sleep(2)
        try:
            left = int(sql("select count(*) from invoice where status in ('queued', 'reading')"))
        except (subprocess.CalledProcessError, ValueError):
            continue  # the database is still starting
        if left == 0 or time.time() - start > 1200:
            break
    print(f"Queue empty after {time.time() - start:.0f} s, left over: {left}")
    print("Status:", sql("select string_agg(status || ' ' || n, ', ') from (select status, count(*) n from invoice group by 1) s"))
    twice = sql("select count(*) from (select 1 from history where event = 'review' group by invoice_id having count(*) > 1) s")
    retaken = sql("select count(*) from invoice where attempts > 1")
    print("Invoices finished more than once:", twice)
    print("Taken a second time after a crash:", retaken)
    print("Model calls:", httpx.get("http://127.0.0.1:1235/calls").text)
    lost = N - int(sql("select count(*) from invoice where status = 'review'"))
    if lost or twice != "0" or retaken == "0":
        sys.exit(f"RESULT: FAILED. {lost} not finished, {twice} finished twice, {retaken} recovered")
    print("RESULT: ok, nothing lost or duplicated")
finally:
    fake.terminate()
    if os.environ.get("KEEP") != "1":
        run("down", "-v")
