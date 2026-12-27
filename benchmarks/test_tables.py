"""Dono models ko sab sample images par test karta hai (deployed app ke through). Usage: python benchmarks/test_tables.py"""
import json
import pathlib
import sys
import time
import urllib.request
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))
from make_samples import SAMPLES  # noqa: E402

env = dict(l.strip().split("=", 1) for l in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)


def call(path, data=None):
    req = urllib.request.Request(env["TABLE_APP_URL"] + path, data=data, headers={"x-api-key": env["OCR_API_KEY"]})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


jobs = []
for name in SAMPLES:
    data = (ROOT / "ui" / "samples" / f"{name}.png").read_bytes()
    for model in ("paddle", "qwen"):
        q = f"?model={model}&task=table"
        jobs.append((name, model, q, call("/read" + q, data)["id"]))

deadline = time.time() + 900
for name, model, q, job in jobs:
    while True:
        r = call(f"/result/{job}{q}")
        if r["status"] != "running" or time.time() > deadline:
            break
        time.sleep(3)
    if r["status"] != "done" or "cells" not in r:
        print(name, model, "FAILED", r.get("error", r.get("text", r["status"]))[:200])
        continue
    # sahi cell = sahi jagah, sahi span aur sahi text
    want = Counter(SAMPLES[name])
    got = Counter((c["r"], c["c"], c["rs"], c["cs"], c["text"]) for c in r["cells"])
    print(f"{name:8} {model:6} cells {sum((want & got).values())}/{sum(want.values())}  {r['seconds']:.1f}s")
