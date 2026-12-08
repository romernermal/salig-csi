#!/usr/bin/env python3
"""Tests for csi_viewer.py — pure logic, no server, no serial, no writes
outside a temp dir.

Run: python3 tests/test_csi_viewer.py  (or pytest tests/)
Covers: path-traversal rejection, empty/ragged as_rect, min-max
decimation, strict-JSON integer payloads, x/series alignment, zoom
window, and the mtime-keyed Data cache.
"""
import csv
import base64
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np

import csi_viewer as cv

PASS = []
FAIL = []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(("ok  " if cond else "FAIL") + f" {name} {extra}")


ROW_HEAD = ["CSI_DATA", "1", "1a:00:00:00:00:00", "-40", "11", "1", "0",
            "1", "1", "1", "0", "0", "0", "0", "-95", "0", "11", "2"]


def make_log(path, n_pkts=64, sub=8, seed=0, marks=True):
    """Write a minimal but parser-identical capture (25-col S3 rows)."""
    rng = np.random.default_rng(seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        for k in range(n_pkts):
            base = 10 + rng.normal(0, 1.5, sub)
            raw = []
            for v in base:
                raw.extend([int(round(v * 100)), int(round(v * 70))])
            row = list(ROW_HEAD) + [str(1_000_000 + k * 10000),
                                    "0", "47", "1",
                                    str(len(raw)), "0", json.dumps(raw)]
            w.writerow(row)
            if marks and k == 10:
                f.write("MARK,START,walk,10,2026-10-20T00:00:00\n")
            if marks and k == 30:
                f.write("MARK,END,walk,30,2026-10-20T00:00:01\n")
    return path


def test_as_rect_edges():
    a, warn = cv.as_rect([])
    check("as_rect(empty) -> 0x0", a.shape == (0, 0) and warn is None, a.shape)
    a, warn = cv.as_rect([[1, 2, 3], [4, 5]])
    check("as_rect(ragged) truncates", a.shape == (2, 2) and "ragged" in warn)
    a, warn = cv.as_rect([[1, 2], [3, 4]])
    check("as_rect(rect) keeps dtype", a.shape == (2, 2) and warn is None)


def test_resolve_security():
    for bad in ("../../etc/passwd", "/etc/passwd", "captures/x.log",
                "a/../b.log", "..", "", "settings.json", "x.LOG"):
        check(f"reject {bad!r}", cv._resolve(bad) is None, cv._resolve(bad))
    # a real capture name resolves inside the library
    caps = cv.list_capture_files()
    if caps:
        p = cv._resolve(caps[-1].name)
        check("accept a real capture", p is not None and p.is_file(), p)


def test_decimation():
    rng = np.random.default_rng(1)
    n = 6000
    y = rng.random(n)
    y[4321] = 99.0
    y[100] = -5.0
    idx = cv._decim(n, y)
    check("decim caps points", idx is not None and len(idx) <= cv.MAX_POINTS,
          len(idx) if idx is not None else None)
    check("decim keeps order", np.all(np.diff(idx) > 0))
    check("decim keeps spike", y[idx].max() == 99.0)
    check("decim keeps trough", y[idx].min() == -5.0)
    check("decim skips short series", cv._decim(cv.MAX_POINTS, y[:cv.MAX_POINTS]) is None)


def test_payload_and_alignment():
    with tempfile.TemporaryDirectory() as td:
        p = make_log(Path(td) / "tiny.log", 64)
        pay = cv.view_payload(p)
        js = json.dumps(pay, allow_nan=False)  # strict JSON: NaN would raise
        check("payload is strict JSON", isinstance(js, str) and len(js) > 0)
        check("t matches packets", len(pay["t"]) == pay["packets"], len(pay["t"]))
        for g, key in (("win", "mean"), ("pkt", "delta")):
            n = len(pay[g][key])
            idx = pay[g]["i"]
            check(f"{g} series non-empty", n > 0, n)
            if idx is None:
                check(f"{g} contiguous indices fit t",
                      pay[g]["first"] + n <= pay["packets"])
            else:
                check(f"{g} explicit indices match", len(idx) == n)
        check("all series are ints",
              all(isinstance(v, int) for v in pay["win"]["mean"] + pay["pkt"]["delta"]))
        check("marks built from spans", len(pay["marks"]) == 1 and pay["marks"][0]["label"] == "walk")
        check("not decimated below cap", pay["decimated"] is False)
        wf = pay["wf"]
        rows = base64.b64decode(wf["rows"])
        check("wf rows = packets x subcarriers",
              len(rows) == pay["packets"] * len(wf["sub"]),
              (len(rows), pay["packets"], len(wf["sub"])))
        check("wf subcarrier indices", all(0 <= s < 64 for s in wf["sub"]))

        big = make_log(Path(td) / "big.log", 2000)
        t0 = time.perf_counter()
        bp = cv.view_payload(big)
        dt = time.perf_counter() - t0
        check("big capture decimated", bp["decimated"] is True)
        check("original_packets kept", bp["original_packets"] == 2000,
              bp["original_packets"])
        check("win decimated to cap", len(bp["win"]["mean"]) <= cv.MAX_POINTS,
              len(bp["win"]["mean"]))
        check("win i matches y", len(bp["win"]["i"]) == len(bp["win"]["mean"]))
        check("pkt i matches y", len(bp["pkt"]["i"]) == len(bp["pkt"]["delta"]))
        check("indices point inside t",
              max(bp["win"]["i"]) < len(bp["t"]))
        z = cv.view_payload(big, 100, 199)
        check("zoom range", z["range"] == [100, 199], z["range"])
        check("zoom first offset", z["pkt"]["first"] == 100, z["pkt"]["first"])
        check("zoom length", len(z["pkt"]["delta"]) == 100, len(z["pkt"]["delta"]))
        zw = z["wf"]
        check("zoom wf offset/length",
              zw["first"] == 100 and
              len(base64.b64decode(zw["rows"])) == 100 * len(zw["sub"]),
              (zw["first"], len(base64.b64decode(zw["rows"]))))
        check("payload build < 1s", dt < 1.0, f"{dt*1000:.0f}ms")


def test_cache():
    with tempfile.TemporaryDirectory() as td:
        p = make_log(Path(td) / "cached.log", 64)
        a = cv.get_data(p)
        b = cv.get_data(p)
        check("cache hit returns same Data", a is b)
        t = time.time() + 5
        import os
        os.utime(p, (t, t))
        c = cv.get_data(p)
        check("mtime change re-parses", c is not a and c.n_pkts == a.n_pkts)


def main():
    for fn in (test_as_rect_edges, test_resolve_security, test_decimation,
               test_payload_and_alignment, test_cache):
        fn()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)


if __name__ == "__main__":
    main()
