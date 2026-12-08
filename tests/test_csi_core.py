#!/usr/bin/env python3
"""Tests for csi_core hairline handling.

Run: python3 tests/test_csi_core.py  (or pytest tests/)
Covers: isolated up/down spike removal, phase preservation, short input,
HT-LTF scale-flip normalisation (including HT40's untouched tail),
compensate_gain removal in parse_log, and the live Reader snapshot path.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np

from csi_core import (Reader, feature_series, normalize_ltf_scale,
                      parse_csi_line, remove_hairlines, trailing_zscore)

PASS, FAIL = [], []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(("ok  " if cond else "FAIL") + f" {name} {extra}")


def test_remove_spikes():
    rng = np.random.default_rng(0)
    z = (10 + rng.normal(0, 0.1, (7, 16))).astype(complex)
    z[3] = 25
    out = remove_hairlines(z)
    check("up spike replaced by neighbour median",
          np.allclose(np.abs(out[3]), 10, atol=0.3), np.abs(out[3]).mean())
    check("normal neighbours untouched",
          np.array_equal(out[[0, 1, 2, 4, 5, 6]], z[[0, 1, 2, 4, 5, 6]]))
    check("phase preserved", np.allclose(np.angle(out), np.angle(z)))

    z[3] = 4
    out = remove_hairlines(z)
    check("down spike (0.4x) replaced",
          np.allclose(np.abs(out[3]), 10, atol=0.3), np.abs(out[3]).mean())

    short = np.ones((2, 4), complex) * 10
    check("short input unchanged", np.array_equal(remove_hairlines(short), short))


def test_normalize_ltf():
    rng = np.random.default_rng(1)
    n = 8
    h1 = 3 + rng.random((n, 64)) * 5
    z = np.zeros((n, 128), complex)
    z[:, :64] = h1
    z[:, 64:] = 4 * h1
    z[2, 64:] = 2 * h1[2]  # the hardware's one-bit flip
    out = normalize_ltf_scale(z)
    got = np.median(np.abs(out[2, 64:]) / np.abs(out[2, :64]))
    check("halved HT-LTF frame restored to 4x", np.isclose(got, 4, rtol=0.01), got)
    check("normal frames untouched", np.array_equal(out[[0, 1, 3]], z[[0, 1, 3]]))

    ht40 = np.zeros((4, 192), complex)
    ht40[:, :64] = h1[:4]
    ht40[:, 64:128] = 4 * h1[:4]
    tail = rng.normal(size=(4, 64))
    ht40[:, 128:] = tail
    out40 = normalize_ltf_scale(ht40)
    check("HT40 third segment untouched", np.array_equal(out40[:, 128:], tail))


def test_feature_series_protected():
    rng = np.random.default_rng(2)
    amp = 5 + rng.normal(0, 0.05, (30, 16))
    z = amp * np.exp(1j * rng.normal(0, 0.1, (30, 16)))
    dirty = z.copy()
    dirty[10] *= 2.5
    clean = z.copy()
    f, c = feature_series(dirty), feature_series(clean)
    check("phase feature unchanged by amplitude spike",
          np.allclose(f["mean"], c["mean"]))
    check("amplitude feature unchanged by spike",
          np.allclose(f["amp"], c["amp"], atol=0.2),
          f"{np.abs(f['amp'] - c['amp']).max():.3f}")


def test_parse_compensation():
    import json
    import tempfile
    from csi_core import parse_log

    raw = [10, -20, 30, -40]  # complex: -20+10j, -40+30j
    base = ["CSI_DATA", "1", "aa:bb:cc:dd:ee:ff", "-40", "0", "0", "0", "0",
            "0", "0", "0", "0", "0", "0", "-90", "0", "11", "0", "0", "0",
            "64", "0"]

    def row(ncol, comp):
        gains = [str(comp), "30", "4"] if ncol == 28 else []
        data = '"' + json.dumps(raw, separators=(",", ":")) + '"'
        return ",".join(base + gains + [str(len(raw)), "0", data]) + "\n"

    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(row(28, 2.5))
        f.write(row(28, 1.0))
        f.write(row(28, 0))
        f.write(row(25, 0))
        path = f.name
    try:
        frames, skipped, _ = parse_log(path)
    finally:
        Path(path).unlink()

    check("parse_log divides out compensate_gain",
          np.allclose(frames[0], [-8 + 4j, -16 + 12j]), frames[0])
    check("comp=1.0 leaves values unchanged",
          np.allclose(frames[1], [-20 + 10j, -40 + 30j]))
    check("zero comp falls back to logged values", np.allclose(frames[2], frames[1]))
    check("OLD 25-column row unchanged", np.allclose(frames[3], frames[1]))
    check("no rows skipped", skipped == 0, skipped)


def test_live_reader_clean():
    import json

    base = ["CSI_DATA", "1", "aa:bb:cc:dd:ee:ff", "-40", "0", "0", "0", "0",
            "0", "0", "0", "0", "0", "0", "-90", "0", "11", "0", "0", "0",
            "64", "0"]

    def line(h2_amp, comp=2.0):
        raw = []
        for i in range(128):
            raw.extend([0, 20 if i < 64 else h2_amp])
        data = '"' + json.dumps(raw, separators=(",", ":")) + '"'
        return ",".join(base + [str(comp), "30", "4", "256", "0", data])

    normal = parse_csi_line(line(80))[1]
    flipped = parse_csi_line(line(40))[1]
    ratio = lambda f: np.median(np.abs(f[64:]) / np.abs(f[:64]))
    check("live parser divides compensate_gain",
          np.allclose(np.abs(normal[:64]), 10), np.abs(normal[:64]).mean())
    check("live parser keeps normal HT-LTF ratio", np.isclose(ratio(normal), 4))
    check("live parser sees the unfinished 0.5x flip", np.isclose(ratio(flipped), 2))

    r = Reader()  # daemon thread idles without a serial port
    with r._flock:
        r.frames.clear()
        r.frames.extend([normal] * 18 + [flipped] + [normal])
        r.stamps.extend(range(20))
    out = r.snapshot()
    check("Reader.snapshot returns every frame", len(out) == 20, len(out))
    check("Reader.snapshot restores the flipped frame",
          np.isclose(ratio(out[-2]), 4, rtol=0.01), ratio(out[-2]))
    check("Reader.snapshot leaves normal frames alone",
          np.array_equal(np.abs(out[0]), np.abs(normal)))
    frames, stamps = r.snapshot_with_ts()
    check("snapshot_with_ts keeps stamps aligned",
          len(frames) == 20 and len(stamps) == 20)


def test_trailing_zscore_matches_loop():
    """Causal z-score must equal the naive per-sample loop."""
    rng = np.random.default_rng(11)
    v = np.concatenate([rng.normal(0, 1, 50), rng.normal(10, 4, 400)])
    span = 120
    got = trailing_zscore(v, span=span)
    ref = []
    for t in range(len(v)):
        w = v[max(0, t + 1 - span):t + 1]
        sd = w.std()
        ref.append((v[t] - w.mean()) / sd if sd > 1e-3 else 0.0)
    check("trailing_zscore == naive causal loop",
          np.allclose(got, ref, rtol=1e-9, atol=1e-9),
          np.max(np.abs(got - np.array(ref))))
    step = trailing_zscore(np.r_[np.zeros(100), np.ones(100)])
    check("trailing_zscore reacts to a step then adapts",
          step[99] == 0 and step[100] > 3 and step[-1] < 2)


def test_feature_series_matches_loop():
    """Vectorised sliding windows must equal the per-window loop bit for bit."""
    rng = np.random.default_rng(7)
    n, m = 75, 24
    amp = 5 + rng.normal(0, 0.4, (n, m))
    z = amp * np.exp(1j * rng.normal(0, 0.4, (n, m)))
    W = 20
    got = feature_series(z, W=W)
    # Reference: the old explicit loop (kept here on purpose).
    csi = remove_hairlines(z)
    a = np.abs(csi)
    keep = a.mean(axis=0) >= 2
    ph = np.unwrap(np.angle(csi[:, keep]), axis=0)
    x = np.arange(ph.shape[1])
    A = np.vstack([x, np.ones_like(x)]).T
    ph = ph - (A @ np.linalg.lstsq(A, ph.T, rcond=None)[0]).T
    mean, maxv, asw = [], [], []
    for i in range(len(ph) - W + 1):
        v = ph[i:i + W].var(axis=0)
        mean.append(v.mean())
        maxv.append(v.max())
        aa = a[:, keep][i:i + W]
        asw.append((aa.max(axis=0) - aa.min(axis=0)).mean())
    for k, ref in (("mean", mean), ("max", maxv), ("amp", asw)):
        check(f"vectorised {k} == window loop",
              np.allclose(got[k], ref, rtol=1e-9, atol=1e-12),
              np.max(np.abs(got[k] - np.array(ref))))
    check("short block returns empty series",
          len(feature_series(z[:10], W=20)["mean"]) == 0)




def test_torn_and_col_count_and_marks():
    import json
    import tempfile
    from csi_core import mark_field, mark_line, parse_log

    raw = [10, -20, 30, -40]
    base = ["CSI_DATA", "1", "aa:bb:cc:dd:ee:ff", "-40", "0", "0", "0", "0",
            "0", "0", "0", "0", "0", "0", "-90", "0", "11", "0", "12345",
            "0", "64", "0"]
    data = '"' + json.dumps(raw, separators=(",", ":")) + '"'
    good25 = ",".join(base + ["4", "0", data])
    # Torn 43-col fused line: broken prefix glued before a valid 25-col CSI_DATA row
    torn_fused = ",".join(base[:18]) + good25
    bad22 = ",".join(base[:19] + ["4", "0", data])   # 22 cols -> reject
    bad30 = ",".join(base + ["1", "30", "4", "0", "0", "4", "0", data])  # 30 cols -> reject
    truly_torn = ",".join(base[:22] + base[:18] + ["4", "0", data])  # single CSI_DATA, 43 cols -> reject

    m1 = mark_line("START", "fall", 1, mono=12.5, subject="s03", room="cluttered")
    m2 = mark_line("END", "fall", 2)

    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(good25 + "\n")
        f.write(torn_fused + "\n")
        f.write(bad22 + "\n")
        f.write(bad30 + "\n")
        f.write(truly_torn + "\n")
        f.write(m1)
        f.write(m2)
        path = f.name
    try:
        frames, skipped, marks = parse_log(path)
    finally:
        Path(path).unlink()

    check("good + fused torn CSI_DATA recovered (2 frames)", len(frames) == 2, len(frames))
    check("invalid col counts + untorn 43-col skipped (3)", skipped == 3, skipped)
    check("MARK START/END preserved with subject/room tail",
          marks == [("START", "fall", 1), ("END", "fall", 2)], marks)
    wf = m1.strip().split(",", 4)[4]
    check("mark_field parses subject=", mark_field(wf, "subject") == "s03", wf)
    check("mark_field parses room=", mark_field(wf, "room") == "cluttered", wf)

if __name__ == "__main__":
    test_remove_spikes()
    test_normalize_ltf()
    test_feature_series_protected()
    test_feature_series_matches_loop()
    test_trailing_zscore_matches_loop()
    test_parse_compensation()
    test_live_reader_clean()
    test_torn_and_col_count_and_marks()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)
