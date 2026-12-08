#!/usr/bin/env python3
"""CSI recording viewer — read-only forensic examination of a capture.

Web/LAN version. Run:
  python3 csi_viewer.py [captures/foo.log] [--vs captures/bar.log]
                        [--port 8001]
Then open the printed http://<lan-ip>:8001/ URL (laptop + viewer on the
same WiFi/LAN) or http://127.0.0.1:8001/ on the same machine — the
loopback URL is always printed and needs no network at all. Bare run
opens the library; ?file= preselects.

Unlike csi_dashboard this is strictly READ-ONLY: no serial, no Reader, no
recording/marking/calibration/deleting — only GET endpoints. DSP comes
from csi_core (parity with analyze_csi and the live feeds) via the Data
class below. PNG export is client-side (canvas download), so the server
never writes anything.

Payloads are integer-scaled (x1000) for strict JSON and min-max
decimated above MAX_POINTS; parsed Data is cached per (path, mtime) so
reopening a capture never re-runs the DSP. /api/view also takes
optional `start`/`end` packet indices to send only that window (raw
data for a UI zoom). The additive `wf` group carries one 8-bit dB row
per packet (base64) so the UI can paint a waterfall without a second
request; every pre-existing key keeps its shape.
"""
import argparse
import base64
import socket
import sys
import threading
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from flask import Flask, jsonify, request, send_file

import csi_core
from csi_core import (baseline_mean, cached_count, feature_series,
                      get_baseline, list_capture_files, load_note,
                      load_settings, mark_spans, per_packet_series)
from analyze_csi import WINDOW

import numpy as np


def as_rect(frames):
    """Object/ragged array -> (rect complex array, warning|None).

    parse_log returns complex frames; mixed radio modes can make rows
    uneven. Truncate to the narrowest (same fallback analyze_csi uses),
    but never silently — the caller surfaces the warning. Empty input
    returns a 0x0 matrix: min() over no rows would raise, and an empty
    packet list is data, not an error (Data says "no valid lines").
    """
    if len(frames) == 0:
        return np.zeros((0, 0), dtype=complex), None
    try:
        a = np.asarray(frames)
    except ValueError:  # NumPy >= 1.24 refuses to make a ragged tensor
        a = np.empty(len(frames), dtype=object)
        for i, r in enumerate(frames):
            a[i] = r
    if a.dtype != object:
        return a, None
    w = min(len(r) for r in frames)
    warn = f"ragged widths: truncated to narrowest ({w} subcarriers)"
    return np.array([list(r[:w]) for r in frames], dtype=complex), warn


def load_aligned(path):
    """Single-pass file read -> (rect frames, ts|None, skipped, marks).

    parse_log + parse_timing in two passes can disagree by a line (a row
    with a valid timestamp but a corrupt payload counts in timing but
    not in frames). Reading once with parse_log-identical acceptance
    keeps frame i aligned with stamp i by construction; the metric math
    still lives in csi_core. Timestamps unwrapped for 32-bit device wrap
    (same formula as analyze_csi.parse_timing).
    """
    import csv
    import json
    from io import StringIO
    frames, tss, skipped, marks = [], [], 0, []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("MARK,"):
                try:
                    _, kind, label, packets, _ = s.split(",", 4)
                    marks.append((kind, label, int(packets)))
                except ValueError:
                    skipped += 1
                continue
            idx = s.find("CSI_DATA")
            if idx == -1:
                continue
            try:
                row = next(csv.reader(StringIO(s[idx:])))
                raw = json.loads(row[-1])
                if int(row[-3]) != len(raw):
                    skipped += 1
                    continue
                scale = float(row[22]) if len(row) == 28 else 1.0
                if not scale > 0:  # zero/NaN gain: keep values as logged
                    scale = 1.0
                n = len(raw) // 2
                frames.append([complex(raw[2 * i + 1], raw[2 * i]) / scale
                               for i in range(n)])
                tss.append(int(row[18]))  # device local_timestamp µs
            except Exception:
                skipped += 1  # malformed line: serial garbage happens
    ts = np.array(tss, dtype=np.int64)
    if len(ts) > 1:
        d = np.diff(ts).astype(np.int64)
        d = ((d + 2 ** 31) % 2 ** 32) - 2 ** 31
        ts = np.concatenate([[ts[0]], ts[0] + np.cumsum(d)])
    return frames, (ts if len(ts) >= 2 else None), skipped, marks


def sec_of(ts, pkt):
    i = min(max(int(pkt), 0), len(ts) - 1)
    return float(ts[i] - ts[0]) / 1e6


class Data:
    """One loaded log: metrics (from core) + X domains + marks."""

    def __init__(self, path):
        self.path = Path(path)
        frames, ts, skipped, marks = load_aligned(self.path)
        if len(frames) == 0:
            raise ValueError(f"No valid CSI_DATA lines in {path}")
        rect, self.warn = as_rect(frames)
        # load_aligned is single-pass; apply the same LTF fix as parse_log.
        rect = csi_core.normalize_ltf_scale(rect)
        if rect.ndim != 2 or rect.shape[1] == 0:
            raise ValueError(f"{path}: frames carry no subcarriers")
        feat = feature_series(rect)
        self.mean = feat["mean"]
        if len(self.mean) == 0:
            raise ValueError(f"{path}: fewer than {WINDOW} valid packets")
        self.maxv = feat["max"]
        self.amp = feat["amp"]
        self.fast8 = feature_series(rect, W=8)["max"]
        self.delta = per_packet_series(rect)["delta"]
        # Per-packet subcarrier amplitudes for the UI waterfall. Same
        # L-LTF half + >=2 mask as csi_dashboard, so the two agree; the
        # HT-LTF duplicate (64:128) is a scaled copy and is not repeated.
        amp = np.abs(rect[:, :min(csi_core.LTF_HALF, rect.shape[1])])
        keep = np.where(amp.mean(axis=0) >= 2)[0]
        if len(keep) < 8:  # all-null log: show every bin rather than none
            keep = np.arange(amp.shape[1])
        self.wf = amp[:, keep]
        self.wf_sub = keep.tolist()
        self.n_pkts = len(rect)
        self.skipped = skipped
        self.marks = marks
        self.spans = mark_spans(marks)
        self.ts = ts  # aligned by construction; None when <2 stamps
        if ts is not None and len(ts) != self.n_pkts:
            # load_aligned appends frame and stamp together, so a mismatch
            # is a code bug: say so loudly rather than misplot every mark.
            print(f"csi_viewer: {self.path.name}: {len(ts)} timestamps for "
                  f"{self.n_pkts} frames — falling back to packet index",
                  file=sys.stderr)
            self.ts = None
        if self.ts is None:
            w = "no usable device timestamps — packet-index X"
            self.warn = f"{self.warn}; {w}" if self.warn else w
        self.xlab_sec = "Seconds since first packet"
        self.xlab_pkt = f"Packet index (window={WINDOW})"

    def summary(self):
        span = sec_of(self.ts, self.n_pkts - 1) if self.ts is not None else 0.0
        rate = (self.n_pkts - 1) / span if span > 0 else 0.0
        return (f"{self.path.name}: {self.n_pkts} pkts, skipped {self.skipped}, "
                f"{len(self.marks)} marks, mean {self.mean.mean():.2f}, "
                f"{span:.1f}s @ {rate:.0f}Hz")


_CACHE = OrderedDict()  # (realpath, mtime_ns, size) -> Data, LRU order
_CACHE_MAX = 5
_CACHE_LOCK = threading.Lock()


def get_data(path):
    """Data for path, re-parsed only when the file's stat changes.

    DSP is the expensive part (~0.5 s per capture); clicking a file twice
    must not pay it twice. Five entries cover A/B comparison + history.
    """
    p = Path(path)
    try:
        st = p.stat()
        key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return Data(p)
    with _CACHE_LOCK:
        d = _CACHE.get(key)
        if d is not None:
            _CACHE.move_to_end(key)
            return d
    d = Data(p)  # outside the lock: a slow parse must not block the UI
    with _CACHE_LOCK:
        _CACHE[key] = d
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return d


app = Flask(__name__)
UI_FILE = HERE / "csi_viewer_ui.html"


def _resolve(name):
    """Capture name -> path, or None when the name is not a safe .log.

    User input never selects a path: no separators, no '..', no hidden
    files, and the resolved file must sit directly in captures/ or the
    project root (a symlink out of the tree is refused, not followed).
    Valid-but-missing names come back as a path so callers can 404.
    """
    name = (name or "").strip()
    if (not name.endswith(".log") or ".." in name or name.startswith(".")
            or any(c in name for c in "/\\\x00")):
        return None
    for base in (csi_core.CAPTURE_DIR, HERE):
        p = (base / name).resolve()
        if p.parent != base.resolve():
            return None  # escapes the allowed tree
        if p.is_file():
            return p
    return csi_core.CAPTURE_DIR / name  # syntactically valid, missing


MAX_POINTS = 1500  # per series; ~1.5 points per pixel at 1000px
WF_DB_LO, WF_DB_HI = 6.0, 36.0  # waterfall dB window (matches csi_dashboard)


def _f(v):
    """Finite float for JSON scalars (NaN/inf is invalid strict JSON)."""
    v = float(v)
    return round(v, 3) if np.isfinite(v) else 0.0


def _ints(a, scale=1000):
    """Series -> strict JSON ints (value*scale); NaN/inf become 0.

    Integers avoid float formatting noise and shave bytes; the client
    divides by payload["scale"]. Strictness matters more: stdlib json
    emits bare NaN, which kills JSON.parse in the browser.
    """
    v = np.nan_to_num(np.asarray(a, dtype=float), nan=0.0, posinf=0.0,
                      neginf=0.0)
    return np.rint(v * scale).astype(np.int64).tolist()


def _decim(n, ref):
    """Min-max bucket indices for a series of length n, or None if short.

    Each bucket keeps the index of ref's min and max, so the envelope —
    including one-sample spikes — survives where stride sampling drops
    it. ref and the series it indexes share a domain (window start
    packet or packet index); the other series keep their values there.
    """
    if n <= MAX_POINTS:
        return None
    buckets = MAX_POINTS // 2
    step = n / buckets
    out = []
    for k in range(buckets):
        i0 = int(k * step)
        i1 = max(min(int((k + 1) * step), n), i0 + 1)
        seg = ref[i0:i1]
        out.append(i0 + int(np.argmax(seg)))
        out.append(i0 + int(np.argmin(seg)))
    return np.unique(np.array(out, dtype=np.intp))


def _pack_group(series, ref, lo, hi):
    """Series sharing one index domain -> (JSON group, pre-decimation n).

    All values are indexed by `i` (packet indices into the t array); when
    not decimated the indices are contiguous and omitted (`first`+k).
    """
    n = min(len(v) for v in series.values())
    if n == 0:
        return {"i": None, "first": 0, **{k: [] for k in series}}, 0
    lo = max(0, min(lo, n - 1))
    hi = max(lo + 1, min(hi, n))
    segs = {k: v[lo:hi] for k, v in series.items()}
    keep = _decim(hi - lo, ref[lo:hi])
    if keep is None:
        idx = None
        vals = segs
    else:
        idx = (keep + lo).tolist()
        vals = {k: v[keep] for k, v in segs.items()}
    out = {"i": idx, "first": lo}
    for k, v in vals.items():
        out[k] = _ints(v)
        if idx is not None and len(out[k]) != len(idx):
            raise AssertionError(f"series {k} lost x alignment")
    return out, hi - lo


def view_payload(path, start=None, end=None):
    """Data -> JSON dict, optionally only packets [start, end].

    Series are integer-scaled (see _ints) and min-max decimated above
    MAX_POINTS; "decimated"/"original_packets" let the UI say so.
    """
    d = get_data(path)
    n = d.n_pkts
    lo = 0 if start is None else max(0, min(int(start), n - 1))
    hi = n if end is None else max(lo + 1, min(int(end) + 1, n))
    tt = (d.ts - d.ts[0]) / 1e6 if d.ts is not None else None
    t = _ints(tt) if tt is not None else []
    assert not t or len(t) == n, "timestamp/packet misalignment"

    # fast8 is 12 samples longer than mean/max/amp; the shared index
    # domain ends at the shortest, so its tail is not drawn.
    win, win_n = _pack_group(
        {"mean": d.mean, "max": d.maxv, "fast": d.fast8, "amp": d.amp},
        d.maxv, lo, hi)
    pkt, pkt_n = _pack_group({"delta": d.delta}, d.delta, lo, hi)

    marks = []
    for i, (label, s, e) in enumerate(d.spans):
        t0 = sec_of(d.ts, s) if d.ts is not None else float(s)
        dur = (((sec_of(d.ts, e) if d.ts is not None else float(e)) - t0)
               if e is not None else None)
        marks.append({"label": label, "pkt": s, "t": _f(t0),
                      "dur": _f(dur) if dur is not None else None,
                      "open": e is None, "span": i})
    # Waterfall rows: quantise |CSI| dB to 0..255 over the fixed display
    # window. Base64 keeps the JSON small (52 B/frame vs ~200 as ints).
    # shortcut: full-rate rows (~2 MB base64 at the 25 MB file cap);
    # decimate time if a huge log ever makes this slow.
    db = 20.0 * np.log10(np.maximum(d.wf[lo:hi], 1e-3))
    q = np.clip((db - WF_DB_LO) * (255.0 / (WF_DB_HI - WF_DB_LO)),
                0, 255).astype(np.uint8)
    return {
        "name": d.path.name,
        "packets": n,
        "skipped": d.skipped,
        "mean": _f(np.mean(d.mean)),
        "summary": d.summary(),
        "warn": d.warn,
        "has_t": tt is not None,
        "scale": 1000,
        "decimated": win["i"] is not None or pkt["i"] is not None,
        "original_packets": max(win_n, pkt_n),
        "range": [lo, hi - 1],
        "t": t,
        "win": win,
        "pkt": pkt,
        "delta_median": _f(np.median(d.delta)),
        "spans": [[lb, s, e if e is not None else -1]
                  for lb, s, e in d.spans],
        "marks": marks,
        "wf": {"sub": d.wf_sub, "db": [WF_DB_LO, WF_DB_HI],
               "first": lo,
               "rows": base64.b64encode(q.tobytes()).decode("ascii")},
        "xlab_sec": d.xlab_sec,
        "xlab_pkt": d.xlab_pkt,
    }


@app.get("/")
def index():
    if not UI_FILE.is_file():
        return "csi_viewer_ui.html missing next to csi_viewer.py", 500
    return send_file(UI_FILE, mimetype="text/html", max_age=0)


@app.get("/api/captures")
def api_captures():
    base = get_baseline()
    out = []
    for p in reversed(list_capture_files()):  # newest first
        out.append({
            "name": p.name,
            "packets": cached_count(p),
            "mtime": p.stat().st_mtime,
            "baseline": bool(base and p.resolve() == base.resolve()),
            "note": load_note(p),
        })
    return jsonify({"captures": out,
                    "baseline": base.name if base else None})


@app.get("/api/note")
def api_note():
    p = _resolve(request.args.get("name", ""))
    if p is None:
        return jsonify({"error": "invalid name"}), 400
    if not p.is_file():
        return jsonify({"error": "file not found"}), 404
    return jsonify({"name": p.name, "note": load_note(p)})


def _qint(v):
    """Optional integer query arg; None when absent, bad values raise."""
    if v is None or v == "":
        return None
    return int(v)


@app.get("/api/view")
def api_view():
    name = request.args.get("name", "")
    p = _resolve(name)
    if p is None:
        return jsonify({"error": f"invalid name: {name}"}), 400
    if not p.is_file():
        return jsonify({"error": f"file not found: {name}"}), 404
    try:
        start = _qint(request.args.get("start"))
        end = _qint(request.args.get("end"))
    except ValueError:
        return jsonify({"error": "start/end must be integers"}), 400
    if start is not None and end is not None and end < start:
        return jsonify({"error": "end before start"}), 400
    try:
        if p.stat().st_size > 25 * 1024 * 1024:
            return jsonify({"error": "file too large to view (>25MB)"}), 400
    except OSError:
        pass
    try:
        primary = view_payload(p, start, end)
    except UnicodeDecodeError:
        # Subclasses ValueError: a binary file (e.g. *_plot.png) needs
        # guidance, not a codec dump.
        return jsonify({"error": f"{p.name} is not a CSI log (binary file?) "
                                 "— open a captures/*.log recording"}), 400
    except (OSError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    resp = {"file": primary}
    vs = request.args.get("vs", "")
    if vs:
        q = _resolve(vs)
        if q is None:
            return jsonify({"error": f"invalid comparison name: {vs}"}), 400
        if not q.is_file():
            return jsonify({"error": f"comparison not found: {vs}"}), 404
        try:
            resp["vs"] = view_payload(q, start, end)
        except UnicodeDecodeError:
            return jsonify({"error": f"{q.name} is not a CSI log"}), 400
        except (OSError, ValueError) as e:
            return jsonify({"error": str(e)}), 400
    else:
        resp["vs"] = None
    cfg = load_settings()  # read-only: thresholds for display only
    try:
        thr_fast = float(cfg.get("thr_fast", 12.0))
    except (ValueError, TypeError):
        thr_fast = None
    resp["thr"] = float(cfg.get("threshold", 3.0))
    resp["thr_fast"] = thr_fast
    resp["baseline"] = baseline_mean()
    return jsonify(resp)


def lan_ips():
    # Copied from csi_dashboard (not imported: importing it would start its
    # Reader thread + poller as a side effect). The route probe runs
    # first: it needs no DNS, so an offline box prints its URL instantly
    # instead of waiting on a hostname lookup that will fail.
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # no packet is sent; picks the route
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        ips.add(socket.gethostbyname(socket.gethostname()))
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file", nargs="?", help="captures/*.log to preselect")
    ap.add_argument("--vs", dest="vs", default=None,
                    help="comparison log (dashed overlay)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0",
                    help="bind address; 127.0.0.1 keeps it local-only "
                         "(works with no network at all)")
    args = ap.parse_args()
    q = ""
    if args.file:
        q += f"?file={Path(args.file).name}"
        if args.vs:
            q += f"&vs={Path(args.vs).name}"
    elif args.vs:
        q += f"?vs={Path(args.vs).name}"
    print("CSI viewer (read-only — no recording, no serial, nothing written)")
    # Loopback is addressable with no WiFi/LAN/route at all: always print it.
    print("Open on this machine:")
    print(f"  http://127.0.0.1:{args.port}/{q}")
    ips = lan_ips() if args.host != "127.0.0.1" else []
    if ips:
        print("Open on this LAN:")
        for ip in ips:
            print(f"  http://{ip}:{args.port}/{q}")
    else:
        print("(no LAN address — local-only; that is fine)")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
