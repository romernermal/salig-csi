#!/usr/bin/env python3
"""csi_core — non-UI logic for the CSI recorder (headless-testable).

Reader talks serial directly at 921600 baud; saved files match idf.py
monitor format so analyze_csi.py reads them unchanged.
"""
import csv
import json
import queue
import threading
import time
from collections import deque
from datetime import datetime
from io import StringIO
from pathlib import Path

import serial
from serial.tools import list_ports

HERE = Path(__file__).resolve().parent
CAPTURE_DIR = HERE / "captures"
BASELINE_PTR = CAPTURE_DIR / ".baseline"
SETTINGS_PATH = CAPTURE_DIR / "settings.json"
LEGACY_BASELINE = HERE / "baseline.log"
BAUD = 921600
DEFAULT_THRESHOLD = 3.0
RATE_PRESETS = (1, 2, 4, 10)
RATE_HZ = 100.0
DATA_FORMAT = "csv-int8-text"
PARSER_VERSION = "2.1"

# Canonical esp-csi DATA_COLUMNS_NAMES indices (25-col legacy / 28-col with gain).
CSI_COLS_25 = 25
CSI_COLS_28 = 28
CSI_VALID_COL_COUNTS = (CSI_COLS_25, CSI_COLS_28)
COL_ID = 1
COL_MAC = 2
COL_RSSI = 3
COL_BW = 7
COL_CHANNEL = 16
COL_TS_US = 18
COL_GAIN_COMP = 22
COL_GAIN_AGC = 23
COL_GAIN_FFT = 24


def load_settings():
    cfg = {"threshold": DEFAULT_THRESHOLD, "rate": 4,
           "label": "walk", "timer": 15, "subject": "", "room": ""}
    if SETTINGS_PATH.is_file():
        try:
            cfg.update(json.loads(SETTINGS_PATH.read_text()))
        except (ValueError, OSError):
            pass
    return cfg


def save_settings(cfg):
    # Last-writer-wins: never run the Tk and Flask apps simultaneously,
    # they share this file and would clobber each other's keys.
    try:
        CAPTURE_DIR.mkdir(exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(cfg, indent=1))
    except OSError:
        pass

# USB-serial chips commonly on ESP32 boards (heuristic — CH340/CP2102 also
# ship on non-ESP32 gadgets, so treat as "likely", not proof).
ESP32_VIDS = {0x1A86, 0x10C4, 0x0403, 0x303A}


def classify_ports():
    """[(device, is_esp32, label)]. Skips built-in motherboard UARTs."""
    out = []
    for p in list_ports.comports():
        if p.device.startswith("/dev/ttyS"):
            continue
        esp = (p.vid in ESP32_VIDS or
               any(k in (p.description or "") + (p.manufacturer or "")
                   for k in ("CP210", "CH340", "CH341", "CP2102", "Espressif",
                             "USB Serial", "USB-SERIAL")))
        out.append((p.device, esp, f"{p.device}  [{'ESP32?' if esp else 'other'}]"))
    return out


LTF_HALF = 64  # complex bins: L-LTF, then a scaled duplicate (HT-LTF)


def normalize_ltf_scale(csi):
    """Undo the ESP32 per-packet HT-LTF scale flip.

    The CSI buffer is L-LTF in bins 0:64 and a scaled duplicate (HT-LTF)
    in 64:128. On the LATEST firmware the PHY halves that duplicate for
    one packet now and then (13% of frames), which reads as a 2x
    amplitude hairline while compensate_gain/agc_gain/fft_gain stay put.
    Rescale only frames whose ratio to the file median is off by >25%,
    so normal packet-to-packet variation is kept. HT40's third segment
    is a different capture, not a duplicate, and is left alone.
    """
    import numpy as np
    csi = np.asarray(csi)
    if csi.ndim != 2 or len(csi) == 0 or csi.shape[1] < 2 * LTF_HALF:
        return csi
    h1 = np.abs(csi[:, :LTF_HALF])
    h2 = np.abs(csi[:, LTF_HALF:2 * LTF_HALF])
    ok = (h1 > 2) & (h2 > 2)  # null/guard bins have no usable ratio
    rows = ok.any(axis=1)
    if not rows.any():
        return csi
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(ok, h2 / np.maximum(h1, 1e-9), np.nan)
    ratio = np.full(len(csi), np.nan)
    ratio[rows] = np.nanmedian(r[rows], axis=1)
    ref = float(np.nanmedian(ratio))
    if not np.isfinite(ref) or ref <= 0:
        return csi
    bad = rows & (np.abs(ratio / ref - 1) > 0.25)
    if not bad.any():
        return csi
    out = csi.copy()
    out[bad, LTF_HALF:2 * LTF_HALF] *= (ref / ratio[bad])[:, None]
    return out


def parse_csi_record(line, *, compensate=True):
    """Parse one CSI_DATA line -> (complex frame, metadata dict).

    Uses rfind("CSI_DATA") so fused torn lines (packet 1 missing its tail +
    newline before packet 2) recover the intact second frame cleanly, and
    enforces len(row) in (25, 28) plus payload length == int(row[-3]).
    """
    s = line.strip()
    idx = s.rfind("CSI_DATA")
    if idx == -1:
        raise ValueError("missing CSI_DATA")
    row = next(csv.reader(StringIO(s[idx:])))
    ncols = len(row)
    if ncols not in CSI_VALID_COL_COUNTS:
        raise ValueError(f"unexpected CSI column count {ncols}")
    raw = json.loads(row[-1])
    plen = int(row[-3])
    if plen != len(raw) or len(raw) % 2 != 0:
        raise ValueError("CSI length mismatch")
    if ncols == CSI_COLS_28:
        comp = float(row[COL_GAIN_COMP])
        agc = int(row[COL_GAIN_AGC])
        fft = int(row[COL_GAIN_FFT])
    else:
        comp, agc, fft = 1.0, None, None
    scale = comp if (compensate and comp > 0) else 1.0
    n = len(raw) // 2
    frame = [complex(raw[2 * i + 1], raw[2 * i]) / scale for i in range(n)]
    meta = {
        "id": int(row[COL_ID]),
        "mac": row[COL_MAC],
        "rssi": int(row[COL_RSSI]),
        "bw": int(row[COL_BW]),
        "channel": int(row[COL_CHANNEL]),
        "ts_us": int(row[COL_TS_US]),
        "len": plen,
        "fwi": int(row[-2]),
        "ncols": ncols,
        "compensate_gain": comp,
        "agc_gain": agc,
        "fft_gain": fft,
    }
    return frame, meta


def parse_log_records(path, *, compensate=True):
    """Single-pass log parser -> (frames_list, metas_list, skipped, marks).

    Returns raw (non-LTF-normalized) frame lists plus per-frame header
    metadata dicts so all downstream tools share one CSV/JSON/torn-line path.
    """
    frames, metas, marks = [], [], []
    skipped = 0
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("MARK,"):
                try:
                    _, kind, label, packets, _ = s.split(",", 4)
                    marks.append((kind, label, int(packets)))
                except ValueError:
                    skipped += 1
                continue
            if "CSI_DATA" not in s:
                continue
            try:
                frame, meta = parse_csi_record(s, compensate=compensate)
            except Exception:
                skipped += 1
                continue
            frames.append(frame)
            metas.append(meta)
    return frames, metas, skipped, marks


def parse_log(path):
    """Parse CSI_DATA lines -> (complex matrix, skipped, marks).

    Marks are MARK,START|END,label,packets,wallclock lines (see mark_line).
    Format follows esp-csi's csi_data_read_parse.py: CSV row per the
    DATA_COLUMNS_NAMES layout, last column is a JSON int array, length
    given by the `len` column (third from last). Complex value i is
    complex(raw[2*i+1], raw[2*i]). HT-LTF scale flips are normalised
    (see normalize_ltf_scale) so every consumer gets clean amplitudes.
    """
    import numpy as np
    frames, _metas, skipped, marks = parse_log_records(path, compensate=True)
    return normalize_ltf_scale(np.array(frames)), skipped, marks


def parse_csi_line(line):
    """One live CSI_DATA line -> (rssi, complex frame), gain removed.

    Mirrors parse_log's compensation step so live and offline amplitudes
    match. HT-LTF flips need a window; Reader.snapshot() normalizes them.
    """
    frame, meta = parse_csi_record(line, compensate=True)
    return meta["rssi"], frame


def _clean_mark_val(val):
    if val is None:
        return ""
    return str(val).replace("\r", " ").replace("\n", " ").replace(",", " ").strip()


def mark_line(kind, label, packets, mono=None, subject=None, room=None):
    """kind: START|END. No CSI_DATA substring, so parsers skip it safely.

    mono: server time.monotonic() at command arrival (or nearest sample).
    subject/room: optional trailing metadata fields (`subject=`, `room=`).
    Old parsers split(",", 4) and ignore the tail, staying compatible.
    """
    wall = datetime.now().isoformat(timespec='seconds')
    extras = []
    if mono is not None:
        extras.append(f"mono={mono:.6f}")
    subj = _clean_mark_val(subject)
    if subj:
        extras.append(f"subject={subj}")
    rm = _clean_mark_val(room)
    if rm:
        extras.append(f"room={rm}")
    suffix = ("," + ",".join(extras)) if extras else ""
    return f"MARK,{kind},{_clean_mark_val(label) or 'event'},{packets},{wall}{suffix}\n"


def mark_field(wallfield, key):
    """Extract `<key>=value` suffix from a MARK line's tail field, or None."""
    token = f",{key}="
    try:
        tail = str(wallfield).rsplit(token, 1)[1]
        val = tail.split(",", 1)[0].strip()
        return val or None
    except IndexError:
        return None


def mark_mono(wallfield):
    """Extract mono= suffix from a MARK line's tail field (None if absent)."""
    val = mark_field(wallfield, "mono")
    if val is None:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def mark_spans(marks):
    """Pair START/END marks -> [(label, start_pkt, end_pkt|None)]."""
    spans, open_ = [], {}
    for kind, label, packets in marks:
        if kind == "START":
            open_[label] = packets
        elif kind == "END" and label in open_:
            spans.append((label, open_.pop(label), packets))
    spans.extend((label, start, None) for label, start in open_.items())
    return spans


_base_cache = {"key": None, "mean": None}


def propose_threshold(var):
    """Robust threshold proposal: median + 3*MAD (MAD scaled to σ).
    Median-based so occasional ambient bursts don't inflate it like mean+σ."""
    import numpy as np
    var = np.asarray(var, dtype=float)
    med = float(np.median(var))
    mad = float(np.median(np.abs(var - med)))
    return med + 3 * 1.4826 * mad


def baseline_mean():
    """Mean variance of the ★ baseline. Cached; recomputed only when the
    baseline file changes (live redraws were re-parsing it every cycle).
    Returns None when there is no usable baseline (missing file, zero
    frames, or non-finite result) — callers must not plot/serialize NaN
    (NaN is invalid strict JSON and kills browser JSON.parse)."""
    base = get_baseline()
    if base is None:
        return None
    try:
        key = (str(base), base.stat().st_mtime)
    except OSError:
        return None
    if _base_cache["key"] != key:
        frames = parse_log(base)[0]
        mean = None
        if len(frames):
            v = float(variance_of(frames).mean())
            mean = v if v == v and abs(v) != float("inf") else None
        _base_cache.update(key=key, mean=mean)
    return _base_cache["mean"]


def remove_hairlines(csi, ratio=2.0):
    """Replace isolated single-packet amplitude spikes with the neighbour median.

    A hairline is one packet >ratio x (or <1/ratio x) the median of its two
    immediate neighbours; normal packets are untouched. Only |csi| is
    changed, phase is preserved, so phase features are unaffected. Edge
    packets have no two-sided neighbour and are left alone.
    """
    import numpy as np
    csi = np.asarray(csi)
    if len(csi) < 3:
        return csi
    amp = np.abs(csi)
    nb = np.median(np.stack([np.roll(amp, 1, axis=0),
                             np.roll(amp, -1, axis=0)]), axis=0)
    spike = (nb > 0) & ((amp > ratio * nb) | (amp < nb / ratio))
    if not spike.any():
        return csi
    fixed = np.where(spike, nb, amp)
    fixed[0] = amp[0]
    fixed[-1] = amp[-1]
    return fixed * np.exp(1j * np.angle(csi))


def feature_series(csi, W=20):
    """Sliding-window features per window: mean/var stats over subcarriers.

    Returns dict of 1-D arrays (one value per window position):
      mean: mean across subcarriers of phase variance (existing metric)
      max:  max across subcarriers of phase variance (explosive local events
            spike max while the mean barely moves)
      amp:  mean across subcarriers of amplitude range (max-min) in window
    Same sanitization as before: drop null subcarriers, unwrap, detrend.
    Amplitude hairlines are removed first (phase untouched), so a single
    bad packet cannot inflate the amp feature.
    """
    import numpy as np
    csi = remove_hairlines(csi)
    amp = np.abs(csi)
    keep = amp.mean(axis=0) >= 2  # null/guard subcarriers: undefined phase
    if not keep.any():  # all-null burst: nothing to reduce over
        empty = np.array([])
        return {"mean": empty, "max": empty, "amp": empty}
    csi = csi[:, keep]
    amp = amp[:, keep]
    phase = np.unwrap(np.angle(csi), axis=0)  # avoid +/-pi jumps inflating variance
    x = np.arange(phase.shape[1])
    A = np.vstack([x, np.ones_like(x)]).T
    # per-packet linear detrend: removes sampling time/phase offset
    phase = phase - (A @ np.linalg.lstsq(A, phase.T, rcond=None)[0]).T
    n_win = len(phase) - W + 1
    if n_win <= 0:
        empty = np.array([])
        return {"mean": empty, "max": empty, "amp": empty}
    # Sliding-window variance == E[x^2] - E[x]^2 (ddof=0, same as
    # np.var). Cumsum keeps this in C: the old per-window loop made ~400
    # tiny numpy calls per tick, which starved the serial thread's GIL.
    zero = np.zeros((1, phase.shape[1]))
    c1 = np.concatenate([zero, np.cumsum(phase, axis=0)])
    c2 = np.concatenate([zero, np.cumsum(phase * phase, axis=0)])
    var = (c2[W:] - c2[:-W]) / W - ((c1[W:] - c1[:-W]) / W) ** 2
    np.maximum(var, 0.0, out=var)  # cancellation can undershoot by 1e-18
    win = np.lib.stride_tricks.sliding_window_view(amp, W, axis=0)
    return {"mean": var.mean(axis=1), "max": var.max(axis=1),
            "amp": (win.max(axis=2) - win.min(axis=2)).mean(axis=1)}


def trailing_zscore(v, span=350, floor=1e-3, limit=100.0):
    """Causal z-score of a feature series against its own trailing baseline.

    z[t] = (v[t] - mean(v[t-span:t+1])) / std(v[t-span:t+1]), so each value
    reads as "how many local standard deviations". Absolute amplitude and
    phase levels differ per room and per session; this removes that offset
    without any cross-room calibration. span=350 is 5 s at ~70 Hz.
    O(N) via cumsum. Values with a near-flat baseline (std <= floor) get 0.
    """
    import numpy as np
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    cs = np.concatenate(([0.0], np.cumsum(v)))
    cs2 = np.concatenate(([0.0], np.cumsum(v * v)))
    idx = np.arange(v.size)
    lo = np.maximum(0, idx + 1 - span)
    cnt = idx + 1 - lo
    mean = (cs[idx + 1] - cs[lo]) / cnt
    var = np.maximum((cs2[idx + 1] - cs2[lo]) / cnt - mean * mean, 0.0)
    sd = np.sqrt(var)
    z = np.zeros(v.size)
    good = sd > floor
    z[good] = (v[good] - mean[good]) / sd[good]
    return np.clip(z, -limit, limit)


def variance_of(csi):
    """Complex (packets x subcarriers) -> sliding-window mean phase variance.

    Shared by analyze_csi.py and the live feed, so offline and live numbers
    always match.
    """
    return feature_series(csi)["mean"]


def per_packet_series(csi):
    """Per-packet mean |Δamp|, companion to feature_series (same mask rule).

    Returns {"delta": 1-D array, one value per packet, delta[0]=0}.
    Raw amplitude units, unsmoothed — the noise floor is the point.
    Offline analyze_csi renders this; both live feeds poll it alongside
    feature_series on the same snapshot. Mask is evaluated over the input
    block here (whole file offline, 150-tail live), so edge subcarriers
    can differ by a hair — same math, documented. Own mask line on
    purpose: passing mask+data as a pair through three call sites buys
    coupling for zero savings.
    """
    import numpy as np
    csi = np.asarray(csi)
    if len(csi) == 0:
        return {"delta": np.array([])}
    amp = np.abs(csi)
    keep = amp.mean(axis=0) >= 2
    if keep.sum() == 0:
        return {"delta": np.zeros(len(csi))}
    d = np.abs(np.diff(amp[:, keep], axis=0)).mean(axis=1)
    return {"delta": np.concatenate([[0.0], d])}


class Reader(threading.Thread):
    """Serial reader. Streams lines to file while recording; stats always.

    Continuous-stream model: every CSI_DATA line is stamped with
    time.monotonic() at receipt, and frames+stamps are always buffered
    (live flag kept for compat). Recording windows are defined in that
    monotonic domain: ("start",path,t0_or_None,secs,seq) opens the file and
    the reader auto-closes at the first sample ts >= t0+secs, so command
    latency shifts WHICH samples land in the file but never the span.

    Precision ceiling: stamps are taken per line after read() returns a
    chunk, so under GIL pressure a burst arriving over ~100ms can compress
    into ~1ms of stamps. Invisible at multi-second-window scale; a separate
    read+stamp thread would be needed for sub-100ms truth.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.cmds = queue.Queue()
        self.stats = queue.Queue()  # (packets, rssi, open, error, buf_bytes)
        self.error = None
        self.ser = None
        self.port = None  # device currently open, if any
        self.fh = None
        self.packets = 0  # global monotonic counter (never reset on start)
        self.file_n = 0   # CSI lines written to the current file (MARK ordinal)
        self.mark_label = None  # label of open MARK, closed at window end
        self.rssi = None
        self._buf = ""
        self.live = False  # compat flag; buffering is now unconditional
        self.frames = deque(maxlen=1200)
        self.stamps = deque(maxlen=1200)  # server mono per frame, aligned
        self.last_mono = None
        self._flock = threading.Lock()
        # active window (sample-time domain)
        self.win_t0 = None
        self.win_t1 = None
        self.win_secs = None
        self.win_path = None
        self.win_n = 0
        self.win_done = None  # consumed by poller: (path,n,t0,t1,interrupted)
        self.applied_seq = 0  # last command seq fully applied (burst order)
        threading.Thread(target=self._loop, daemon=True).start()

    def snapshot(self, tail=0):
        """Thread-safe normalized copy of buffered frames (np.array over a
        live deque can raise 'deque mutated during iteration').

        tail: keep only the newest N frames (0 = all). The live view only
        needs ~300, and normalising 1200 frames every tick was 7 ms of the
        shared GIL for nothing.
        """
        with self._flock:
            frames = list(self.frames)
        if tail:
            frames = frames[-tail:]
        return normalize_ltf_scale(frames)

    def snapshot_with_ts(self):
        """Thread-safe normalized (frames, mono_stamps) pair for window slicing."""
        with self._flock:
            frames, stamps = list(self.frames), list(self.stamps)
        return normalize_ltf_scale(frames), stamps

    def consume_win_done(self):
        with self._flock:
            done, self.win_done = self.win_done, None
        return done

    def reset_frames(self):
        """Drop the live frame buffer (replay loop restart).

        Display/RF only: the packet counter and any recording window keep
        their coordinates, so a capture in progress is unaffected.
        """
        with self._flock:
            self.frames.clear()
            self.stamps.clear()

    def _loop(self):
        while True:  # never exit: a dead thread freezes clients at "connected"
            try:
                self._run()
            except Exception as e:  # report + close instead of dying silent
                self.error = f"reader loop: {e!r}"
                self._close_all()
                time.sleep(0.5)

    def _run(self):
        last_report = 0
        while True:
            try:
                while True:
                    self._handle(self.cmds.get_nowait())
            except queue.Empty:
                pass
            except Exception as e:  # bad port etc: report, stay alive
                self.error = str(e)
                self._close_all()
            if self.ser and self.ser.is_open:
                try:
                    # Bounded drain (blocks at most ~20ms when idle): read(n)
                    # with a short timeout. readlines() never returns on a
                    # live board (data never stops) and would starve the
                    # command queue, so never use it here.
                    chunk = self.ser.read(self.ser.in_waiting or 1)
                    self._buf += chunk.decode("utf-8", "replace")
                    *lines, self._buf = self._buf.split("\n")
                    for line in lines:
                        line = line.rstrip("\r")
                        if self.fh:
                            self.fh.write(line + "\n")
                        if "CSI_DATA" in line:
                            # stamp BEFORE the heavy parse: relative spacing
                            # is what window durations are measured in.
                            ts = time.monotonic()
                            self.packets += 1
                            self.last_mono = ts
                            try:
                                self.rssi, frame = parse_csi_line(line)
                                with self._flock:
                                    self.frames.append(frame)
                                    self.stamps.append(ts)
                                if self.fh:
                                    self.file_n += 1
                                    if self.win_path is not None:
                                        self.win_n += 1
                                    if self.win_t0 is None and self.win_path is not None:
                                        # cold start: window opens on the
                                        # first sample after the command.
                                        self.win_t0 = ts
                                        if self.win_secs:
                                            self.win_t1 = ts + self.win_secs
                                        else:
                                            self.win_t1 = None
                                    if (self.win_t1 is not None
                                            and ts >= self.win_t1):
                                        self._finish_window(interrupted=False)
                            except Exception:
                                pass  # malformed line: serial garbage happens
                except (OSError, serial.SerialException) as e:
                    self.error = str(e)  # unplugged mid-record: report, stay alive
                    self._close_all()
            now = time.time()
            if now - last_report > 0.25:
                last_report = now
                err, self.error = self.error, None
                try:
                    buf = self.ser.in_waiting if self.ser else 0
                except (OSError, serial.SerialException):
                    buf = -1
                self.stats.put((self.packets, self.rssi,
                                bool(self.ser and self.ser.is_open), err, buf))
            time.sleep(0.01)

    def _finish_window(self, interrupted):
        """Close the file at a sample-time boundary; poller finalizes."""
        path, n, t0, t1 = self.win_path, self.win_n, self.win_t0, self.win_t1
        if self.fh:
            if self.mark_label is not None:  # never leave a dangling span
                try:
                    self.fh.write(mark_line("END", self.mark_label, self.file_n))
                except Exception:
                    pass  # close the file regardless
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None
        self.mark_label = None
        if path is not None:
            with self._flock:
                self.win_done = (str(path), n, t0, t1 if not interrupted else None,
                                 interrupted)
        self.win_t0 = self.win_t1 = self.win_secs = self.win_path = None
        self.win_n = 0
        self.file_n = 0

    def _handle(self, cmd):
        op = cmd[0]
        if op == "open":
            seq = cmd[2] if len(cmd) > 2 else 0
            if self.port == cmd[1] and self.ser is not None and self.ser.is_open:
                # idempotent: already ours — no reset, no reopen glitch.
                self.applied_seq = max(self.applied_seq, seq)
                return
            self._close_all()
            self.ser = serial.Serial(cmd[1], BAUD, timeout=0.02)
            self.port = cmd[1]
            self.rssi = None
            self.applied_seq = max(self.applied_seq, seq)
        elif op == "close":
            seq = cmd[1] if len(cmd) > 1 else 0
            if self.win_path is not None:
                self._finish_window(interrupted=True)
            else:
                self._close_all()
            self.applied_seq = max(self.applied_seq, seq)
        elif op == "start":
            # ("start", path) legacy  |  ("start", path, t0_or_None, secs, seq)
            path = cmd[1]
            t0 = cmd[2] if len(cmd) > 2 else time.monotonic()
            secs = cmd[3] if len(cmd) > 3 else 0
            seq = cmd[4] if len(cmd) > 4 else 0
            CAPTURE_DIR.mkdir(exist_ok=True)
            if self.fh:
                try:
                    self.fh.close()
                except Exception:
                    pass
            self.fh = open(path, "w")
            self.file_n = 0
            self.mark_label = None
            self.win_path = str(path)
            self.win_n = 0
            if t0 is None:
                self.win_t0, self.win_secs = None, (secs or None)
                self.win_t1 = None
            else:
                self.win_t0 = float(t0)
                self.win_secs = secs or None
                self.win_t1 = (float(t0) + secs) if secs else None
            self.applied_seq = max(self.applied_seq, seq)
        elif op == "stop":
            seq = cmd[2] if len(cmd) > 2 else (cmd[1] if len(cmd) > 1 else 0)
            if self.fh or self.win_path is not None:
                t1 = time.monotonic()
                if self.win_t0 is not None:
                    self.win_t1 = t1  # manual stop truncates the window now
                self._finish_window(interrupted=False)
            self.applied_seq = max(self.applied_seq, seq)
        elif op == "mark":
            # ("mark", kind, label) | ("mark", kind, label, mono, seq[, subject, room])
            kind, label = cmd[1], cmd[2]
            mono = cmd[3] if len(cmd) > 3 else None
            seq = cmd[4] if len(cmd) > 4 else 0
            subject = cmd[5] if len(cmd) > 5 else None
            room = cmd[6] if len(cmd) > 6 else None
            if self.fh:
                # file ordinal (not the global counter) so MARK overlay math
                # in analyze_csi stays exact across recordings.
                self.fh.write(mark_line(kind, label, self.file_n,
                                        mono if isinstance(mono, float)
                                        else time.monotonic(),
                                        subject=subject, room=room))
                self.fh.flush()
                self.mark_label = label if kind == "START" else None
            self.applied_seq = max(self.applied_seq, seq)

    def _close_all(self):
        self.port = None
        if self.win_path is not None:
            # error / port-change mid-record: keep a partial done record
            # instead of silently dropping the file.
            path, n, t0 = self.win_path, self.win_n, self.win_t0
            with self._flock:
                self.win_done = (str(path), n, t0, None, True)
            self.win_t0 = self.win_t1 = self.win_secs = self.win_path = None
            self.win_n = 0
        if self.fh:
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None
        self.file_n = 0
        self.mark_label = None
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None


def list_capture_files():
    if not CAPTURE_DIR.is_dir():
        return []
    return sorted((p for p in CAPTURE_DIR.glob("*.log") if p.is_file()),
                  key=lambda p: p.stat().st_mtime)


def count_packets(path):
    n = 0
    try:
        with open(path) as f:
            for line in f:
                if "CSI_DATA" in line:
                    n += 1
    except OSError:
        pass
    return n


_count_cache = {}  # {str(path): ((size, mtime), n)}


def cached_count(path):
    """count_packets cached by (size, mtime).

    Completed logs are immutable, so they hit forever; a growing file
    changes size on every append and always misses (one rescan per
    refresh while recording — cheap). Missing files return 0 and drop
    their entry. Same stat call serves the caller needing mtime.
    """
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        _count_cache.pop(str(p), None)
        return 0
    k = str(p)
    ent = _count_cache.get(k)
    if ent is not None and ent[0] == (st.st_size, st.st_mtime):
        return ent[1]
    n = count_packets(p)
    _count_cache[k] = ((st.st_size, st.st_mtime), n)
    return n


def check_port(port):
    """Pre-open self-test. Raises RuntimeError with a human reason."""
    try:
        probe = serial.Serial(port, BAUD, timeout=0.5)
        probe.close()
    except Exception as e:
        raise RuntimeError(f"cannot open {port}: {e}")


def delete_capture(path):
    """Delete log + sidecar; clear baseline pointer if it pointed here."""
    path = Path(path)
    path.with_suffix(".json").unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    _count_cache.pop(str(path), None)
    if BASELINE_PTR.is_file() and BASELINE_PTR.read_text().strip() == path.name:
        BASELINE_PTR.unlink()


def rename_capture(path, new_stem):
    """Rename log + sidecar; fix baseline pointer. Returns new log path."""
    path = Path(path)
    new = path.with_name(new_stem + path.suffix)
    path.rename(new)
    _count_cache.pop(str(path), None)  # new name misses once, then caches
    side = path.with_suffix(".json")
    if side.is_file():
        side.rename(new.with_suffix(".json"))
    if BASELINE_PTR.is_file() and BASELINE_PTR.read_text().strip() == path.name:
        BASELINE_PTR.write_text(new.name + "\n")
    return new


def set_baseline(path):
    """Point the baseline reference at a recording."""
    CAPTURE_DIR.mkdir(exist_ok=True)
    BASELINE_PTR.write_text(Path(path).name + "\n")


def get_baseline():
    """Baseline reference: pointer file, else legacy baseline.log, else None."""
    if BASELINE_PTR.is_file():
        cand = CAPTURE_DIR / BASELINE_PTR.read_text().strip()
        if cand.is_file():
            return cand
    if LEGACY_BASELINE.is_file():
        return LEGACY_BASELINE
    return None


def save_note(log_path, text):
    """Sidecar note for a recording (dataset conditions matter)."""
    log_path = Path(log_path)
    log_path.with_suffix(".json").write_text(json.dumps(
        {"file": log_path.name, "note": text,
         "saved": datetime.now().isoformat(timespec="seconds")}, indent=1))


def load_note(log_path):
    sidecar = Path(log_path).with_suffix(".json")
    if sidecar.is_file():
        try:
            return json.loads(sidecar.read_text()).get("note", "")
        except (ValueError, OSError):
            pass
    return ""


class Session:
    """Recording session state machine (no UI).

    Window semantics: start() stamps arrival_mono immediately and defines
    [t0_mono, t0_mono+secs) in sample time. The Reader enforces the close
    at the first sample ts >= t1, so HTTP/queue latency shifts WHICH
    samples are saved, never the span. Raises RuntimeError if a closed
    port fails its pre-record self-test; reuses an already-open port
    without reopening (no reset, no extra ~0.4 s).
    """

    def __init__(self, reader):
        self.reader = reader
        self.path = None
        self.t0 = None          # legacy wall start (Tk display compat)
        self.deadline = None    # legacy wall deadline (Tk display compat)
        self.t0_mono = None
        self.t1_mono = None
        self.secs = 0
        self.seq = 0

    @property
    def recording(self):
        return self.path is not None

    def start(self, port, label, secs, arrival_mono=None, seq=0):
        arrival = arrival_mono if isinstance(arrival_mono, float) \
            else time.monotonic()
        already_open = (self.reader.port == port
                        and self.reader.ser is not None
                        and self.reader.ser.is_open)
        streaming = (self.reader.last_mono is not None
                     and arrival - self.reader.last_mono < 2.0)
        if not already_open:
            check_port(port)
            self.reader.cmds.put(("open", port, seq))
        # Continuous stream: window opens on arrival. Cold start (port was
        # just opened / stale) opens on the first sample instead, so the
        # span still measures secs of actual samples.
        t0 = arrival if (already_open and streaming) else None
        self.path = CAPTURE_DIR / f"{label}_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.reader.cmds.put(("start", str(self.path), t0, secs, seq))
        self.t0 = time.time()
        self.deadline = self.t0 + secs if secs > 0 else None
        self.t0_mono = arrival
        self.t1_mono = (arrival + secs) if secs > 0 else None
        self.secs = secs
        self.seq = seq
        return self.path

    def eff_window(self):
        """Preferred (t0_mono, t1_mono): live Reader window, else estimate."""
        r = self.reader
        if r.win_path is not None and (r.win_t0 is not None or r.win_t1 is not None):
            return r.win_t0, r.win_t1
        if self.recording:
            return self.t0_mono, self.t1_mono
        return None, None

    def time_left(self, now=None):
        """Seconds remaining (timer mode) or elapsed (manual). None if idle.

        No-arg (phone path) measures in monotonic sample time. A wall
        timestamp (Tk poll passes time.time()) is answered in the wall
        domain for backward compat.
        """
        if not self.recording:
            return None
        if now is None:
            _, t1 = self.eff_window()
            if t1 is None:
                t0, _ = self.eff_window()
                base = t0 if t0 is not None else self.t0_mono
                return time.monotonic() - base if base else 0.0
            return t1 - time.monotonic()
        if now > 1e9:  # wall domain (Tk): ponytail: magnitude hack, Tk passes time.time()
            if self.deadline:
                return self.deadline - now
            return now - self.t0
        _, t1 = self.eff_window()
        if t1 is None:
            return now - (self.t0_mono or now)
        return t1 - now

    def _clear(self):
        self.path = None
        self.t0 = self.deadline = None
        self.t0_mono = self.t1_mono = None
        self.secs = 0

    def stop(self, arrival_mono=None, seq=0):
        """Queue a sample-time stop; O(1) — no file rescan on the hot path."""
        if not self.recording:
            return None, 0
        self.reader.cmds.put(("stop", arrival_mono
                              if isinstance(arrival_mono, float)
                              else time.monotonic(), seq))
        path, self.seq = self.path, seq
        n = int(getattr(self.reader, "win_n", 0)
                or getattr(self.reader, "file_n", 0))
        self._clear()
        return path, n
