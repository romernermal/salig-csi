#!/usr/bin/env python3
"""csi_dashboard — one web dashboard for the CSI recorder (laptop + phone).

Serves a responsive dark page that works as a wide control panel on the
laptop and as a stacked, touch-friendly view on a phone over LAN. Tabs:
Record (session, mark, calibrate), Live (trace + waterfall),
Fall Alert (random-forest fall verdict, screen-filling), Library (captures,
preview, rename/delete/baseline), Dev (simulate a fall, phone URLs,
dispatch location).

Isolation guarantee: imports ONLY csi_core (shared headless logic).
csi_recorder.py (Tk app) is never imported or modified. Both write the
same captures/*.log + MARK + .json format, so analyze_csi.py and
train_fall.py work unchanged.

Run on the laptop (RX stays plugged into the LAPTOP, not the phone):
    python csi_dashboard.py [--port 8000]
    python csi_dashboard.py --log dataset/cluttered/fall/<clip>.log  # replay
Then on the phone (same WiFi): http://<laptop-IP>:8000/
The laptop IP is printed on startup. Windows Firewall will prompt once:
Allow on Private networks.

Phone apps served by this same process (mobile_app.html):
    /m?mode=victim    siren + full-screen CALL to the emergency contact
    /m?mode=contact   live confidence + dispatch log, updated on the ack
    /m                role picker (also the home-screen install target)
The phone talks to whatever host:port served it, so nothing is configured
on the phone. Alerts ride /api/mobile/stream (SSE, 5 Hz), a separate
producer from the chart stream, so phones alert even with no browser open.

Transport: the page holds ONE Server-Sent Events stream (/api/stream) that
pushes the live trace, status and waterfall rows as they are produced.
Nothing in the recording path belongs to it: one producer thread computes and
pre-encodes each chunk, and stream threads only forward the newest one, so a
slow or closed browser can never delay a capture.

Pipeline notes (must stay in sync with csi_core/analyze_csi):
complex(raw[2i+1], raw[2i]), drop null subcarriers, unwrap, per-packet
detrend, sliding windows W=20 (+fast W=8). All DSP stays in csi_core.
"""
import json
import math
import random
import socket
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

import csi_core
from csi_core import (Reader, Session, baseline_mean, cached_count, check_port,
                      classify_ports, delete_capture,
                      feature_series, get_baseline, list_capture_files,
                      load_note, load_settings, mark_spans, per_packet_series,
                      propose_threshold,
                      rename_capture, save_note, save_settings, set_baseline,
                      variance_of)

try:
    import statistical_fall_detection as statfall
except ImportError:
    statfall = None

HERE = Path(__file__).resolve().parent
UI_FILE = HERE / "csi_dashboard_ui.html"
MOBILE_FILE = HERE / "mobile_app.html"
PRESENT_FILE = HERE / "WiFi_CSI_Fall_Detection_Presentation.html"
PRESENT_REMOTE = HERE / "present_remote.html"
RF_MODEL = HERE / "models" / "demo_model.joblib"
CAL_SECS = 15
LIVE_BUF = 150  # frames kept for the live trace (matches Tk ~150)
LIVE_TAIL = 300  # frames normalised per tick (>= LIVE_BUF, covers ~3 s)
LIVE_HZ = 10.0  # display pipeline rate: DSP + publish (recording ignores it)
STAT_EVERY = 4  # run the ~27 ms stat-fall detector every N live ticks
RF_HZ = 5.0  # fall inference rate: a 2 s window every 0.2 s
RF_TAIL = 1000  # frames per score (~10 s at 100 Hz; >= WIN+POST_PEAK+NORM_SPAN)
RF_GATE = 2.5  # motion peak (sigma) below which a window never alarms
RF_HOLD = 4.0  # seconds the red screen stays up after the last hit
SIM_SECS = 3.0  # Dev tab fake fall: flat, ramp, plateau, decay
CAL_TOL = 0.05  # stopwatch mark -> ring-buffer stamp tolerance (seconds)
RF_CAL_SECS = 10.0  # few-shot fall calibration: 2 s quiet, 5 s fall, 3 s quiet
WF_DEPTH = 400  # waterfall rows kept (~4 s at 100 Hz)
MOBILE_HZ = 5.0  # phone broadcast rate (same verdict the laptop shows)
MOBILE_CAP = 6  # concurrent phone clients (each SSE client = one thread)
MOBILE_EVENTS = 40  # dispatch-log entries kept server-side across reloads
WF_DB_LO, WF_DB_HI = 6.0, 36.0  # amplitude dB mapped to the colour ramp
STREAM_CAP = 8  # concurrent SSE clients (dev server: one thread each)

app = Flask(__name__)


# The native APK page is local (http://localhost), so its calls to this
# server are cross-origin; the browser PWA is same-origin and unaffected.
@app.before_request
def _cors_preflight():
    if request.method == "OPTIONS":
        return "", 204


@app.after_request
def _cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp

reader = Reader()
session = Session(reader)
cfg = load_settings()
# A user/calibrated threshold wins; otherwise adopt the bundle's OOF point.
_has_fall_thr = "fall_thr" in cfg
# Normalize keys the Tk app persists that csi_core defaults lack.
cfg.setdefault("thr_fast", 12.0)
cfg.setdefault("use_mean", True)
cfg.setdefault("use_fast", True)
cfg.setdefault("automark", False)
cfg.setdefault("use_statfall", False)
cfg["use_statfall"] = False  # stat tool retired here: RF owns the verdict
cfg.setdefault("fall_thr", 0.5)
cfg.setdefault("location", "Room 1")  # shown in the contact app's dispatch log
cfg.setdefault("subject", "")
cfg.setdefault("room", "")
cfg.setdefault("preroll", "5")
cfg.setdefault("show", {"mean": True, "max": True, "fast": True,
                        "amp": True, "thr": True, "base": True,
                        "packet": False})
cfg["show"].setdefault("packet", False)  # legacy settings.json lacks it

lock = threading.Lock()
latest = {"packets": 0, "rssi": None, "open": False, "err": None,
          "buf": 0, "rate": 0.0}
# Rolling waterfall (display only): (absolute packet index, bytes of 0..255).
# One row per CSI packet, newest last. Written by the poller, read by SSE.
wf = {"rows": deque(maxlen=WF_DEPTH), "idx": None, "last": 0}
_streams = {"n": 0, "lk": threading.Lock()}  # live SSE client count
_cmd_seq = 0  # server command sequence; every POST gets one, Reader applies in order
# One published frame per producer tick. Clients only forward these strings,
# so a phone that is slow to read never costs a JSON encode or a lock.
pub = {"cond": threading.Condition(), "live": "", "live_tick": 0,
       "wf": "", "wf_tick": 0, "status": "", "status_tick": 0,
       "fall": "", "fall_tick": 0}


def next_seq():
    """Monotonic command id stamped at HTTP arrival (burst-safe ordering)."""
    global _cmd_seq
    with lock:
        _cmd_seq += 1
        return _cmd_seq
motion_state = {"over": 0, "under": 0, "motion": False,
                "fover": 0, "funder": 0, "fmotion": False}
mark_open = None          # absolute packet index of open mark, or None
mark_open_mono = None     # server mono at mark arrival (live MARKING timer)
mark_open_label = None    # label written at START; END must match it
live_spans = []           # [(start_pkt, end_pkt)] absolute coords
cached_live = None        # last computed series dict (poller fills)
pending = None            # delayed-start {at_mono, port, label, secs, note}
cal = None                # active calibration {t0, path}
cal_result = None         # finished proposal {prop, prop_fast, n, path}
rf_cal = {"running": False}  # fall_thr auto-calibration in progress
rec_note = ""             # note text captured at record start
paused = False
charts_on = True          # False while the browser sits on Fall Alert
_last_n = 0
_last_t = time.time()
_rate_hist = deque(maxlen=32)  # (wall time, packets): ~1 s window, stable rate
# statistical fall detector (shared module; gated cascade like Tk)
stat_prof = statfall.load_profile(HERE / "stat_calibration.json") \
    if statfall is not None else None
stat_latch = statfall.FallLatch() if statfall is not None else None
stat_state = {"state": "—", "alarm": False}
stat_cal_job = None  # background calibration {running, msg}


def load_rf_model():
    """demo_model.joblib + train_fall.py, or (None, error). Never exits.

    The dashboard must survive a missing/corrupt model: recording and the
    .log writer do not depend on any of this.
    """
    try:
        import joblib
        import train_fall as tf
        b = joblib.load(RF_MODEL)
        feats = b.get("features") or []
        if feats != tf.FEATURES:
            # train_fall.py grew candidate features (shape/histogram/moments)
            # after this model was trained. The first len(feats) names are
            # unchanged and computed by the same code, so scoring the prefix
            # is exact; anything else is a real mismatch and must not load.
            if not feats or feats != tf.FEATURES[:len(feats)]:
                raise ValueError("features differ from train_fall.py — retrain")
            b["n_features"] = len(feats)
            b["compat"] = (f"{len(feats)} of {len(tf.FEATURES)} features "
                           f"— retrain to use the new ones")
        if b.get("post_peak") != tf.POST_PEAK:
            raise ValueError("post_peak differs from train_fall.py — retrain")
        if b.get("win") != tf.WIN or b.get("step") != tf.STEP:
            raise ValueError("win/step differ from train_fall.py — retrain")
        if (b.get("format") != tf.DATA_FORMAT
                or b.get("parser_version") != tf.PARSER_VERSION
                or b.get("rate_hz") != tf.RATE_HZ):
            raise ValueError("model provenance/rate_hz/format differs — retrain")
        tf.set_rf_n_jobs(b["model"], 1)  # per-call joblib overhead dwarfs trees (even calibrated)
        b["pos_col"] = tf.resolve_pos_col(
            b["model"], positive=b.get("positive", "fall"), classes=b.get("classes"),
        )
        return b, tf, None
    except Exception as e:  # missing sklearn/joblib/model: UI says so
        return None, None, f"fall model: {e}"


rf_bundle, rf_tf, rf_error = load_rf_model()
if rf_bundle is not None and not _has_fall_thr:
    cfg["fall_thr"] = float(rf_bundle.get("live_thr", 0.5))
# prob: newest window, alarm_prob: probability that raised the current alert,
# until: monotonic deadline of the alert hold. Alarm is derived from `until`
# so it decays even if packets stop arriving.
rf_state = {"prob": 0.0, "alarm_prob": 0.0, "peak": 0.0, "ready": False,
            "until": 0.0, "sim_until": 0.0, "sim_t0": 0.0, "sim_peak": 0.0}
# Dev tab: silences every client (laptop + phones) without touching inference.
global_mute_alarms = False
REPLAY = None  # ReplaySerial when --log is used
REPLAY_PORT = "replay"  # pseudo serial device for the replay source


class ReplaySerial:
    """Minimal pyserial stand-in that plays a .log back at capture rate.

    The Reader is not modified: it reads the same CSI_DATA lines, runs
    parse_csi_line (gain removed) and snapshot (HT-LTF normalized), and
    feeds the charts, the waterfall and the RF thread exactly like a board.
    Only the transport differs, so --log exercises the real pipeline.
    """

    def __init__(self, path, hz=100.0, on_loop=None):
        self.path = Path(path)
        self.on_loop = on_loop  # e.g. Reader.reset_frames: each pass is fresh
        self.lines = []
        with open(self.path, "rb") as f:
            for raw in f:
                if b"CSI_DATA" in raw:
                    self.lines.append(raw.rstrip(b"\r\n") + b"\n")
        self.hz = max(1.0, float(hz))
        self.i = 0
        self.t0 = time.monotonic()
        self.is_open = True
        self._lock = threading.Lock()

    @property
    def in_waiting(self):
        """Reader treats nonzero as 'data ready' (value itself unused)."""
        with self._lock:
            return 1 if self.i < len(self.lines) else 0

    def read(self, n=1):
        """Return the batch of lines whose slots have arrived.

        Batched, not one line per call: the Reader sleeps 10 ms per loop,
        which would otherwise cap playback below the capture rate.
        """
        with self._lock:
            due = int((time.monotonic() - self.t0) * self.hz) + 1
            k = min(due - self.i, len(self.lines) - self.i)
            if k > 0:
                chunk = b"".join(self.lines[self.i:self.i + k])
                self.i += k
                return chunk
            if self.i >= len(self.lines):  # loop: the demo keeps running
                self.i = 0
                self.t0 = time.monotonic()
                # A fresh pass: drop the previous loop's tail, otherwise the
                # HT-LTF reference and the 2 s windows are contaminated and
                # the same fall scores differently on every pass.
                if self.on_loop is not None:
                    self.on_loop()
                return b""
            wait = self.t0 + self.i / self.hz - time.monotonic()
        time.sleep(min(max(wait, 0.0), 0.02))
        return b""

    def close(self):
        self.is_open = False


def _f(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v, default):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def current_label():
    """Mark label from settings; phone path records falls, so default fall."""
    return str(cfg.get("label") or "").strip() or "fall"


def persist():
    save_settings(cfg)


def do_stop(arrival_mono=None, seq=0):
    """Stop recording (or cancel pending start). Returns (name, n).

    O(1): the Reader owns the sample-time close, so this only queues the
    stop and finalizes bookkeeping — no file rescan on the hot path.
    """
    global pending, mark_open, mark_open_mono, mark_open_label, rec_note
    arr = arrival_mono if isinstance(arrival_mono, float) else time.monotonic()
    with lock:
        pend = pending
        pending = None
        mo = mark_open
        ml = mark_open_label
        mark_open = None
        mark_open_mono = None
        mark_open_label = None
        note = rec_note
        rec_note = ""
    if pend is not None and not session.recording:
        return None, 0  # was a cancelled countdown
    if not session.recording:
        return None, 0
    if mo is not None:
        reader.cmds.put(("mark", "END", ml or current_label(), arr, seq))
    path, n = session.stop(arr, seq)
    if note and path:
        try:
            save_note(path, note)
        except OSError:
            pass
    return (Path(path).name if path else None), n


def finalize_window(path, n, t0, t1, interrupted):
    """Poller-side finalize for a Reader sample-time close (auto or manual)."""
    global mark_open, mark_open_mono, mark_open_label, rec_note, live_spans
    with lock:
        mo = mark_open
        mark_open = None
        mark_open_mono = None
        mark_open_label = None
        note = rec_note
        rec_note = ""
        if mo is not None:
            live_spans.append((mo, reader.packets))
        session._clear()
    p = Path(path) if path else None
    if note and p is not None:
        try:
            save_note(p, note)
        except OSError:
            pass
    span = (t1 - t0) if (t0 is not None and t1 is not None) else None
    try:
        slog(f"window closed {p.name if p else '?'} n={n}"
             + (f" span={span:.2f}s" if span is not None else "")
             + (" (interrupted)" if interrupted else ""))
    except Exception:
        pass
    return (p.name if p else None), n


def automark_on_motion(motion):
    """Mirror of the Tk auto-mark: open on MOTION, close on QUIET."""
    global mark_open, mark_open_mono, mark_open_label
    if not cfg.get("automark") or not session.recording:
        return
    arr = time.monotonic()
    seq = next_seq()
    with lock:
        cool = motion_state.get("am_cool", 0)
        mo = mark_open
        if motion and mo is None and arr > cool:
            reader.cmds.put(("mark", "START", "auto", arr, seq))
            mark_open = reader.packets
            mark_open_mono = arr
            mark_open_label = "auto"
        elif not motion and mo is not None:
            reader.cmds.put(("mark", "END", "auto", arr, seq))
            live_spans.append((mo, reader.packets))
            mark_open = None
            mark_open_mono = None
            mark_open_label = None
            motion_state["am_cool"] = arr + 5


def wf_push(m):
    """Append new waterfall rows from the live snapshot (display only).

    One row per packet, quantised to 0..255 over a fixed dB range so the
    browser paints a row with one lookup per subcarrier. `m` is the same
    normalised array the chart uses (Reader.snapshot() has already applied
    normalize_ltf_scale); this never touches the capture file.
    Returns the rows appended this call: [(packet index, bytes)].
    """
    import numpy as np
    n = reader.packets
    with lock:
        k = n - wf["last"]
        if k <= 0:
            return []
        k = min(k, len(m))
        m = np.asarray(m)
        if wf["idx"] is None:
            # Subcarriers carrying signal, fixed for this run. Null/guard
            # bins read ~0; same >=2 mask rule csi_core.feature_series uses.
            keep = np.where(np.abs(m).mean(axis=0)[:csi_core.LTF_HALF] >= 2)[0]
            wf["idx"] = keep if len(keep) >= 8 else np.arange(csi_core.LTF_HALF)
        a = np.abs(m[-k:][:, wf["idx"]])
        db = 20.0 * np.log10(np.maximum(a, 1e-3))
        q = np.clip((db - WF_DB_LO) * (255.0 / (WF_DB_HI - WF_DB_LO)),
                    0, 255).astype(np.uint8)
        out = []
        for i, row in enumerate(q):
            wf["rows"].append((n - k + i, bytes(row)))
            out.append((n - k + i, bytes(row)))
        wf["last"] = n
        return out


def poller():
    """Background live loop (LIVE_HZ): stats, auto-stop, motion, publish.

    Everything display-related happens here, once per tick, and is published
    as pre-encoded SSE chunks. Request threads never compute: they only write
    a ready string, so a slow phone cannot stretch the tick.
    """
    global _last_n, _last_t, pending, cal, cal_result, cached_live, mark_open
    global _cmd_seq, rec_note
    import queue
    period = 1.0 / LIVE_HZ
    last_status_pub = 0.0
    tick = 0
    while True:
        tick_t0 = time.monotonic()
        stat_due = tick % STAT_EVERY == 0
        tick += 1
        live_chunk = wf_chunk = status_chunk = ""
        try:
            batch = []
            while True:
                batch.append(reader.stats.get_nowait())
        except queue.Empty:
            pass
        if batch:
            # Rate over ~1 s, not over one tick: at 10 Hz a single quiet
            # 100 ms (3 packets) would read as "30/s" and a single retry
            # interval as a spike. Batch-span math avoids per-item dt≈0.
            n, rssi, open_, err, buf = batch[-1]
            now = time.time()
            _rate_hist.append((now, n))
            while len(_rate_hist) > 2 and now - _rate_hist[0][0] > 1.0:
                _rate_hist.popleft()
            t0, n0 = _rate_hist[0]
            if now - t0 > 0.2:
                latest["rate"] = (n - n0) / (now - t0)
            _last_n, _last_t = n, now
            latest.update(packets=n, rssi=rssi, open=open_, err=err, buf=buf)
        now = time.time()
        # Stall episodes: record silence/recovery so a transient gap can
        # be diagnosed after the fact instead of leaving no trace.
        try:
            active = bool(reader.live or session.recording)
            if active and latest["rate"] == 0 and latest["packets"] > 0:
                if _stall["since"] is None:
                    _stall["since"] = now
                    slog(f"silence started (packets={latest['packets']}, "
                         f"recording={bool(session.recording)}, "
                         f"rssi={latest['rssi']})")
            elif _stall["since"] is not None:
                dur = now - _stall["since"]
                _stall["since"] = None
                if dur >= 3:
                    slog(f"recovered after {dur:.1f}s "
                         f"(packets={latest['packets']})")
        except Exception:
            pass
        # Delayed (walk-away) start, in monotonic sample time. Fired under
        # one lock hold (check + session.start + bookkeeping, same as the
        # direct path) so a manual Record can't slip in mid-fire and
        # double-start. Cold starts hold this across check_port (≤0.5s),
        # stalling status polls by one cycle at most. Rare path — accepted.
        mono_now = time.monotonic()
        with lock:
            pend = pending
            if pend is None or mono_now < pend["at_mono"]:
                pass
            elif session.recording or cal is not None:
                pending = None
                latest["err"] = "walk-away start skipped — busy"
            else:
                pending = None
                _cmd_seq += 1
                try:
                    session.start(pend["port"], pend["label"], pend["secs"],
                                  arrival_mono=mono_now, seq=_cmd_seq)
                except RuntimeError as e:
                    latest["err"] = str(e)
                else:
                    rec_note = pend["note"]
                    live_spans.clear()
        # Sample-time close: the Reader auto-closes at t1 (exact span);
        # the poller only finalizes bookkeeping — no wall-timer quantization.
        try:
            done = reader.consume_win_done()
        except Exception:
            done = None
        if done is not None:
            finalize_window(*done)
        # No-data flag (frontend surfaces it).
        # Calibration finish.
        with lock:
            c = cal
        if c is not None and now - c["t0"] >= CAL_SECS:
            # Only stop our own capture: a recording started after cal began
            # owns the window now (record-during-cal is rejected above, but
            # never stop a stranger's file).
            if (reader.win_path is not None
                    and Path(reader.win_path).name == c["path"].name):
                reader.cmds.put(("stop",))
            elif reader.win_path is not None:
                latest["err"] = "calibration capture lost — rerun it"
            with lock:
                cal = None
            import numpy as np
            frames = reader.snapshot()
            try:
                if len(frames) >= 40:
                    m = np.array(frames[-int(min(len(frames), 15 * 80)):])
                    var = feature_series(m)["mean"]
                    fast = feature_series(m, W=8)["max"]
                    with lock:
                        cal_result = {
                            "prop": float(propose_threshold(var)),
                            "prop_fast": float(propose_threshold(fast)),
                            "n": int(len(var)),
                            "path": str(c["path"].name),
                        }
                else:
                    with lock:
                        cal_result = {"error": "too few packets — check the link"}
            except Exception as e:
                with lock:
                    cal_result = {"error": str(e)}
        # Live feature cache + motion hysteresis (mirrors csi_recorder live_draw).
        # Skipped entirely while the browser is on Fall Alert (charts_on
        # false): that is the CPU the RF thread gets back. Auto-mark needs
        # motion regardless of what the screen shows, so it keeps the block.
        try:
            if reader.live and not paused and (charts_on or cfg.get("automark")):
                frames = reader.snapshot(tail=LIVE_TAIL)
                if len(frames) > 25:
                    import numpy as np
                    m = np.array(frames[-LIVE_BUF:])
                    feat = feature_series(m)
                    feat8 = feature_series(m, W=8)["max"]
                    pdelta = per_packet_series(m)["delta"]
                    var = feat["mean"]
                    thr = _f(cfg.get("threshold", 3.0), 3.0) \
                        if cfg.get("use_mean", True) else None
                    fthr = _f(cfg.get("thr_fast", 12.0), 12.0) \
                        if cfg.get("use_fast", True) else None
                    with lock:
                        if thr:
                            cur = bool(var[-1] > thr)
                            if cur:
                                motion_state["over"] += 1
                                motion_state["under"] = 0
                            else:
                                motion_state["under"] += 1
                                motion_state["over"] = 0
                            if not motion_state["motion"] and motion_state["over"] >= 2:
                                slow_hit = True
                            elif motion_state["motion"] and motion_state["under"] >= 4:
                                slow_hit = False
                            else:
                                slow_hit = motion_state["motion"]
                        else:
                            slow_hit = False
                        if fthr and len(feat8):
                            fcur = bool(feat8[-1] > fthr)
                            if fcur:
                                motion_state["fover"] += 1
                                motion_state["funder"] = 0
                            else:
                                motion_state["funder"] += 1
                                motion_state["fover"] = 0
                            if not motion_state["fmotion"] and motion_state["fover"] >= 2:
                                fast_hit = True
                            elif motion_state["fmotion"] and motion_state["funder"] >= 4:
                                fast_hit = False
                            else:
                                fast_hit = motion_state["fmotion"]
                        else:
                            fast_hit = motion_state["fmotion"]
                        motion_state["fmotion"] = fast_hit
                        motion = bool(slow_hit or fast_hit)
                        motion_state["motion"] = motion
                        # statistical fall (gated cascade): same slice,
                        # alarm needs motion + latched FALL. detect() costs
                        # ~27 ms, so it runs STAT_EVERY ticks — a fall is a
                        # multi-second event and 10 Hz would only burn GIL.
                        fall_state = stat_state["state"]
                        fall_alarm = bool(stat_state["alarm"])
                        if not (statfall is not None and cfg.get("use_statfall")):
                            fall_state = "—"
                        elif stat_due:
                            fall_state = "—"
                            try:
                                if stat_prof is None:
                                    fall_state, fall_alarm = "NO CALIB", False
                                    if stat_latch is not None:
                                        stat_latch.alarm = False
                                elif len(m) >= statfall.MIN_FRAMES:
                                    st, info = statfall.detect(m, stat_prof)
                                    stat_latch.require = 2 if stat_prof.reliable else 3
                                    if st == statfall.STATE_INCOMPLETE:
                                        # true hold (Bug-1): no hit, no miss
                                        fall_alarm = stat_latch.update(st, info=info)
                                    elif st == statfall.STATE_FALL and motion:
                                        fall_alarm = stat_latch.update(st, info=info)
                                    else:
                                        if st != statfall.STATE_FALL:
                                            stat_latch.update(statfall.STATE_NONE, info=info)
                                        fall_alarm = stat_latch.alarm
                                    fall_state = st
                            except Exception as e:
                                latest["err"] = f"stat fall: {e}"
                        stat_state["state"] = fall_state
                        stat_state["alarm"] = fall_alarm
                        mo = mark_open
                        spans = list(live_spans)
                        if mo is not None:
                            spans.append((mo, reader.packets))
                        base = reader.packets - len(m)
                        bl = baseline_mean()
                        cached_live = {
                            "mean": [round(float(x), 3) for x in feat["mean"]],
                            "max": [round(float(x), 3) for x in feat["max"]],
                            "fast": [round(float(x), 3) for x in feat8],
                            "amp": [round(float(x), 2) for x in feat["amp"]],
                            "packet": [round(float(x), 2) for x in pdelta],
                            "thr": thr, "fast_thr": fthr,
                            "baseline": (bl if isinstance(bl, float)
                                         and math.isfinite(bl) else None),
                            "motion": motion,
                            "packets": reader.packets,
                            "buffered": len(m),
                            "win_base": base,
                            "spans": spans,
                            "show": dict(cfg.get("show", {})),
                        }
                    automark_on_motion(motion)
                    # Browser is on Fall Alert: no waterfall rows, no chart
                    # payload — the RF event keeps flowing either way.
                    if charts_on:
                        # m is reader.snapshot(): HT-LTF flips already normalized.
                        rows = wf_push(m)
                        if rows:
                            wf_chunk = _sse("wf", {
                                "rows": [[int(v) for v in r] for _, r in rows],
                                "idx": ([] if wf["idx"] is None
                                        else [int(i) for i in wf["idx"]]),
                            })
                        live_chunk = _sse("live", cached_live)
        except Exception as e:
            latest["err"] = f"live compute: {e}"
        if now - last_status_pub >= 1.0:
            last_status_pub = now
            status_chunk = _sse("status", status_payload())
        if live_chunk or wf_chunk or status_chunk:
            with pub["cond"]:
                if live_chunk:
                    pub["live"], pub["live_tick"] = live_chunk, pub["live_tick"] + 1
                if wf_chunk:
                    pub["wf"], pub["wf_tick"] = wf_chunk, pub["wf_tick"] + 1
                if status_chunk:
                    pub["status"] = status_chunk
                    pub["status_tick"] += 1
                pub["cond"].notify_all()
        time.sleep(max(0.0, period - (time.monotonic() - tick_t0)))


_stall = {"since": None}


# ---------------- random-forest fall (own thread, 5 Hz) ----------------
def sim_prob(el, peak):
    """Dev-tab fake-fall trajectory, in seconds since the request.

    0.0-0.8 flat ~0.03, 0.8-1.6 logistic ramp, 1.6-2.0 plateau at `peak`,
    2.0-3.0 exponential decay. Called at the same 5 Hz as the real stream.
    """
    if el < 0.8:
        p = 0.03 + random.uniform(-0.02, 0.02)
    elif el < 1.6:
        x = (el - 0.8) / 0.8      # 0..1 across the ramp
        p = 0.05 + (peak - 0.05) / (1.0 + math.exp(-8.0 * (x - 0.5)))
    elif el < 2.0:
        p = peak + random.uniform(-0.01, 0.01)
    else:
        p = 0.03 + (peak - 0.03) * math.exp(-6.0 * (el - 2.0))
    return min(0.94, max(0.0, p))


def fall_payload():
    """Live RF state for the SSE `fall` event and the hello frame.

    `sim_until` is the Dev tab's fake fall: its probability trajectory
    replaces the forest's number for 3 s and feeds the same alert hold, so
    the laptop, /api/status and the phones all see one consistent curve.
    """
    now = time.monotonic()
    with lock:
        st = dict(rf_state)
        sim = now < st["sim_until"]
        p = st["prob"]
        if sim:
            p = sim_prob(now - st["sim_t0"], st["sim_peak"])
            if p > _f(cfg.get("fall_thr", 0.5), 0.5):
                # Same hold a real RF hit uses, so the alert decays like one.
                rf_state["until"] = max(rf_state["until"], now + RF_HOLD)
                rf_state["alarm_prob"] = p
                st["until"] = rf_state["until"]
                st["alarm_prob"] = p
    return {
        "prob": round(p, 3),
        "alarm_prob": round(st["alarm_prob"], 3),
        "alarm": bool(now < st["until"]) and not global_mute_alarms,
        "muted": bool(global_mute_alarms),
        "sim": bool(sim),
        "ready": bool(st["ready"]),
        "peak": round(st["peak"], 2),
        "thr": round(_f(cfg.get("fall_thr", 0.5), 0.5), 2),
        "model": rf_bundle is not None,
        "err": rf_error,
    }


def rf_worker():
    """Score the newest 2 s window every 0.2 s, mirroring live_demo.py.

    Own thread, never called from a Flask request: the poller and the RF
    loop only share the Reader snapshot and the pre-encoded `pub` strings.
    The window ends POST_PEAK[1] packets before the newest one because the
    model needs ~1.5 s of "after the impact" data inside its features.
    """
    period = 1.0 / RF_HZ
    need = rf_tf.WIN + rf_tf.POST_PEAK[1] + rf_tf.NORM_SPAN \
        if rf_tf is not None else 0
    while True:
        t0 = time.monotonic()
        if rf_bundle is not None and reader.ser is not None:
            try:
                frames = reader.snapshot(tail=RF_TAIL)
                ready = len(frames) >= need
                if ready:
                    import numpy as np
                    S = rf_tf.clip_series(np.asarray(frames),
                                          rf_bundle["norm_span"])
                    i = len(S["mean"]) - rf_tf.WIN - rf_tf.POST_PEAK[1]
                    x = np.array([rf_tf.featurize_window(S, i)])
                    if rf_bundle.get("n_features"):
                        x = x[:, :rf_bundle["n_features"]]
                    p = float(rf_bundle["model"].predict_proba(x)[0][rf_bundle["pos_col"]])
                    peak = float(S["score"][i:i + rf_tf.WIN].max())
                    thr = _f(cfg.get("fall_thr", 0.5), 0.5)
                    hit = peak >= RF_GATE and p > thr
                    with lock:
                        if hit:  # hold the alert long enough to see it
                            rf_state["until"] = t0 + RF_HOLD
                            rf_state["alarm_prob"] = p
                        rf_state.update(prob=p, peak=peak, ready=True)
                else:
                    with lock:
                        rf_state["ready"] = False
            except Exception as e:
                latest["err"] = f"rf: {e}"
                with lock:
                    rf_state["ready"] = False
        # Publish every tick (tiny payload): the alert decays even when the
        # link goes silent, and the UI never keeps a stale red screen.
        with pub["cond"]:
            pub["fall"] = _sse("fall", fall_payload())
            pub["fall_tick"] += 1
            pub["cond"].notify_all()
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


# ---------------- phone apps (victim + contact) ----------------
# One pre-encoded frame at MOBILE_HZ, same producer/consumer discipline as
# the chart stream: the RF thread owns the verdict, this thread owns the wire
# format, and Flask request threads only append an acknowledgement. Encoding,
# never inference, happens off the request path. Separate lock: an ack must
# never wait behind the RF/poller lock.
mlk = threading.Lock()
mobile = {
    "cond": threading.Condition(), "payload": "", "tick": 0,
    "seq": 0,                 # fall-event counter: the contact log keys on it
    "alarm": False,           # previous tick's verdict, for edge detection
    "fall_time": None,        # wall clock of the newest fall ("14:03:12")
    "fall_ts": None,          # epoch seconds of the newest fall
    "alarm_prob": 0.0,        # confidence that raised the newest fall
    "events": deque(maxlen=MOBILE_EVENTS),
    "ack": None,              # last victim acknowledgement
}
mstreams = {"n": 0, "lk": threading.Lock()}


def mobile_snapshot(fp=None):
    """One JSON-able blob for the phone apps (SSE frame + REST initial paint)."""
    fp = fp or fall_payload()
    with mlk:
        return {
            "prob": fp["prob"], "alarm": fp["alarm"],
            "alarm_prob": fp["alarm_prob"], "thr": fp["thr"],
            "sim": fp["sim"], "ready": fp["ready"],
            "model": fp["model"], "err": fp["err"],
            "fall_time": mobile["fall_time"], "fall_ts": mobile["fall_ts"],
            "event_id": mobile["seq"],
            "location": cfg.get("location") or "Room 1",
            "ack": dict(mobile["ack"]) if mobile["ack"] else None,
            "events": [dict(e) for e in mobile["events"]],
            "server_time": datetime.now().strftime("%H:%M:%S"),
        }


def mobile_worker():
    """5 Hz verdict broadcast to the phones, with one log entry per fall.

    A fall is recorded on the rising edge of the alarm (live RF hit or the
    Dev tab's simulation), not once per tick, so the dispatch log stays one
    row per event. Expiry is derived from the deadline, so the phones never
    keep a stale red screen when packets stop.
    """
    period = 1.0 / MOBILE_HZ
    while True:
        t0 = time.monotonic()
        fp = fall_payload()
        with mlk:
            if fp["alarm"] and not mobile["alarm"]:
                mobile["seq"] += 1
                mobile["fall_time"] = datetime.now().strftime("%H:%M:%S")
                mobile["fall_ts"] = round(time.time(), 3)
                mobile["alarm_prob"] = fp["alarm_prob"]
                mobile["events"].append({
                    "id": mobile["seq"], "time": mobile["fall_time"],
                    "ts": mobile["fall_ts"], "prob": fp["alarm_prob"],
                    "location": cfg.get("location") or "Room 1",
                    "ack": None,
                })
            mobile["alarm"] = fp["alarm"]
        frame = _sse("alert", mobile_snapshot(fp))
        with mobile["cond"]:
            mobile["payload"] = frame
            mobile["tick"] += 1
            mobile["cond"].notify_all()
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


def slog(msg):
    """Timestamped stall/event record (csi_stalls.log) — transient gaps
    leave no trace in memory, so persist them for post-mortem."""
    try:
        with open(HERE / "csi_stalls.log", "a") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")
    except OSError:
        pass


# Started at the bottom of the file, once every function it calls exists.


# ---------------- pages ----------------
@app.get("/alarm.mp3")
def alarm_mp3():
    """The fair siren. Served from the project root, no static/ folder needed."""
    path = HERE / "alarm.mp3"
    if not path.is_file():
        return "alarm.mp3 missing next to csi_dashboard.py", 404
    return send_file(path, mimetype="audio/mpeg", max_age=3600)


@app.get("/")
def index():
    if not UI_FILE.is_file():
        return "csi_dashboard_ui.html missing next to csi_dashboard.py", 500
    # No client caching: phones otherwise keep a stale copy for days and
    # debug with old JS while the server is already fixed.
    return send_file(UI_FILE, mimetype="text/html", max_age=0)


# ---------------- presentation: LAN deck + phone slide remote ----------------
# The deck polls /api/present/state for deltas posted by the remote page.
# Deltas (not an index) keep local arrow-key navigation authoritative.
_present = {"seq": 0, "cmds": deque(maxlen=100)}


@app.get("/present")
def present_deck():
    if not PRESENT_FILE.is_file():
        return "WiFi_CSI_Fall_Detection_Presentation.html missing next to csi_dashboard.py", 500
    return send_file(PRESENT_FILE, mimetype="text/html", max_age=0)


@app.get("/esp32 image.jpg")
def present_image():
    """Relative asset used by the deck's ESP32 slide."""
    path = HERE / "esp32 image.jpg"
    if not path.is_file():
        return "", 404
    return send_file(path, mimetype="image/jpeg", max_age=3600)


@app.get("/present/remote")
def present_remote_page():
    if not PRESENT_REMOTE.is_file():
        return "present_remote.html missing next to csi_dashboard.py", 500
    return send_file(PRESENT_REMOTE, mimetype="text/html", max_age=0)


@app.post("/api/present/nav")
def api_present_nav():
    d = (request.get_json(force=True, silent=True) or {}).get("dir")
    if d not in ("next", "prev"):
        return jsonify({"error": "dir must be next or prev"}), 400
    with lock:
        _present["seq"] += 1
        _present["cmds"].append({"seq": _present["seq"],
                                 "delta": 1 if d == "next" else -1})
        seq = _present["seq"]
    return jsonify({"seq": seq})


@app.get("/api/present/state")
def api_present_state():
    since = request.args.get("since", 0, type=int)
    with lock:
        cmds = [c for c in _present["cmds"] if c["seq"] > since]
        seq = _present["seq"]
    return jsonify({"seq": seq, "delta": sum(c["delta"] for c in cmds)})


# ---------------- settings / ports ----------------
@app.get("/api/settings")
def api_settings():
    return jsonify(cfg)


@app.post("/api/settings")
def api_set_settings():
    b = request.get_json(force=True, silent=True) or {}
    with lock:
        for k in ("threshold", "thr_fast"):
            if k in b:
                cfg[k] = _f(b[k], cfg.get(k, 3.0))
        if "fall_thr" in b:  # Fall Alert slider, clamped to a probability
            cfg["fall_thr"] = min(1.0, max(0.0, _f(b["fall_thr"], 0.5)))
        for k in ("use_mean", "use_fast", "automark", "use_statfall"):
            if k in b:
                cfg[k] = bool(b[k])
        if "rate" in b:
            try:
                _r = int(b["rate"])
            except (TypeError, ValueError):
                _r = None
            if _r in (1, 2, 4, 10):
                cfg["rate"] = _r
        for k in ("label", "timer", "preroll"):
            if k in b:
                cfg[k] = str(b[k])
        if "location" in b:  # dispatch-log room name, shown on the phones
            cfg["location"] = (str(b["location"]).strip()[:60] or "Room 1")
        if "subject" in b:
            cfg["subject"] = str(b["subject"]).strip()[:40]
        if "room" in b:
            cfg["room"] = str(b["room"]).strip()[:60]
        if isinstance(b.get("show"), dict):
            cfg["show"].update({k: bool(v) for k, v in b["show"].items()})
        persist()
        return jsonify(cfg)


@app.get("/api/ports")
def api_ports():
    if REPLAY is not None:
        return jsonify([{"device": REPLAY_PORT, "esp": True,
                         "label": f"replay · {REPLAY.path.name}"}])
    return jsonify([{"device": d, "esp": e, "label": l}
                    for d, e, l in classify_ports()])


@app.post("/api/connect")
def api_connect():
    b = request.get_json(force=True, silent=True) or {}
    port = b.get("port", "")
    if not port:
        return jsonify({"error": "no port given"}), 400
    if REPLAY is not None and port == REPLAY_PORT:
        reader.live = True  # the replay source is already attached
        return jsonify({"port": REPLAY_PORT, "connected": True, "seq": 0,
                        "applied_seq": 0})
    if reader.port == port and reader.ser is not None and reader.ser.is_open:
        reader.live = True  # idempotent: already ours, just (re)attach live
        return jsonify({"port": port, "connected": True,
                        "seq": _cmd_seq, "applied_seq": int(getattr(reader, "applied_seq", 0))})
    try:
        check_port(port)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 400
    seq = next_seq()
    reader.cmds.put(("open", port, seq))
    reader.live = True
    return jsonify({"port": port, "connected": True, "seq": seq,
                    "applied_seq": int(getattr(reader, "applied_seq", 0))})


@app.post("/api/disconnect")
def api_disconnect():
    reader.live = False
    if REPLAY is not None:
        return jsonify({"connected": False, "replay": True})
    if not session.recording:
        reader.cmds.put(("close", next_seq()))
    return jsonify({"connected": False})


@app.post("/api/pause")
def api_pause():
    global paused
    b = request.get_json(force=True, silent=True) or {}
    paused = bool(b.get("paused", not paused))
    return jsonify({"paused": paused})


@app.post("/api/focus")
def api_focus():
    """Browser signal: charts=false while the Fall Alert tab is visible.

    The producer then stops computing/publishing trace + waterfall frames,
    leaving the CPU to the RF thread. shortcut: one global flag, last client
    wins — the fair demo runs one browser; a second viewer toggles it back.
    """
    global charts_on
    b = request.get_json(force=True, silent=True) or {}
    charts_on = bool(b.get("charts", True))
    return jsonify({"charts": charts_on})


# ---------------- status / live -------------------
@app.get("/api/status")
def api_status():
    return jsonify(status_payload())


def status_payload():
    """Server truth for one status tick (REST + SSE share this)."""
    tl = session.time_left()
    mono_now = time.monotonic()
    t0m, t1m = session.eff_window()
    with lock:
        pend = dict(pending) if pending else None
        c = dict(cal) if cal else None
        cr = dict(cal_result) if cal_result else None
        mo = mark_open
        mmo = mark_open_mono
        last_seq = _cmd_seq
        fprob = rf_state["prob"]
        falarm = time.monotonic() < rf_state["until"]
        sim_until = rf_state["sim_until"]
        sim_t0 = rf_state["sim_t0"]
        sim_peak = rf_state["sim_peak"]
    if mono_now < sim_until:  # Dev tab fake fall: same curve as the phones
        fprob = sim_prob(mono_now - sim_t0, sim_peak)
    if global_mute_alarms:
        falarm = False
    if pend is not None:
        rec = f"starting in {max(0.0, pend['at_mono'] - mono_now):.0f}s"
    elif session.recording:
        rec = str(session.path.name) if session.path else "recording"
    else:
        rec = None
    silent = latest["rate"] == 0 and (session.recording or reader.live)
    return {
        "connected": bool(latest["open"]),
        "port": reader.port,
        "packets": latest["packets"],
        "rate": round(latest["rate"], 1),
        "rssi": latest["rssi"],
        "buf": latest["buf"],
        "err": latest["err"],
        "recording": bool(session.recording),
        "rec_file": rec,
        "time_left": None if tl is None else round(tl, 1),
        "marking": mo is not None,
        "mark_elapsed": (round(mono_now - mmo, 1)
                         if (mo is not None and mmo is not None) else None),
        "motion": bool(motion_state["motion"] and latest["open"]),
        "fall_prob": round(fprob, 3),
        "fall_alarm": bool(falarm),
        "muted": bool(global_mute_alarms),
        "pending_in": None if pend is None
        else round(max(0.0, pend["at_mono"] - mono_now), 1),
        "cal_remaining": None if c is None
        else round(max(0.0, CAL_SECS - (time.time() - c["t0"])), 1),
        "cal_result": cr,
        "paused": paused,
        "no_data": silent,
        # sample-time window + command backlog (server truth, no prediction)
        "server_mono": mono_now,
        "win_t0": t0m,
        "win_t1": t1m,
        "last_seq": last_seq,
        "applied_seq": int(getattr(reader, "applied_seq", 0)),
    }


@app.get("/api/stalls")
def api_stalls():
    p = HERE / "csi_stalls.log"
    try:
        lines = p.read_text().splitlines()[-20:] if p.is_file() else []
    except OSError:
        lines = []
    return jsonify({"stalls": lines})


@app.get("/api/live")
def api_live():
    with lock:
        snap = dict(cached_live) if cached_live else None
    if not snap or not latest["open"]:
        return jsonify({"empty": True, "packets": reader.packets,
                        "connected": bool(latest["open"])})
    return jsonify(snap)


def _sse(event, data):
    return (f"event: {event}\n"
            f"data: {json.dumps(data, separators=(',', ':'))}\n\n")


@app.get("/api/stream")
def api_stream():
    """One Server-Sent Events stream: live trace, status, waterfall rows.

    The producer thread encodes each chunk once per tick; this generator only
    writes the newest one it has not sent yet. No JSON, no DSP and no lock is
    held while a client is slow — transport cost per client is one write.

    `?hz=1|2|4|10` throttles live/waterfall pushes per client (the producer
    still runs at LIVE_HZ; this only saves transport and browser work).
    Status stays at 1 Hz so the connection and recording state never go stale.
    """
    hz = request.args.get("hz", LIVE_HZ, type=float)
    if not math.isfinite(hz):
        hz = LIVE_HZ
    hz = min(LIVE_HZ, max(1.0, hz))
    interval = 1.0 / hz
    with _streams["lk"]:
        if _streams["n"] >= STREAM_CAP:
            return jsonify({"error": "too many live streams — close a tab"}), 503
        _streams["n"] += 1

    def gen():
        try:
            with lock:
                snap = dict(cached_live) if cached_live else None
                rows = list(wf["rows"])
                idx = wf["idx"]
            with pub["cond"]:
                seen_live = pub["live_tick"]
                seen_wf = pub["wf_tick"]
                seen_fall = pub["fall_tick"]
            seen_status = 0
            yield _sse("hello", {
                "live": snap,
                "fall": fall_payload(),
                "wf": {"db": [WF_DB_LO, WF_DB_HI], "depth": WF_DEPTH,
                       "idx": [] if idx is None else [int(i) for i in idx],
                       "rows": [[int(v) for v in r] for _, r in rows]},
            })
            last_status = 0.0
            next_push = 0.0
            while True:
                # Woken by the producer, so a tick reaches the browser
                # immediately instead of waiting for our next poll.
                with pub["cond"]:
                    pub["cond"].wait(0.5)
                    p = dict(pub)
                now = time.monotonic()
                if now >= next_push:
                    # Advance on the producer's time base, not on our own
                    # send time — otherwise a 99.9 ms tick misses a 100 ms
                    # gate and the client halves the frame rate.
                    next_push += interval
                    if next_push < now:
                        next_push = now + interval
                    if p["live_tick"] > seen_live:
                        seen_live = p["live_tick"]
                        yield p["live"]
                    if p["wf_tick"] > seen_wf:
                        seen_wf = p["wf_tick"]
                        yield p["wf"]
                # Fall verdict is tiny and must stay responsive: it goes
                # out on every producer tick, not on the chart throttle.
                if p["fall_tick"] > seen_fall:
                    seen_fall = p["fall_tick"]
                    yield p["fall"]
                if (p["status"] and p["status_tick"] > seen_status
                        and now - last_status >= 1.0):
                    seen_status = p["status_tick"]
                    last_status = now
                    yield p["status"]
        except GeneratorExit:
            return
        finally:
            with _streams["lk"]:
                _streams["n"] -= 1

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


# ---------------- phone apps: pages + their transport ----------------
@app.get("/m")
def mobile_page():
    """Victim (?mode=victim) and contact (?mode=contact) apps, one file.

    Served by this process, so the phones talk to the same host:port they
    were loaded from — no IP configuration on the phone.
    """
    if not MOBILE_FILE.is_file():
        return "mobile_app.html missing next to csi_dashboard.py", 500
    return send_file(MOBILE_FILE, mimetype="text/html", max_age=0)


# Home-screen install (Android/Chrome reads the manifest; iOS uses the meta
# tags inside the page). An inline SVG icon avoids shipping image files.
_MOBILE_ICON = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 192 192'>"
                "<rect width='192' height='192' rx='34' fill='#0b0d12'/>"
                "<circle cx='96' cy='96' r='13' fill='#f85149'/>"
                "<g fill='none' stroke='#3fb950' stroke-width='9' "
                "stroke-linecap='round'>"
                "<path d='M64 64a45 45 0 0 0 0 64'/><path d='M128 64a45 45 0 0 1 0 64'/>"
                "<path d='M42 44a76 76 0 0 0 0 104'/><path d='M150 44a76 76 0 0 1 0 104'/>"
                "</g></svg>")


@app.get("/m/manifest.json")
def mobile_manifest():
    # Installed from the victim page, the home-screen icon must reopen the
    # victim app (and likewise for the contact page), not the role picker.
    mode = request.args.get("mode", "")
    mode = mode if mode in ("victim", "contact") else ""
    return jsonify({
        "name": "CSI Fall Alert" + (f" — {mode.title()}" if mode else ""),
        "short_name": "Fall Alert",
        "start_url": "/m" + (f"?mode={mode}" if mode else ""),
        "scope": "/", "display": "standalone",
        "background_color": "#0b0d12", "theme_color": "#0b0d12",
        "icons": [{"src": "/m/icon.svg", "sizes": "any",
                   "type": "image/svg+xml", "purpose": "any"}],
    })


@app.get("/m/icon.svg")
def mobile_icon():
    return Response(_MOBILE_ICON, mimetype="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/mobile/stream")
def api_mobile_stream():
    """SSE for the phones: the same verdict the laptop shows, 5 Hz.

    One pre-encoded frame per producer tick; this generator only forwards the
    newest unseen one, so a phone on a weak signal never costs an encode.
    """
    # Tick first, snapshot second: a frame published in between is newer
    # than the hello and must still reach this client.
    with mobile["cond"]:
        tick0 = mobile["tick"]
    hello = mobile_snapshot()
    with mstreams["lk"]:
        if mstreams["n"] >= MOBILE_CAP:
            return jsonify({"error": "too many phones connected"}), 503
        mstreams["n"] += 1

    def gen():
        seen = tick0
        try:
            yield _sse("hello", hello)
            while True:
                with mobile["cond"]:
                    mobile["cond"].wait(1.0)
                    p, t = mobile["payload"], mobile["tick"]
                if t > seen:
                    seen = t
                    yield p
                else:
                    yield ": ping\n\n"  # keeps a dozing phone aware we are up
        except GeneratorExit:
            return
        finally:
            with mstreams["lk"]:
                mstreams["n"] -= 1

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


@app.get("/api/mobile/state")
def api_mobile_state():
    """REST twin of the SSE frame: used for debugging and the Dev tab."""
    return jsonify(mobile_snapshot())


@app.post("/api/victim/acknowledge")
def api_victim_ack():
    """Victim pressed CALL: attach the contact + phone to the newest fall.

    Stored server-side (not just in the victim's browser) so the contact app
    sees it and so the dispatch log survives a page reload.
    """
    b = request.get_json(force=True, silent=True) or {}
    name = str(b.get("contact_name") or "").strip()[:80]
    phone = str(b.get("phone") or "").strip()[:40]
    if not name and not phone:
        return jsonify({"error": "contact_name or phone required"}), 400
    ack = {"contact_name": name or "emergency contact", "phone": phone,
           "time": datetime.now().strftime("%H:%M:%S"),
           "ts": round(time.time(), 3)}
    with mlk:
        mobile["ack"] = ack
        ev = mobile["events"][-1] if mobile["events"] else None
        if ev is not None:
            ev["ack"] = dict(ack)
    slog(f"mobile: victim calling {ack['contact_name']} {phone} at {ack['time']}")
    return jsonify({"ok": True, "ack": ack,
                    "event_id": ev["id"] if ev else None})


@app.post("/api/dev/simulate_fall")
def api_dev_simulate_fall():
    """Fake a fall trajectory for 3 s — no board needed.

    Writes the same rf_state/SSE path the forest uses (see sim_prob), so the
    laptop screen, /api/status and the phones agree during the test.
    """
    peak = random.uniform(0.86, 0.94)
    now = time.monotonic()
    with lock:
        rf_state.update(sim_t0=now, sim_until=now + SIM_SECS, sim_peak=peak)
    slog(f"dev: simulated fall {SIM_SECS:.1f}s peak={peak:.3f}")
    return jsonify({"ok": True, "seconds": SIM_SECS,
                    "prob": round(peak, 3), "peak": round(peak, 3),
                    "until_mono": round(now + SIM_SECS, 3)})


@app.post("/api/dev/mute")
def api_dev_mute():
    """Dev tab: mute sirens + red screens everywhere, RF keeps scoring.

    Bodies: {"mute": true|false} to set, empty to toggle.
    """
    global global_mute_alarms
    b = request.get_json(force=True, silent=True) or {}
    global_mute_alarms = bool(b["mute"]) if "mute" in b else not global_mute_alarms
    slog(f"dev: alarms {'MUTED' if global_mute_alarms else 'unmuted'}")
    return jsonify({"muted": global_mute_alarms})


@app.get("/api/mobile/info")
def api_mobile_info():
    """Phone URLs for the laptop Dev tab (LAN IPs, same port as this page)."""
    port = request.environ.get("SERVER_PORT") or "8000"
    return jsonify({
        "urls": [f"http://{ip}:{port}" for ip in (lan_ips() or [])],
        "pick": "/m", "victim": "/m?mode=victim",
        "contact": "/m?mode=contact",
        "location": cfg.get("location") or "Room 1",
        "clients": mstreams["n"],
    })


# ---------------- record / mark ----------------
@app.post("/api/record/start")
def api_record_start():
    global pending, rec_note, _cmd_seq
    arr = time.monotonic()
    b = request.get_json(force=True, silent=True) or {}
    port = b.get("port") or reader.port
    if not port:
        return jsonify({"error": "no port — connect first"}), 400
    label = (b.get("label") or cfg.get("label") or "capture").strip() or "capture"
    secs = _i(b.get("timer", cfg.get("timer", 15)), 15)
    pre = _i(b.get("preroll", cfg.get("preroll", 5)), 0)
    note = (b.get("note") or "").strip()
    subject = str(b.get("subject", cfg.get("subject", ""))).strip()[:40]
    room = str(b.get("room", cfg.get("room", ""))).strip()[:60]
    # Check-and-start under one lock: concurrent double-taps must not queue
    # two ("start",...) cmds (the Reader would orphan file A opening B).
    # next_seq is inlined (it takes the same lock — calling it here would
    # deadlock). Cold starts hold this across check_port (≤0.5s), delaying
    # status polls by one cycle at most.
    with lock:
        cfg.update(label=label, timer=str(secs), preroll=str(pre),
                   subject=subject, room=room)
        persist()
        if session.recording or pending is not None:
            return jsonify({"error": "already recording/starting"}), 400
        if cal is not None:
            return jsonify({"error": "calibration running — wait or discard it"}), 400
        if pre > 0:
            pending = {"at_mono": arr + pre, "port": port,
                       "label": label, "secs": secs, "note": note}
            return jsonify({"pending": True, "in": pre, "seq": _cmd_seq})
        _cmd_seq += 1
        seq = _cmd_seq
        try:
            path = session.start(port, label, secs, arrival_mono=arr, seq=seq)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400
        reader.live = True
        rec_note = note
        live_spans.clear()  # fresh coords per recording (never reset packets)
        t0m, t1m = session.eff_window()
        return jsonify({"recording": True, "file": Path(path).name,
                        "seq": seq, "t0_mono": t0m, "t1_mono": t1m})


@app.post("/api/record/stop")
def api_record_stop():
    arr = time.monotonic()
    seq = next_seq()
    name, n = do_stop(arrival_mono=arr, seq=seq)
    # Stop raced an auto sample-time close, or the count was read before the
    # Reader drained the stop: win_done is the exact non-blocking truth.
    if name is None or n == 0:
        try:
            done = reader.consume_win_done()
        except Exception:
            done = None
        if done is not None:
            dname, dn = finalize_window(*done)
            # Prefer the exact Reader-side count, but only for the same file
            # (a foreign win_done here would mean the poller died mid-loop).
            if dname is not None and (name is None or dname == name):
                if name is None or dn >= n:
                    return jsonify({"stopped": True, "file": dname,
                                    "packets": dn, "seq": seq})
                name, n = dname, dn
    if name is None:
        return jsonify({"stopped": False, "note": "nothing recording"})
    return jsonify({"stopped": True, "file": name, "packets": n, "seq": seq})


@app.post("/api/record/mark")
def api_record_mark():
    """Body {action: toggle|start|end}. Toggle mirrors the Tk Spacebar.

    Each POST is stamped (arrival_mono, seq) and queued in order, so rapid
    bursts keep distinct timestamps even when the Reader is briefly behind.
    """
    global mark_open, mark_open_mono, mark_open_label
    arr = time.monotonic()
    b = request.get_json(force=True, silent=True) or {}
    action = b.get("action", "toggle")
    if not session.recording:
        return jsonify({"error": "not recording"}), 400
    seq = next_seq()
    with lock:
        mo = mark_open
        subject = str(b.get("subject", cfg.get("subject", ""))).strip()[:40] or None
        room = str(b.get("room", cfg.get("room") or cfg.get("location", ""))).strip()[:60] or None
        if action == "start" or (action == "toggle" and mo is None):
            label = current_label()
            reader.cmds.put(("mark", "START", label, arr, seq, subject, room))
            mark_open = reader.packets
            mark_open_mono = arr
            mark_open_label = label
            return jsonify({"marking": True, "seq": seq})
        else:
            label = mark_open_label or current_label()
            reader.cmds.put(("mark", "END", label, arr, seq, subject, room))
            if mo is not None:
                live_spans.append((mo, reader.packets))
            mark_open = None
            mark_open_mono = None
            mark_open_label = None
            return jsonify({"marking": False, "seq": seq})


# ---------------- calibration ----------------
@app.post("/api/calibrate/start")
def api_cal_start():
    global cal, cal_result
    if session.recording:
        return jsonify({"error": "stop the recording first"}), 400
    if not (reader.port and reader.ser and reader.ser.is_open):
        return jsonify({"error": "no open port — connect first"}), 400
    path = (csi_core.CAPTURE_DIR /
            f"calib_{datetime.now():%Y%m%d_%H%M%S}.log")
    reader.cmds.put(("start", str(path)))
    reader.live = True
    with lock:
        cal = {"t0": time.time(), "path": path}
        cal_result = None
    return jsonify({"calibrating": True, "secs": CAL_SECS})


@app.post("/api/calibrate/accept")
def api_cal_accept():
    global cal_result
    b = request.get_json(force=True, silent=True) or {}
    with lock:
        cr = dict(cal_result) if cal_result else None
    if not cr or "prop" not in cr:
        return jsonify({"error": "no calibration result"}), 400
    with lock:
        thr = _f(b.get("threshold", cr["prop"]), cr["prop"])
        fast = _f(b.get("fast", cr["prop_fast"]), cr["prop_fast"])
        cfg["threshold"] = round(thr, 2)
        cfg["thr_fast"] = round(fast, 2)
        persist()
        msg = f"threshold -> {thr:.2f} / fast {fast:.2f}"
        cal_result = None
        settings = dict(cfg)
    if b.get("set_baseline", True):
        p = csi_core.CAPTURE_DIR / cr["path"]
        if p.is_file():
            set_baseline(p)
            msg += " + baseline"
    return jsonify({"ok": True, "msg": msg, "settings": settings})


@app.post("/api/calibrate/discard")
def api_cal_discard():
    global cal_result
    with lock:
        cal_result = None
    return jsonify({"ok": True})


@app.post("/api/calibrate")
def api_fall_calibrate():
    """Few-shot fall calibration: one fall, threshold at the noise/fall midpoint.

    Samples the RF thread's real probability for exactly 10 s. The user stays
    still for the first 2 s (noise), falls during the middle 5 s, and stays
    still for the last 3 s (noise again). Threshold = midpoint of the two
    maxima, floored at 0.5 and clamped to 0.9. The Dev tab's simulated
    trajectory never reaches rf_state["prob"], so a stale simulation cannot
    skew it.
    """
    if rf_bundle is None:
        return jsonify({"error": rf_error or "fall model not loaded"}), 400
    if not latest["open"]:
        return jsonify({"error": "no live link — connect the RX board"}), 400
    with lock:
        if rf_cal["running"]:
            return jsonify({"error": "calibration already running"}), 409
        rf_cal["running"] = True
    try:
        base_vals, fall_vals = [], []
        ready_seen = False
        t0 = time.monotonic()
        while True:
            el = time.monotonic() - t0
            if el >= RF_CAL_SECS:
                break
            with lock:
                p = float(rf_state["prob"])
                ready_seen = ready_seen or bool(rf_state["ready"])
            if el < 2.0 or el >= 7.0:  # quiet head + quiet tail
                base_vals.append(p)
            else:                      # the fall
                fall_vals.append(p)
            time.sleep(0.1)
        if not ready_seen:
            return jsonify({"error": "no live fall data — connect the RX board"}), 400
        if not base_vals or not fall_vals:
            return jsonify({"error": "no samples — check the link"}), 400
        peak = max(fall_vals)
        base = max(base_vals)
        raw = (peak + base) / 2.0
        thr = min(0.9, max(0.5, raw))
        warn = None
        if raw > 0.9:
            warn = (f"fall {peak:.2f} vs noise {base:.2f} too close — "
                    f"threshold clamped to {thr:.2f}")
        elif peak < base + 0.05:
            warn = (f"fall peak {peak:.2f} barely above noise {base:.2f} — "
                    f"retry the fall")
        with lock:
            cfg["fall_thr"] = round(thr, 2)
            persist()
        slog(f"few-shot calibrate: base={base:.3f} peak={peak:.3f} "
             f"thr={thr:.2f}" + (f" ({warn})" if warn else ""))
        # The 5 Hz `fall` SSE frame carries cfg["fall_thr"], so every open
        # dashboard and phone sees the new threshold on its next tick.
        return jsonify({"ok": True, "fall_thr": round(thr, 2),
                        "peak_fall_prob": round(peak, 3),
                        "max_baseline_prob": round(base, 3),
                        "warn": warn})
    finally:
        with lock:
            rf_cal["running"] = False


def empty_room_std():
    """Std of the starred baseline's phase-variance series (rad^2).

    The starred capture is this room with nobody moving, so it is the
    reference the stopwatch calibration compares W_base against. Falls back
    to the stat profile's measured empty-room sigma when no baseline exists.
    """
    import numpy as np
    base = csi_core.get_baseline()
    if base is not None:
        try:
            frames = csi_core.parse_log(base)[0]
            if len(frames) >= 60:
                v = csi_core.feature_series(np.asarray(frames))["mean"]
                return float(np.std(v))
        except Exception:
            pass
    if stat_prof is not None and stat_prof.empty_var_std > 0:
        return float(stat_prof.empty_var_std)
    return None


@app.post("/api/calibrate/stopwatch")
def api_calibrate_stopwatch():
    """Calibrate fall_thr from the app's hidden stopwatch marks.

    Body {t_start, t_stop, t_save?} in local Unix seconds (ms accepted).
    t_save lets the server cancel phone/laptop clock skew; without it the
    marks are mapped through the request-arrival offset. Marks land in the
    Reader's monotonic ring buffer within CAL_TOL, the RF window is slid over
    the fall (50% hop), and the threshold is the midpoint between peak fall
    probability and the baseline's 95th percentile.
    """
    import numpy as np
    b = request.get_json(force=True, silent=True) or {}
    t_start = _f(b.get("t_start"), 0.0)
    t_stop = _f(b.get("t_stop"), 0.0)
    if t_start > 1e11:  # Date.now() milliseconds
        t_start /= 1000.0
        t_stop /= 1000.0
    if t_start <= 0 or t_stop <= 0:
        return jsonify({"ok": False, "reason": "Missing stopwatch timestamps"})
    fall_secs = t_stop - t_start
    if fall_secs < 0.40:
        return jsonify({"ok": False, "reason": "Fall too short, tap stop later"})
    if fall_secs > 5.0:
        return jsonify({"ok": False,
                        "reason": "Window too long, did you forget to stop?"})
    if rf_bundle is None or rf_tf is None:
        return jsonify({"ok": False, "reason": rf_error or "fall model not loaded"})

    frames_all, stamps = reader.snapshot_with_ts()
    if len(frames_all) < rf_tf.WIN or not stamps:
        return jsonify({"ok": False, "reason": "No live CSI data — connect the RX board"})
    # Client wall clock -> server monotonic. Pairing t_stop with the client's
    # save time cancels phone/laptop clock skew; plain marks fall back to the
    # request-arrival offset.
    arr_mono = time.monotonic()
    t_save = _f(b.get("t_save"), 0.0)
    if t_save > 1e11:
        t_save /= 1000.0
    if t_save > 0:
        lag = max(0.0, t_save - t_stop)
        m_stop = arr_mono - lag
        m_start = m_stop - (t_stop - t_start)
    else:
        offset = arr_mono - time.time()
        m_start, m_stop = t_start + offset, t_stop + offset

    def nearest(m, tol=None):
        i = min(range(len(stamps)), key=lambda j: abs(stamps[j] - m))
        return i if tol is None or abs(stamps[i] - m) <= tol else None

    i_start = nearest(m_start, CAL_TOL)
    i_stop = nearest(m_stop, CAL_TOL)
    if i_start is None or i_stop is None or i_stop <= i_start:
        return jsonify({"ok": False,
                        "reason": "No CSI packets at the stopwatch marks (±50 ms) — "
                                  "keep the link live and save right after stopping"})
    base_lo = nearest(m_start - 3.5)
    base_hi = nearest(m_start - 0.5)
    if base_lo is None or base_hi is None or base_hi - base_lo < 10:
        return jsonify({"ok": False, "reason": "Baseline window is outside the live buffer"})
    if stamps[0] > m_start - 3.5 + CAL_TOL:
        return jsonify({"ok": False,
                        "reason": "Baseline window is outside the live buffer — "
                                  "keep the link live and save within ~10 s"})

    lo = max(0, base_lo - rf_tf.NORM_SPAN)  # prior data for trailing z-score
    m = np.asarray(frames_all[lo:])
    if len(m) < rf_tf.WIN:
        return jsonify({"ok": False, "reason": "Not enough packets — retry"})
    S = rf_tf.clip_series(m, rf_bundle.get("norm_span", rf_tf.NORM_SPAN))
    win, hop = rf_tf.WIN, max(1, rf_tf.WIN // 2)
    last = len(S["mean"]) - win
    rel = lambda i: i - lo

    start_lo, start_hi = rel(i_start), rel(i_stop)
    fall_starts = [i for i in range(start_lo, start_hi + 1, hop)
                   if 0 <= i <= last]
    if not fall_starts:
        # Saved immediately: the newest full window still covers the fall.
        i = last
        if 0 <= i <= start_hi and i + win > start_lo:
            fall_starts = [i]
    if not fall_starts:
        return jsonify({"ok": False,
                        "reason": "Not enough packets around the fall — retry"})

    # Baseline windows must stay inside W_base so the fall cannot leak in.
    base_top = rel(base_hi) - win
    base_starts = [i for i in range(rel(base_lo), rel(base_hi) + 1, hop)
                   if 0 <= i <= min(last, base_top)]
    if not base_starts:
        return jsonify({"ok": False,
                        "reason": "Baseline window is outside the live buffer — "
                                  "keep the link live and save within ~10 s"})

    def score(starts):
        X = np.array([rf_tf.featurize_window(S, i) for i in starts])
        if rf_bundle.get("n_features"):
            X = X[:, :rf_bundle["n_features"]]
        return rf_bundle["model"].predict_proba(X)[:, rf_bundle["pos_col"]]

    fall_p = score(fall_starts)
    base_p = score(base_starts)
    peak_prob = float(fall_p.max())
    noise_prob = float(np.percentile(base_p, 95))

    base_v = csi_core.feature_series(np.asarray(frames_all[base_lo:base_hi + 1]))["mean"]
    base_std = float(np.std(base_v)) if len(base_v) > 2 else 0.0
    ref_std = empty_room_std()
    if ref_std is not None and base_std > ref_std:
        return jsonify({"ok": False, "reason": "Baseline noisy, clear the room",
                        "baseline_std": round(base_std, 3),
                        "empty_std": round(ref_std, 3)})
    if peak_prob < 0.5:
        return jsonify({"ok": False,
                        "reason": "Fall too weak, fall perpendicular to TX-RX line",
                        "peak_prob": round(peak_prob, 3),
                        "noise_prob": round(noise_prob, 3)})
    if peak_prob - noise_prob < 0.15:
        return jsonify({"ok": False, "reason": "Insufficient separation, retry",
                        "peak_prob": round(peak_prob, 3),
                        "noise_prob": round(noise_prob, 3)})

    thr = min(0.75, max(0.35, (peak_prob + noise_prob) / 2.0))
    with lock:
        cfg["fall_thr"] = round(thr, 2)
        persist()
    slog(f"stopwatch calibrate: fall={fall_secs:.2f}s peak={peak_prob:.3f} "
         f"noise={noise_prob:.3f} base_std={base_std:.2f} thr={thr:.2f}")
    return jsonify({"ok": True, "threshold": round(thr, 2),
                    "peak_prob": round(peak_prob, 3),
                    "noise_prob": round(noise_prob, 3),
                    "fall_secs": round(fall_secs, 2),
                    "windows": len(fall_starts),
                    "baseline_std": round(base_std, 3)})


# ---------------- statistical fall ----------------
@app.get("/api/statfall/status")
def api_statfall_status():
    if statfall is None:
        return jsonify({"available": False,
                        "error": "statistical_fall_detection.py missing"})
    p = stat_prof
    return jsonify({
        "available": True,
        "enabled": bool(cfg.get("use_statfall", False)),
        "calibrated": p is not None,
        "state": stat_state["state"],
        "alarm": bool(stat_state["alarm"]),
        "profile": None if p is None else {
            "n_fall": p.n_fall, "n_adl": p.n_adl, "n_empty": p.n_empty,
            "thr_spike_amp": p.thr_spike_amp,
            "thr_still_amp": p.thr_still_amp,
            "thr_still_phase": p.thr_still_phase,
            "separated": p.separated, "reliable": p.reliable,
            "notes": p.notes,
        },
        "job": dict(stat_cal_job) if stat_cal_job else None,
    })


@app.post("/api/statfall/calibrate")
def api_statfall_calibrate():
    global stat_prof, stat_latch, stat_cal_job
    if statfall is None:
        return jsonify({"error": "statistical_fall_detection.py missing"}), 500
    with lock:
        if stat_cal_job and stat_cal_job.get("running"):
            return jsonify({"error": "stat calibration already running"}), 400
        stat_cal_job = {"running": True, "msg": "calibrating on stat_fall_captures/ …"}

    def work():
        global stat_prof, stat_latch, stat_cal_job
        try:
            prof, _details = statfall.calibrate(HERE / "stat_fall_captures")
            statfall.save_profile(prof, HERE / "stat_calibration.json")
            with lock:
                stat_prof = prof
                stat_latch = statfall.FallLatch()
                stat_cal_job = {"running": False,
                                "msg": (f"fall={prof.n_fall} adl={prof.n_adl} "
                                        f"empty={prof.n_empty} reliable={prof.reliable}")}
        except Exception as e:
            with lock:
                stat_cal_job = {"running": False, "msg": f"failed: {e}"}

    threading.Thread(target=work, daemon=True).start()
    return jsonify({"started": True})


# ---------------- library ----------------
@app.get("/api/captures")
def api_captures():
    base = get_baseline()
    out = []
    for p in reversed(list_capture_files()):  # newest first for phones
        out.append({
            "name": p.name,
            "packets": cached_count(p),  # (size,mtime) cache: no rescan
            "mtime": p.stat().st_mtime,
            "baseline": bool(base and p.resolve() == base.resolve()),
            "note": load_note(p),
        })
    return jsonify({"captures": out,
                    "baseline": base.name if base else None})


@app.post("/api/captures/baseline")
def api_baseline():
    b = request.get_json(force=True, silent=True) or {}
    p = csi_core.CAPTURE_DIR / b.get("name", "")
    if not p.is_file():
        return jsonify({"error": "file not found"}), 404
    set_baseline(p)
    return jsonify({"baseline": p.name})


@app.post("/api/captures/delete")
def api_delete():
    b = request.get_json(force=True, silent=True) or {}
    names = b.get("names", [])
    deleted, failed = [], {}
    for n in names:
        p = csi_core.CAPTURE_DIR / n
        if not p.is_file():
            failed[n] = "not found"
            continue
        try:
            delete_capture(p)
            deleted.append(n)
        except OSError as e:
            # Windows locks files the reader still holds (e.g. a calib log
            # whose stop is still in flight) — report, don't 500.
            failed[n] = str(e)
    return jsonify({"deleted": deleted, "failed": failed})


@app.post("/api/captures/rename")
def api_rename():
    b = request.get_json(force=True, silent=True) or {}
    p = csi_core.CAPTURE_DIR / b.get("old", "")
    new = (b.get("new") or "").strip()
    if not p.is_file() or not new:
        return jsonify({"error": "bad rename"}), 400
    try:
        out = rename_capture(p, new)
    except OSError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"name": out.name})


@app.get("/api/note")
def api_get_note():
    p = csi_core.CAPTURE_DIR / request.args.get("name", "")
    if not p.is_file():
        return jsonify({"error": "file not found"}), 404
    return jsonify({"name": p.name, "note": load_note(p)})


@app.post("/api/note")
def api_set_note():
    b = request.get_json(force=True, silent=True) or {}
    p = csi_core.CAPTURE_DIR / b.get("name", "")
    if not p.is_file():
        return jsonify({"error": "file not found"}), 404
    save_note(p, b.get("note", ""))
    return jsonify({"ok": True})


# ---------------- plot data + png ----------------
@app.get("/api/plot_data")
def api_plot_data():
    name = request.args.get("name", "")
    p = csi_core.CAPTURE_DIR / name
    if not p.is_file():
        # also allow legacy root-level logs (baseline.log)
        alt = HERE / name
        p = alt if alt.is_file() else p
    if not p.is_file():
        return jsonify({"error": "file not found"}), 404
    try:
        if p.stat().st_size > 25 * 1024 * 1024:
            return jsonify({"error": "file too large to plot (>25MB)"}), 400
    except OSError:
        pass
    try:
        frames, skipped, marks = csi_core.parse_log(p)
        if len(frames) == 0:
            return jsonify({"error": "no CSI_DATA lines"}), 400
        import numpy as np
        feat = feature_series(np.array(frames))
        fast = feature_series(np.array(frames), W=8)["max"]
        # Downsample to <=1500 pts so phones stay smooth.
        def ds(a):
            a = np.asarray(a, dtype=float)
            if len(a) > 1500:
                idx = np.linspace(0, len(a) - 1, 1500).astype(int)
                a = a[idx]
            return [round(float(x), 3) for x in a]
        return jsonify({
            "name": p.name,
            "packets": int(len(frames)),
            "skipped": int(skipped),
            "mean": float(np.asarray(feat["mean"]).mean()),
            "mean_series": ds(feat["mean"]),
            "max_series": ds(feat["max"]),
            "fast_series": ds(fast),
            "spans": [[label, s, e if e is not None else -1]
                      for label, s, e in mark_spans(marks)],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/api/plot.png")
def api_plot_png():
    import io
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    from matplotlib.figure import Figure
    name = request.args.get("name", "")
    vs = request.args.get("vs", "")
    def load(n):
        p = csi_core.CAPTURE_DIR / n
        if not p.is_file():
            alt = HERE / n
            p = alt if alt.is_file() else p
        return p
    logs = [load(name)] if name else []
    if vs:
        logs.append(load(vs))
    logs = [p for p in logs if p.is_file()]
    if not logs:
        return jsonify({"error": "file not found"}), 404
    # OO API only (no pyplot): no global figure state, so concurrent
    # renders can't cross-talk. Parse via csi_core directly — analyze_csi's
    # CLI helper sys.exits on empty logs, which would kill this worker.
    fig = Figure()
    FigureCanvas(fig)
    ax = fig.add_subplot(111)
    for log in logs:
        frames, _, _ = csi_core.parse_log(log)
        if len(frames) == 0:
            return jsonify({"error": f"no CSI_DATA lines in {log.name}"}), 400
        var = variance_of(frames)
        ax.plot(var, label=f"{log.stem} ({var.mean():.2f})")
    ax.set_xlabel("Packet index (window=20)")
    ax.set_ylabel("Mean phase variance (rad^2)")
    ax.legend(fontsize="small")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")


@app.post("/api/snapshot")
def api_snapshot():
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    from matplotlib.figure import Figure
    with lock:
        snap = dict(cached_live) if cached_live else None
    if not snap:
        return jsonify({"error": "no live data"}), 400
    # OO API (no pyplot global state) — see api_plot_png.
    fig = Figure()
    FigureCanvas(fig)
    ax = fig.add_subplot(111)
    ax.plot(snap["mean"], label="live mean")
    ax.plot(snap["max"], label="live max", linewidth=1)
    ax.set_xlabel("Packet index (last ~150)")
    ax.set_ylabel("Mean phase variance (rad^2)")
    ax.set_title("Live CSI snapshot")
    ax.legend(fontsize="small")
    fig.tight_layout()
    out = (csi_core.CAPTURE_DIR /
           f"live_{datetime.now():%Y%m%d_%H%M%S}.png")
    csi_core.CAPTURE_DIR.mkdir(exist_ok=True)
    fig.savefig(out, dpi=100)
    return jsonify({"snapshot": out.name})


def lan_ips():
    ips = set()
    try:
        ips.add(socket.gethostbyname(socket.gethostname()))
    except OSError:
        pass
    # Connect-out trick to find the LAN source address (no traffic sent).
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(i for i in ips if not i.startswith("127."))


threading.Thread(target=poller, daemon=True).start()
# RF inference lives on its own thread (5 Hz): never runs in a request
# thread, and keeps scoring while the charts are paused. Started even when
# the model is missing so the UI receives the load error instead of silence.
threading.Thread(target=rf_worker, daemon=True).start()
# Phone broadcast (5 Hz verdict + dispatch log). Own thread: the phones stay
# correct even when no laptop browser is open.
threading.Thread(target=mobile_worker, daemon=True).start()


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="CSI dashboard (laptop server)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (pass 0.0.0.0 for LAN phones)")
    ap.add_argument("--log", help="replay a saved .log instead of the serial port")
    ap.add_argument("--thr", type=float,
                    help="fall probability threshold (default 0.5)")
    args = ap.parse_args()
    if args.log:
        p = Path(args.log)
        if not p.is_file():
            sys.exit(f"no such log: {p}")
        REPLAY = ReplaySerial(p, on_loop=reader.reset_frames)
        reader.ser = REPLAY
        reader.port = REPLAY_PORT
        reader.live = True
    if args.thr is not None:
        cfg["fall_thr"] = min(1.0, max(0.0, args.thr))
    print(("CSI dashboard  (csi_core only; Tk app untouched; "
           "one SSE stream per browser)"))
    if REPLAY is not None:
        print(f"replay: {REPLAY.path}  ({len(REPLAY.lines)} packets, "
              f"looping at {REPLAY.hz:.0f} Hz)")
    print(f"fall model: {'loaded' if rf_bundle is not None else rf_error}"
          f"  threshold={cfg['fall_thr']:.2f}")
    if rf_bundle is not None and rf_bundle.get("compat"):
        print(f"  model compatibility: {rf_bundle['compat']}")
    print("Laptop URL:")
    print(f"  http://127.0.0.1:{args.port}/")
    print("Phone URL(s) — same WiFi:")
    for ip in lan_ips() or ["<laptop-IP>"]:
        print(f"  laptop dashboard  http://{ip}:{args.port}/")
        print(f"  victim app        http://{ip}:{args.port}/m?mode=victim")
        print(f"  contact app       http://{ip}:{args.port}/m?mode=contact")
        print(f"  presentation      http://{ip}:{args.port}/present")
        print(f"  slide remote      http://{ip}:{args.port}/present/remote")
    print("Allow Python on Private networks if Windows asks.")
    app.run(host=args.host, port=args.port, threaded=True)
