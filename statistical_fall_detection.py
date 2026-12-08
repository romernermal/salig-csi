#!/usr/bin/env python3
"""Statistical fall detector — pure logic, no UI, no serial.

Design (mattress revision):
  spike on amplitude aggregate (top-k variance subcarriers -> 1D mean) as
  the largest 0.1 s mean-level step, not a single-frame jump. Stillness is
  the quietest 0.3 s sub-window in the 0.3-2.0 s after that step, on
  amplitude AND detrended phase (csi_core.feature_series). The pre-gate is
  the same quietest-sub-window shape mirrored before the step. Every time
  constant is in seconds; frame counts are derived from profile.rate_hz.
  No fallback constants: without a calibration profile detect()
  returns NO_CALIB. Continued motion after a spike returns NONE
  (never an alarming POSSIBLE). Truncated windows return INCOMPLETE.

Decision-log names are unchanged for compatibility, but their meaning
changed: spike_mag is now the 0.1 s step (was max |diff|); post_var_amp /
post_var_phase are quietest 0.3 s values (were fixed 1 s variances).

Shares with csi_core (csi_core.py:69 parse_log, csi_core.py:130
mark_spans, csi_core.py:178 feature_series, csi_core.py:190 null mask).
Tk (csi_recorder.py:759 live_draw) and phone (csi_phone.py:296 poller)
both import this module; hysteresis lives in FallLatch so both UIs
behave identically.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

MIN_FRAMES = 30
TOP_K_DEFAULT = 10
RATE_HZ_DEFAULT = 70.0
# Metric time constants (seconds). w=0.1 s is long enough to average out
# single-frame monitor glitches, short enough to resolve a fall edge.
STEP_SECS = 0.10       # half-width of the mean-level step
STILL_SECS = 0.30      # quietest sub-window length
SETTLE_SECS = 0.30     # post/pre region starts this far from the step
POST_SECS_DEFAULT = 2.0  # post region horizon (0.3-2.0 s)
PRE_SECS = 2.0         # pre-gate lookback, same shape as post
# Calibration uses the live loop's 1.5 s observation window (150 frames at
# the 100 Hz reference), regardless of the clip rate, so resampling cannot
# change how much time the statistic sees.
BUF_SECS = 1.5
POLL_SECS = 0.25       # live poll; calibration scans the same cadence
# Empty-room amplitude bursts bound the spike threshold: thr_spike_amp is
# never below empty_spike_p95 * K, so documented false alarms (ambient
# bangs) cannot cross it. K=2.0 leaves room for a real fall, which is
# several times larger than an empty-room burst. Only active when empty/
# clips exist (empty_spike_p95 > 0) — no constant is masked in otherwise.
SPIKE_FLOOR_K = 2.0
# Hardware gate: clips whose measured rate differs by more than this
# fraction from the reference are excluded (HT40 90 Hz vs HT20 100 Hz).
RATE_TOL = 0.10

# detect() outcome states. Only FALL (latched 2-in-a-row by the caller)
# may drive a banner. LIKELY is log/marker only. INCOMPLETE means the
# spike sits inside the last post window — FallLatch treats it as a TRUE
# HOLD (no hit, no miss, no latch change), re-evaluate next poll.
STATE_FALL = "FALL"
STATE_LIKELY = "LIKELY"
STATE_NONE = "NONE"
STATE_INCOMPLETE = "INCOMPLETE"
STATE_NO_CALIB = "NO_CALIB"

# Bug-3 decision log: one JSONL record per detect()/latch decision.
LOG_PATH = Path(__file__).resolve().parent / "stat_fall_log.jsonl"
LOG_MAX_BYTES = 10 * 1024 * 1024  # rotate at 10 MB, keep one .1 backup


@dataclass
class CalibrationProfile:
    """Thresholds measured from YOUR room/data — never constants."""

    created: str = ""
    rate_hz: float = RATE_HZ_DEFAULT
    top_k: int = TOP_K_DEFAULT
    post_secs: float = POST_SECS_DEFAULT   # post horizon, seconds
    post_frames: int = 140                 # display only: post_secs * rate
    step_secs: float = STEP_SECS
    still_secs: float = STILL_SECS
    settle_secs: float = SETTLE_SECS
    pre_secs: float = PRE_SECS
    subcarriers: int = 192
    n_fall: int = 0
    n_adl: int = 0
    n_empty: int = 0
    empty_var_mean: float = 0.0   # phase, rad^2 (feature_series mean)
    empty_var_std: float = 0.0    # phase, rad^2
    empty_var_p95: float = 0.0    # phase, rad^2
    empty_amp_p95: float = 0.0    # amplitude aggregate variance, amplitude^2
    empty_spike_p95: float = 0.0  # 0.1 s step of amplitude aggregate, amplitude
    fall_spikes: list = field(default_factory=list)
    adl_spikes: list = field(default_factory=list)
    thr_spike_amp: float = 0.0
    thr_spike_floor: float = 0.0   # empty_spike_p95 * SPIKE_FLOOR_K, 0 = unused
    thr_spike_source: str = ""     # which term set thr_spike_amp
    thr_still_amp: float = 0.0     # amplitude^2 (quietest post_var_amp)
    thr_still_phase: float = 0.0   # rad^2 (quietest post_var_phase)
    separated: bool = False
    reliable: bool = False
    hardware: dict = field(default_factory=dict)      # reference signature
    excluded_clips: list = field(default_factory=list)  # hardware mismatches
    units: dict = field(default_factory=dict)         # what each threshold means
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(text: str) -> "CalibrationProfile":
        d = json.loads(text)
        # tolerate older files missing new keys
        known = {f for f in CalibrationProfile.__dataclass_fields__}
        return CalibrationProfile(**{k: v for k, v in d.items() if k in known})


def load_profile(path) -> "CalibrationProfile | None":
    """None when missing/unreadable — caller shows NO CALIB, never defaults."""
    try:
        return CalibrationProfile.from_json(Path(path).read_text())
    except (OSError, ValueError):
        return None


def save_profile(prof: CalibrationProfile, path) -> None:
    Path(path).write_text(prof.to_json() + "\n")


def _log_roll(path: Path, max_bytes: int) -> None:
    """Rotate the decision log once it reaches max_bytes (path -> path.1)."""
    try:
        if path.stat().st_size < max_bytes:
            return
    except OSError:
        return
    backup = path.with_name(path.name + ".1")
    try:
        backup.unlink(missing_ok=True)
        path.rename(backup)
    except OSError:
        pass


def log_decision(state: str, *, spike_mag=None, post_var_amp=None,
                 post_var_phase=None, pre_var_phase=None, latch_count=None,
                 latch_miss=None, alarm_fired=None, source: str = "detect",
                 path=None, max_bytes: int = LOG_MAX_BYTES) -> None:
    """Append one JSONL record per decision (mattress-case forensics).

    Every detect() and FallLatch.update() call lands here; timestamps +
    the raw numbers show why a state was chosen. Never raises — a full
    disk must not stall the live feed.
    """
    import math

    def _num(x):
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        return round(x, 6) if math.isfinite(x) else None

    rec = {
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "source": source, "state": state,
        "spike_mag": _num(spike_mag),
        "post_var_amp": _num(post_var_amp),
        "post_var_phase": _num(post_var_phase),
        "pre_var_phase": _num(pre_var_phase),
        "latch_count": None if latch_count is None else int(latch_count),
        "latch_miss": None if latch_miss is None else int(latch_miss),
        "alarm_fired": None if alarm_fired is None else bool(alarm_fired),
    }
    p = Path(path) if path is not None else LOG_PATH
    _log_roll(p, max_bytes)
    try:
        with open(p, "a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except OSError:
        pass


def amplitude_signal(csi, top_k: int = TOP_K_DEFAULT):
    """Complex (n_frames, n_sub) -> 1D amplitude aggregate.

    Same null mask as csi_core.py:190 (amp.mean >= 2); rank kept
    subcarriers by temporal variance, mean the top-k per frame.
    Returns (signal_1d, kept_indices).
    """
    import numpy as np

    csi = np.asarray(csi)
    amp = np.abs(csi)
    keep = amp.mean(axis=0) >= 2
    idx = [i for i, k in enumerate(keep) if k]
    if not idx:
        return np.zeros(len(csi)), []
    A = amp[:, idx]
    var = A.var(axis=0)
    order = sorted(range(A.shape[1]), key=lambda j: var[j], reverse=True)
    k = max(1, min(top_k, A.shape[1]))
    sel = sorted(order[:k])
    return A[:, sel].mean(axis=1), [idx[j] for j in sel]


def step_from_signal(sig, rate_hz: float = RATE_HZ_DEFAULT,
                     lo: int | None = None, hi: int | None = None,
                     half_secs: float = STEP_SECS):
    """The one spike measurement: largest 0.1 s mean-level step.

    step(j) = |mean(sig[j-w:j]) - mean(sig[j:j+w])|, w = half_secs*rate.
    j (first frame after the change) is bounded by [lo, hi] inclusive;
    None = the whole signal. Rate-derived w makes the metric rate-invariant.
    Returns (idx, magnitude in amplitude units).
    """
    import numpy as np

    sig = np.asarray(sig, dtype=float)
    w = max(2, int(round(float(half_secs) * float(rate_hz))))
    n = len(sig)
    if n < 2 * w + 1:
        return 0, 0.0
    cs = np.concatenate(([0.0], np.cumsum(sig)))
    a = w if lo is None else max(w, int(lo))
    b = n - w if hi is None else min(n - w, int(hi))
    if b < a:
        return 0, 0.0
    js = np.arange(a, b + 1)
    left = (cs[js] - cs[js - w]) / w
    right = (cs[js + w] - cs[js]) / w
    mags = np.abs(right - left)
    i = int(np.argmax(mags))
    return int(js[i]), float(mags[i])


def _quietest_var(x, w: int):
    """Quietest w-frame variance of 1D x -> (start idx, variance)."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    n = len(x) - int(w) + 1
    if n < 1:
        return None, float("inf")
    cs = np.concatenate(([0.0], np.cumsum(x)))
    cs2 = np.concatenate(([0.0], np.cumsum(x * x)))
    mean = (cs[w:] - cs[:n]) / w
    var = np.maximum((cs2[w:] - cs2[:n]) / w - mean * mean, 0.0)
    i = int(np.argmin(var))
    return i, float(var[i])


def _quietest_phase(seg, w: int):
    """Quietest w-frame phase variance -> (start idx, rad^2)."""
    import numpy as np

    from csi_core import feature_series

    try:
        fm = feature_series(seg, W=int(w))["mean"]
    except Exception:
        return None, float("inf")
    if not len(fm):
        return None, float("inf")
    i = int(np.argmin(fm))
    return i, float(fm[i])


def measure_window(csi, top_k: int = TOP_K_DEFAULT,
                   rate_hz: float = RATE_HZ_DEFAULT, *,
                   step_secs: float = STEP_SECS,
                   still_secs: float = STILL_SECS,
                   settle_secs: float = SETTLE_SECS,
                   post_secs: float = POST_SECS_DEFAULT,
                   pre_secs: float = PRE_SECS,
                   j_lo: int | None = None, j_hi: int | None = None):
    """Shared live/calibration measurement over one window of frames.

    Spike is the 0.1 s step. Stillness is the quietest 0.3 s sub-window in
    [step+0.3 s, step+2.0 s] (truncated to the frames available); amp and
    phase each pick their own quietest sub-window (thresholds are
    per-channel). The pre-gate is the same shape mirrored before the step.
    post_ok/pre_ok say whether at least one full sub-window existed.

    j_lo/j_hi restrict where the step may sit (calibration's MARK span).
    Everything else is identical to live, which is what makes the
    calibration numbers comparable to detect().
    """
    import numpy as np

    sig, _ = amplitude_signal(csi, top_k)
    n = len(sig)
    j, spike = step_from_signal(sig, rate_hz, j_lo, j_hi, step_secs)
    w_still = max(2, int(round(still_secs * rate_hz)))
    settle = max(1, int(round(settle_secs * rate_hz)))

    post_lo = j + settle
    post_hi = min(n, max(post_lo, j + int(round(post_secs * rate_hz))))
    post_ok = post_hi - post_lo >= w_still
    amp = phase = float("inf")
    amp_at = phase_at = None
    if post_ok:
        amp_at, amp = _quietest_var(sig[post_lo:post_hi], w_still)
        phase_at, phase = _quietest_phase(
            np.asarray(csi)[post_lo:post_hi], w_still)

    pre_hi = max(0, j - settle)
    pre_lo = max(0, j - max(settle, int(round(pre_secs * rate_hz))))
    pre_ok = pre_hi - pre_lo >= w_still
    pre_phase = float("inf")
    if pre_ok:
        _i, pre_phase = _quietest_phase(np.asarray(csi)[pre_lo:pre_hi],
                                        w_still)

    return {"spike_idx": int(j), "spike_mag": float(spike),
            "post_var_amp": float(amp), "post_var_phase": float(phase),
            "pre_var_phase": float(pre_phase),
            "post_ok": bool(post_ok), "pre_ok": bool(pre_ok),
            "post_amp_at": amp_at, "post_phase_at": phase_at,
            "pre_lo": pre_lo, "pre_hi": pre_hi,
            "post_lo": post_lo, "post_hi": post_hi}


def detect(frames, profile: "CalibrationProfile | None",
           top_k: int | None = None):
    """Single-window decision. frames: complex (n, sub) array.

    Returns (state, info dict). Never raises on short/empty input —
    returns INCOMPLETE. profile None -> NO_CALIB (no constants, ever).
    Every decision is logged to stat_fall_log.jsonl (Bug-3).
    """
    import numpy as np

    def _decide(state, info):
        # one exit point: no decision path can skip the log
        log_decision(state, spike_mag=info.get("spike_mag"),
                     post_var_amp=info.get("post_var_amp"),
                     post_var_phase=info.get("post_var_phase"),
                     pre_var_phase=info.get("pre_var_phase"))
        return state, info

    if profile is None:
        return _decide(STATE_NO_CALIB, {"reason": "no calibration profile"})
    k = top_k or profile.top_k
    m = np.asarray(frames)
    if len(m) < MIN_FRAMES:
        return _decide(STATE_INCOMPLETE,
                       {"reason": f"need >={MIN_FRAMES} frames"})
    r = measure_window(
        m, k, profile.rate_hz,
        step_secs=profile.step_secs, still_secs=profile.still_secs,
        settle_secs=profile.settle_secs, post_secs=profile.post_secs,
        pre_secs=profile.pre_secs)
    spike_mag = r["spike_mag"]
    if spike_mag < profile.thr_spike_amp:
        return _decide(STATE_NONE, {"spike_mag": spike_mag,
                                    "thr": profile.thr_spike_amp})
    if not r["post_ok"]:
        return _decide(STATE_INCOMPLETE,
                       {"spike_mag": spike_mag,
                        "reason": "spike inside last post window"})
    info = {"spike_mag": spike_mag, "spike_idx": r["spike_idx"],
            "post_var_amp": r["post_var_amp"],
            "post_var_phase": r["post_var_phase"]}
    # quiet-before gate (Bug-4): a fall is quiet -> spike -> quiet. The
    # pre-gate is the same quietest-sub-window shape mirrored before the
    # step; the live buffer may be too short to hold one (then it is
    # skipped, never guessed).
    quiet_thr = float(profile.empty_var_p95) * 1.5
    if quiet_thr <= 0:
        # no empty/ clips in this profile: fall back to the still
        # threshold, the same empty_p95*1.5 value once empty clips
        # exist (calibrate(): thr_still_phase)
        quiet_thr = float(profile.thr_still_phase)
    if quiet_thr > 0 and r["pre_ok"]:
        pre_var_phase = r["pre_var_phase"]
        info["pre_var_phase"] = pre_var_phase
        if not (pre_var_phase < quiet_thr):
            info["quiet_before"] = False
            return _decide(STATE_NONE, info)
        info["quiet_before"] = True
    amp_still = r["post_var_amp"] <= profile.thr_still_amp
    ph_still = r["post_var_phase"] <= profile.thr_still_phase
    info["amp_still"] = bool(amp_still)
    info["phase_still"] = bool(ph_still)
    if amp_still and ph_still:
        return _decide(STATE_FALL, info)
    if amp_still or ph_still:
        return _decide(STATE_LIKELY, info)
    # spike with continued motion = evidence AGAINST a fall (WiSense
    # returns POSSIBLE here — we return NONE by design).
    return _decide(STATE_NONE, info)


class FallLatch:
    """Hysteresis shared by Tk + phone: 2 consecutive FALL to raise,
    4 consecutive NONE/LIKELY to clear, 2.5 s duplicate-alarm cooldown.
    The cooldown dies with the latch: once cleared, the next FALL counts
    immediately. INCOMPLETE is a true hold: no hit, no miss, no latch
    change. LIKELY never latches — marker only."""

    def __init__(self, require: int = 2, clear: int = 4, cooldown_s: float = 2.5):
        self.require = require
        self.clear = clear
        self.cooldown_s = cooldown_s
        self.hit = 0
        self.miss = 0
        self.alarm = False
        self._cool_until = 0.0

    def update(self, state: str, now: float | None = None, info=None) -> bool:
        import time

        now = time.monotonic() if now is None else now

        def _done():
            info_ = info or {}
            log_decision(state, spike_mag=info_.get("spike_mag"),
                         post_var_amp=info_.get("post_var_amp"),
                         post_var_phase=info_.get("post_var_phase"),
                         pre_var_phase=info_.get("pre_var_phase"),
                         latch_count=self.hit, latch_miss=self.miss,
                         alarm_fired=self.alarm, source="latch")
            return self.alarm

        if state == STATE_INCOMPLETE:
            # true hold (Bug-1): spike may still sit inside the trailing
            # post window — keep streak and alarm exactly as they are
            return _done()
        if state == STATE_FALL and now >= self._cool_until:
            self.hit += 1
            self.miss = 0
        elif state == STATE_FALL:
            return _done()  # in cooldown: hold current alarm state
        else:
            self.miss += 1
            self.hit = 0
        if not self.alarm and self.hit >= self.require:
            self.alarm = True
            self._cool_until = now + self.cooldown_s
        elif self.alarm and self.miss >= self.clear:
            self.alarm = False
            self._cool_until = 0.0  # re-arm: a cleared latch counts FALLs immediately
        return _done()


def _window_vars(sig, w: int):
    """Sliding-window variances of a 1D signal (same statistic as post_var_amp)."""
    import numpy as np

    w = max(3, int(w))
    if len(sig) < w:
        return []
    return [float(np.var(sig[i:i + w])) for i in range(len(sig) - w + 1)]


def _clip_hardware(path) -> dict | None:
    """Channel/bandwidth/subcarriers/rate from every CSI_DATA header.

    Header fields only (no CSI parse). Rate is the median local_timestamp
    delta over the whole clip, so a short stall or one corrupt stamp cannot
    swing it the way a first-64-frames estimate did. None when unreadable.
    """
    import csv
    from io import StringIO

    import numpy as np

    ch = bw = nsub = None
    ts = []
    try:
        with open(path) as f:
            for line in f:
                i = line.find("CSI_DATA")
                if i == -1:
                    continue
                try:
                    row = next(csv.reader(StringIO(line[i:].strip())))
                    if ch is None:  # header fields are constant per clip
                        bw = int(row[7])
                        ch = int(row[16])
                        nsub = int(row[-3]) // 2  # len: 25-col legacy or 28-col gain rows
                    ts.append(int(row[18]))
                except (ValueError, IndexError):
                    continue
    except OSError:
        return None
    if ch is None or nsub is None:
        return None
    d = np.diff(np.asarray(ts, dtype=float))
    d = d[d > 0]
    rate = float(1e6 / np.median(d)) if len(d) else 0.0
    return {"channel": ch, "bandwidth": bw, "subcarriers": nsub,
            "rate": round(rate, 1)}


def _same_hardware(a: dict, ref: dict) -> bool:
    """Same radio setup: channel/bw/subcarriers equal, rate within RATE_TOL."""
    if (a["channel"], a["bandwidth"], a["subcarriers"]) != (
            ref["channel"], ref["bandwidth"], ref["subcarriers"]):
        return False
    if ref["rate"] <= 0:
        return True
    return abs(a["rate"] - ref["rate"]) / ref["rate"] <= RATE_TOL


def _scan_measurement(m, prof: "CalibrationProfile", spans=None,
                      prefer_labels: set | None = None):
    """Best live-shaped measurement over a clip.

    Replays the live loop offline: trailing 1.5 s windows at the 0.25 s
    poll cadence, each measured with measure_window(). With MARK spans the
    step must fall inside a span (the strongest such measurement wins);
    without spans the whole clip is scanned. Windows are the same shape
    live sees, so top-k ranking and stillness use the same frames.
    """
    import numpy as np

    m = np.asarray(m)
    n = len(m)
    L = min(n, max(MIN_FRAMES, int(round(BUF_SECS * prof.rate_hz))))
    stride = max(1, int(round(POLL_SECS * prof.rate_hz)))
    lead = max(1, int(round((prof.settle_secs + prof.still_secs
                             + POLL_SECS) * prof.rate_hz)))
    spans = list(spans or [])
    # MARK labels are advisory: folder class wins, so a fall/ clip marked
    # 'walk' is still a fall. Prefer the primary label, else any span.
    pick = [s for s in spans
            if prefer_labels and s[0].strip().lower() in prefer_labels]
    if not pick:
        pick = spans

    jobs = []
    if pick:
        for label, s, e in pick:
            s = max(0, min(int(s), n - 1))
            e = n if e is None else min(int(e), n)
            if e <= s:
                continue
            last = min(n, e + lead)
            for end in range(min(n, s + lead), last + 1, stride):
                jobs.append((end, label, s, e))
    else:
        first = min(n, L)
        ends = list(range(first, n + 1, stride))
        if n not in ends:
            ends.append(n)
        jobs = [(end, None, 0, n) for end in ends]

    rows = []
    for end, label, s, e in jobs:
        lo = max(0, end - L)
        if end - lo < MIN_FRAMES:
            continue
        j_lo = j_hi = None
        if label is not None:
            j_lo = max(0, s - lo)
            j_hi = max(j_lo, (e - lo) - 1)
        r = measure_window(
            m[lo:end], prof.top_k, prof.rate_hz,
            step_secs=prof.step_secs, still_secs=prof.still_secs,
            settle_secs=prof.settle_secs, post_secs=prof.post_secs,
            pre_secs=prof.pre_secs, j_lo=j_lo, j_hi=j_hi)
        if not r["post_ok"]:
            continue
        abs_j = lo + r["spike_idx"]
        if label is not None and not (s <= abs_j < e):
            continue
        r.update(win_lo=lo, win_hi=end, abs_j=abs_j,
                 in_mark=label is not None, mark_label=label)
        rows.append(r)
    if not rows:
        return None
    return max(rows, key=lambda r: r["spike_mag"])


def _clip_measurement(path, prof: "CalibrationProfile",
                      prefer_labels: set | None):
    """Per-clip (spike_mag, post_var_amp, post_var_phase, in_mark bool).

    The clip's class comes from its folder (calibrate()); MARK labels are
    advisory only. See _scan_measurement() for the window shape.
    """
    from csi_core import mark_spans, parse_log

    m, _skipped, marks = parse_log(str(path))
    if len(m) < MIN_FRAMES:
        return None
    r = _scan_measurement(m, prof, mark_spans(marks), prefer_labels)
    if r is None:
        return None
    r["n_sub"] = int(m.shape[1]) if len(m) else 0
    r["n_frames"] = int(len(m))
    return r


def calibrate(data_dir, mark_label: str = "fall",
              top_k: int = TOP_K_DEFAULT, post_secs: float = POST_SECS_DEFAULT,
              rate_hz: float | None = None, accept_event_fallback: bool = True,
              hardware: str = "exclude"):
    """Measure fall/adl/empty folders -> (profile, details).

    The clip's class comes from its FOLDER (fall/, adl/, empty/), never
    from its MARK label; labels only pick which span to measure and are
    advisory. mark_label/accept_event_fallback choose the preferred span
    label inside fall/ (default: 'fall' or 'event').

    rate_hz None measures the median clip rate; a >10% spread between
    clips is warned about. The same measure_window() used live produces
    every clip number, so thresholds are in live units.

    hardware: 'exclude' (default) drops clips whose channel/bandwidth/
    subcarrier count/rate differ from the majority and reports them;
    'reject' raises instead; 'off' keeps the old silent blending.

    When fall/ is empty the legacy HT40 corpus in fall_legacy/ is used
    (warned + hardware-gated), so the live detector stays testable until
    new HT20 fall clips exist. It is never blended with fall/ clips.
    """
    import numpy as np
    from collections import Counter

    from csi_core import feature_series, parse_log

    root = Path(data_dir)
    wants = {mark_label.strip().lower()}
    if accept_event_fallback:
        wants.add("event")
    details = {"fall": [], "adl": [], "empty": [], "warnings": [],
               "empty_var_all": [], "empty_amp_p95": 0.0,
               "hardware": {}, "excluded": []}

    def logs(sub):
        d = root / sub
        return sorted(d.glob("*.log")) if d.is_dir() else []

    paths = {k: logs(k) for k in ("fall", "adl", "empty")}
    legacy_used = False
    if not paths["fall"]:
        # fall/ is clean until new HT20 falls arrive: use the regression
        # corpus alone (never mixed) so the detector is still testable
        paths["fall"] = logs("fall_legacy")
        legacy_used = bool(paths["fall"])
        if legacy_used:
            details["warnings"].append(
                f"fall/ empty — calibrated on {len(paths['fall'])} legacy "
                "HT40 clip(s) from fall_legacy/ (not mixed with fall/)")

    # --- hardware gate: one room, one radio setup -------------------
    hw = {}
    for ps in paths.values():
        for p in ps:
            v = _clip_hardware(p)
            if v is not None:
                hw[p] = v
    # rate: measured from the clips unless the caller overrides it. Warn
    # on a >10% spread (hardware gate may exclude the outliers later).
    rates = [v["rate"] for v in hw.values() if v["rate"] > 0]
    if rate_hz is None or rate_hz <= 0:
        rate_hz = float(np.median(rates)) if rates else RATE_HZ_DEFAULT
        details["warnings"].append(
            f"rate measured from clips: {rate_hz:.1f} Hz")
    if len(rates) >= 2:
        med = float(np.median(rates))
        spread = (max(rates) - min(rates)) / med if med > 0 else 0.0
        if spread > RATE_TOL:
            details["warnings"].append(
                f"clip rates disagree {min(rates):.1f}-{max(rates):.1f} Hz "
                f"({spread * 100:.0f}% > {RATE_TOL * 100:.0f}%)")
    post_frames = max(8, int(round(post_secs * rate_hz)))
    w_still = max(2, int(round(STILL_SECS * rate_hz)))
    metric = CalibrationProfile(
        rate_hz=rate_hz, top_k=top_k, post_secs=post_secs,
        post_frames=post_frames, step_secs=STEP_SECS,
        still_secs=STILL_SECS, settle_secs=SETTLE_SECS, pre_secs=PRE_SECS)
    excluded = {}
    if hardware != "off" and hw:
        def key(v):
            return (v["channel"], v["bandwidth"], v["subcarriers"],
                    int(round(v["rate"] / 10.0)))

        # majority signature wins; fall_legacy/ is only used when fall/ is
        # empty, so a real HT20 corpus always becomes the reference
        ref_key = Counter(key(v) for v in hw.values()).most_common(1)[0][0]
        counts = Counter(key(v) for v in hw.values()).most_common(2)
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            raise ValueError(
                f"mixed hardware in {root}: no majority signature "
                f"({counts[0][1]} clips of {counts[0][0]} vs "
                f"{counts[1][1]} of {counts[1][0]}); separate the folders "
                "or pass hardware='off'.")
        ref = next(v for v in hw.values() if key(v) == ref_key)
        details["hardware"] = dict(ref)
        for p, v in hw.items():
            if not _same_hardware(v, ref):
                excluded[p] = {
                    "file": p.name, "folder": p.parent.name,
                    "channel": v["channel"], "bandwidth": v["bandwidth"],
                    "subcarriers": v["subcarriers"], "rate": v["rate"],
                    "reason": (f"reference ch{ref['channel']} "
                               f"bw{ref['bandwidth']} "
                               f"{ref['subcarriers']}sc {ref['rate']}Hz")}
        if excluded and hardware == "reject":
            lines = "\n".join(
                f"  {e['folder']}/{e['file']}: ch{e['channel']} "
                f"bw{e['bandwidth']} {e['subcarriers']}sc {e['rate']}Hz"
                for e in excluded.values())
            raise ValueError(
                f"mixed hardware in {root} (reference ch{ref['channel']} "
                f"bw{ref['bandwidth']} {ref['subcarriers']}sc "
                f"{ref['rate']}Hz); {len(excluded)} clip(s) differ:\n"
                f"{lines}\nMove them out or pass hardware='exclude'.")
        details["excluded"] = [excluded[p] for p in sorted(excluded, key=str)]
        if excluded:
            details["warnings"].append(
                f"hardware gate: excluded {len(excluded)} clip(s) not matching "
                f"ch{ref['channel']} bw{ref['bandwidth']} "
                f"{ref['subcarriers']}sc {ref['rate']}Hz")
        paths = {k: [p for p in ps if p not in excluded]
                 for k, ps in paths.items()}

    # empty: two quiet distributions, kept in their own units.
    # phase -> rad^2 (feature_series mean) drives thr_still_phase and the
    # quiet-before gate; amplitude -> amplitude^2 window variance drives
    # thr_still_amp. Deriving both from the phase p95 (old bug) put
    # thr_still_amp at ~1.5 amplitude^2 and no fall could ever pass.
    empty_vars = []
    empty_amp_vars = []
    empty_spikes = []
    n_sub_seen = set()
    for p in paths["empty"]:
        m, _s, _mk = parse_log(str(p))
        if len(m) < MIN_FRAMES:
            details["warnings"].append(f"empty/{p.name}: too short, skipped")
            continue
        n_sub_seen.add(int(m.shape[1]))
        try:
            fm = feature_series(m, W=w_still)["mean"]
            empty_vars.extend([float(v) for v in fm])
        except Exception as e:
            details["warnings"].append(f"empty/{p.name}: feat failed ({e})")
            continue
        sig, _ = amplitude_signal(m, top_k)
        if len(sig) >= 2:
            r = _scan_measurement(m, metric)
            if r is not None:
                empty_spikes.append(r["spike_mag"])
            empty_amp_vars.extend(_window_vars(sig, w_still))
        details["empty"].append({"file": p.name, "n": int(len(m))})
    if empty_vars:
        ev = np.array(empty_vars)
        e_mean, e_std, e_p95 = float(ev.mean()), float(ev.std()), float(np.percentile(ev, 95))
    else:
        e_mean = e_std = e_p95 = 0.0
    e_amp_p95 = (float(np.percentile(empty_amp_vars, 95))
                 if empty_amp_vars else 0.0)
    e_spike_p95 = float(np.percentile(empty_spikes, 95)) if empty_spikes else 0.0
    details["empty_var_all"] = [e_mean, e_std, e_p95]
    details["empty_amp_p95"] = e_amp_p95

    def measure_folder(sub):
        out = []
        advisory = 0
        for p in paths[sub]:
            prefer = wants if sub == "fall" else None
            r = _clip_measurement(p, metric, prefer)
            if r is None:
                details["warnings"].append(f"{sub}/{p.name}: unmeasurable, skipped")
                continue
            if (sub == "fall" and r["in_mark"]
                    and r["mark_label"].strip().lower() not in wants):
                advisory += 1
            n_sub_seen.add(r["n_sub"])
            r["file"] = p.name
            out.append(r)
            details[sub].append(r)
        if advisory:
            details["warnings"].append(
                f"{sub}/: {advisory} clip(s) used a non-'{mark_label}' MARK "
                "label — folder class wins (MARK is advisory)")
        return [o["spike_mag"] for o in out], out

    fall_spikes, fall_rows = measure_folder("fall")
    adl_spikes, adl_rows = measure_folder("adl")

    # spike threshold from YOUR data, then the empty-burst floor.
    # floor = empty_spike_p95 * SPIKE_FLOOR_K; 0 when no empty/ clips,
    # so fall-only data keeps exactly the old behaviour.
    if fall_spikes and adl_spikes and max(adl_spikes) < min(fall_spikes):
        thr_spike = (max(adl_spikes) + min(fall_spikes)) / 2.0
        separated = True
        source = "gap-midpoint"
    elif fall_spikes and adl_spikes:
        thr_spike = (float(np.median(adl_spikes)) + float(np.median(fall_spikes))) / 2.0
        separated = False
        source = "median-midpoint"
    elif fall_spikes:
        thr_spike = float(np.percentile(fall_spikes, 10))
        separated = False
        source = "fall-p10"
    else:
        thr_spike = 0.0
        separated = False
        source = "none"
    spike_floor = e_spike_p95 * SPIKE_FLOOR_K if e_spike_p95 > 0 else 0.0
    if thr_spike > 0 and spike_floor > thr_spike:
        thr_spike = spike_floor
        source = f"empty-spike-p95*{SPIKE_FLOOR_K:g}"
    if spike_floor and fall_spikes and spike_floor > min(fall_spikes):
        details["warnings"].append(
            f"empty spike floor {spike_floor:.2f} > min fall spike "
            f"{min(fall_spikes):.2f} — "
            f"{sum(1 for v in fall_spikes if v < spike_floor)} fall clip(s) "
            "cannot fire")

    # still thresholds stay in their own units — never mix them
    thr_still_amp = (e_amp_p95 * 1.5) if e_amp_p95 > 0 else 0.0
    thr_still_phase = (e_p95 * 1.5) if e_p95 > 0 else 0.0
    # cross-check stillness against fall post windows when available
    fpost = [r["post_var_amp"] for r in fall_rows if r["post_var_amp"] < float("inf")]
    fpost_ph = [r["post_var_phase"] for r in fall_rows if r["post_var_phase"] < float("inf")]
    if fpost and thr_still_amp > 0:
        # keep empty-derived threshold; record overlap info only
        details["warnings"].append(
            f"fall post_var_amp median {float(np.median(fpost)):.3f} vs thr {thr_still_amp:.3f}")
    if thr_still_amp <= 0 and fpost:
        # No empty/ clips: provisional still thresholds from fall post
        # windows (p90) so the detector is live-testable. Specificity is
        # UNKNOWN — flagged via reliable=false + notes. Collect empty/
        # clips to replace these with room-derived numbers.
        thr_still_amp = float(np.percentile(fpost, 90))
        details["warnings"].append(
            "no empty/ clips — thr_still_amp provisional (p90 of fall post windows)")
    if thr_still_phase <= 0 and fpost_ph:
        thr_still_phase = float(np.percentile(fpost_ph, 90))
        details["warnings"].append(
            "no empty/ clips — thr_still_phase provisional (p90 of fall post windows)")
    if not fall_rows:
        details["warnings"].append("no fall/ clips — spike threshold is 0, detector cannot fire")
    if not adl_rows:
        details["warnings"].append("no adl/ clips — spike threshold from fall p10 only (specificity unknown)")

    if hardware == "off" and len(n_sub_seen) > 1:
        details["warnings"].append(
            f"mixed subcarrier counts {sorted(n_sub_seen)} — check channel/rate")
    sub = (details["hardware"].get("subcarriers")
           or (sorted(n_sub_seen)[-1] if n_sub_seen else 192))

    notes = ["class from folder; MARK labels advisory",
             f"step {STEP_SECS:g}s; still {STILL_SECS:g}s in {SETTLE_SECS:g}-"
             f"{post_secs:g}s; {BUF_SECS:g}s live window"]
    if legacy_used:
        notes.append("fall/ empty — legacy HT40 corpus used (fall_legacy/)")
    if details["excluded"]:
        notes.append(f"{len(details['excluded'])} clip(s) excluded by hardware gate")
    if not details["empty"]:
        notes.append("PROVISIONAL still thresholds (no empty/ clips)")
    prof = CalibrationProfile(
        created=datetime.now().isoformat(timespec="seconds"),
        rate_hz=rate_hz, top_k=top_k, post_secs=post_secs,
        post_frames=post_frames, step_secs=STEP_SECS,
        still_secs=STILL_SECS, settle_secs=SETTLE_SECS, pre_secs=PRE_SECS,
        subcarriers=int(sub),
        n_fall=len(fall_rows), n_adl=len(adl_rows), n_empty=len(details["empty"]),
        empty_var_mean=e_mean, empty_var_std=e_std, empty_var_p95=e_p95,
        empty_amp_p95=e_amp_p95, empty_spike_p95=e_spike_p95,
        fall_spikes=[float(v) for v in fall_spikes],
        adl_spikes=[float(v) for v in adl_spikes],
        thr_spike_amp=float(thr_spike),
        thr_spike_floor=float(spike_floor),
        thr_spike_source=source,
        thr_still_amp=float(thr_still_amp),
        thr_still_phase=float(thr_still_phase),
        separated=bool(separated),
        reliable=bool(separated and fall_rows and adl_rows and details["empty"]),
        hardware=dict(details["hardware"]),
        excluded_clips=list(details["excluded"]),
        units={"thr_still_amp": ("amplitude^2 (quietest 0.3 s post-window "
                                  "variance)"),
               "thr_still_phase": ("rad^2 (quietest 0.3 s feature_series "
                                   "mean)"),
               "thr_spike_amp": ("amplitude (0.1 s mean-level step of the "
                                 "amplitude aggregate)"),
               "empty_amp_p95": "amplitude^2 (0.3 s window variance)",
               "empty_var_p95": "rad^2 (0.3 s feature_series mean)",
               "empty_spike_p95": "amplitude (0.1 s mean-level step)"},
        notes="; ".join(notes),
    )
    return prof, details
