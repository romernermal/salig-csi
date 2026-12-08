#!/usr/bin/env python3
"""Tests for statistical_fall_detection.py — pure logic, no hardware.

Run: python3 tests/test_stat_fall.py  (or pytest tests/)
Covers: threshold math, INCOMPLETE hold, overlap fallback,
continued-motion->NONE (not POSSIBLE), JSON round-trip, latch.
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from statistical_fall_detection import (
    STATE_FALL, STATE_INCOMPLETE, STATE_LIKELY, STATE_NO_CALIB, STATE_NONE,
    CalibrationProfile, FallLatch, _clip_measurement, amplitude_signal,
    calibrate, detect, load_profile, measure_window, save_profile,
    step_from_signal,
)

PASS = []
FAIL = []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(("ok  " if cond else "FAIL") + f" {name} {extra}")


def synth_quiet(n=200, sub=32, noise=0.4, seed=0):
    rng = np.random.default_rng(seed)
    base = 20.0 + rng.normal(0, noise, size=(n, sub))
    return base[:, ::2] + 1j * base[:, 1::2]


def synth_fall(n_pre=100, n_post=100, sub=32, spike=25.0, seed=1):
    rng = np.random.default_rng(seed)
    pre = 20.0 + rng.normal(0, 0.4, size=(n_pre, sub // 2))
    post = 20.0 + spike + rng.normal(0, 0.4, size=(n_post, sub // 2))
    amp = np.vstack([pre, post])
    return amp + 1j * (amp * 0.5)


def make_profile(**kw):
    d = dict(rate_hz=70.0, top_k=8, post_secs=2.0, post_frames=140,
             step_secs=0.1, still_secs=0.3, settle_secs=0.3,
             pre_secs=2.0, subcarriers=16, n_fall=5, n_adl=5, n_empty=3,
             thr_spike_amp=8.0, thr_still_amp=5.0, thr_still_phase=5.0,
             separated=True, reliable=True)
    d.update(kw)
    return CalibrationProfile(**d)


def test_spike_fires_and_quiet_does_not():
    prof = make_profile()
    st, _ = detect(synth_fall(), prof)
    check("fall-shape -> FALL/LIKELY", st in (STATE_FALL, STATE_LIKELY), st)
    st2, _ = detect(synth_quiet(), prof)
    check("quiet -> NONE", st2 == STATE_NONE, st2)


def test_continued_motion_is_none_not_possible():
    # spike then continued large oscillation: must be NONE (WiSense
    # returns POSSIBLE here — we refuse by design).
    prof = make_profile(thr_spike_amp=5.0, thr_still_amp=1.0,
                        thr_still_phase=1.0)
    rng = np.random.default_rng(7)
    pre = 20.0 + rng.normal(0, 0.4, size=(80, 16))
    post = 60.0 + rng.normal(0, 20.0, size=(80, 16))  # keeps moving hard
    amp = np.vstack([pre, post])  # sustained 40-unit level step
    # random-walk phase after the step so PHASE also thrashes (a constant
    # real/imag ratio would pin the angle and fake stillness)
    phase = np.vstack([np.zeros((80, 16)),
                       np.cumsum(rng.choice([-2.0, 2.0], size=(80, 16)),
                                 axis=0)])
    m = amp * np.exp(1j * phase)
    st, info = detect(m, prof)
    check("motion-after-spike -> NONE", st == STATE_NONE,
          f"{st} {info.get('spike_mag', 0):.1f}")


def test_truncated_window_is_incomplete():
    prof = make_profile()
    m = synth_quiet(n=40)  # barely above MIN_FRAMES, spike at end likely
    st, _ = detect(m, prof)
    check("short/truncated -> NONE-or-INCOMPLETE",
          st in (STATE_NONE, STATE_INCOMPLETE), st)
    # sustained step inside the last post window: no full 0.3 s still
    # sub-window exists yet, so the decision must hold, not fire
    m2 = synth_quiet(n=150).copy()
    m2[-10:] = m2[-10:] + 500
    st2, _ = detect(m2, prof)
    check("end-spike -> INCOMPLETE", st2 == STATE_INCOMPLETE, st2)


def test_no_profile_no_constants():
    st, info = detect(synth_fall(), None)
    check("no profile -> NO_CALIB", st == STATE_NO_CALIB, st)


def test_json_roundtrip():
    prof = make_profile()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "prof.json"
        save_profile(prof, p)
        back = load_profile(p)
    check("json round-trip", back is not None
          and back.thr_spike_amp == prof.thr_spike_amp)
    check("missing file -> None", load_profile(Path(td) / "nope.json") is None)


def test_calibrate_overlap_marks_unreliable():
    # fall and adl with identical signals -> overlap -> separated False
    import csi_core
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl", "empty"):
            (root / sub).mkdir()
        q = synth_quiet(n=300)
        # write minimal logs via csi_core-compatible writer
        for sub in ("fall", "adl"):
            for i in range(3):
                p = root / sub / f"{sub}{i}_20260101_000000.log"
                with open(p, "w") as f:
                    for k in range(len(q)):
                        row = (f"CSI_DATA,{k},1a:00:00:00:00:00,-50,11,1,0,1,"
                               f"1,1,0,0,0,0,-98,0,11,2,{1000*k},0,47,1,384,0,"
                               f"\"[{','.join(str(int(v)) for v in [0]*384)}]\"")
                        f.write(row + "\n")
                    f.write(f"MARK,START,{sub},10,2026-01-01T00:00:00\n")
                    f.write(f"MARK,END,{sub},200,2026-01-01T00:00:01\n")
        prof, _d = calibrate(root, mark_label="x-nonexistent")
        check("identical fall/adl -> not separated",
              prof.separated is False and prof.reliable is False,
              f"sep={prof.separated} rel={prof.reliable}")


def test_latch_hysteresis():
    latch = FallLatch(require=2, clear=4, cooldown_s=1000.0)
    check("latch needs 2", latch.update(STATE_FALL, now=0.0) is False)
    check("latch fires on 2nd", latch.update(STATE_FALL, now=0.1) is True)
    check("LIKELY never latches fresh",
          FallLatch().update(STATE_LIKELY, now=0.0) is False)
    l2 = FallLatch(require=1, clear=2, cooldown_s=0.0)
    l2.update(STATE_FALL, now=0.0)
    l2.update(STATE_NONE, now=1.0)
    check("latch clears after misses",
          l2.update(STATE_NONE, now=2.0) is False)


def test_latch_rearms_after_clear():
    # Regression: a 10 s cooldown must not outlive the latch. The old code
    # swallowed FALL until _cool_until, so a real fall after a false alarm
    # never counted.
    latch = FallLatch(require=2, clear=4, cooldown_s=10.0)
    latch.update(STATE_FALL, now=0.0)
    check("latch raises before clear", latch.update(STATE_FALL, now=0.25) is True)
    for k in range(4):
        latch.update(STATE_NONE, now=0.5 + 0.25 * k)
    check("latch clears inside cooldown", latch.alarm is False)
    check("first FALL after clear counts",
          latch.update(STATE_FALL, now=2.0) is False)
    check("cleared latch re-alarms inside old cooldown",
          latch.update(STATE_FALL, now=2.25) is True)


def test_latch_incomplete_is_hold():
    latch = FallLatch(require=2, clear=4, cooldown_s=1000.0)
    latch.update(STATE_INCOMPLETE, now=0.0)
    check("INCOMPLETE alone never counts",
          latch.hit == 0 and latch.miss == 0 and not latch.alarm)
    latch.update(STATE_FALL, now=0.1)
    latch.update(STATE_INCOMPLETE, now=0.2)
    latch.update(STATE_INCOMPLETE, now=0.3)
    check("INCOMPLETE keeps the hit streak",
          latch.hit == 1 and latch.miss == 0)
    check("FALL after INCOMPLETEs still raises",
          latch.update(STATE_FALL, now=0.4) is True)
    l2 = FallLatch(require=1, clear=2, cooldown_s=0.0)
    l2.update(STATE_FALL, now=0.0)
    l2.update(STATE_INCOMPLETE, now=0.1)
    l2.update(STATE_INCOMPLETE, now=0.2)
    check("INCOMPLETE never clears the alarm", l2.alarm is True)


def test_quiet_before_gate():
    # phase-thrashing quiet pre; constant-phase still post, +40 step
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.choice([-2.0, 2.0], size=(80, 16)), axis=0)
    pre = 20.0 * np.exp(1j * walk)
    post = 60.0 + 0.3 * rng.normal(0, 1, size=(60, 16))
    post = post + 1j * post * 0.5
    m = np.vstack([pre, post])
    st_open, _ = detect(m, make_profile(empty_var_p95=1e6))
    check("busy pre passes when gate open",
          st_open in (STATE_FALL, STATE_LIKELY), st_open)
    st_shut, info = detect(m, make_profile(empty_var_p95=0.0,
                                           thr_still_phase=2.0,
                                           thr_still_amp=1e9))
    check("busy pre -> NONE when gate closed",
          st_shut == STATE_NONE and info.get("quiet_before") is False, st_shut)


def test_step_measurement_shared():
    rng = np.random.default_rng(5)
    sig = rng.normal(0, 0.1, 200)
    sig[50:] += 5.0
    sig[100:] += 10.0  # two level steps: +5 @50, +10 more @100
    j, mag = step_from_signal(sig, rate_hz=100)
    check("step_from_signal finds the strongest level change",
          abs(j - 100) <= 1 and abs(mag - 10.0) < 0.4, f"j={j} mag={mag:.3f}")
    j2, mag2 = step_from_signal(sig, rate_hz=100, lo=40, hi=60)
    check("step_from_signal honours the slice",
          abs(j2 - 50) <= 1 and abs(mag2 - 5.0) < 0.3,
          f"j={j2} mag={mag2:.3f}")


def _rate_clip(rate, dur=1.5, sub=16, step_at=0.6):
    """1.5 s deterministic clip: +20 level step and a 10 Hz post ripple."""
    t = np.arange(int(round(dur * rate))) / rate
    amp = np.where(t < step_at, 20.0, 40.0 + 2.0 * np.sin(2 * np.pi * 10 * t))
    csi = np.repeat(amp[:, None], sub, axis=1) * np.exp(1j * 0.3)
    return csi


def test_metric_is_rate_invariant():
    rows = {r: measure_window(_rate_clip(r), top_k=8, rate_hz=r)
            for r in (70.0, 100.0, 130.0)}
    spikes = [rows[r]["spike_mag"] for r in rows]
    stills = [rows[r]["post_var_amp"] for r in rows]
    check("rate: 0.1 s step stays within 10%",
          max(spikes) / min(spikes) < 1.10,
          " ".join(f"{r:g}Hz={v:.2f}" for r, v in zip(rows, spikes)))
    check("rate: quietest 0.3 s still stays within 10%",
          max(stills) / min(stills) < 1.10,
          " ".join(f"{r:g}Hz={v:.2f}" for r, v in zip(rows, stills)))
    check("rate: post region exists at every rate",
          all(rows[r]["post_ok"] for r in rows))


def test_quietest_subwindow_is_selected():
    rate = 100.0
    n = 150
    t = np.arange(n) / rate
    amp = np.where(t < 0.5, 20.0, 40.0)
    phase = np.zeros(n)
    # post region starts at 0.8 s: loud 0.8-1.1 s, quiet 1.1-1.5 s
    loud = (t >= 0.8) & (t < 1.1)
    amp[loud] += np.random.default_rng(4).normal(0, 8.0, loud.sum())
    # phase thrashes early and is pinned late, independently of amplitude
    phase[(t >= 0.8) & (t < 1.1)] = np.cumsum(
        np.random.default_rng(6).choice([-1.5, 1.5], loud.sum()))
    m = amp[:, None] * np.exp(1j * phase[:, None])
    r = measure_window(np.repeat(m, 8, axis=1), top_k=8, rate_hz=rate)
    amp_start = r["post_lo"] + (r["post_amp_at"] or 0)
    ph_start = r["post_lo"] + (r["post_phase_at"] or 0)
    check("quietest amplitude window is in the quiet tail",
          amp_start >= int(1.1 * rate), f"start={amp_start} var={r['post_var_amp']:.2f}")
    check("quietest phase window is in the quiet tail",
          ph_start >= int(1.1 * rate), f"start={ph_start} var={r['post_var_phase']:.2f}")


def test_calibration_live_parity():
    import statistical_fall_detection as sfd
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "fall.log"
        write_csi_log(p, fall_clip(), marks=[("START", "fall", 100),
                                             ("END", "fall", 250)])
        metric = CalibrationProfile(
            rate_hz=100.0, top_k=8, post_secs=2.0, post_frames=200,
            step_secs=0.1, still_secs=0.3, settle_secs=0.3, pre_secs=2.0)
        r = _clip_measurement(p, metric, {"fall"})
        from csi_core import parse_log
        m, _s, _mk = parse_log(str(p))
        live = measure_window(
            m[r["win_lo"]:r["win_hi"]], metric.top_k, metric.rate_hz,
            step_secs=metric.step_secs, still_secs=metric.still_secs,
            settle_secs=metric.settle_secs, post_secs=metric.post_secs,
            pre_secs=metric.pre_secs)
        prof = make_profile(
            rate_hz=100.0, post_secs=2.0, post_frames=200,
            thr_spike_amp=r["spike_mag"] * 0.5,
            thr_still_amp=r["post_var_amp"] + 1e3,
            thr_still_phase=r["post_var_phase"] + 1e3,
            empty_var_p95=1e9)
        old_log = sfd.LOG_PATH
        sfd.LOG_PATH = Path(td) / "log.jsonl"
        try:
            st, info = detect(m[r["win_lo"]:r["win_hi"]], prof)
        finally:
            sfd.LOG_PATH = old_log
    check("calibration and live use the same step",
          abs(r["spike_mag"] - live["spike_mag"]) < 1e-12,
          f"{r['spike_mag']:.6f} vs {live['spike_mag']:.6f}")
    check("calibration and live use the same still windows",
          abs(r["post_var_amp"] - live["post_var_amp"]) < 1e-12
          and abs(r["post_var_phase"] - live["post_var_phase"]) < 1e-12)
    check("detect() reads the same measurement",
          st == STATE_FALL
          and abs(info["spike_mag"] - r["spike_mag"]) < 1e-12
          and abs(info["post_var_amp"] - r["post_var_amp"]) < 1e-12, st)


def test_decision_log_writes_and_rotates():
    import statistical_fall_detection as sfd
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "log.jsonl"
        sfd.log_decision("NONE", path=p, max_bytes=1)
        sfd.log_decision("FALL", path=p, max_bytes=1)
        backup = Path(str(p) + ".1")
        strict = [json.loads(x) for x in p.read_text().splitlines()]
        old = ([json.loads(x) for x in backup.read_text().splitlines()]
               if backup.is_file() else [])
        check("decision log writes strict JSONL",
              strict and strict[0]["state"] == "FALL")
        check("decision log rotates one backup",
              bool(old) and old[0]["state"] == "NONE")


def test_amplitude_signal_ignores_nulls():
    m = synth_quiet()
    m[:, :4] = 0.1 + 0j  # dead subcarriers
    sig, kept = amplitude_signal(m, top_k=8)
    check("null mask drops dead", len(kept) <= m.shape[1] - 4,
          f"kept={len(kept)}")
    check("signal finite", bool(np.all(np.isfinite(sig))))


def write_csi_log(path, csi, bw=0, ts_us=10000, marks=()):
    """Write complex frames as a csi_recv-style log (25-column CSI_DATA)."""
    with open(path, "w") as f:
        for k, row in enumerate(np.asarray(csi)):
            raw = []
            for v in row:
                raw += [int(round(v.real)), int(round(v.imag))]
            f.write(f"CSI_DATA,{k},1a:00:00:00:00:00,-50,11,1,0,{bw},1,1,0,0,0,0,"
                    f"-98,0,11,2,{ts_us * k},0,47,1,{len(raw)},0,"
                    f"\"[{','.join(map(str, raw))}]\"\n")
        for kind, label, pkt in marks:
            f.write(f"MARK,{kind},{label},{pkt},2026-01-01T00:00:00\n")


def empty_room(n=300, sub=16, seed=11, burst=False):
    """Steady amplitude, wild phase: phase p95 >> amplitude p95."""
    rng = np.random.default_rng(seed)
    amp = 20.0 + rng.normal(0, 0.8, size=(n, sub))
    if burst:
        # 0.15 s ambient bang: a level step the new metric can see
        amp[n // 2:n // 2 + 15] += 40.0
    return amp * np.exp(1j * rng.uniform(-np.pi, np.pi, size=(n, sub)))


def fall_clip(n_pre=150, n_post=120, sub=16, seed=12):
    rng = np.random.default_rng(seed)
    amp = np.vstack([20.0 + rng.normal(0, 0.8, size=(n_pre, sub)),
                     60.0 + rng.normal(0, 0.8, size=(n_post, sub))])
    return amp * np.exp(1j * rng.uniform(-np.pi, np.pi, size=amp.shape))


def test_empty_stats_keep_units_separate():
    # Bug 1: phase p95 (rad^2) must never set thr_still_amp (amplitude^2).
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl", "empty"):
            (root / sub).mkdir()
        write_csi_log(root / "empty" / "e0.log", empty_room())
        write_csi_log(root / "fall" / "f0.log", fall_clip(),
                      marks=[("START", "fall", 100), ("END", "fall", 250)])
        write_csi_log(root / "adl" / "a0.log", empty_room(seed=13))
        prof, _d = calibrate(root)
    check("empty amp p95 measured", prof.empty_amp_p95 > 0,
          f"{prof.empty_amp_p95:.3f} amp^2")
    check("empty phase p95 measured", prof.empty_var_p95 > 0,
          f"{prof.empty_var_p95:.3f} rad^2")
    check("thr_still_amp from amplitude p95",
          abs(prof.thr_still_amp - 1.5 * prof.empty_amp_p95) < 1e-9,
          f"{prof.thr_still_amp:.3f}")
    check("thr_still_phase from phase p95",
          abs(prof.thr_still_phase - 1.5 * prof.empty_var_p95) < 1e-9,
          f"{prof.thr_still_phase:.3f}")
    check("still units not mixed", prof.thr_still_amp < prof.thr_still_phase,
          f"amp={prof.thr_still_amp:.3f} phase={prof.thr_still_phase:.3f}")


def test_spike_floor_bounds_empty_bursts():
    # Bug 2: empty_spike_p95 * K raises thr_spike_amp when it is higher.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl", "empty"):
            (root / sub).mkdir()
        write_csi_log(root / "empty" / "e0.log", empty_room(burst=True))
        write_csi_log(root / "fall" / "f0.log", fall_clip(),
                      marks=[("START", "fall", 100), ("END", "fall", 250)])
        write_csi_log(root / "adl" / "a0.log", empty_room(seed=13))
        prof, _d = calibrate(root)
    check("spike floor = 2 * empty p95",
          abs(prof.thr_spike_floor - 2.0 * prof.empty_spike_p95) < 1e-9,
          f"{prof.thr_spike_floor:.3f}")
    check("spike floor raises threshold",
          prof.thr_spike_amp >= prof.thr_spike_floor - 1e-9
          and prof.thr_spike_source.startswith("empty-spike-p95"),
          f"{prof.thr_spike_amp:.3f} from {prof.thr_spike_source}")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl"):
            (root / sub).mkdir()
        write_csi_log(root / "fall" / "f0.log", fall_clip(),
                      marks=[("START", "fall", 100), ("END", "fall", 250)])
        write_csi_log(root / "adl" / "a0.log", empty_room(seed=13))
        prof2, _d = calibrate(root)
    check("no empty/ -> no floor (old behaviour)",
          prof2.thr_spike_floor == 0.0 and prof2.thr_spike_source == "gap-midpoint",
          f"{prof2.thr_spike_amp:.3f} from {prof2.thr_spike_source}")


def test_class_from_folder_not_mark_label():
    # Bug 3: fall/ + MARK walk is still a fall; adl/ + MARK sit still adl.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl", "empty"):
            (root / sub).mkdir()
        write_csi_log(root / "empty" / "e0.log", empty_room())
        write_csi_log(root / "fall" / "f0.log", fall_clip(),
                      marks=[("START", "walk", 100), ("END", "walk", 250)])
        write_csi_log(root / "adl" / "a0.log", empty_room(seed=13),
                      marks=[("START", "sit", 100), ("END", "sit", 250)])
        prof, det = calibrate(root)
    check("fall/ + MARK walk -> fall", prof.n_fall == 1,
          f"n_fall={prof.n_fall}")
    check("fall/ MARK walk span used",
          det["fall"] and det["fall"][0]["in_mark"]
          and det["fall"][0]["mark_label"] == "walk")
    check("adl/ + MARK sit -> adl", prof.n_adl == 1,
          f"n_adl={prof.n_adl}")


def test_hardware_gate_excludes_mismatch():
    # Bug 4: HT40 clip in an HT20 folder is excluded, never blended.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for sub in ("fall", "adl", "empty"):
            (root / sub).mkdir()
        write_csi_log(root / "empty" / "e0.log", empty_room())
        for i in range(2):
            write_csi_log(root / "fall" / f"f{i}.log", fall_clip(seed=20 + i),
                          marks=[("START", "fall", 100), ("END", "fall", 250)])
        write_csi_log(root / "fall" / "old.log", fall_clip(sub=32, seed=30),
                      bw=1, marks=[("START", "fall", 100), ("END", "fall", 250)])
        write_csi_log(root / "adl" / "a0.log", empty_room(seed=13))
        prof, det = calibrate(root)
        check("HT40 clip excluded", prof.n_fall == 2
              and len(prof.excluded_clips) == 1
              and prof.excluded_clips[0]["file"] == "old.log",
              f"n_fall={prof.n_fall} excluded={len(prof.excluded_clips)}")
        check("reference hardware stored",
              prof.hardware.get("bandwidth") == 0
              and prof.hardware.get("subcarriers") == 16,
              str(prof.hardware))
        try:
            calibrate(root, hardware="reject")
            rejected = False
        except ValueError as e:
            rejected = "mixed hardware" in str(e)
        check("hardware=reject refuses the run", rejected)


if __name__ == "__main__":
    test_spike_fires_and_quiet_does_not()
    test_continued_motion_is_none_not_possible()
    test_truncated_window_is_incomplete()
    test_no_profile_no_constants()
    test_json_roundtrip()
    test_calibrate_overlap_marks_unreliable()
    test_latch_hysteresis()
    test_latch_rearms_after_clear()
    test_latch_incomplete_is_hold()
    test_quiet_before_gate()
    test_step_measurement_shared()
    test_metric_is_rate_invariant()
    test_quietest_subwindow_is_selected()
    test_calibration_live_parity()
    test_decision_log_writes_and_rotates()
    test_amplitude_signal_ignores_nulls()
    test_empty_stats_keep_units_separate()
    test_spike_floor_bounds_empty_bursts()
    test_class_from_folder_not_mark_label()
    test_hardware_gate_excludes_mismatch()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED:", FAIL)
        sys.exit(1)
