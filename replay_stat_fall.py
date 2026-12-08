#!/usr/bin/env python3
"""Replay the statistical fall detector over labeled fall clips (no hardware).

Simulates the live loop (csi_recorder.py live_draw / csi_dashboard.py poller):
trailing 150-frame window (csi_recorder.py:843, csi_dashboard.py:58), one
detect() + FallLatch.update() decision per 250 ms of sample time, latch
require from profile.reliable (csi_recorder.py:925). The UI motion gate is
not simulated (it is a UI-configured cascade outside detect()).

The raw state from detect() is fed straight to FallLatch.update(), so this
script reproduces BOTH pre-fix and post-fix caller behaviour unchanged:
older latch builds treat INCOMPLETE as a miss (the old callers mapped it to
STATE_NONE), fixed builds hold it.

Per clip it reports whether the latch raised, and whether that alarm came
before or after the clip's MARK,START (fall event).

Usage:
  python3 replay_stat_fall.py
  python3 replay_stat_fall.py --clips stat_fall_captures/fall_legacy \
      --profile stat_calibration.json --json replay_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import statistical_fall_detection as sf  # noqa: E402
from csi_core import mark_spans, parse_log  # noqa: E402

LIVE_BUF = 150    # trailing frames in both live loops
POLL_SECS = 0.25  # csi_recorder root.after(250) / csi_dashboard sleep(0.25)


def mark_start_frame(marks, labels=("fall",)):
    """First MARK,START packet index for labels (None when absent)."""
    for label, start, _end in mark_spans(marks):
        if label.strip().lower() in labels:
            return int(start)
    return None


def replay_clip(m, prof, step):
    """One live-style pass over a clip; returns list of alarm frame idxs."""
    latch = sf.FallLatch()
    latch.require = 2 if prof.reliable else 3  # mirrors both callers
    alarms = []
    n = len(m)
    for i in range(step - 1, n, step):  # poll i: window ends at frame i
        win = m[max(0, i + 1 - LIVE_BUF):i + 1]
        if len(win) < sf.MIN_FRAMES:
            continue
        st, _info = sf.detect(win, prof)
        fired = latch.update(st, now=(i + 1) / prof.rate_hz)
        if fired:
            alarms.append(i + 1)
    return alarms


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", default=str(HERE / "stat_fall_captures" / "fall"))
    ap.add_argument("--profile", default=str(HERE / "stat_calibration.json"))
    ap.add_argument("--step", type=int, default=0,
                    help="frames per poll (default: 0.25 s * profile.rate_hz)")
    ap.add_argument("--log", default=str(HERE / "stat_fall_replay.jsonl"),
                    help="decision log written by detect()/latch during replay")
    ap.add_argument("--json", default="", help="write full per-clip results here")
    args = ap.parse_args()

    if hasattr(sf, "LOG_PATH"):
        sf.LOG_PATH = Path(args.log)

    prof = sf.load_profile(Path(args.profile))
    if prof is None:
        print(f"no profile at {args.profile}", file=sys.stderr)
        return 1
    step = args.step or max(1, round(POLL_SECS * prof.rate_hz))
    clips = sorted(Path(args.clips).glob("*.log"))
    if not clips and Path(args.clips) == HERE / "stat_fall_captures" / "fall":
        # default folder is clean until new HT20 falls arrive; replay the
        # legacy corpus instead of failing
        clips = sorted((HERE / "stat_fall_captures" / "fall_legacy").glob("*.log"))
    if not clips:
        print(f"no clips in {args.clips}", file=sys.stderr)
        return 1

    print(f"profile={args.profile} rate_hz={prof.rate_hz} "
          f"post={prof.post_secs:.1f}s still={prof.still_secs:.1f}s "
          f"post_frames={prof.post_frames} reliable={prof.reliable} "
          f"thr_spike={prof.thr_spike_amp:.3f} step={step}f "
          f"({step / prof.rate_hz * 1000:.0f} ms) clips={len(clips)}")

    rows = []
    for p in clips:
        m, _skipped, marks = parse_log(str(p))
        start = mark_start_frame(marks)
        if start is None:
            print(f"  {p.name:38s} no MARK,START — skipped")
            continue
        alarms = replay_clip(m, prof, step)
        before = [a for a in alarms if a < start]
        after = [a for a in alarms if a >= start]
        rows.append({"file": p.name, "frames": int(len(m)),
                     "mark_start": start, "alarms": alarms,
                     "before": bool(before), "after": bool(after)})
        if not alarms:
            verdict = "no-alarm"
        elif before and after:
            verdict = "BOTH"
        elif after:
            verdict = "after"
        else:
            verdict = "BEFORE"
        print(f"  {p.name:38s} frames={len(m):5d} mark_start={start:5d} "
              f"alarms={alarms!s:24s} {verdict}")

    n = len(rows)
    after_n = sum(r["after"] for r in rows)
    before_n = sum(r["before"] for r in rows)
    both_n = sum(r["before"] and r["after"] for r in rows)
    none_n = sum(not r["alarms"] for r in rows)
    print()
    print(f"clips with alarm after  MARK,START: {after_n}/{n}")
    print(f"clips with alarm before MARK,START: {before_n}/{n}")
    print(f"  (both before+after: {both_n}, no alarm: {none_n})")

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
        print(f"-> {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
