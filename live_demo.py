#!/usr/bin/env python3
"""Live fall detector demo, driven by models/demo_model.joblib.

Reads CSI from the board's serial port (default /dev/ttyACM0) or replays a
saved .log, slides a 2 s window, and prints FALL DETECTED when the forest
probability passes --thr (default 0.6 from the bundle).

Quiet windows are gated out (motion peak < 2.5 sigma), so an empty room
prints "idle" instead of a verdict. That is the "ignore baseline" rule:
the model compares a fall only against jump / sit / stand.

Usage:
  python3 live_demo.py                      # live, /dev/ttyACM0
  python3 live_demo.py --port /dev/ttyUSB0
  python3 live_demo.py --log dataset/cluttered/fall/ClutteredFall1_*.log
"""
import argparse
import queue
import sys
import time
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from csi_core import Reader, parse_log  # noqa: E402

MODEL = HERE / "models" / "demo_model.joblib"
GATE = 2.5  # sigma of the window's motion peak below which nothing is classified
REFRACTORY = 5.0  # seconds between two banners


def load():
    b = joblib.load(MODEL)
    if b.get("features") != tf.FEATURES:
        sys.exit("demo_model.features != train_fall.FEATURES — retrain with train_demo.py")
    if b.get("post_peak") != tf.POST_PEAK:
        sys.exit("demo_model was built with a different post_peak window — retrain")
    if b.get("win") != tf.WIN or b.get("step") != tf.STEP:
        sys.exit("demo_model was built with a different win/step — retrain")
    if (b.get("format") != tf.DATA_FORMAT
            or b.get("parser_version") != tf.PARSER_VERSION
            or b.get("rate_hz") != tf.RATE_HZ):
        sys.exit("demo_model provenance/rate_hz/format mismatch — retrain with train_demo.py")
    tf.set_rf_n_jobs(b["model"], 1)
    return b


def banner(p):
    print("\n" + "#" * 60)
    print("#" + " F A L L   D E T E C T E D ".center(58) + "#")
    print("#" + f" probability {p:.2f} ".center(58) + "#")
    print("#" * 60 + "\n")


def score(b, S, i):
    """(probability, motion peak) for the window that ends at the newest packet."""
    x = np.array([tf.featurize_window(S, i)])
    col = tf.resolve_pos_col(b["model"], positive=b.get("positive", "fall"),
                             classes=b.get("classes"))
    p = float(b["model"].predict_proba(x)[0][col])
    return p, float(S["score"][i:i + tf.WIN].max())


def show(t, p, peak, thr, last):
    if peak < GATE:
        print(f"{t:6.1f}s  peak={peak:4.1f}  p_fall={p:.2f}  idle")
        return last
    if p > thr and t - last > REFRACTORY:
        banner(p)
        return t
    print(f"{t:6.1f}s  peak={peak:4.1f}  p_fall={p:.2f}  motion")
    return last


def replay(b, path, thr):
    print(f"replay: {path}\nmodel: {MODEL.name}  threshold={thr}")
    m, _skipped, _marks = parse_log(path)
    if len(m) < tf.WIN:
        sys.exit("clip too short")
    S = tf.clip_series(m, b["norm_span"])
    last, best = -1e9, 0.0
    for i in range(0, len(m) - tf.WIN + 1, max(1, tf.STEP // 5)):  # 0.2 s, as live
        p, peak = score(b, S, i)
        if peak >= GATE:
            best = max(best, p)
        last = show(i / b.get("rate_hz", tf.RATE_HZ), p, peak, thr, last)
    print(f"\nmax p_fall = {best:.2f}  verdict: "
          f"{'FALL' if best > thr else 'no fall'}")


def live(b, port, thr):
    r = Reader()
    r.cmds.put(("open", port))
    print(f"live: {port}  model: {MODEL.name}  threshold={thr}\n"
          "ctrl-c to stop")
    t0 = time.monotonic()
    last, opened = -1e9, False
    while True:
        time.sleep(0.2)  # 0.2 s keeps every part of a 2 s fall inside some window
        err = None
        while True:  # Reader reports port state through stats, not .error
            try:
                _n, _rssi, is_open, e, _buf = r.stats.get_nowait()
            except queue.Empty:
                break
            opened = opened or is_open
            err = e or err
        if err:
            sys.exit(f"serial error: {err}")
        frames = r.snapshot(tail=900)
        need = tf.WIN + tf.POST_PEAK[1] + tf.NORM_SPAN
        if len(frames) < need:
            print("waiting for packets..." if opened else
                  "opening port...", end="\r", flush=True)
            continue
        S = tf.clip_series(np.asarray(frames), b["norm_span"])
        # score the window that ended 1.5 s ago: post_peak needs the future
        i = len(S["mean"]) - tf.WIN - tf.POST_PEAK[1]
        p, peak = score(b, S, i)
        last = show(time.monotonic() - t0, p, peak, thr, last)


def main():
    ap = argparse.ArgumentParser(description="live fall-detection demo")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--log", help="replay a saved .log instead of the serial port")
    ap.add_argument("--thr", type=float, help="override the bundle threshold")
    args = ap.parse_args()
    b = load()
    thr = args.thr if args.thr is not None else b.get("live_thr", 0.6)
    if args.log:
        replay(b, args.log, thr)
    else:
        try:
            live(b, args.port, thr)
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
