#!/usr/bin/env python3
"""CSI phase-variance analysis.

Reads an idf.py monitor log (or any .log with CSI_DATA lines, e.g. baseline.log),
extracts per-subcarrier phase, computes sliding-window phase variance,
and saves a line chart. Also reports recording length (device clock),
effective rate, id gaps, and per-mark start/duration/position.

Usage: python3 analyze_csi.py [--packets] [--windowed|--packet|--both] baseline.log [other.log]
  Default X axis is seconds since first packet; --packets restores packet index.
  --windowed (default): sliding-window view only. --packet: per-packet
  mean |Δamp| bars only, unsmoothed. --both: stacked companion views.
  Packet views are single-log only.
"""
import csv
import os
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from csi_core import (feature_series, mark_mono, mark_spans,
                      parse_log as _parse, variance_of)

WINDOW = 20  # sliding-window size in packets (must match csi_core)

# Column roles per esp-csi DATA_COLUMNS_NAMES (verified against live logs).
TS_COL = 18  # local_timestamp: device microseconds
ID_COL = 1   # tx packet counter (gaps = loss or silence)


def _iter_csi_rows(path):
    """Yield parsed CSV rows for exactly the lines csi_core.parse_log accepts.

    Single offline source of truth for row acceptance (mirrors _parse
    line-for-line: MARK skip, CSI_DATA search, JSON + len check, complex
    build). csi_core stays frozen; every offline helper below consumes
    this, so frame indices stay aligned across parsers by construction.
    (A torn line at file start once stretched the whole time axis +7.5s
    for one parser but not the other — never again.)
    """
    import json
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("MARK,"):
                continue
            idx = s.find("CSI_DATA")
            if idx == -1:
                continue
            try:
                row = next(csv.reader(StringIO(s[idx:])))
                raw = json.loads(row[-1])
                if int(row[-3]) != len(raw):
                    continue
                n = len(raw) // 2
                [complex(raw[2 * i + 1], raw[2 * i]) for i in range(n)]
            except Exception:
                continue
            yield row


def _unwrap_interp(t):
    """32-bit device-µs unwrap + NaN interpolation, in place."""
    ok = ~np.isnan(t)
    if ok.sum() > 1:
        v = t[ok]
        d = np.diff(v)
        d = ((d + 2 ** 31) % 2 ** 32) - 2 ** 31
        v = np.concatenate([[v[0]], v[0] + np.cumsum(d)])
        t[ok] = v
        if (~ok).any():
            t[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v)
    return t


def parse_timing(path):
    """Per-accepted-frame (timestamps_us, ids); index i == frame i."""
    ts, ids = [], []
    for row in _iter_csi_rows(path):
        try:
            ts.append(float(int(row[TS_COL])))
        except Exception:
            ts.append(float("nan"))
        try:
            ids.append(int(row[ID_COL]))
        except Exception:
            ids.append(-1)
    return _unwrap_interp(np.array(ts, dtype=float)), np.array(ids,
                                                               dtype=np.int64)


def timing_summary(ts, ids):
    """(span_s, rate_hz, id_gaps). Zeros when too few valid samples."""
    ts = np.asarray(ts, dtype=float)
    ok = np.isfinite(ts)
    if ok.sum() < 2:
        return 0.0, 0.0, 0
    t = ts[ok]
    span_s = float(t[-1] - t[0]) / 1e6
    rate = (ok.sum() - 1) / span_s if span_s > 0 else 0.0
    valid_ids = np.asarray(ids)[ok & (np.asarray(ids) >= 0)]
    gaps = (int(valid_ids[-1] - valid_ids[0] + 1 - len(valid_ids))
            if len(valid_ids) else 0)
    return span_s, rate, max(gaps, 0)


def parse_mark_details(path):
    """MARK lines in file order -> [(kind,label,packets,wall,mono_or_None)]."""
    out = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s.startswith("MARK,"):
                continue
            try:
                _, kind, label, packets, tail = s.split(",", 4)
                wall = tail.split(",mono=")[0]
                out.append((kind, label, int(packets), wall,
                            mark_mono(tail)))
            except ValueError:
                continue
    return out


def packet_deltas(path):
    """Per-packet mean |Δamp| + per-packet X, aligned by construction.

    Single pass with _parse-identical acceptance (same skips, same order),
    capturing amplitude + device-µs alongside — so index i here is frame i
    of csi_core.parse_log output, guaranteed. Offline-only; csi_core frozen.
    delta[i] = mean over kept subcarriers of |amp[i]-amp[i-1]|, delta[0]=0.
    No smoothing: the noise floor is the point. Ragged widths
    (mixed radio modes) truncate to the narrowest. Returns
    (delta, x_seconds, used_time); x falls back to arange when <2 stamps.
    """
    import json
    amps, tss = [], []
    for row in _iter_csi_rows(path):
        raw = json.loads(row[-1])
        n = len(raw) // 2
        amps.append(np.abs(np.array([complex(raw[2 * i + 1], raw[2 * i])
                                     for i in range(n)], dtype=complex)))
        try:
            tss.append(float(int(row[TS_COL])))
        except Exception:
            tss.append(float("nan"))
    if not amps:
        return np.array([]), np.array([]), False
    try:
        A = np.array(amps)
    except ValueError:
        w = min(len(a) for a in amps)
        A = np.array([a[:w] for a in amps])
    keep = A.mean(axis=0) >= 2  # same null-subcarrier rule as feature_series
    if keep.sum() == 0:
        return np.zeros(len(A)), np.arange(len(A), dtype=float), False
    delta = np.concatenate([[0.0],
                            np.abs(np.diff(A[:, keep], axis=0)).mean(axis=1)])
    t = _unwrap_interp(np.array(tss, dtype=float))
    if (~np.isnan(t)).sum() < 2:
        return delta, np.arange(len(delta), dtype=float), False
    return delta, (t - t[0]) / 1e6, True


def parse_log(path):
    frames, skipped, marks = _parse(path)
    if len(frames) == 0:
        sys.exit(f"No valid CSI_DATA lines in {path}")
    print(f"parsed {len(frames)} packets, skipped {skipped} bad lines, "
          f"{len(marks)} marks")
    return frames


def variance_series(path):
    return variance_of(parse_log(path))


def main():
    raw = sys.argv[1:]
    use_packets = "--packets" in raw
    mode = "windowed"
    if "--both" in raw or "--per-packet" in raw:  # --per-packet: legacy alias
        mode = "both"
    elif "--packet" in raw:
        mode = "packet"
    paths = [a for a in raw if not a.startswith("--")]
    if len(paths) not in (1, 2):
        sys.exit(f"Usage: {sys.argv[0]} [--packets] [--windowed|--packet|--both] "
                 f"<csi.log> [other.log]")
    logs = [Path(a) for a in paths]
    series = [(log, variance_series(log)) for log in logs]
    timing = {log: timing_summary(*parse_timing(log)) for log, _ in series}
    for log, var in series:
        span_s, rate, gaps = timing[log]
        print(f"{log.name}: n={len(var)} mean={var.mean():.2f} "
              f"max={var.max():.1f} duty>3={(var > 3).mean() * 100:.0f}% "
              f"duration={span_s:.3f}s ({span_s * 1000:.0f}ms) "
              f"rate={rate:.1f}Hz id_gaps={gaps}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure()
    multi = len(series) > 1
    if mode != "windowed" and multi:
        print("note: packet views are single-log only — compare unchanged")
        mode = "windowed"
    ax_top = plt.subplot(2, 1, 1) if mode == "both" else None
    top_ax = None
    pkt_ax = None
    for log, var in series:
        ax = ax_top if ax_top is not None else plt.gca()
        if multi:
            # overlays keep the mean trace only, for readability
            ax.plot(var, label=f"{log.stem} (mean {var.mean():.2f})")
            continue
        # marks store session packet counts, which equal CSI-line ordinals
        # in the file; var index i covers file packets [i, i+WINDOW)
        _, _, marks = _parse(log)
        ts, _ids = parse_timing(log)
        span_s, rate, _gaps = timing[log]
        n_pkts = len(ts)

        def offset(pkt):
            if not n_pkts:
                return 0.0
            i = min(max(pkt, 0), n_pkts - 1)
            return float(ts[i] - ts[0]) / 1e6

        # Shared X domain (both panels, either mode): device seconds when the
        # stamps are usable, else packet index. Unified acceptance guarantees
        # len(ts) == frame count, so every slice below fits by construction.
        time_ok = (not use_packets and len(ts) >= 2
                   and bool(np.isfinite(np.asarray(ts, dtype=float)).all()))
        if not time_ok and not use_packets:
            print("warning: no usable device timestamps — "
                  "X falls back to packet index")
        xlab = ("Seconds since first packet" if time_ok
                else f"Packet index (window={WINDOW})")

        def sx(pkt):
            if time_ok:
                return offset(pkt)
            return min(max(pkt, 0), max(len(var) - 1, 0))

        # stdout mark details (all modes; pixels stay in their panels).
        open_marks = {}
        for kind, label, packets, wall, mono in parse_mark_details(log):
            if kind != "START":
                continue
            open_marks[label] = (packets, mono)
            pos = packets / max(n_pkts - 1, 1) * 100 if n_pkts else 0
            print(f"  mark START {label}: pkt {packets} "
                  f"({offset(packets):.3f}s in, {pos:.0f}%) wall {wall}"
                  + (f" mono {mono:.3f}" if mono is not None else ""))
        for kind, label, packets, wall, mono in parse_mark_details(log):
            if kind == "END" and label in open_marks:
                sp, sm = open_marks.pop(label)
                d_pkts = packets - sp
                d_s = d_pkts / rate if rate else 0.0
                m = (f" mono-span {mono - sm:.3f}s"
                     if (mono is not None and sm is not None) else "")
                print(f"  mark END {label}: pkt {packets} "
                      f"| duration {d_pkts} pkts = {d_s:.3f}s{m}")
        for label, (sp, _sm) in open_marks.items():
            print(f"  mark {label}: still open since pkt {sp}")

        if mode != "packet":
            # Windowed panel. The W=8 fast trace is longer than the W=20
            # one, so each gets its own X.
            m, _, _ = _parse(log)
            feat = feature_series(m)
            fast8 = feature_series(m, W=8)["max"]
            if time_ok:
                xw = (ts[:len(var)] - ts[0]) / 1e6
                xw8 = (ts[:len(fast8)] - ts[0]) / 1e6
            else:
                xw = np.arange(len(var))
                xw8 = np.arange(len(fast8))
            ax.set_xlabel(xlab)
            ax.plot(xw, var, label=f"{log.stem} mean ({var.mean():.2f})")
            ax.plot(xw, feat["max"], label="max subcarrier",
                    color="orange", linewidth=1)
            ax.plot(xw8, fast8, label="fast max W8",
                    color="purple", linewidth=1)
            ax2 = ax.twinx()
            ax2.plot(xw, feat["amp"], label="amp swing", color="green",
                     linewidth=1, linestyle="--")
            ax2.set_ylabel("Amplitude swing", color="green")
            ax2.tick_params(axis="y", colors="green")
            for label, start, end in mark_spans(marks):
                ax.axvspan(sx(start),
                           sx(end if end is not None else n_pkts - 1),
                           color="green", alpha=0.2)
            _open = {}
            for kind, label, packets, wall, mono in parse_mark_details(log):
                if kind == "START":
                    _open[label] = packets
                    ax.axvline(sx(packets), color="green", linestyle="--",
                               linewidth=1)
                elif kind == "END" and label in _open:
                    del _open[label]
                    ax.axvline(sx(packets), color="green", linestyle=":",
                               linewidth=1)
            for label, sp in _open.items():
                ax.axvline(sx(sp), color="red", linestyle=":", linewidth=1)
            # No legend: trace colors are fixed across all plots (blue mean,
            # orange max, purple fast, green amp) and boxes covered the data.
            # Stats stay labeled in stdout.
            top_ax = ax
        if mode != "windowed":
            # Per-packet bars: raw activity, sharing the X domain so event
            # edges line up with the windowed trace (in --both).
            delta, xp_raw, has_t = packet_deltas(log)
            xp = xp_raw if (has_t and not use_packets) else np.arange(
                len(delta), dtype=float)
            print(f"per-packet mean |Δamp| = {float(np.mean(delta)):.2f} "
                  f"(unsmoothed noise floor)")
            if mode == "both":
                ax.set_xlabel("")  # bottom panel carries the shared label
                axb = plt.subplot(2, 1, 2, sharex=ax)
            else:
                axb = plt.subplot(111)
            pkt_ax = axb
            w = float(np.median(np.diff(xp))) if len(xp) > 1 else 1.0
            axb.bar(xp, delta, width=w, color="C0", alpha=0.7,
                    linewidth=0, label="per-packet |Δamp|")
            med = float(np.median(delta)) if len(delta) else 0.0
            axb.axhline(med, color="gray", linestyle="--", linewidth=1,
                        label=f"median ({med:.2f})")
            for label, start, end in mark_spans(marks):
                axb.axvspan(sx(start),
                            sx(end if end is not None else n_pkts - 1),
                            color="green", alpha=0.2)
            axb.set_ylabel("Mean |Δamp| / packet")
            axb.set_xlabel(xlab)
    if multi:
        plt.xlabel(f"Packet index (window={WINDOW})")
        plt.ylabel("Mean phase variance (rad^2)")
    else:
        # Explicit axes: plt.* would hit the bottom panel when it exists.
        if top_ax is not None:
            top_ax.set_ylabel("Mean phase variance (rad^2)")
    if len(series) == 2:
        (l1, v1), (l2, v2) = series
        plt.title(f"{l1.stem} vs {l2.stem} (ratio {v1.mean() / v2.mean():.1f}x)")
        out = Path("compare_plot.png")
        print(f"ratio {l1.stem}/{l2.stem}: {v1.mean() / v2.mean():.2f}x")
    else:
        log, var = series[0]
        span_s, rate, _gaps = timing[log]
        kind = ("calibration" if log.name.startswith("calib_")
                else log.stem)
        (top_ax if top_ax is not None else pkt_ax).set_title(
            f"{kind}: {len(var) + WINDOW - 1} packets, "
            f"{span_s:.1f}s @ {rate:.0f}Hz")
        out = log.with_name(log.stem + "_plot.png")
    try:
        plt.tight_layout()
    except Exception:
        pass
    if multi:
        # Compare mode still needs its legend (two logs); single-log
        # panels are legend-free by design (see above).
        plt.legend()
    plt.savefig(out, dpi=100)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
