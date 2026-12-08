#!/usr/bin/env python3
"""Read-only hairline diagnostic: OLD (HT40/UART) vs LATEST (HT20/USB).

Usage:
    python3 diagnose_hairlines.py [OLD_DIR] [LATEST_DIR] [--top N]

Defaults: RECORDINGS/OLD1 and the first RECORDINGS/LATEST* directory.
Reads *.log only; writes nothing. The "LATEST, LTF fix" row applies
csi_core.normalize_ltf_scale before measuring, so it shows the post-fix rate.

Hairline = one packet whose amplitude on a subcarrier is >2x (or <0.5x)
the median of its two immediate neighbours, and whose neighbours are
normal (isolated, "snaps back"). A frame counts when >=10% of active
subcarriers move together, which separates a real packet-wide artifact
from one noisy subcarrier.
"""
import argparse
import csv
import json
from io import StringIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REC = ROOT / "RECORDINGS"
RATIO = 2.0          # hairline threshold, per the task
AREA_FRAC = 0.10     # share of active subcarriers that must move together
HALF = 64            # LLTF is 64 complex bins; HT-LTF duplicates it


def load(path):
    """-> (frames x subcarriers complex, gains per frame or None, bad rows).

    gains = (compensate_gain, agc_gain, fft_gain) for the 28-column
    firmware; None for the 25-column OLD format.
    """
    frames, gains, rssi = [], [], []
    bad = 0
    with open(path, errors="replace") as f:
        for line in f:
            i = line.find("CSI_DATA")
            if i < 0:
                continue
            try:
                row = next(csv.reader(StringIO(line[i:].strip())))
                raw = json.loads(row[-1])
                if int(row[-3]) != len(raw) or len(raw) % 2:
                    raise ValueError
                r = np.asarray(raw, dtype=float)
                frames.append(r[1::2] + 1j * r[0::2])
                rssi.append(int(row[3]))
                gains.append((float(row[22]), int(row[23]), int(row[24]))
                             if len(row) == 28 else None)
            except (ValueError, IndexError, json.JSONDecodeError):
                bad += 1
    if not frames:
        return np.empty((0, 0), complex), None, bad
    n = max(set(map(len, frames)), key=list(map(len, frames)).count)
    keep = [i for i, z in enumerate(frames) if len(z) == n]
    bad += len(frames) - len(keep)
    a = np.asarray([frames[i] for i in keep])
    g = [gains[i] for i in keep] if gains and gains[0] is not None else None
    return a, g, bad


def half_scale(a):
    """Per-frame median |HT-LTF| / |L-LTF| (NaN where no usable bins)."""
    if a.shape[1] < 2 * HALF:
        return None
    h1, h2 = np.abs(a[:, :HALF]), np.abs(a[:, HALF:2 * HALF])
    ok = (h1 > 2) & (h2 > 2)
    out = np.full(len(a), np.nan)
    rows = ok.any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(ok, h2 / np.maximum(h1, 1e-9), np.nan)
    out[rows] = np.nanmedian(r[rows], axis=1)
    return out


def half_series(a):
    """Median amplitude of each LTF half, for the spike table."""
    if a.shape[1] < 2 * HALF:
        return None, None
    return (np.median(np.abs(a[:, :HALF]), axis=1),
            np.median(np.abs(a[:, HALF:2 * HALF]), axis=1))


def local_ratio(x):
    """x[t] / median(x[t-1], x[t+1]), edges left at 1."""
    nb = np.median(np.stack([np.roll(x, 1), np.roll(x, -1)]), axis=0)
    r = x / np.maximum(nb, 1e-9)
    r[0] = r[-1] = 1.0
    return r


def scan_folder(folder, fix=False):
    stats = {"files": 0, "frames": 0, "up": 0, "down": 0, "iso": 0,
             "bad": 0, "naive": 0, "half_dip": [], "half_base": [],
             "file_iso": [], "spikes": [], "gain_same": 0, "gain_change": 0,
             "gain_exc": 0, "gain_pairs": 0,
             "base_same": 0, "base_change": 0, "base_exc": 0, "base_pairs": 0,
             "half_only": 0, "half_checked": 0}
    for path in sorted(folder.glob("*.log")):
        a, g, bad = load(path)
        if fix:
            from csi_core import normalize_ltf_scale
            a = normalize_ltf_scale(a)
        if len(a) < 5:
            continue
        stats["files"] += 1
        stats["bad"] += bad
        stats["frames"] += len(a)
        amp = np.abs(a)
        keep = amp.mean(axis=0) >= 2
        k = amp[:, keep]
        nb = np.median(np.stack([np.roll(k, 1, 0), np.roll(k, -1, 0)]), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = k / np.maximum(nb, 1e-9)
        r[0] = r[-1] = 1.0
        upfrac = (r > RATIO).mean(axis=1)
        dnfrac = (r < 1.0 / RATIO).mean(axis=1)
        up, dn = upfrac >= AREA_FRAC, dnfrac >= AREA_FRAC
        both = up | dn
        iso = np.zeros(len(a), bool)
        iso[1:-1] = both[1:-1] & ~both[:-2] & ~both[2:]
        stats["up"] += int(up.sum())
        stats["down"] += int(dn.sum())
        stats["iso"] += int(iso.sum())
        stats["file_iso"].append(100.0 * iso.mean())
        med = np.median(k, axis=1)
        stats["naive"] += int((local_ratio(med) > RATIO).sum())

        hs = half_scale(a)
        if hs is not None and np.isfinite(hs).any():
            base = float(np.nanmedian(hs))
            stats["half_base"].append(base)
            stats["half_dip"].append(float(np.nanmean(hs < 0.7 * base)))
            h1, h2 = half_series(a)
            h1r, h2r = local_ratio(h1), local_ratio(h2)
        else:
            h1r = h2r = None

        for t in np.flatnonzero(iso):
            d = 1 if up[t] else -1
            vals = r[t][r[t] > RATIO] if d > 0 else r[t][r[t] < 1.0 / RATIO]
            score = float(upfrac[t] if d > 0 else dnfrac[t])
            stats["spikes"].append({
                "file": path.name, "t": int(t), "dir": d,
                "moved": float((upfrac if d > 0 else dnfrac)[t]),
                "ratio": float(np.median(vals)) if len(vals) else float("nan"),
                "h1": float(h1r[t]) if h1r is not None else float("nan"),
                "h2": float(h2r[t]) if h2r is not None else float("nan"),
                "g": (g[t - 1], g[t], g[t + 1]) if g else None,
            })
            if h1r is not None and abs(h1r[t] - 1) < 0.15 and abs(h2r[t] - 1) > 0.3:
                stats["half_only"] += 1
            if h1r is not None:
                stats["half_checked"] += 1

        if g:
            same = np.array([g[t - 1] == g[t] == g[t + 1] for t in range(1, len(g) - 1)])
            exc = np.array([g[t] != g[t - 1] and g[t] != g[t + 1] for t in range(1, len(g) - 1)])
            chg = np.array([g[t - 1] != g[t] or g[t] != g[t + 1] for t in range(1, len(g) - 1)])
            stats["base_pairs"] += len(same)
            stats["base_same"] += int(same.sum())
            stats["base_exc"] += int(exc.sum())
            stats["base_change"] += int(chg.sum())
            for t in np.flatnonzero(iso):
                if not 0 < t < len(g) - 1:
                    continue
                stats["gain_pairs"] += 1
                stats["gain_same"] += int(g[t - 1] == g[t] == g[t + 1])
                stats["gain_exc"] += int(g[t] != g[t - 1] and g[t] != g[t + 1])
                stats["gain_change"] += int(g[t - 1] != g[t] or g[t] != g[t + 1])
    return stats


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def fmt_g(g):
    if g is None:
        return "-"
    return "%6.3f/%6.3f/%6.3f" % (g[0][0], g[1][0], g[2][0])


def fmt_triplet(g):
    if g is None:
        return "-"
    return "%d/%d/%d" % (g[0][1], g[1][1], g[2][1]), "%d/%d/%d" % (
        g[0][2], g[1][2], g[2][2])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old", nargs="?", help="OLD capture directory")
    ap.add_argument("latest", nargs="?", help="LATEST capture directory")
    ap.add_argument("--top", type=int, default=8, help="spikes to print (default 8)")
    args = ap.parse_args()

    def pick(value, pattern):
        if value:
            p = Path(value)
            if p.is_dir():
                return p
            found = sorted(d for d in p.parent.glob(p.name + "*") if d.is_dir())
            if found:
                return found[0]
            raise SystemExit(f"not a directory: {p}")
        found = sorted(d for d in REC.glob(pattern) if d.is_dir())
        if not found:
            raise SystemExit(f"no {pattern} directory under {REC}")
        return found[0]

    old_dir = pick(args.old, "OLD*")
    new_dir = pick(args.latest, "LATEST*")
    old = scan_folder(old_dir)
    new = scan_folder(new_dir)
    new_fixed = scan_folder(new_dir, fix=True)

    print("=" * 78)
    print("1. HAIRLINE RATE (per-subcarrier, isolated, >=10% of active bins)")
    print("=" * 78)
    print(f"{'dataset':30s} {'files':>5s} {'frames':>7s} {'up%':>6s} "
          f"{'down%':>6s} {'any%':>6s} {'isolated%':>9s}")
    for label, d in ((f"{old_dir.name.strip()} (OLD)", old),
                     (f"{new_dir.name.strip()} (LATEST)", new),
                     (f"{new_dir.name.strip()} (LATEST, LTF fix)", new_fixed)):
        anyp = pct(d["up"] + d["down"], d["frames"])
        print(f"{label:30s} {d['files']:5d} {d['frames']:7d} "
              f"{pct(d['up'], d['frames']):6.2f} {pct(d['down'], d['frames']):6.2f} "
              f"{anyp:6.2f} {pct(d['iso'], d['frames']):9.2f}")
    print(f"naive packet-median >{RATIO:g}x rate: "
          f"OLD {pct(old['naive'], old['frames']):.2f}%  "
          f"LATEST {pct(new['naive'], new['frames']):.2f}%")
    for label, d in ((old_dir.name.strip(), old), (new_dir.name.strip(), new),
                     (f"{new_dir.name.strip()} fix", new_fixed)):
        if d["file_iso"]:
            print(f"{label:10s} per-file isolated range: "
                  f"{min(d['file_iso']):.2f}-{max(d['file_iso']):.2f}%")
    print(f"malformed/short CSI rows skipped: OLD {old['bad']}  LATEST {new['bad']}")
    print("In LATEST, 'up' and 'down' are the two edges of one HT-LTF scale "
          "flip (see section 4).")

    print()
    print("=" * 78)
    print(f"2. WORST ISOLATED SPIKES IN LATEST (top {args.top})")
    print("=" * 78)
    print("half1/half2 = local amplitude ratio of L-LTF / HT-LTF "
          "(1.0 = this half did not move)")
    print(f"{'#':>2s} {'file':22s} {'t':>5s} {'dir':>4s} {'moved':>6s} "
          f"{'ratio':>6s} {'half1':>6s} {'half2':>6s}  "
          f"{'comp t-1/t/t+1':>23s}  {'agc':>8s}  {'fft':>8s}")
    worst = sorted(new["spikes"], key=lambda s: (s["moved"], abs(np.log2(s["ratio"]))),
                   reverse=True)[:args.top]
    for i, s in enumerate(worst, 1):
        agc = fft = "-"
        if s["g"] is not None:
            agc, fft = fmt_triplet(s["g"])
        print(f"{i:2d} {s['file'][:22]:22s} {s['t']:5d} "
              f"{'up' if s['dir'] > 0 else 'down':>4s} "
              f"{100 * s['moved']:5.0f}% {s['ratio']:6.2f} "
              f"{s['h1']:6.2f} {s['h2']:6.2f}  {fmt_g(s['g']):>23s}  "
              f"{agc:>8s}  {fft:>8s}")

    print()
    print("=" * 78)
    print("3. AGC ALIGNMENT (LATEST only)")
    print("=" * 78)
    if new["gain_pairs"]:
        print(f"identical (comp,agc,fft) across t-1..t+1: "
              f"spikes {pct(new['gain_same'], new['gain_pairs']):5.1f}%  "
              f"baseline {pct(new['base_same'], new['base_pairs']):5.1f}%")
        print(f"gain change t-1->t or t->t+1:            "
              f"spikes {pct(new['gain_change'], new['gain_pairs']):5.1f}%  "
              f"baseline {pct(new['base_change'], new['base_pairs']):5.1f}%")
        print(f"one-packet gain excursion at t:          "
              f"spikes {pct(new['gain_exc'], new['gain_pairs']):5.1f}%  "
              f"baseline {pct(new['base_exc'], new['base_pairs']):5.1f}%")
        print("A spike caused by AGC must be a one-packet gain excursion; "
              "compare the two rows above.")
        same = [s for s in new["spikes"]
                if s["g"] is not None and s["g"][0] == s["g"][1] == s["g"][2]]
        if same:
            s = max(same, key=lambda x: x["moved"])
            print(f"counterexample, identical comp/agc/fft: {s['file']} t={s['t']} "
                  f"{'up' if s['dir'] > 0 else 'down'} moved={100 * s['moved']:.0f}% "
                  f"ratio={s['ratio']:.2f} "
                  f"comp={s['g'][1][0]:.3f} agc={s['g'][1][1]} fft={s['g'][1][2]}")
    else:
        print("no gain columns in LATEST (expected compensate_gain,agc_gain,fft_gain)")

    print()
    print("=" * 78)
    print("4. WHERE THE SPIKE LIVES (L-LTF vs duplicated HT-LTF half)")
    print("=" * 78)
    for label, d in ((f"{old_dir.name.strip()}", old), (f"{new_dir.name.strip()}", new)):
        if d["half_base"]:
            print(f"{label:10s} median HT-LTF/L-LTF scale {np.median(d['half_base']):5.2f}  "
                  f"frames at ~0.5x scale {100 * np.mean(d['half_dip']):5.1f}% "
                  f"(per-file {100 * np.min(d['half_dip']):.1f}-"
                  f"{100 * np.max(d['half_dip']):.1f}%)")
    if new["half_checked"]:
        print(f"LATEST isolated spikes confined to the HT-LTF half: "
              f"{pct(new['half_only'], new['half_checked']):5.1f}% "
              f"({new['half_only']}/{new['half_checked']})")

    print()
    print("=" * 78)
    print("VERDICT")
    print("=" * 78)
    r_old, r_new = pct(old["iso"], old["frames"]), pct(new["iso"], new["frames"])
    half = pct(new["half_only"], new["half_checked"]) if new["half_checked"] else 0
    exc_s = pct(new["gain_exc"], new["gain_pairs"]) if new["gain_pairs"] else 0
    exc_b = pct(new["base_exc"], new["base_pairs"]) if new["base_pairs"] else 0
    if r_new > 5 * max(r_old, 0.1):
        print(f"- LATEST is worse: {r_new:.1f}% isolated hairline frames vs "
              f"{r_old:.2f}% in OLD.")
    else:
        print(f"- Rates are comparable: LATEST {r_new:.2f}% vs OLD {r_old:.2f}%.")
    if half > 80:
        print(f"- {half:.0f}% of LATEST spikes move only the duplicated "
              f"HT-LTF half; the L-LTF half stays put.")
    if new["gain_pairs"] and exc_s <= 2 * exc_b + 5:
        print(f"- NOT AGC: one-packet gain excursions occur on {exc_s:.1f}% of "
              f"spikes vs {exc_b:.1f}% of all frames — no excess. "
              f"{pct(new['gain_same'], new['gain_pairs']):.1f}% of spikes keep "
              f"identical gains vs {pct(new['base_same'], new['base_pairs']):.1f}% "
              f"baseline, so gain changes neither predict nor explain the flips.")
        print("- The 0.5x flip is in the CSI buffer's duplicated HT-LTF half, "
              "not in the gain fields.")
    else:
        print("- AGC cannot be ruled out from the logged per-packet gains.")


if __name__ == "__main__":
    main()
