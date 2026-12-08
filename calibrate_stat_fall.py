#!/usr/bin/env python3
"""Calibrate the statistical fall detector from labeled folders.

Usage:
  python3 calibrate_stat_fall.py --data stat_fall_captures \
      --out stat_calibration.json --plot stat_calib_plot.png

Folders: <data>/fall/*.log, <data>/adl/*.log, <data>/empty/*.log
Same .log format as captures/ (CSI_DATA + MARK,START|END).
The clip's class comes from its folder; MARK labels are advisory only.
A --hardware gate (default: exclude) drops clips whose channel,
bandwidth, subcarrier count or rate differ from the majority, so HT40
clips can never blend into an HT20 calibration.

No fallback constants: thresholds come only from these clips.
Missing adl/ or empty/ -> separated=false, reliable=false.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from statistical_fall_detection import POST_SECS_DEFAULT, calibrate, save_profile


def write_plot(details, prof, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    # (a) spike histogram
    f = np.array(prof.fall_spikes, dtype=float)
    a = np.array(prof.adl_spikes, dtype=float)
    bins = 20
    if len(f):
        ax1.hist(f, bins=bins, alpha=0.6, label=f"fall (n={len(f)})")
    if len(a):
        ax1.hist(a, bins=bins, alpha=0.6, label=f"adl (n={len(a)})")
    if prof.empty_spike_p95 > 0:
        ax1.axvline(prof.empty_spike_p95, color="gray", linestyle="--",
                     label=f"empty p95 ({prof.empty_spike_p95:.2f})")
    ax1.axvline(prof.thr_spike_amp, color="red", linestyle=":",
                label=f"thr_spike ({prof.thr_spike_amp:.2f})")
    if prof.thr_spike_floor > 0:
        ax1.axvline(prof.thr_spike_floor, color="darkred", linestyle="--",
                    label=f"empty floor ({prof.thr_spike_floor:.2f})")
    ax1.set_xlabel("spike magnitude (0.1 s mean-level step, amplitude units)")
    ax1.set_ylabel("clips")
    ax1.set_title("spike magnitudes")
    ax1.legend(fontsize="small")
    # (b) spike vs stillness scatter (log y)
    fall_rows = details.get("fall", [])
    adl_rows = details.get("adl", [])
    for rows, col, nm in ((fall_rows, "C0", "fall"), (adl_rows, "C1", "adl")):
        if not rows:
            continue
        x = [r["spike_mag"] for r in rows]
        y = [max(r["post_var_amp"], 1e-6) for r in rows]
        ax2.scatter(x, y, c=col, alpha=0.7, label=nm)
    ax2.axvline(prof.thr_spike_amp, color="red", linestyle=":")
    if prof.thr_still_amp > 0:
        ax2.axhline(prof.thr_still_amp, color="red", linestyle=":",
                    label=f"thr_still ({prof.thr_still_amp:.3f})")
    ax2.set_xlabel("spike magnitude (0.1 s step)")
    ax2.set_ylabel("quietest 0.3 s post-window amplitude variance (log)")
    ax2.set_yscale("log")
    ax2.set_title("spike vs stillness")
    ax2.legend(fontsize="small")
    gap = ""
    if prof.fall_spikes and prof.adl_spikes:
        gap = (f"min(fall)={min(prof.fall_spikes):.2f} "
               f"max(adl)={max(prof.adl_spikes):.2f}")
    fig.suptitle(f"stat fall calibration  separated={prof.separated} "
                 f"reliable={prof.reliable}  {gap}  "
                 f"excluded={len(prof.excluded_clips)}")
    try:
        fig.tight_layout()
    except Exception:
        pass
    fig.savefig(out_path, dpi=100)
    print(f"-> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="statistical fall calibration")
    ap.add_argument("--data", default="stat_fall_captures")
    ap.add_argument("--out", default="stat_calibration.json")
    ap.add_argument("--plot", default="stat_calib_plot.png")
    ap.add_argument("--mark-label", default="fall")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--post-secs", type=float, default=POST_SECS_DEFAULT,
                    help="post-event horizon in seconds (default 2.0)")
    ap.add_argument("--rate-hz", type=float, default=None,
                    help="sample rate; default measures the median clip rate")
    ap.add_argument("--hardware", choices=("exclude", "reject", "off"),
                    default="exclude",
                    help="gate on channel/bandwidth/subcarriers/rate across "
                         "clips: exclude mismatches (default), reject the "
                         "run, or off (old silent blending)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    prof, details = calibrate(args.data, mark_label=args.mark_label,
                              top_k=args.top_k, post_secs=args.post_secs,
                              rate_hz=args.rate_hz, hardware=args.hardware)
    save_profile(prof, args.out)
    print(f"fall={prof.n_fall} adl={prof.n_adl} empty={prof.n_empty}"
          f" excluded={len(prof.excluded_clips)} rate={prof.rate_hz:.1f}Hz")
    print(f"thr_spike={prof.thr_spike_amp:.3f} "
          f"(floor={prof.thr_spike_floor:.3f} from {prof.thr_spike_source}) "
          f"thr_still_amp={prof.thr_still_amp:.4f}amp^2 "
          f"thr_still_phase={prof.thr_still_phase:.4f}rad^2")
    print(f"separated={prof.separated} reliable={prof.reliable}")
    for e in prof.excluded_clips:
        print(f"excluded: {e['folder']}/{e['file']} "
              f"(ch{e['channel']} bw{e['bandwidth']} {e['subcarriers']}sc "
              f"{e['rate']}Hz vs {e['reason']})")
    for w in details.get("warnings", [])[:15]:
        print(f"warn: {w}")
    print(f"-> {args.out}")
    if not args.no_plot:
        write_plot(details, prof, args.plot)


if __name__ == "__main__":
    main()
