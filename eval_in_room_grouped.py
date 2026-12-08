#!/usr/bin/env python3
"""5-fold GroupKFold inside each room, with synthetic fall copies grouped.

Reuses eval_cross_room_grouped.load_room: mark-gated labels, 2 synthetic
falls per real fall, group = parent clip. A fold never trains on a real fall
or any of its synthetic copies that it tests on.

Reports both:
  - all held-out variants (real + synthetic), the literal requested protocol
  - real-only held-out rows, so synthetic test copies cannot inflate the score

Usage: python3 eval_in_room_grouped.py [--aug 2] [--folds 5] [--seed 0]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from eval_cross_room_grouped import (ROOMS, clip_level, load_room,  # noqa: E402
                                     metrics, summarize)


def run_room(room, aug, folds, seed):
    t0 = time.time()
    X, y, groups, syn, clip_fall, clips = load_room(room, aug, seed)
    counts = Counter(c for _n, c, _w, _p, _v in clips)
    real_falls = counts["fall"]
    adl = counts["sit_to_stand"] + counts["stand_to_sit"]
    baseline = counts["baseline"]
    synth = sum(v - 1 for _n, c, _w, _p, v in clips if c == "fall")
    print(f"\n=== {room} ===")
    print(f"real clips={len(clips)} fall={real_falls} ADL={adl} "
          f"baseline={baseline}; synthetic falls={synth}; "
          f"rows={len(y)} ({y.mean():.1%} fall); {time.time()-t0:.0f}s")

    gkf = GroupKFold(n_splits=folds)
    real_win, real_clip = [], []
    oof_real_p = np.zeros(len(y), dtype=float)
    for k, (tr, va) in enumerate(gkf.split(X, y, groups), 1):
        assert not (set(groups[tr]) & set(groups[va])), "group split across folds"
        clf = tf.fit_rf(X[tr], y[tr], groups[tr], random_state=seed)
        col = tf.resolve_pos_col(clf, 1)
        # Never evaluate held-out synthetic copies — filter va to real clips only
        real = ~syn[va]
        assert not syn[va][real].any()
        p_real = clf.predict_proba(X[va][real])[:, col]
        oof_real_p[va[real]] = p_real

        mwr = metrics(y[va][real], p_real)
        mcr = clip_level(y[va][real], p_real, groups[va][real],
                         clip_fall[va][real])
        real_win.append(mwr)
        real_clip.append(mcr)

        print(f"  fold {k}: train {len(np.unique(groups[tr]))} groups / "
              f"{len(tr)} rows | real-only window acc {mwr['acc']:.3f} "
              f"prec {mwr['prec']:.3f} rec {mwr['rec']:.3f} "
              f"f1 {mwr['f1']:.3f} auc {mwr['auc']:.3f} | clip rec {mcr['rec']:.3f} auc {mcr['auc']:.3f}")

    def line(tag, rows):
        return (f"  {tag}: " + " ".join(
            f"{k}={summarize(rows, k)[0]:.3f}±{summarize(rows, k)[1]:.3f}"
            for k in ("acc", "prec", "rec", "f1", "auc")))

    real_all = ~syn
    thr_oof, rec_oof, far_oof, tp_o, fp_o, fn_o, tn_o = tf.select_oof_threshold(
        oof_real_p[real_all], groups[real_all], clip_fall[real_all], max_far=0.10,
    )
    print(line("real window (thr=0.5)", real_win))
    print(line("real clip   (thr=0.5)", real_clip))
    print(f"  OOF threshold (FAR<=10%): thr={thr_oof:.3f} clip_recall={rec_oof:.3f} "
          f"clip_FAR={far_oof:.3f} (tp={tp_o} fp={fp_o} fn={fn_o} tn={tn_o})")
    print(f"  always-rest real window acc: {1 - y[real_all].mean():.3f}; "
          f"always-rest real clip acc: {1 - real_falls / len(clips):.3f}")

    return {
        "room": room,
        "counts": {"real_clips": len(clips), "real_falls": real_falls,
                   "adl": adl, "baseline": baseline, "synthetic_falls_train_only": synth,
                   "real_rows": int(real_all.sum()), "real_fall_rate": float(y[real_all].mean())},
        "oof_threshold": thr_oof,
        "oof_clip_recall": rec_oof,
        "oof_clip_far": far_oof,
        "real_window_folds": real_win, "real_clip_folds": real_clip,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results_in_room_grouped.json"))
    args = ap.parse_args()

    out = [run_room(room, args.aug, args.folds, args.seed) for room in ROOMS]
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
