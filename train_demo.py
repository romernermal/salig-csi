#!/usr/bin/env python3
"""In-room demo model: fall vs everything else, cluttered room only.

Labels come from the MARK span: a window inside a fall's marked action is
positive, every other window (jump/sit/stand action, quiet lead-in and
lead-out) is negative. That keeps a still room and an ADL at low
probability, which is what the live script needs. Measured in-room, this
beat clip-wide labels (window AUC 0.73 vs 0.59, FPR@0.6 0.02 vs 0.07) and
beat event-only labels on empty-room false alarms.

Strict leave-one-clip-out: every clip is scored by a forest that never saw
it. Baseline clips are excluded. Writes models/demo_model.joblib.

Usage: python3 train_demo.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from csi_core import mark_spans, parse_log  # noqa: E402

DATA = HERE / "dataset" / "cluttered"
OUT = HERE / "models" / "demo_model.joblib"
# Physics-preserving synthetic falls per real fall clip (train_fall.make_
# synthetic: time-warp + per-subcarrier gain + subcarrier dropout). Set 0
# to train on raw data only. Synthetic windows stay in their parent clip's
# LOO group, so the metrics below remain strict leave-one-clip-out.
AUG_PER_FALL = 2
AUG_SEED = 0


def load_event_windows(aug_per_fall=AUG_PER_FALL, seed=AUG_SEED):
    import numpy as np
    X, y, groups, syn, clip_fall, names = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    tot_frames = tot_skipped = 0
    for path, clip in tf.discover_clips(DATA, True):
        if clip == "baseline":
            continue
        m, skipped, marks = parse_log(path)
        tot_frames += len(m)
        tot_skipped += skipped
        if skipped:
            print(f"note {path.name}: frames={len(m)} skipped={skipped}")
        if len(m) < tf.WIN:
            continue
        variants = [(m, marks, False)]
        for _ in range(aug_per_fall if clip == "fall" else 0):
            m2, mk2 = tf.make_synthetic(m, marks, rng)
            variants.append((m2, mk2, True))
        n = 0
        for mm, mk, is_syn in variants:
            spans = mark_spans(mk)
            S = tf.clip_series(mm)
            for i in range(0, len(mm) - tf.WIN + 1, tf.STEP):
                hit = any(s < i + tf.WIN and (e if e is not None else s) > i
                          for _l, s, e in spans)
                X.append(tf.featurize_window(S, i))
                y.append(1 if (clip == "fall" and hit) else 0)
                groups.append(str(path))  # parent clip: synthetics share it
                syn.append(is_syn)
                clip_fall.append(clip == "fall")
                n += 1
        if n:
            names.append((str(path), clip, n))
    print(f"loaded {len(names)} clips: frames={tot_frames} skipped={tot_skipped}")
    return (np.array(X), np.array(y), np.array(groups),
            np.array(syn), np.array(clip_fall), names)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="train the in-room demo model")
    ap.add_argument("--aug", type=int, default=AUG_PER_FALL,
                    help="synthetic falls per real fall clip (0 = raw only)")
    ap.add_argument("--seed", type=int, default=AUG_SEED)
    ap.add_argument("--out", default=str(OUT),
                    help="bundle path (default models/demo_model.joblib)")
    ap.add_argument("--dry-run", action="store_true",
                    help="evaluate and print OOF metrics without saving joblib")
    args = ap.parse_args()
    aug, out = max(0, args.aug), Path(args.out)
    X, y, groups, syn, clip_fall, names = load_event_windows(aug, args.seed)
    real = ~syn
    print(f"clips={len(names)} total_windows={len(y)} real_windows={int(real.sum())} "
          f"real_fall={y[real].mean():.1%} aug_per_fall={aug}")

    p = np.zeros(len(y), dtype=float)
    logo = LeaveOneGroupOut()
    for tr, va in logo.split(X, y, groups):
        fold_clf = tf.fit_rf(X[tr], y[tr], groups[tr])
        col = tf.resolve_pos_col(fold_clf, positive=1)
        p[va] = fold_clf.predict_proba(X[va])[:, col]

    # Headline evaluation strictly on real-only held-out windows/clips
    p_r, y_r, g_r, cf_r = p[real], y[real], groups[real], clip_fall[real]
    thr_oof, rec_c, far_c, tp_c, fp_c, fn_c, tn_c = tf.select_oof_threshold(
        p_r, g_r, cf_r, max_far=0.10,
    )
    pred = p_r >= thr_oof
    tn, fp, fn, tp = confusion_matrix(y_r, pred, labels=[0, 1]).ravel()
    print(f"\nleave-one-clip-out REAL-ONLY, event window level (OOF thr={thr_oof:.3f}):")
    print(f"  accuracy={(tp+tn)/len(y_r):.3f} precision={tp/max(tp+fp,1):.3f} "
          f"recall={tp/max(tp+fn,1):.3f} auc={roc_auc_score(y_r, p_r):.3f}")
    print(f"  tp{tp} fp{fp} fn{fn} tn{tn}")

    u = np.unique(g_r)
    cmax = np.array([p_r[g_r == c].max() for c in u])
    cy = np.array([int(cf_r[g_r == c][0]) for c in u])
    print(f"\nREAL-ONLY clip level, max window prob: auc={roc_auc_score(cy, cmax):.3f}")
    print(f"  chosen OOF thr={thr_oof:.3f} (<=10% FAR): "
          f"recall={rec_c:.3f} false-alarm={far_c:.3f} "
          f"(tp={tp_c} fp={fp_c} fn={fn_c} tn={tn_c})")

    delta = np.maximum(X[real, 1], X[real, 4]) - X[real, 10]
    dmax = np.array([delta[g_r == c].max() for c in u])
    print(f"\nphysics rule alone (peak - post_peak), real clip level: "
          f"auc={roc_auc_score(cy, dmax):.3f}")

    clf = tf.fit_rf(X, y, groups)
    if not args.dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": clf,
            **tf.bundle_provenance(
                ["rest", "fall"], "fall",
                extra={
                    "trained_on": ["cluttered"],
                    "labels": "mark-gated",
                    "live_thr": thr_oof,
                    "aug_per_fall": aug,
                    "jump_excluded": True,
                },
            ),
        }
        joblib.dump(bundle, out)
        print(f"\nsaved -> {out} ({out.stat().st_size // 1024} KiB)")
    else:
        print("\n[dry-run] skipped saving bundle")
    print("importances:")
    for f, imp in sorted(zip(tf.FEATURES, tf.rf_feature_importances(clf)),
                         key=lambda t: -t[1]):
        print(f"  {f}: {imp:.3f}")


if __name__ == "__main__":
    main()
