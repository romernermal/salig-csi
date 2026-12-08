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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from csi_core import mark_spans, parse_log  # noqa: E402

DATA = HERE / "dataset" / "cluttered"
OUT = HERE / "models" / "demo_model.joblib"
LIVE_THR = 0.6
# Physics-preserving synthetic falls per real fall clip (train_fall.make_
# synthetic: time-warp + per-subcarrier gain + subcarrier dropout). Set 0
# to train on raw data only. Synthetic windows stay in their parent clip's
# LOO group, so the metrics below remain strict leave-one-clip-out.
AUG_PER_FALL = 2
AUG_SEED = 0


def load_event_windows(aug_per_fall=AUG_PER_FALL, seed=AUG_SEED):
    import numpy as np
    X, y, groups, names = [], [], [], []
    rng = np.random.default_rng(seed)
    for path, clip in tf.discover_clips(DATA, True):
        if clip == "baseline":
            continue
        m, _skipped, marks = parse_log(path)
        if len(m) < tf.WIN:
            continue
        variants = [(m, marks)]
        for _ in range(aug_per_fall if clip == "fall" else 0):
            m2, mk2 = tf.make_synthetic(m, marks, rng)
            variants.append((m2, mk2))
        n = 0
        for mm, mk in variants:
            spans = mark_spans(mk)
            S = tf.clip_series(mm)
            for i in range(0, len(mm) - tf.WIN + 1, tf.STEP):
                hit = any(s < i + tf.WIN and (e if e is not None else s) > i
                          for _l, s, e in spans)
                X.append(tf.featurize_window(S, i))
                y.append(1 if (clip == "fall" and hit) else 0)
                groups.append(str(path))  # parent clip: synthetics share it
                n += 1
        if n:
            names.append((str(path), clip, n))
    return np.array(X), np.array(y), np.array(groups), names


def main():
    import argparse
    ap = argparse.ArgumentParser(description="train the in-room demo model")
    ap.add_argument("--aug", type=int, default=AUG_PER_FALL,
                    help="synthetic falls per real fall clip (0 = raw only)")
    ap.add_argument("--seed", type=int, default=AUG_SEED)
    ap.add_argument("--out", default=str(OUT),
                    help="bundle path (default models/demo_model.joblib)")
    args = ap.parse_args()
    aug, out = max(0, args.aug), Path(args.out)
    X, y, groups, names = load_event_windows(aug, args.seed)
    print(f"clips={len(names)} event windows={len(y)} fall={y.mean():.1%} "
          f"aug_per_fall={aug}")

    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=0, n_jobs=4)
    from joblib import parallel_backend
    # threading backend: loky process pools hang here with one fold per
    # clip; trees release the GIL, so threads still use the cores.
    with parallel_backend("threading"):
        p = cross_val_predict(clf, X, y, groups=groups, cv=LeaveOneGroupOut(),
                              method="predict_proba")[:, 1]

    pred = p >= LIVE_THR
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"\nleave-one-clip-out, event window level (thr={LIVE_THR}):")
    print(f"  accuracy={(tp+tn)/len(y):.3f} precision={tp/max(tp+fp,1):.3f} "
          f"recall={tp/max(tp+fn,1):.3f} auc={roc_auc_score(y, p):.3f}")
    print(f"  tp{tp} fp{fp} fn{fn} tn{tn}")

    u = np.unique(groups)
    cmax = np.array([p[groups == c].max() for c in u])
    cy = np.array([y[groups == c].max() for c in u])
    print(f"\nclip level, max window prob: auc={roc_auc_score(cy, cmax):.3f}")
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        hit = cmax >= thr
        print(f"  thr={thr:.1f} recall={hit[cy==1].mean():.2f} "
              f"false-alarm={hit[cy==0].mean():.2f}")

    # physics score alone (peak - post_peak), for the record: it does not
    # discriminate well enough at 1.5 s to be a trigger, so the forest is.
    delta = np.maximum(X[:, 1], X[:, 4]) - X[:, 10]
    dmax = np.array([delta[groups == c].max() for c in u])
    print(f"\nphysics rule alone (peak - post_peak), clip level: "
          f"auc={roc_auc_score(cy, dmax):.3f}")

    clf.fit(X, y)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "features": tf.FEATURES, "win": tf.WIN,
                 "step": tf.STEP, "thr": tf.THR, "norm_span": tf.NORM_SPAN,
                 "post_peak": tf.POST_PEAK, "classes": ["rest", "fall"],
                 "positive": "fall", "trained_on": ["cluttered"],
                 "labels": "mark-gated", "live_thr": LIVE_THR,
                 "aug_per_fall": aug, "jump_excluded": True}, out)
    print(f"\nsaved -> {out} ({out.stat().st_size // 1024} KiB)")
    print("importances:")
    for f, imp in sorted(zip(tf.FEATURES, clf.feature_importances_),
                         key=lambda t: -t[1]):
        print(f"  {f}: {imp:.3f}")


if __name__ == "__main__":
    main()
