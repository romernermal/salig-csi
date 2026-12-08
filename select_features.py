#!/usr/bin/env python3
"""Feature / augmentation selection for the demo fall model (offline).

Loads dataset/cluttered once (fall vs sit_to_stand/stand_to_sit; baseline
and jump excluded), builds mark-gated windows exactly like
train_demo.load_event_windows, and scores feature subsets + synthetic
fall augmentation under strict leave-one-clip-out: every synthetic clip
stays in its parent's group, so a fold never validates on a variant of a
clip it trained on.

Usage:
  python3 select_features.py                  # E1..E3 sweep + importances
  python3 select_features.py f1 f2 ...        # one subset, real+synthetic
  python3 select_features.py --no-aug f1 ...  # one subset, real only
  python3 select_features.py --hgb f1 ...     # HistGradientBoosting trial
"""
import argparse
import faulthandler
import os
import pickle
import resource
import sys
import time
from pathlib import Path

# Nested joblib threads + OpenBLAS threads deadlocked here once; pin BLAS
# before numpy/sklearn import, and dump all thread stacks if we stall >120 s.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
faulthandler.dump_traceback_later(120, repeat=True)

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from csi_core import mark_spans, parse_log  # noqa: E402

DATA = HERE / "dataset" / "cluttered"
CACHE = Path("/tmp/csi_cluttered_cache.pkl")  # parsed matrices (complex)
AUG_PER_FALL = 2
SEED = 0


def load_clips():
    """[(name, clip, matrix, marks)] for the cluttered training clips."""
    if CACHE.is_file():
        with open(CACHE, "rb") as f:
            return pickle.load(f)
    clips = []
    for p, clip in tf.discover_clips(DATA, True):
        if clip == "baseline":
            continue
        m, _sk, marks = parse_log(p)
        if len(m) < tf.WIN:
            continue
        clips.append((p.name, clip, m, marks))
    with open(CACHE, "wb") as f:
        pickle.dump(clips, f, protocol=4)
    return clips


def build_windows(clips, synth_per_fall=0):
    """X (all FEATURES columns), y, groups, names.

    group = the real parent clip for both real and synthetic windows, so
    leave-one-clip-out holds out parent + variants together.
    """
    rng = np.random.default_rng(SEED)
    X, y, g, names = [], [], [], []
    for name, clip, m, marks in clips:
        variants = [(name, m, marks)]
        for k in range(synth_per_fall if clip == "fall" else 0):
            m2, mk2 = tf.make_synthetic(m, marks, rng)
            variants.append((f"{name}#syn{k}", m2, mk2))
        for vname, mm, mk in variants:
            S = tf.clip_series(mm)
            spans = mark_spans(mk)
            n = 0
            for i in range(0, len(mm) - tf.WIN + 1, tf.STEP):
                hit = any(s < i + tf.WIN and (e if e is not None else s) > i
                          for _l, s, e in spans)
                X.append(tf.featurize_window(S, i))
                y.append(1 if (clip == "fall" and hit) else 0)
                g.append(name)  # parent, never the variant tag
                n += 1
            if vname == name and n:
                names.append((name, clip, n))
    return np.array(X), np.array(y), np.array(g), names


def col_idx(feature_names):
    return [tf.FEATURES.index(n) for n in feature_names]


def score(X, y, groups, tag, hgb=False, nest=120):
    """Strict LOGO metrics for one matrix; prints and returns (auc, p)."""
    from joblib import parallel_backend
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.metrics import confusion_matrix, roc_auc_score
    if hgb:
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                             class_weight="balanced",
                                             random_state=0)
    else:
        clf = RandomForestClassifier(n_estimators=nest,
                                     class_weight="balanced",
                                     random_state=0, n_jobs=4)
    # threading backend: loky's per-fold process pools hang in this
    # environment (LOGO spawns one pool per clip); trees release the GIL.
    with parallel_backend("threading"):
        t0 = time.time()
        p = cross_val_predict(clf, X, y, groups=groups,
                              cv=LeaveOneGroupOut(),
                              method="predict_proba")[:, 1]
    dt = time.time() - t0
    auc = roc_auc_score(y, p)
    print(f"\n=== {tag} :: windows={len(y)} fall={y.mean():.1%} "
          f"groups={len(set(groups))} ({dt:.0f}s) ===")
    print(f"  window LOO: auc={auc:.3f}")
    for thr in (0.5, 0.6):
        pred = p >= thr
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        print(f"  thr={thr}: acc={(tp+tn)/len(y):.3f} "
              f"prec={tp/max(tp+fp,1):.3f} rec={tp/max(tp+fn,1):.3f} "
              f"tp{tp} fp{fp} fn{fn} tn{tn}")
    # clip level: max window prob per real clip (synthetic windows count
    # toward their parent — that is the honest deployable score)
    u = np.unique(groups)
    cmax = np.array([p[groups == c].max() for c in u])
    cy = np.array([y[groups == c].max() for c in u])
    print(f"  clip level (max window prob): auc={roc_auc_score(cy, cmax):.3f}")
    for thr in (0.5, 0.6, 0.8, 0.9):
        hit = cmax >= thr
        print(f"    thr={thr:.1f} recall={hit[cy == 1].mean():.2f} "
              f"false-alarm={hit[cy == 0].mean():.2f}")
    return auc, p, cy, cmax, u


def importances(X, y, tag):
    from joblib import parallel_backend
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 random_state=0, n_jobs=4)
    with parallel_backend("threading"):
        clf.fit(X, y)
    imp = sorted(zip(tf.FEATURES, clf.feature_importances_),
                 key=lambda t: -t[1])
    print(f"\n--- importances ({tag}, full-data fit) ---")
    for f, v in imp:
        print(f"  {f}: {v:.3f}")
    return imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features", nargs="*", help="feature subset (default: sweep)")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--hgb", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    clips = load_clips()
    print(f"clips={len(clips)} (parse+load {time.time()-t0:.0f}s)")

    if args.features:
        names = args.features
        for n in names:
            if n not in tf.FEATURES:
                sys.exit(f"unknown feature: {n} (have {tf.FEATURES})")
        Wa = build_windows(clips, 0 if args.no_aug else AUG_PER_FALL)
        Xs = Wa[0][:, col_idx(names)]
        tag = f"subset({len(names)} feats, {'no-aug' if args.no_aug else 'aug'})"
        score(Xs, Wa[1], Wa[2], f"{tag} {'+'.join(names[:6])}…", hgb=args.hgb)
        if args.hgb:
            mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(f"  peak RSS: {mb:.2f} GB")
        return

    # ---- sweep: E1 base / E2 base+candidates / E3 + augmentation ----
    Wr = build_windows(clips, 0)
    base_i = col_idx(tf.BASE_FEATURES)
    score(Wr[0][:, base_i], Wr[1], Wr[2], "E1 base 11 feats, real only")
    score(Wr[0], Wr[1], Wr[2], "E2 all candidate feats, real only")
    importances(Wr[0], Wr[1], "E2 real")

    Wa = build_windows(clips, AUG_PER_FALL)
    nsyn = len(Wa[3]) and len(Wa[0]) - len(Wr[0])
    print(f"\naugmentation: +{nsyn} synthetic windows "
          f"(groups stay {len(set(Wr[2]))} -> {len(set(Wa[2]))})")
    score(Wa[0], Wa[1], Wa[2], "E3 all candidate feats, real+synthetic")
    importances(Wa[0], Wa[1], "E3 real+synthetic")


if __name__ == "__main__":
    main()
