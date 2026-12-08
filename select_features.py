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

import hashlib
DATA = HERE / "dataset" / "cluttered"
AUG_PER_FALL = 2
SEED = 0


def _cache_path():
    core_st = Path(tf.csi_core.__file__).stat()
    clips = sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                   for p in DATA.rglob("*.log") if p.is_file()) if DATA.is_dir() else []
    sig = hashlib.sha256(repr(clips).encode()).hexdigest()[:12]
    key = (f"{tf.PARSER_VERSION}:{int(core_st.st_mtime)}:{sig}:"
           f"{tf.WIN}:{tf.STEP}:{tf.NORM_SPAN}:{DATA.resolve()}")
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    return Path(f"/tmp/csi_cluttered_cache_{digest}.pkl")


def load_clips():
    """[(name, clip, matrix, marks)] for the cluttered training clips."""
    cache = _cache_path()
    if cache.is_file():
        with open(cache, "rb") as f:
            return pickle.load(f)
    clips = []
    tot_frames = tot_skipped = 0
    for p, clip in tf.discover_clips(DATA, True):
        if clip == "baseline":
            continue
        m, sk, marks = parse_log(p)
        tot_frames += len(m)
        tot_skipped += sk
        if sk:
            print(f"note {p.name}: frames={len(m)} skipped={sk}")
        if len(m) < tf.WIN:
            continue
        clips.append((p.name, clip, m, marks))
    print(f"loaded {len(clips)} clips: frames={tot_frames} skipped={tot_skipped}")
    with open(cache, "wb") as f:
        pickle.dump(clips, f, protocol=4)
    return clips


def build_windows(clips, synth_per_fall=0):
    """X (all FEATURES columns), y, groups, syn, clip_fall, names.

    group = the real parent clip for both real and synthetic windows, so
    leave-one-clip-out holds out parent + variants together while real-only
    masks exclude synthetic variants from evaluation.
    """
    rng = np.random.default_rng(SEED)
    X, y, g, syn, clip_fall, names = [], [], [], [], [], []
    for name, clip, m, marks in clips:
        variants = [(name, m, marks, False)]
        for k in range(synth_per_fall if clip == "fall" else 0):
            m2, mk2 = tf.make_synthetic(m, marks, rng)
            variants.append((f"{name}#syn{k}", m2, mk2, True))
        for vname, mm, mk, is_syn in variants:
            S = tf.clip_series(mm)
            spans = mark_spans(mk)
            n = 0
            for i in range(0, len(mm) - tf.WIN + 1, tf.STEP):
                hit = any(s < i + tf.WIN and (e if e is not None else s) > i
                          for _l, s, e in spans)
                X.append(tf.featurize_window(S, i))
                y.append(1 if (clip == "fall" and hit) else 0)
                g.append(name)  # parent, never the variant tag
                syn.append(is_syn)
                clip_fall.append(clip == "fall")
                n += 1
            if not is_syn and n:
                names.append((name, clip, n))
    return (np.array(X), np.array(y), np.array(g),
            np.array(syn), np.array(clip_fall), names)


def col_idx(feature_names):
    return [tf.FEATURES.index(n) for n in feature_names]


def score(X, y, groups, tag, hgb=False, nest=120, syn=None, clip_fall=None):
    """Strict LOGO metrics (real-only evaluation); prints and returns (auc, p, ...)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.metrics import confusion_matrix, roc_auc_score
    t0 = time.time()
    p = np.zeros(len(y), dtype=float)
    for tr, va in LeaveOneGroupOut().split(X, y, groups):
        if hgb:
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                 class_weight="balanced",
                                                 random_state=0)
            clf.fit(X[tr], y[tr])
        else:
            clf = tf.fit_rf(X[tr], y[tr], groups[tr], n_estimators=nest)
        p[va] = clf.predict_proba(X[va])[:, tf.resolve_pos_col(clf, 1)]
    dt = time.time() - t0
    real = (~syn) if syn is not None else np.ones(len(y), dtype=bool)
    p_r, y_r, g_r = p[real], y[real], groups[real]
    cf_r = clip_fall[real] if clip_fall is not None else (y_r == 1)
    auc = roc_auc_score(y_r, p_r)
    print(f"\n=== {tag} :: real_windows={len(y_r)} fall={y_r.mean():.1%} "
          f"groups={len(set(g_r))} ({dt:.0f}s) ===")
    print(f"  window LOO (real-only): auc={auc:.3f}")
    thr_oof, rec_c, far_c, tp_c, fp_c, fn_c, tn_c = tf.select_oof_threshold(
        p_r, g_r, cf_r, max_far=0.10,
    )
    pred = p_r >= thr_oof
    tn, fp, fn, tp = confusion_matrix(y_r, pred, labels=[0, 1]).ravel()
    print(f"  OOF thr={thr_oof:.3f}: acc={(tp+tn)/len(y_r):.3f} "
          f"prec={tp/max(tp+fp,1):.3f} rec={tp/max(tp+fn,1):.3f} "
          f"tp{tp} fp{fp} fn{fn} tn{tn}")
    u = np.unique(g_r)
    cmax = np.array([p_r[g_r == c].max() for c in u])
    cy = np.array([int(cf_r[g_r == c].any()) for c in u])
    print(f"  REAL-ONLY clip level: auc={roc_auc_score(cy, cmax):.3f} "
          f"thr={thr_oof:.3f} recall={rec_c:.2f} false-alarm={far_c:.2f}")
    return auc, p_r, cy, cmax, u


def importances(X, y, groups, tag):
    clf = tf.fit_rf(X, y, groups, n_estimators=300)
    imp = sorted(zip(tf.FEATURES, tf.rf_feature_importances(clf)),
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
        score(Xs, Wa[1], Wa[2], f"{tag} {'+'.join(names[:6])}…", hgb=args.hgb, syn=Wa[3], clip_fall=Wa[4])
        if args.hgb:
            mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
            print(f"  peak RSS: {mb:.2f} GB")
        return

    # ---- sweep: E1 base / E2 base+candidates / E3 + augmentation ----
    Wr = build_windows(clips, 0)
    base_i = col_idx(tf.BASE_FEATURES)
    score(Wr[0][:, base_i], Wr[1], Wr[2], "E1 base 11 feats, real only",
          hgb=args.hgb, syn=Wr[3], clip_fall=Wr[4])
    score(Wr[0], Wr[1], Wr[2], "E2 all candidate feats, real only",
          hgb=args.hgb, syn=Wr[3], clip_fall=Wr[4])
    importances(Wr[0], Wr[1], Wr[2], "E2 real")

    Wa = build_windows(clips, AUG_PER_FALL)
    nsyn = int(Wa[3].sum())
    print(f"\naugmentation: +{nsyn} synthetic windows "
          f"(groups stay {len(set(Wr[2]))} -> {len(set(Wa[2]))})")
    score(Wa[0], Wa[1], Wa[2], "E3 all candidate feats, real-only eval (+aug train)",
          hgb=args.hgb, syn=Wa[3], clip_fall=Wa[4])
    importances(Wa[0], Wa[1], Wa[2], "E3 +aug")


if __name__ == "__main__":
    main()
