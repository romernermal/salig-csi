#!/usr/bin/env python3
"""Cross-environment fall-vs-rest experiment: models A, B, C.

A: train dataset/non_cluttered, test dataset/cluttered
B: train dataset/cluttered,    test dataset/non_cluttered
C: train both; validation is leave-one-room-out GroupKFold, then refit on both

Uses train_fall.py's clip loader and window features unchanged; binary label
is 1 for a clip in .../fall/ and 0 for every other folder. Artifacts:
models/model_{a,b,c}_*.joblib, bundle format compatible with train_fall.py.

Usage: python3 train_cross_env.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402

ENVS = ("non_cluttered", "cluttered")
MODELS = HERE / "models"


def load(env):
    data = tf.load_dataset(HERE / "dataset" / env, True, None)
    if data is None:
        sys.exit(f"no usable clips under dataset/{env}")
    X, ys, groups, names = data
    y = np.array([1 if c == "fall" else 0 for c in ys])
    return X, y, np.array(groups), names


def scores(y, prob, thr=0.5):
    from sklearn.metrics import roc_auc_score
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    n = len(y)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, prob) if len(set(y)) > 1 else 0.0
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc,
            "n": n, "fall": int(y.sum()), "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)}


def row(label, s):
    print(f"{label:<28} {s['acc']:6.3f} {s['prec']:6.3f} {s['rec']:6.3f} "
          f"{s['f1']:6.3f} {s['auc']:6.3f}   {s['n']:4d} ({s['fall']/s['n']:.0%})  "
          f"tp{s['tp']} fp{s['fp']} fn{s['fn']} tn{s['tn']}")


def save(name, model, trained_on, live_thr):
    MODELS.mkdir(exist_ok=True)
    bundle = {
        "model": model,
        **tf.bundle_provenance(
            ["rest", "fall"], "fall",
            extra={"trained_on": trained_on, "live_thr": live_thr},
        ),
    }
    path = MODELS / f"{name}.joblib"
    joblib.dump(bundle, path)
    print(f"saved -> {path.relative_to(HERE)} ({path.stat().st_size // 1024} KiB)")


def oof_thr_for(X, y, groups):
    oof = np.zeros(len(y), dtype=float)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    for tr, va in gkf.split(X, y, groups):
        fc = tf.fit_rf(X[tr], y[tr], groups[tr])
        oof[va] = fc.predict_proba(X[va])[:, tf.resolve_pos_col(fc, 1)]
    thr, rec, far, *_ = tf.select_oof_threshold(oof, groups, y == 1, max_far=0.10)
    return thr, rec, far


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    Xa, ya, ga, na = load("non_cluttered")
    Xb, yb, gb, nb = load("cluttered")
    print(f"\nnon_cluttered: {len(na)} clips, {int(ya.sum())} fall / "
          f"{int((1 - ya).sum())} rest")
    print(f"cluttered:     {len(nb)} clips, {int(yb.sum())} fall / "
          f"{int((1 - yb).sum())} rest\n")

    print(f"{'model':<28} {'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} "
          f"{'auc':>6}   n_test (fall%)  confusion")

    thr_a, rec_a, far_a = oof_thr_for(Xa, ya, ga)
    a = tf.fit_rf(Xa, ya, ga)
    pa = a.predict_proba(Xb)[:, tf.resolve_pos_col(a, 1)]
    row(f"A nc->cl (thr={thr_a:.2f})", scores(yb, pa, thr=thr_a))
    if not args.dry_run:
        save("model_a_non_cluttered", a, ["non_cluttered"], thr_a)

    thr_b, rec_b, far_b = oof_thr_for(Xb, yb, gb)
    b = tf.fit_rf(Xb, yb, gb)
    pb = b.predict_proba(Xa)[:, tf.resolve_pos_col(b, 1)]
    row(f"B cl->nc (thr={thr_b:.2f})", scores(ya, pb, thr=thr_b))
    if not args.dry_run:
        save("model_b_cluttered", b, ["cluttered"], thr_b)

    X = np.vstack([Xa, Xb])
    y = np.concatenate([ya, yb])
    g = np.concatenate([ga, gb])
    env = np.array(["non_cluttered"] * len(ya) + ["cluttered"] * len(yb))
    prob = np.zeros(len(y), dtype=float)
    for tr, va in GroupKFold(n_splits=len(ENVS)).split(X, y, env):
        fc = tf.fit_rf(X[tr], y[tr], g[tr])
        prob[va] = fc.predict_proba(X[va])[:, tf.resolve_pos_col(fc, 1)]
    thr_c, rec_c, far_c, *_ = tf.select_oof_threshold(prob, g, y == 1, max_far=0.10)
    row(f"C LORO (thr={thr_c:.2f})", scores(y, prob, thr=thr_c))
    c = tf.fit_rf(X, y, g)
    if not args.dry_run:
        save("model_c_both", c, ["non_cluttered", "cluttered"], thr_c)

    print(f"\nOOF <=10% FAR thresholds: A={thr_a:.3f} (rec={rec_a:.2f}, far={far_a:.2f}), "
          f"B={thr_b:.3f} (rec={rec_b:.2f}, far={far_b:.2f}), "
          f"C={thr_c:.3f} (rec={rec_c:.2f}, far={far_c:.2f})")
    print("baseline of always predicting 'rest': "
          f"non_cluttered {1 - ya.mean():.3f}, cluttered {1 - yb.mean():.3f}")
    print("C importances:")
    for f, imp in sorted(zip(tf.FEATURES, tf.rf_feature_importances(c)),
                         key=lambda t: -t[1]):
        print(f"  {f}: {imp:.3f}")


if __name__ == "__main__":
    main()
