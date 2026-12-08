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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402

ENVS = ("non_cluttered", "cluttered")
MODELS = HERE / "models"


def load(env):
    data = tf.load_dataset(HERE / "dataset" / env, True, None)
    if data is None:
        sys.exit(f"no usable clips under dataset/{env}")
    X, ys, _groups, names = data
    y = np.array([1 if c == "fall" else 0 for c in ys])
    return X, y, names


def make_clf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=0, n_jobs=-1)


def scores(y, prob):
    from sklearn.metrics import roc_auc_score
    pred = (prob >= 0.5).astype(int)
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


def save(name, model, trained_on):
    MODELS.mkdir(exist_ok=True)
    bundle = {"model": model, "features": tf.FEATURES, "win": tf.WIN,
              "step": tf.STEP, "thr": tf.THR, "norm_span": tf.NORM_SPAN,
              "classes": ["rest", "fall"],
              "positive": "fall", "trained_on": trained_on}
    path = MODELS / f"{name}.joblib"
    joblib.dump(bundle, path)
    print(f"saved -> {path.relative_to(HERE)} ({path.stat().st_size // 1024} KiB)")


def main():
    Xa, ya, na = load("non_cluttered")
    Xb, yb, nb = load("cluttered")
    print(f"\nnon_cluttered: {len(na)} clips, {int(ya.sum())} fall / "
          f"{int((1 - ya).sum())} rest")
    print(f"cluttered:     {len(nb)} clips, {int(yb.sum())} fall / "
          f"{int((1 - yb).sum())} rest\n")

    print(f"{'model':<28} {'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} "
          f"{'auc':>6}   n_test (fall%)  confusion")

    a = make_clf().fit(Xa, ya)
    row("A non_cluttered->cluttered", scores(yb, a.predict_proba(Xb)[:, 1]))
    save("model_a_non_cluttered", a, ["non_cluttered"])

    b = make_clf().fit(Xb, yb)
    row("B cluttered->non_cluttered", scores(ya, b.predict_proba(Xa)[:, 1]))
    save("model_b_cluttered", b, ["cluttered"])

    X = np.vstack([Xa, Xb])
    y = np.concatenate([ya, yb])
    env = np.array(["non_cluttered"] * len(ya) + ["cluttered"] * len(yb))
    prob = cross_val_predict(make_clf(), X, y, groups=env,
                             cv=GroupKFold(n_splits=len(ENVS)),
                             method="predict_proba")[:, 1]
    row("C leave-one-room-out", scores(y, prob))
    c = make_clf().fit(X, y)
    save("model_c_both", c, ["non_cluttered", "cluttered"])

    print("\nbaseline of always predicting 'rest': "
          f"non_cluttered {1 - ya.mean():.3f}, cluttered {1 - yb.mean():.3f}")
    print("C importances:")
    for f, imp in sorted(zip(tf.FEATURES, c.feature_importances_),
                         key=lambda t: -t[1]):
        print(f"  {f}: {imp:.3f}")


if __name__ == "__main__":
    main()
