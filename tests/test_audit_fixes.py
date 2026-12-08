#!/usr/bin/env python3
"""Unit tests for audit-fixes ML contracts, hygiene, and defaults."""

import ast
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import train_fall as tf
from csi_core import DATA_FORMAT, PARSER_VERSION, RATE_HZ

PASS, FAIL = [], []


def check(name, cond, extra=""):
    (PASS if cond else FAIL).append(name)
    print(("ok  " if cond else "FAIL") + f" {name} {extra}")


def test_window_and_rf_factory():
    w, s, ns, pp = tf.window_params(100.0)
    check("window_params(100.0) == (200, 100, 500, (20, 150))",
          (w, s, ns, pp) == (200, 100, 500, (20, 150)), (w, s, ns, pp))
    rf = tf.make_rf()
    check("make_rf max_depth == 10", rf.max_depth == 10, rf.max_depth)
    check("make_rf class_weight == balanced", rf.class_weight == "balanced", rf.class_weight)


def test_grouped_fit_and_n_jobs_and_pos_col():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 6))
    groups = np.repeat(np.arange(12), 10)
    y = (groups >= 6).astype(int)
    X[y == 1] += 2.0
    clf = tf.fit_rf(X, y, groups=groups, n_estimators=20, cal_folds=4)
    check("fit_rf produces CalibratedClassifierCV with inner estimators",
          hasattr(clf, "calibrated_classifiers_") and len(clf.calibrated_classifiers_) >= 2)
    tf.set_rf_n_jobs(clf, 1)
    inner_jobs = [cc.estimator.n_jobs for cc in clf.calibrated_classifiers_]
    check("set_rf_n_jobs sets inner estimator n_jobs=1",
          all(j == 1 for j in inner_jobs), inner_jobs)
    imps = tf.rf_feature_importances(clf)
    check("rf_feature_importances matches feature dim",
          len(imps) == X.shape[1] and float(imps.sum()) > 0, len(imps))

    class DummyClf:
        def __init__(self, classes):
            self.classes_ = classes

    check("resolve_pos_col handles [1, 0]",
          tf.resolve_pos_col(DummyClf([1, 0]), positive=1) == 0)
    check("resolve_pos_col handles ['fall', 'rest']",
          tf.resolve_pos_col(DummyClf(["fall", "rest"]), positive="fall") == 0)
    check("resolve_pos_col handles classes lookup",
          tf.resolve_pos_col(DummyClf([0, 1]), positive="fall", classes=["fall", "rest"]) == 0)


def test_select_oof_threshold_and_provenance():
    # 10 quiet clips max probs up to 0.35 (one outlier at 0.35 -> 1/10 = 10% FAR if thr <= 0.35)
    # 10 fall clips max probs from 0.40 to 0.95
    probs = np.array([
        0.05, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.55,  # neg (10 clips)
        0.40, 0.45, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90,  # pos (10 clips)
    ])
    groups = np.arange(20)
    is_fall = np.r_[np.zeros(10, dtype=bool), np.ones(10, dtype=bool)]
    thr, rec, far, tp, fp, fn, tn = tf.select_oof_threshold(probs, groups, is_fall, max_far=0.10)
    check("select_oof_threshold respects <=10% FAR", far <= 0.10 + 1e-9, far)
    check("select_oof_threshold maximizes recall within FAR budget", rec == 1.0, (thr, rec, far))

    prov = tf.bundle_provenance(["rest", "fall"], "fall")
    for k in ("rate_hz", "format", "parser_version", "train_date", "classes", "positive"):
        check(f"bundle_provenance includes {k}", k in prov)
    check("bundle_provenance matches csi_core contract",
          prov["rate_hz"] == RATE_HZ and prov["format"] == DATA_FORMAT
          and prov["parser_version"] == PARSER_VERSION)


def test_broken_symlink_and_dashboard_defaults():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "broken.log").symlink_to(d / "does_not_exist.log")
        found = list(tf.discover_clips(d, by_folder=False))
        check("discover_clips ignores broken symlinks", found == [], found)

    tree = ast.parse((ROOT / "csi_dashboard.py").read_text())
    replay_hz = None
    host_default = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ReplaySerial":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for arg, dflt in zip(reversed(item.args.args), reversed(item.args.defaults)):
                        if arg.arg == "hz" and isinstance(dflt, ast.Constant):
                            replay_hz = dflt.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--host":
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        host_default = kw.value.value
    check("ReplaySerial default hz == 100.0", replay_hz == 100.0, replay_hz)
    check("csi_dashboard --host default == 127.0.0.1", host_default == "127.0.0.1", host_default)


if __name__ == "__main__":
    test_window_and_rf_factory()
    test_grouped_fit_and_n_jobs_and_pos_col()
    test_select_oof_threshold_and_provenance()
    test_broken_symlink_and_dashboard_defaults()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)
