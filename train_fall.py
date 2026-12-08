#!/usr/bin/env python3
"""Stage-1 fall classifier: clip-fed RandomForest on handcrafted window features.

Dataset (multiclass): python3 train_fall.py --by-folder
Dataset (binary):     python3 train_fall.py --by-folder --pos fall
Quick (no model):  python3 train_fall.py [--pos fall] [--dir captures]
Models:
  python3 train_fall.py --models                        # list models
  python3 train_fall.py --new NAME --from DATASET_DIR   # new model (copies data)
  python3 train_fall.py --train NAME                    # train it
  python3 train_fall.py --delete NAME                   # delete it

Labels: clip class = filename stem minus trailing _YYYYMMDD_HHMMSS, or parent
directory with --by-folder (lowercased). With --by-folder the folder is the
class for every window and MARK labels are ignored (MARK text is stale —
e.g. V3fall1 holds "V3fall0" marks); otherwise windows overlapping a MARK
span take the span label, else the clip class.
data root layout: dataset/<environment>/<class>/*.log, so --dir
dataset/non_cluttered trains one room and --dir dataset pools both rooms.
Modes: binary (--pos fall[,...], rest = negative) or multiclass
(no --pos: every folder class). Validation: leave-one-clip-out (GroupKFold,
groups = source clip). Never window-split.
Features are z-scored against a trailing 5 s baseline per clip
(csi_core.trailing_zscore), so every value is in local standard deviations
rather than raw rad^2 / amplitude units. That removes the room- and
session-level offset that otherwise dominates a RandomForest.

Shape features (entropy, correlation, moments, histogram fractions) are
scale-free but NOT room-free: their resting value is set by the room's fixed
multipath profile (deep fades raise spat_cv and corr_abs), so a quiet window
in one room can look like a fall window in another. They are therefore
anchored too: see _shape_baseline.
"""
import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = HERE / "models"

from csi_core import (feature_series, mark_spans, parse_log as core_parse,
                      remove_hairlines, trailing_zscore)

WIN, STEP, THR = 140, 70, 3.0
NORM_SPAN = 350  # 5 s at ~70 Hz: causal baseline for the per-clip z-score
POST_PEAK = (14, 105)  # 0.2..1.5 s after the peak spike, in packets @70 Hz
BASE_FEATURES = ["mean_mean", "mean_max", "max_mean", "max_max", "amp_mean",
                 "amp_max", "rise", "dur", "tail_quiet", "fast_max",
                 "post_peak"]
# Shape candidates (2026-10-27): Doppler spectrum, spatial spread,
# subcarrier correlation, DAPD-style amplitude histogram + moments.
# Each is emitted anchored to the clip's own quiet baseline (see
# _shape_baseline), so the suffix is part of the model contract.
CANDIDATES = ["dop_ent", "dop_cent", "spat_cv", "spat_cv_max", "corr_abs",
              *[f"hist{k}" for k in range(10)],
              "skew_amp", "kurt_amp", "skew_ph", "kurt_ph"]
FEATURES = BASE_FEATURES + [f"{c}_anchored" for c in CANDIDATES]
ANCHOR_CAP = 12  # baseline samples per clip (2 s windows, ~1 s apart)

# Jump recordings are quarantined (dataset/quarantine/jumps/) and never
# trained on — the demo is Fall vs Sit/Stand/Baseline only. Any clip whose
# class or path contains one of these names is dropped.
IGNORED_NAMES = {"jump", "quarantine", "jumps"}


def clip_class(path):
    stem = Path(path).stem
    stem = re.sub(r"_\d{8}_\d{6}$", "", stem)  # strip _YYYYMMDD_HHMMSS
    return stem.strip().lower() or "unknown"


def discover_clips(root, by_folder):
    """Yield (path, class). Prefix mode: class from filename; folder mode:
    class from parent directory name (recursive). Clips under a folder
    named jump/quarantine/jumps are skipped regardless of mode."""
    root = Path(root)
    paths = sorted(root.rglob("*.log")) if by_folder else sorted(root.glob("*.log"))
    for p in paths:
        if not p.is_file():
            continue
        cls = p.parent.name.strip().lower() if by_folder else clip_class(p)
        if cls in IGNORED_NAMES:
            continue
        dirs = {q.name.lower() for q in p.parents}
        if dirs & IGNORED_NAMES:
            continue
        yield p, cls


def prep_csi(csi):
    """(amp, phase) matrices on kept subcarriers, phase detrended per packet.

    Raw material for the shape features. Same mask/unwrap/detrend math as
    csi_core.feature_series — documented duplication, because feature_series
    returns reduced series and the shape features need the full matrices.
    """
    import numpy as np
    csi = remove_hairlines(csi)
    amp = np.abs(csi)
    keep = amp.mean(axis=0) >= 2  # null/guard subcarriers: undefined phase
    if not keep.any():
        z = np.zeros((len(csi), 0))
        return z, z
    csi = csi[:, keep]
    amp = amp[:, keep]
    phase = np.unwrap(np.angle(csi), axis=0)
    x = np.arange(phase.shape[1])
    A = np.vstack([x, np.ones_like(x)]).T
    phase = phase - (A @ np.linalg.lstsq(A, phase.T, rcond=None)[0]).T
    return amp, phase


def clip_series(m, span=NORM_SPAN):
    """Per-packet feature series for the whole clip, in local-sigma units.

    Z-scoring against the trailing 5 s baseline removes the absolute
    amplitude/phase level, which drifts per room, session and AGC state.
    Computed once per clip so every window shares the same baseline.
    "score" is the combined motion level used to locate the impact peak.
    Also carries the raw masked matrices ("ampm", "phz") and the clip's
    median amplitude ("amed") for the per-window shape features.
    """
    import numpy as np
    s20 = feature_series(m)
    S = {"mean": trailing_zscore(s20["mean"], span),
         "max": trailing_zscore(s20["max"], span),
         "amp": trailing_zscore(s20["amp"], span),
         "fast": trailing_zscore(feature_series(m, W=8)["max"], span)}
    score = np.maximum(S["mean"], S["amp"])
    S["score"] = np.convolve(score, np.ones(21) / 21, mode="same")
    S["ampm"], S["phz"] = prep_csi(m)
    S["amed"] = float(np.median(S["ampm"])) if S["ampm"].size else 0.0
    # Room fingerprint for the shape features. Same call offline and live: a
    # live buffer (900 packets, ~12 s) is just a short clip, so the rolling
    # baseline needs no extra buffer in the dashboard or live_demo.
    S["shape_base"] = _shape_baseline(S["ampm"], S["phz"], S["amed"],
                                      S["score"])
    return S


def _moments(x):
    """(skewness, excess kurtosis) of a flat sample; 0,0 when degenerate."""
    import numpy as np
    s = x.std()
    if s < 1e-9:
        return 0.0, 0.0
    z = (x - x.mean()) / s
    return float((z ** 3).mean()), float((z ** 4).mean() - 3.0)


def _shape_features(amw, phw, amed):
    """Scale-free shape descriptors for one window (see CANDIDATES).

    amw/phw: (WIN x K) amplitude / detrended phase slices; amed: clip
    median amplitude. All values are dimensionless, so they need no
    z-score and stay comparable across rooms and sessions.
    """
    import numpy as np
    d = {}
    # Doppler: FFT of the detrended phase per subcarrier. A fall sweeps
    # energy across many Doppler bins (broad, flat spectrum -> high
    # entropy, high centroid); a quiet or slowly moving room concentrates
    # it near DC.
    F = np.fft.rfft(phw * np.hanning(len(phw))[:, None], axis=0)
    P = F.real ** 2 + F.imag ** 2
    P = P / np.maximum(P.sum(axis=0, keepdims=True), 1e-12)
    d["dop_ent"] = float(-(P * np.log(np.maximum(P, 1e-12)))
                         .sum(axis=0).mean())
    fbin = np.arange(1, P.shape[0], dtype=float)[:, None]
    ptot = np.maximum(P[1:].sum(axis=0), 1e-12)
    d["dop_cent"] = float(((P[1:] * fbin).sum(axis=0) / ptot).mean())
    # Spatial variance: across-subcarrier spread per packet, normalised by
    # the packet mean (coefficient of variation). A fall disrupts all
    # subcarriers at once, reshaping the static profile.
    cv = amw.std(axis=1) / np.maximum(amw.mean(axis=1), 1e-9)
    d["spat_cv"] = float(cv.mean())
    d["spat_cv_max"] = float(cv.max())
    # Subcarrier correlation: mean |r| off-diagonal of the amplitude
    # correlation matrix inside the window. Independent noise
    # decorrelates; a body-wide disturbance correlates subcarriers.
    Xc = amw - amw.mean(axis=0)
    sd = Xc.std(axis=0)
    good = sd > 1e-9
    if int(good.sum()) >= 2:
        Xg = Xc[:, good] / sd[good]
        R = (Xg.T @ Xg) / len(amw)
        off = R[~np.eye(R.shape[0], dtype=bool)]
        d["corr_abs"] = float(np.abs(off).mean())
    else:
        d["corr_abs"] = 0.0
    # DAPD-style amplitude histogram: 10 bins over log2(am / clip median)
    # in [-2, +3]. Edges ride the session level, so the fractions are
    # comparable everywhere; falls push mass into the high bins.
    lr = np.log2(np.maximum(amw, 1e-6) / max(amed, 1e-6))
    h, _ = np.histogram(lr, bins=np.linspace(-2.0, 3.0, 11))
    tot = max(int(h.sum()), 1)
    for k in range(10):
        d[f"hist{k}"] = h[k] / tot
    d["skew_amp"], d["kurt_amp"] = _moments(amw.ravel())
    d["skew_ph"], d["kurt_ph"] = _moments(phw.ravel())
    return d


def _shape_baseline(am, ph, amed, score):
    """Median of each CANDIDATE over this clip's calmest windows.

    The room's fingerprint: what each shape feature reads when nobody moves.
    Sampled at half-window stride and capped at ANCHOR_CAP, because a baseline
    is a room statistic, not a precise fit.

    "Calmest" is relative (the quietest two thirds by motion peak), not an
    absolute sigma cut: in a live 12 s buffer the trailing z-score has barely
    warmed up, so absolute sigma values are inflated and a fixed gate would
    reject every window — including in an empty room. Taking the calmest
    share always yields a baseline and still drops the fall itself, which is
    always among the most violent windows.
    """
    import numpy as np
    n = len(am)
    if n < WIN or am.shape[1] < 2 or amed <= 0:
        return None
    step = max(WIN // 2, (n - WIN) // ANCHOR_CAP)
    idx = list(range(0, n - WIN + 1, step))
    k = max(3, 2 * len(idx) // 3)
    idx = sorted(idx, key=lambda i: score[i:i + WIN].max())[:k]
    rows = [_shape_features(am[i:i + WIN], ph[i:i + WIN], amed) for i in idx]
    return np.median(np.array([[r[c] for c in CANDIDATES] for r in rows]),
                     axis=0)


def _shape_window(S, i):
    """Raw (unanchored) shape features for window i, or None if unusable."""
    am = S.get("ampm")
    if (am is None or am.shape[1] < 2 or len(am) < i + WIN
            or S.get("amed", 0.0) <= 0):
        return None
    return _shape_features(am[i:i + WIN], S["phz"][i:i + WIN], S["amed"])


def featurize_window(S, i):
    """Feature vector for window [i, i+WIN) of clip_series output, ordered
    like FEATURES (BASE_FEATURES then anchored candidates).
    Single code path for train and predict — never duplicate this math."""
    import numpy as np
    vm, vx, va = (S["mean"][i:i + WIN], S["max"][i:i + WIN],
                  S["amp"][i:i + WIN])
    f8 = S["fast"][i:i + WIN]
    d = max(0.0, float(vm[1:].max() - vm[0])) if len(vm) > 1 else 0.0
    tail = float(vm[len(vm) * 3 // 4:].mean()) if len(vm) else 0.0
    # physics: motion level 0.2-1.5 s after this window's peak. A fall ends
    # still (low), a jump lands and keeps moving (high).
    sc = S["score"]
    p = i + int(np.argmax(sc[i:i + WIN]))
    post = sc[p + POST_PEAK[0]:p + POST_PEAK[1]]
    post_peak = float(post.mean()) if len(post) >= 10 else float(sc[i:i + WIN].mean())
    base = [float(vm.mean()), float(vm.max()),
            float(vx.mean()), float(vx.max()),
            float(va.mean()), float(va.max()),
            d, int((vm > THR).sum()),
            tail, float(f8.max()) if len(f8) else 0.0, post_peak]
    # Anchored: how far this window's shape sits above the room's own rest
    # value. Subtracting the median is what makes the feature room-invariant;
    # dividing by its spread was tried and rejected — a 12 s live buffer
    # estimates that spread 8-19x too large, which collapsed live recall.
    sb = S.get("shape_base")
    shape = _shape_window(S, i)
    if sb is not None and shape is not None:
        anchored = [float(shape[c] - sb[j]) for j, c in enumerate(CANDIDATES)]
    else:
        anchored = [0.0] * len(CANDIDATES)
    return base + anchored


# ---------- physics-preserving augmentation (synthetic falls) ----------
# Three transforms that keep the wave physics intact: the time axis is
# resampled (fall duration varies with height/speed), a smooth
# per-subcarrier gain rides the clip (body weight / antenna orientation
# change the multipath profile, never just a scalar the z-score would
# erase), and a few subcarriers are zeroed (they drop below the >=2 null
# mask exactly like real dead bins).

def rescale_marks(marks, factor):
    """MARK packet indices after a time warp by `factor`."""
    return [(k, lab, max(0, int(round(p * factor)))) for k, lab, p in marks]


def synth_time_warp(m, factor):
    """Resample the packet axis by `factor` (>1 stretches, <1 compresses).

    Linear blend of adjacent I/Q samples: over a 10-25% stretch neighbours
    are close in phase, so amplitude and phase trajectories survive
    without wrap artifacts."""
    import numpy as np
    m = np.asarray(m)
    n = len(m)
    n2 = max(WIN + 10, int(round(n * factor)))
    pos = np.linspace(0.0, n - 1, n2)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (pos - i0)[:, None]
    return m[i0] * (1 - w) + m[i1] * w


def synth_gain_profile(m, rng, sigma=None):
    """Smooth log-normal per-subcarrier gain, unit mean. sigma ~ +/-20%."""
    import numpy as np
    k = np.asarray(m).shape[1]
    w = rng.normal(0.0, 1.0, k)
    w = np.convolve(w, np.ones(7) / 7, mode="same")
    w = w / (w.std() + 1e-9)
    g = np.exp((rng.uniform(0.10, 0.30) if sigma is None else sigma) * w)
    return np.asarray(m) * (g / g.mean())[None, :]


def synth_dropout(m, rng, lo=3, hi=6):
    """Zero a few random subcarriers (dead bins under a new orientation)."""
    import numpy as np
    m = np.asarray(m).copy()
    k = m.shape[1]
    n = int(rng.integers(lo, hi + 1))
    if n > 0 and k > 8:
        idx = rng.choice(k, size=min(n, k // 8), replace=False)
        m[:, idx] = 0
    return m


def make_synthetic(m, marks, rng, warp=(0.80, 1.25)):
    """One synthetic variant of a clip: (new matrix, rescaled marks)."""
    f = float(rng.uniform(*warp))
    m2 = synth_time_warp(m, f)
    m2 = synth_gain_profile(m2, rng)
    m2 = synth_dropout(m2, rng)
    return m2, rescale_marks(marks, f)


def window_rows(path, clip, classes, pos, use_marks=True):
    """Returns (X, y_idx_or_None, clip). y None when clip not in classes."""
    import numpy as np
    m, _skipped, marks = core_parse(path)
    if len(m) < WIN:
        return np.zeros((0, len(FEATURES))), None, clip
    spans = mark_spans(marks) if use_marks else []
    S = clip_series(m)
    feats, ys = [], []
    for i in range(0, len(m) - WIN + 1, STEP):
        lo, hi = i, i + WIN
        lab = None
        for _l, s, e in spans:
            e = e if e is not None else s
            if s < hi and e > lo:  # overlap
                lab = _l.strip().lower()
                break
        lab = lab or clip
        if classes is not None and lab not in classes:
            continue  # outside this model's class set
        feats.append(featurize_window(S, i))
        ys.append(lab)
    if not feats:
        return np.zeros((0, len(FEATURES))), None, clip
    return np.array(feats), ys, clip


def load_dataset(root, by_folder, classes):
    import numpy as np
    Xs, ys, groups, names = [], [], [], []
    for p, clip in discover_clips(root, by_folder):
        try:
            Xi, yi, _ = window_rows(p, clip, classes, None,
                                    use_marks=not by_folder)
        except Exception as e:
            print(f"skip {p.name}: {e}")
            continue
        if Xi is None or len(Xi) == 0:
            print(f"skip {p.name}: too short / outside classes")
            continue
        Xs.append(Xi)
        ys += yi
        groups += [str(p)] * len(Xi)
        names.append((str(p), clip, len(Xi)))
    if not Xs:
        return None
    return np.vstack(Xs), ys, groups, names


def encode_labels(ys, pos, classes):
    """Binary (pos vs rest) or multiclass. Returns (y_idx, names)."""
    import numpy as np
    if pos:
        return np.array([1 if y in pos else 0 for y in ys]), ["rest"] + sorted(pos)
    uniq = classes or sorted(set(ys))
    idx = {c: i for i, c in enumerate(uniq)}
    return np.array([idx[y] for y in ys]), uniq


def train_report(X, y, groups, names, class_names, out_dir=None):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import confusion_matrix, classification_report
    from collections import Counter
    print(f"clips={len(names)} windows={len(y)}")
    cc = Counter()
    for _n, c, k in names:
        cc[c] += 1
    print("clip counts:", dict(sorted(cc.items())))
    ncv = max(2, min(len(names), 5))
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=0, n_jobs=4)
    from joblib import parallel_backend
    with parallel_backend("threading"):  # loky pools hang on many folds here
        pred = cross_val_predict(clf, X, y, groups=groups,
                                 cv=GroupKFold(n_splits=ncv))
    cm = confusion_matrix(y, pred, labels=list(range(len(class_names))))
    rep = classification_report(y, pred, labels=list(range(len(class_names))),
                                target_names=class_names, zero_division=0)
    print(f"leave-one-clip-out accuracy={(pred == y).mean():.3f}")
    print(cm)
    print(rep)
    clf.fit(X, y)
    imps = sorted(zip(FEATURES, clf.feature_importances_), key=lambda t: -t[1])
    print("importances:")
    for f, imp in imps:
        print(f"  {f}: {imp:.3f}")
    lines = [f"date: {datetime.now().isoformat(timespec='seconds')}",
             f"clips={len(names)} windows={len(y)} cv_folds={ncv}",
             f"classes={class_names}", f"clip_counts={dict(sorted(cc.items()))}",
             f"accuracy={(pred == y).mean():.3f}", "confusion:", str(cm),
             rep, "importances:"]
    lines += [f"  {f}: {imp:.3f}" for f, imp in imps]
    for n, c, k in names:
        lines.append(f"  clip {n} class={c} windows={k}")
    if out_dir:
        import joblib
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": clf, "features": FEATURES, "win": WIN,
                     "step": STEP, "thr": THR, "norm_span": NORM_SPAN,
                     "classes": class_names}, out_dir / "model.joblib")
        (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
        print(f"saved -> {out_dir}/model.joblib + report.txt")
    return clf


# ---------- model manager ----------

def cmd_models():
    if not MODELS.is_dir():
        print("no models/ yet — create one with --new NAME --from DATASET_DIR")
        return
    for m in sorted(p for p in MODELS.iterdir() if p.is_dir()):
        import json
        cfg = {}
        if (m / "config.json").is_file():
            try:
                cfg = json.loads((m / "config.json").read_text())
            except ValueError:
                pass
        ds = m / "dataset"
        counts = {}
        if ds.is_dir():
            for log in ds.rglob("*.log"):
                rel = log.parent.relative_to(ds)
                key = str(rel) if str(rel) != "." else clip_class(log)
                counts[key] = counts.get(key, 0) + 1
        rep = ""
        if (m / "report.txt").is_file():
            for line in (m / "report.txt").read_text().splitlines():
                if line.startswith("accuracy="):
                    rep = f" {line}"
                    break
        print(f"{m.name}: {counts or 'no dataset'}{rep or ' (untrained)'}")


def cmd_new(name, src, classes):
    import json
    dest = MODELS / name
    if dest.exists():
        sys.exit(f"models/{name} exists — pick another name (models are never overwritten)")
    src = Path(src)
    logs = sorted(p for p in src.rglob("*.log") if p.is_file())
    if not logs:
        sys.exit(f"no .log files under {src}")
    for p in logs:
        rel = p.relative_to(src)
        t = dest / "dataset" / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, t)
        side = p.with_suffix(".json")
        if side.is_file():
            shutil.copy2(side, t.with_suffix(".json"))
    cfg = {"name": name, "created": datetime.now().isoformat(timespec="seconds"),
           "source": str(src), "classes": classes or [],
           "win": WIN, "step": STEP, "thr": THR}
    (dest / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"models/{name}: copied {len(logs)} clips + sidecars; config written")


def cmd_delete(name):
    import shutil as _sh
    dest = MODELS / name
    if not dest.is_dir():
        sys.exit(f"no such model: {name}")
    ans = input(f"delete models/{name} ({sum(1 for _ in dest.rglob('*.log'))} clips)? [y/N] ")
    if ans.strip().lower() == "y":
        _sh.rmtree(dest)
        print("deleted")
    else:
        print("kept")


def cmd_train(name, pos):
    import json
    import numpy as np
    dest = MODELS / name
    if not dest.is_dir():
        sys.exit(f"no such model: {name} (create with --new)")
    cfg = json.loads((dest / "config.json").read_text()) if (dest / "config.json").is_file() else {}
    classes = cfg.get("classes") or None
    ds = dest / "dataset"
    by_folder = any(p.parent != ds for p in ds.rglob("*.log"))
    data = load_dataset(ds, by_folder, classes)
    if data is None:
        sys.exit("no usable clips in model dataset")
    X, ys, groups, names = data
    if pos:
        y, class_names = encode_labels(ys, pos, None)
        if len(set(y)) < 2:
            sys.exit(f"--pos {pos} matches nothing/all: check class names")
    else:
        uniq = classes or sorted(set(ys))
        if len(uniq) < 2:
            sys.exit(f"need 2+ classes, found {uniq}")
        y, class_names = encode_labels(ys, None, uniq)
    train_report(X, y, groups, names, class_names, out_dir=dest)


def cmd_predict(model_name, logfile, verbose):
    import time
    import numpy as np
    import joblib
    dest = MODELS / model_name
    bundle_path = dest / "model.joblib"
    if not bundle_path.is_file():
        sys.exit(f"no trained model at {bundle_path} (run --train {model_name})")
    b = joblib.load(bundle_path)
    if b.get("features") != FEATURES:
        sys.exit("model features differ from this script — retrain with current code")
    span = b.get("norm_span")
    if span is None:
        sys.exit("model predates per-clip z-score normalisation — retrain")
    global WIN, STEP, THR
    WIN, STEP, THR = b.get("win", WIN), b.get("step", STEP), b.get("thr", THR)
    classes = b.get("classes", [])
    m, skipped, marks = core_parse(logfile)
    if len(m) < WIN:
        sys.exit("clip too short for one window")
    clf = b["model"]
    clf.n_jobs = 1  # n_jobs=-1 parallel overhead per call dwarfs a 10-feature predict
    S = clip_series(m, span)
    rows, probs, ms = [], [], []
    for i in range(0, len(m) - WIN + 1, STEP):
        x = np.array([featurize_window(S, i)])
        t0 = time.perf_counter()
        pr = clf.predict_proba(x)[0]
        ms.append((time.perf_counter() - t0) * 1000)
        rows.append((i, classes[int(pr.argmax())], float(pr.max()), pr))
        probs.append(pr)
    probs = np.array(probs)
    ms = np.array(ms)
    best = int(probs.max(axis=0).argmax())
    top_cls = classes[best]
    top_conf = float(probs[:, best].max())
    peak_i = int(np.argmax(probs[:, best]))
    frac = {(c): float((np.array([r[1] for r in rows]) == c).mean()) for c in classes}
    print(f"file: {logfile}  windows={len(rows)} model={model_name}")
    print(f"verdict: {top_cls}  confidence={top_conf:.2f} "
          f"(peak window {peak_i}, ~{peak_i * STEP / 70:.1f}s in)")
    print(f"window share: {', '.join(f'{c}={frac[c]:.0%}' for c in classes)}")
    print(f"inference: mean {ms.mean():.3f}ms p99 {np.percentile(ms, 99):.3f}ms per window")
    spans = mark_spans(marks)
    if spans:
        agree = tot = 0
        for i, pred_c, _p, _pr in rows:
            lo, hi = i, i + WIN
            for _l, s, e in spans:
                e = e if e is not None else s
                if s < hi and e > lo:
                    tot += 1
                    agree += (pred_c == _l.strip().lower())
                    break
        print(f"mark self-check: {agree}/{tot} windows agree with marks"
              + (" (marks use labels outside model classes — partial credit only)"
                 if tot and agree < tot else ""))
    if verbose:
        for i, pred_c, conf, pr in rows:
            print(f"  win{i}: {pred_c} {conf:.2f} "
                  + " ".join(f"{c}={p:.2f}" for c, p in zip(classes, pr)))


def main():
    global WIN, STEP
    ap = argparse.ArgumentParser(description="fall/ADL classifier + model manager")
    ap.add_argument("--pos", default="", help="binary positives, comma list")
    ap.add_argument("--classes", default="", help="multiclass set, comma list")
    ap.add_argument("--dir", default="dataset/non_cluttered")
    ap.add_argument("--win", type=int, default=WIN)
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--by-folder", action="store_true",
                    help="class from parent folder (dataset mode)")
    ap.add_argument("--models", action="store_true", help="list models")
    ap.add_argument("--new", metavar="NAME", help="create model from --from DATASET")
    ap.add_argument("--from", dest="src", metavar="DATASET", help="source for --new")
    ap.add_argument("--train", metavar="NAME", help="train a model")
    ap.add_argument("--delete", metavar="NAME", help="delete a model")
    ap.add_argument("--predict", nargs=2, metavar=("NAME", "LOG"),
                    help="score a log with a trained model")
    ap.add_argument("--verbose", action="store_true", help="per-window table")
    args = ap.parse_args()
    WIN, STEP = args.win, args.step

    if args.models:
        return cmd_models()
    if args.delete:
        return cmd_delete(args.delete)
    if args.new:
        if not args.src:
            sys.exit("--new NAME needs --from DATASET_DIR")
        classes = [c.strip().lower() for c in args.classes.split(",") if c.strip()]
        return cmd_new(args.new, args.src, classes)
    if args.train:
        pos = {p.strip().lower() for p in args.pos.split(",") if p.strip()}
        return cmd_train(args.train, pos)
    if args.predict:
        return cmd_predict(args.predict[0], args.predict[1], args.verbose)

    # quick path (no model): --pos = binary, no --pos + folder classes = multiclass
    pos = {p.strip().lower() for p in args.pos.split(",") if p.strip()}
    if not pos and not args.by_folder:
        pos = {"fall"}  # flat captures/ stays binary by default
    import numpy as np
    data = load_dataset(args.dir, args.by_folder, None)
    if data is None:
        sys.exit("no usable clips (did you mean --by-folder?)")
    X, ys, groups, names = data
    y, class_names = encode_labels(ys, pos, None)
    if len(set(y)) < 2:
        sys.exit(f"--pos {sorted(pos)} matches nothing/all: check class names")
    train_report(X, y, groups, names, class_names)


if __name__ == "__main__":
    main()
