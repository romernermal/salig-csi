#!/usr/bin/env python3
"""Cross-room fall-vs-rest with baseline-anchored features.

Direction A: train non_cluttered -> test cluttered.
Direction B: train cluttered     -> test non_cluttered.

Source falls get AUG synthetic copies (train_fall.make_synthetic). GroupKFold
over source parent clips keeps every real fall and all its synthetic copies in
the same fold. The target room is scored on real clips only, so synthetic
copies can never inflate the test score.

Labels are mark-gated exactly like train_demo.py: a window is positive only
when it overlaps a MARK span in a fall clip. Windows in the quiet lead-in/out
of a fall clip are negative, as are all ADL/baseline windows.

Usage: python3 eval_cross_room_grouped.py [--aug 2] [--folds 5] [--seed 0]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import parallel_backend
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_fall as tf  # noqa: E402
from csi_core import mark_spans, parse_log  # noqa: E402

ROOMS = ("non_cluttered", "cluttered")
THR = 0.5


def load_room(room, aug, seed):
    """Feature rows for one room, real + synthetic fall variants.

    Returns X, y (mark-gated window label), groups (parent clip path), syn
    (True for a synthetic variant), clip_fall (True for every window of a
    fall clip), and per-clip counts.
    """
    rng = np.random.default_rng(seed)
    X, y, groups, syn, clip_fall = [], [], [], [], []
    clips = []
    tot_frames = tot_skipped = 0
    for path, clip in tf.discover_clips(HERE / "dataset" / room, True):
        m, skipped, marks = parse_log(path)
        tot_frames += len(m)
        tot_skipped += skipped
        if skipped:
            print(f"note {room}/{path.name}: frames={len(m)} skipped={skipped}")
        if len(m) < tf.WIN:
            continue
        variants = [(m, marks, False)]
        if clip == "fall":
            for _ in range(aug):
                m2, mk2 = tf.make_synthetic(m, marks, rng)
                variants.append((m2, mk2, True))
        n_win = n_pos = 0
        for mm, mk, is_syn in variants:
            S = tf.clip_series(mm)
            spans = mark_spans(mk)
            for i in range(0, len(mm) - tf.WIN + 1, tf.STEP):
                hit = any(s < i + tf.WIN and (e if e is not None else s) > i
                          for _l, s, e in spans)
                label = 1 if (clip == "fall" and hit) else 0
                X.append(tf.featurize_window(S, i))
                y.append(label)
                groups.append(str(path))
                syn.append(is_syn)
                clip_fall.append(clip == "fall")
                n_win += 1
                n_pos += label
        clips.append((path.name, clip, n_win, n_pos, len(variants)))
    print(f"loaded {room}: clips={len(clips)} frames={tot_frames} skipped={tot_skipped}")
    return (np.array(X), np.array(y), np.array(groups), np.array(syn),
            np.array(clip_fall), clips)


def metrics(y, prob, thr=THR):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y) if len(y) else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, prob) if len(set(y)) > 1 else float("nan")
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc,
            "n": int(len(y)), "fall": int(y.sum()), "tn": int(tn),
            "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def clip_level(y, prob, groups, clip_fall, thr=THR):
    """One score per real clip: max window probability, folder label."""
    uniq = np.unique(groups)
    cmax = np.array([prob[groups == c].max() for c in uniq])
    cy = np.array([int(clip_fall[groups == c][0]) for c in uniq])
    return metrics(cy, cmax, thr=thr)


def summarize(rows, key):
    vals = np.array([r[key] for r in rows], dtype=float)
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def run_direction(src, tgt, data, aug, folds, seed):
    Xs, ys, gs, syn_s, fall_s = data[src][:5]
    Xt_all, yt_all, gt_all, syn_t, fall_t = data[tgt][:5]
    real = ~syn_t
    assert not syn_t[real].any(), "target room must be scored on real clips only"
    Xt, yt, gt, ft = Xt_all[real], yt_all[real], gt_all[real], fall_t[real]
    print(f"\n=== {src} -> {tgt} ===")
    print(f"source: {len(np.unique(gs))} real clips, {len(ys)} windows "
          f"({ys.mean():.1%} fall), {int((~syn_s).sum())} real rows")
    print(f"target: {len(np.unique(gt))} real clips, {len(yt)} windows "
          f"({yt.mean():.1%} fall), {int(ft.sum())} fall-clip rows")

    gkf = GroupKFold(n_splits=folds)
    win_rows, clip_rows, thrs = [], [], []
    oof_src = np.zeros(len(ys), dtype=float)
    for k, (tr, va) in enumerate(gkf.split(Xs, ys, gs), 1):
        assert not (set(gs[tr]) & set(gs[va])), "group split across folds"
        clf = tf.fit_rf(Xs[tr], ys[tr], gs[tr], random_state=seed)
        col = tf.resolve_pos_col(clf, 1)
        oof_src[va] = clf.predict_proba(Xs[va])[:, col]
        # Per-fold OOF threshold on source train real clips
        tr_real = ~syn_s[tr]
        thr_f, *_ = tf.select_oof_threshold(
            oof_src[va][~syn_s[va]], gs[va][~syn_s[va]], fall_s[va][~syn_s[va]], max_far=0.10,
        )
        thrs.append(thr_f)
        p = clf.predict_proba(Xt)[:, col]
        mw = metrics(yt, p, thr=thr_f)
        mc = clip_level(yt, p, gt, ft, thr=thr_f)
        win_rows.append(mw)
        clip_rows.append(mc)
        print(f"  fold {k} (thr={thr_f:.3f}): train {len(np.unique(gs[tr]))} groups / "
              f"{len(tr)} windows | window acc {mw['acc']:.3f} "
              f"prec {mw['prec']:.3f} rec {mw['rec']:.3f} "
              f"f1 {mw['f1']:.3f} auc {mw['auc']:.3f} | clip acc "
              f"{mc['acc']:.3f} prec {mc['prec']:.3f} rec {mc['rec']:.3f} "
              f"f1 {mc['f1']:.3f} auc {mc['auc']:.3f}")

    # Full-source fit using real-only source OOF <=10% FAR threshold
    src_real = ~syn_s
    thr_full, src_rec, src_far, *_ = tf.select_oof_threshold(
        oof_src[src_real], gs[src_real], fall_s[src_real], max_far=0.10,
    )
    clf = tf.fit_rf(Xs, ys, gs, random_state=seed)
    p = clf.predict_proba(Xt)[:, tf.resolve_pos_col(clf, 1)]
    full_w = metrics(yt, p, thr=thr_full)
    full_c = clip_level(yt, p, gt, ft, thr=thr_full)
    tgt_far = full_c["fp"] / max(1, full_c["fp"] + full_c["tn"])

    print(f"  source OOF threshold (<=10% FAR): thr={thr_full:.3f} "
          f"src_recall={src_rec:.3f} src_FAR={src_far:.3f}")
    print(f"  window 5-fold mean±sd: " + " ".join(
        f"{k}={summarize(win_rows, k)[0]:.3f}±{summarize(win_rows, k)[1]:.3f}"
        for k in ("acc", "prec", "rec", "f1", "auc")))
    print(f"  clip   5-fold mean±sd: " + " ".join(
        f"{k}={summarize(clip_rows, k)[0]:.3f}±{summarize(clip_rows, k)[1]:.3f}"
        for k in ("acc", "prec", "rec", "f1", "auc")))
    print(f"  full-source window: acc {full_w['acc']:.3f} prec "
          f"{full_w['prec']:.3f} rec {full_w['rec']:.3f} f1 {full_w['f1']:.3f} "
          f"auc {full_w['auc']:.3f} (tp{full_w['tp']} fp{full_w['fp']} "
          f"fn{full_w['fn']} tn{full_w['tn']})")
    print(f"  full-source clip:   acc {full_c['acc']:.3f} prec "
          f"{full_c['prec']:.3f} rec {full_c['rec']:.3f} f1 {full_c['f1']:.3f} "
          f"auc {full_c['auc']:.3f} FAR={tgt_far:.3f} (tp{full_c['tp']} fp{full_c['fp']} "
          f"fn{full_c['fn']} tn{full_c['tn']})")
    print(f"  always-rest window acc: {1 - yt.mean():.3f}; "
          f"always-rest clip acc: {1 - ft.mean():.3f}")

    return {"source": src, "target": tgt,
            "source_clips": int(len(np.unique(gs))),
            "source_windows": int(len(ys)), "source_fall_rate": float(ys.mean()),
            "target_clips": int(len(np.unique(gt))),
            "target_windows": int(len(yt)), "target_fall_rate": float(yt.mean()),
            "oof_threshold": thr_full, "source_oof_recall": src_rec, "source_oof_far": src_far,
            "window_folds": win_rows, "clip_folds": clip_rows,
            "window_full": full_w, "clip_full": full_c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=2,
                    help="synthetic falls per real fall (default 2)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results_cross_room_grouped.json"))
    args = ap.parse_args()

    t0 = time.time()
    data = {}
    for room in ROOMS:
        print(f"loading {room} ...", flush=True)
        data[room] = load_room(room, args.aug, args.seed)
        c = data[room][5]
        print(f"  {len(c)} real clips, {len(data[room][1])} windows "
              f"({data[room][1].mean():.1%} fall), "
              f"{time.time() - t0:.0f}s", flush=True)

    out = [run_direction(src, tgt, data, args.aug, args.folds, args.seed)
           for src, tgt in (("non_cluttered", "cluttered"),
                            ("cluttered", "non_cluttered"))]
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nsaved -> {args.out} ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
