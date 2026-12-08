# Cross-room results — grouped, synthetic-aware rerun

Run: `python3 eval_cross_room_grouped.py` on 2026-11-12.
Raw JSON: `results_cross_room_grouped.json`.

## Data actually used

| Room | Real clips | Fall | Sit-to-stand | Stand-to-sit | Baseline |
|---|---:|---:|---:|---:|---:|
| `non_cluttered` ("empty") | 100 | 36 | 32 | 32 | 0 |
| `cluttered` | 113 | 43 | 32 | 33 | 5 |

79 real falls total, not 86. The 5 clean baseline clips are all in the
cluttered room; the 5 non-cluttered baseline clips are quarantined because
they contain motion. The model uses **30** features: 11 base + 19
baseline-anchored shape features (the older report's "31 / 11 + 20" is a
miscount).

Implementation caveat: the anchor in the code is **per clip**, not a
separate 30 s empty-room recording. The base features use a causal trailing
5 s z-score (350 packets), and each shape feature subtracts the median over
the clip's calmest two-thirds of windows. The paper's methods text should say
that, not "30-second empty-room baseline".

## Protocol

- Features: per-clip trailing z-score for the 11 base features, plus the 19
  shape features minus the same clip's quiet-baseline median. Anchoring is on
  in both directions.
- Labels: mark-gated, exactly like `train_demo.py`. A window is positive only
  if it overlaps a MARK span inside a fall clip. Lead-in/lead-out, ADL and
  baseline windows are negative.
- Augmentation: 2 synthetic falls per real fall, **training room only**
  (`train_fall.make_synthetic`: time warp + per-subcarrier gain + dropout).
- Grouping: 5-fold `GroupKFold` over training-room parent clips. Every real
  fall and all of its synthetic copies stay in the same fold.
- Target room: real clips only, never augmented, never seen in training.
- Model: RandomForest, 200 trees, `class_weight="balanced"`, threshold 0.5
  fixed before seeing the target room.
- Mean ± SD is the sample standard deviation across the 5 folds.

## Window level (2 s windows, 50% overlap)

| Direction | Windows (fall %) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| non_cluttered -> cluttered | 2260 (11.1%) | 0.877 ± 0.005 | 0.391 ± 0.030 | 0.194 ± 0.019 | 0.258 ± 0.013 | 0.789 ± 0.011 |
| cluttered -> non_cluttered | 1994 (12.0%) | 0.853 ± 0.006 | 0.303 ± 0.026 | 0.169 ± 0.022 | 0.216 ± 0.020 | 0.743 ± 0.010 |
| Always predict "rest" | — | 0.889 / 0.880 | — | 0.000 | — | 0.500 |

Window accuracy is **below the always-rest baseline** in both directions.
AUC is above chance, so the ranking carries some signal, but the 0.5
threshold is badly calibrated for the target room.

## Clip level (alert if any window in the clip fires)

| Direction | Clips (fall) | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---:|---:|---:|---:|---:|
| non_cluttered -> cluttered | 113 (43) | 0.678 ± 0.018 | 0.561 ± 0.019 | 0.702 ± 0.058 | 0.623 ± 0.030 | 0.761 ± 0.012 |
| cluttered -> non_cluttered | 100 (36) | 0.526 ± 0.025 | 0.409 ± 0.020 | 0.711 ± 0.064 | 0.519 ± 0.030 | 0.578 ± 0.032 |

Clip-level recall looks usable (0.70 / 0.71), but it comes with many false
alarms. Always-rest clip accuracy is 0.619 (cluttered) / 0.639
(non_cluttered); the cluttered -> non_cluttered model is below it. With a
model trained on all source clips, the held-out room gives:

| Direction | TP | FP | FN | TN | Fall recall | False-alarm rate |
|---|---:|---:|---:|---:|---:|---:|
| non_cluttered -> cluttered | 34 | 19 | 9 | 51 | 0.791 | 19/70 = 0.271 |
| cluttered -> non_cluttered | 28 | 39 | 8 | 25 | 0.778 | 39/64 = 0.609 |

The cluttered -> non_cluttered direction is the worse one: clip-level AUC
0.578 (near chance) and 61% of quiet/ADL clips trigger an alarm.

## Full-source fit (one model per direction, all source clips)

| Direction | Level | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---:|---:|---:|---:|---:|
| non_cluttered -> cluttered | window | 0.886 | 0.468 | 0.236 | 0.314 | 0.790 |
| non_cluttered -> cluttered | clip | 0.752 | 0.642 | 0.791 | 0.708 | 0.774 |
| cluttered -> non_cluttered | window | 0.850 | 0.305 | 0.192 | 0.235 | 0.760 |
| cluttered -> non_cluttered | clip | 0.530 | 0.418 | 0.778 | 0.544 | 0.612 |

## Earlier single-split run (verified from saved models)

`models/model_a_non_cluttered.joblib` and `model_b_cluttered.joblib` are a
real earlier run (2026-11-12 10:30). Reloading them reproduces the old
`results_cross_room.md` numbers:

| Direction | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| non_cluttered -> cluttered | 0.634 | 0.579 | 0.141 | 0.226 | 0.589 |
| cluttered -> non_cluttered | 0.597 | 0.440 | 0.425 | 0.432 | 0.615 |

That run used clip-wide labels (every window of a fall clip was positive)
and no synthetic copies, so it is not directly comparable to the table above.
It also does not answer the "same fold" requirement.

## Reading

Baseline anchoring is working as designed — every feature is normalized
inside its own clip (trailing z-score for the base features, quiet-baseline
median for the shape features), so no room-level offset is carried in — but
it is **not sufficient for cross-room transfer**. The model still ranks falls above
chance (window AUC 0.79 / 0.74), yet at a fixed 0.5 threshold it misses most
fall windows and, at clip level, either misses falls or alarms on most quiet
clips depending on direction.

The 0.99 AUC / 100% recall figure in `script.md` is **not** a cross-room
result. It is the within-room, leave-one-clip-out demo model on the cluttered
room. Do not label it as cross-room in the paper.

Defensible claim: within-room performance is strong; cross-room transfer with
baseline-anchored features alone remains weak and direction-dependent. That
is the finding, and it motivates per-room calibration or domain adaptation.
