# Cross-room results (baseline-anchored features)

> **Superseded for the paper by `results_cross_room_grouped.md`.** This file
> is the earlier single-split, clip-wide-label run. The grouped run keeps each
> real fall with its synthetic copies and reports mean ± SD.

Run: `python3 train_cross_env.py` on 2026-11-12, over `dataset/non_cluttered`
(36 fall / 32 sit-to-stand / 32 stand-to-sit = 100 clips) and
`dataset/cluttered` (43 fall / 32 sit-to-stand / 33 stand-to-sit / 5 baseline
= 113 clips). RandomForest, 200 trees, balanced, all 30 features
(11 base + 19 baseline-anchored shape features). Window 140 packets (~2 s),
step 70 (50% overlap). Every feature is computed relative to its own clip's
baseline, so anchoring is ON in both directions.

## Window level

| Direction | Windows | Acc | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| non_cluttered -> cluttered | 2260 (38% fall) | 0.634 | 0.579 | 0.141 | 0.226 | 0.589 |
| cluttered -> non_cluttered | 1994 (36% fall) | 0.597 | 0.440 | 0.425 | 0.432 | 0.615 |
| pooled, leave-one-room-out | 4254 | 0.617 | 0.472 | 0.270 | 0.344 | 0.589 |
| always predict "rest" | — | 0.639 / 0.619 | — | 0.000 | — | 0.500 |

Window-level accuracy is **at or below the always-rest baseline** in both
directions, and AUC sits barely above chance (0.59 / 0.62).

## Clip level (alert if any window in the clip fires, threshold 0.5)

| Direction | Clips | AUC | Recall | False-alarm rate |
|---|---|---|---|---|
| non_cluttered -> cluttered | 113 | 0.685 | 0.81 | 0.53 |
| cluttered -> non_cluttered | 100 | 0.789 | 1.00 | 0.95 |

Clip-level recall looks respectable only because the model fires on almost
everything: it alarms on 53% and 95% of non-fall clips. A detector that
flags nine of ten quiet clips is not deployable.

## Reading

The baseline-anchoring idea is sound in principle — both the window z-score and
the shape-feature anchor are computed inside each clip, so no room-level offset
is carried into the features. But the experiment shows it is **not sufficient**:
a model trained in one room does not rank falls above activities of daily living
in the other. The anchor removes the room's static multipath offset, yet the
discriminative dynamics of a fall still vary with geometry, distance and
clutter, and the Random Forest learned decision boundaries that fit the training
room's feature distribution rather than a room-independent one.

The 0.99 AUC / 100% recall figure in `script.md` is **not** a cross-room result.
`models/demo_model.joblib` records `trained_on: ['cluttered']` and is validated
by leave-one-clip-out *within* that room with 2x synthetic augmentation, where
every fold's training set contains clips from the same room. Using it as the
cross-room number is the single most likely thing a panelist could catch.

## What to claim instead

Report the two numbers separately and label them honestly:

1. Within-room, leave-one-clip-out (same room in train and test): strong.
2. Cross-room transfer (this table): near chance; the open problem.

That framing is defensible, matches the data on disk, and turns the failure into
the paper's actual research finding: baseline anchoring alone does not solve
domain shift, which motivates the next experiment (anchoring plus per-room
calibration data, or a domain-adversarial / feature-standardisation approach).
