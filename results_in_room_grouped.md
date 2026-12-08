# In-room 5-fold results — grouped synthetic copies

Run: `python3 eval_in_room_grouped.py` on 2026-11-12.
Raw JSON: `results_in_room_grouped.json`.

## Data used

| Room | Real clips | Real falls | ADL | Baseline | Synthetic falls |
|---|---:|---:|---:|---:|---:|
| `non_cluttered` ("empty") | 100 | 36 | 64 | 0 | 72 |
| `cluttered` | 113 | 43 | 65 | 5 | 86 |
| **Total** | **213** | **79** | **129** | **5** | **158** |

ADL = sit-to-stand + stand-to-sit. The non-cluttered room has no clean
baseline clips; its 5 baseline captures are quarantined because they contain
motion. Synthetic falls = 2 per real fall, so 237 fall clips including
synthetic copies.

## Protocol

- Features: 30 (11 base + 19 baseline-anchored shape), same as the model.
- Labels: mark-gated, exactly like `train_demo.py`.
- Augmentation: 2 synthetic falls per real fall (`train_fall.make_synthetic`).
- 5-fold `GroupKFold` over parent clips. Every real fall and all of its
  synthetic copies are in the same fold; no parent appears in both train and
  test.
- Model: RandomForest, 200 trees, `class_weight="balanced"`, threshold 0.5.
- Mean ± SD is the sample standard deviation across the 5 folds.

The **real-only** table is the deployment-relevant one: the model trains on
real + synthetic falls, but the held-out fold is scored on real clips only.
The **all-variant** table also scores the held-out synthetic copies. That is
the literal "real + synthetic" protocol, but it inflates clip-level recall to
100% because each fall gets three chances to fire. Do not use the all-variant
clip recall as the headline.

## Real-only held-out (honest, deployment-relevant)

| Room | Level | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---:|---:|---:|---:|---:|
| non_cluttered | window | 0.889 ± 0.012 | 0.572 ± 0.080 | 0.418 ± 0.083 | 0.473 ± 0.031 | 0.886 ± 0.008 |
| non_cluttered | clip | 0.741 ± 0.099 | 0.603 ± 0.125 | 0.943 ± 0.078 | 0.728 ± 0.090 | 0.880 ± 0.048 |
| cluttered | window | 0.902 ± 0.012 | 0.562 ± 0.162 | 0.329 ± 0.172 | 0.409 ± 0.182 | 0.855 ± 0.032 |
| cluttered | clip | 0.747 ± 0.120 | 0.614 ± 0.151 | 0.803 ± 0.228 | 0.694 ± 0.181 | 0.880 ± 0.092 |

Always-rest baselines: non_cluttered window 0.792, clip 0.640; cluttered
window 0.810, clip 0.619.

## All held-out variants (real + synthetic)

| Room | Level | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---:|---:|---:|---:|---:|
| non_cluttered | window | 0.845 ± 0.020 | 0.680 ± 0.074 | 0.504 ± 0.060 | 0.574 ± 0.033 | 0.861 ± 0.028 |
| non_cluttered | clip | 0.761 ± 0.105 | 0.616 ± 0.127 | 1.000 ± 0.000 | 0.757 ± 0.095 | 0.996 ± 0.010 |
| cluttered | window | 0.844 ± 0.016 | 0.631 ± 0.087 | 0.413 ± 0.073 | 0.498 ± 0.076 | 0.824 ± 0.028 |
| cluttered | clip | 0.816 ± 0.050 | 0.676 ± 0.080 | 1.000 ± 0.000 | 0.804 ± 0.058 | 0.994 ± 0.010 |

## Reading

Within-room performance is much stronger than cross-room: real-only clip
recall is 0.94 / 0.80, clip AUC 0.88 / 0.88, and window AUC 0.89 / 0.86.
Window recall at the fixed 0.5 threshold is lower (0.42 / 0.33) because the
windows are heavily imbalanced; AUC is the better summary at window level.

The 100% all-variant clip recall is not a real improvement. It is the max
over three variants of each held-out fall, so the synthetic copies act as
extra alarm opportunities. Grouping them into the same fold prevents leakage,
but it does not make them independent test samples. Report the real-only
numbers.

## Subcarrier count

The project uses **52 usable data subcarriers**, not 128. The raw ESP32-S3
CSI row is 128 complex bins because it contains two 64-bin LTF halves:
bins 0–63 are the L-LTF and bins 64–127 are a scaled HT-LTF duplicate. The
first 64-bin half has exactly 52 bins above the null/guard mask; the second
half is the same channel, not 128 independent subcarriers. The parser keeps
both halves to undo the HT-LTF 0.5x scale flips, which is why
`m.shape[1]` prints 128. In the paper, say 52 usable subcarriers (HT20) and,
if needed, explain the 128-bin duplicate buffer.
