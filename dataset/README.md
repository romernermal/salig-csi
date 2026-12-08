# dataset layout

One folder per room, one folder per class inside it:

    dataset/non_cluttered/{fall,sit_to_stand,stand_to_sit}/       36/32/32
    dataset/cluttered/{fall,sit_to_stand,stand_to_sit,baseline}/  43/32/33/5
    dataset/quarantine/                   5 contaminated non-cluttered baseline clips
    dataset/quarantine/jumps/             66 jump clips (cluttered__jump/, non_cluttered__jump/)

**Jumps are quarantined (2026-10-27) and excluded from every training run**
— the demo model is Fall vs Sit/Stand/Baseline only. `train_fall.py`
additionally refuses any clip whose class or path contains `jump`,
`quarantine` or `jumps`, so dropping a stray jump folder back in cannot
leak into a model.

`train_fall.py` takes the class from the parent folder (`--by-folder`), so
adding a room needs no code change: put clips in `dataset/<room>/<class>/`
and train per room (`--dir dataset/cluttered`) or pool rooms
(`--dir dataset`). `train_cross_env.py` runs the A/B/C cross-room experiment
and writes `models/model_{a,b,c}_*.joblib`.

Recording-name -> class:

| capture prefix | folder |
|---|---|
| `V2fall*`, `V3fall*`, `v2test*`, `ClutteredFall*` | `fall` |
| `Jump*`, `Clutteredjum*` (includes the `jum1` typo) | `jump` (quarantined) |
| `Chairstand*`, `Floorstand*`, `Clutteredstand*` (getting up) | `sit_to_stand` |
| `Chairsit*`, `Floorsit*`, `Clutteredsit*` (going down) | `stand_to_sit` |
| `chill*`, `Chill*`, `Clutteredchill*` (no MARK lines) | `baseline` |

Do not touch the MARK text inside the logs; it is stale (e.g.
`V3fall1_*.log` carries `MARK,START,V3fall0,...`, `Clutteredjump18_*.log`
carries `Clutteredjump17`). Folder names are the label.

The non-cluttered `baseline/` folder is gone: those 5 clips contain motion
and sit in `quarantine/` until clean empty-room clips are recorded.
`stat_fall_captures/` is parked (its `empty/` links were removed with them).
