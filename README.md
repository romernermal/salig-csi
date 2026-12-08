# salig-csi

Private code-review snapshot of the Wi-Fi CSI fall-detection project: two ESP32-S3
boards (one TX, one RX) stream Channel State Information over USB serial to a
laptop, where it is parsed, labelled and used to train fall detectors.

## What is in this repo

- `csi_core.py` — the single shared parser/DSP layer for `.log` captures and the live serial stream. **All** CSI reading must go through `parse_log()` / `Reader` (see the golden rule in `AGENTS.md`).
- `analyze_csi.py`, `csi_recorder.py`, `csi_recorder_v2.py`, `csi_dashboard.py`, `csi_viewer.py`, `live_demo.py` — analysis, recording, dashboard, viewing and live demo.
- `train_fall.py`, `train_demo.py`, `train_cross_env.py`, `eval_cross_room_grouped.py`, `eval_in_room_grouped.py`, `select_features.py`, `statistical_fall_detection.py`, `calibrate_stat_fall.py`, `replay_stat_fall.py` — ML and statistical detection.
- `tests/` — first-party tests. (A bundled `wisense/` library existed in earlier snapshots but is not part of the current workspace.)
- `IMPORTANT! OPTIMIZATIONS.txt` — current optimization plan, affected files and ranked follow-up fixes.
- `documentation.md` — methodology and replication log; `AGENTS.md` — workspace rules and hardware facts.
- `mobile_app.html`, `mobile_apk/` — mobile front-end source (build output and `node_modules` excluded).
- `esp-csi/examples/get-started/{csi_recv,csi_send}/{main/app_main.c,sdkconfig.defaults}` — the two vendor firmware files that matter for the binary-output optimization. The rest of `esp-csi` and all of `esp-idf` are **not** included.
- `captures/` — `settings.json` plus a small sample of recent `.log` clips; `DATA_MANIFEST.txt` indexes all bulk data left out.

## Running

Host code needs system Python 3 with `numpy`, `matplotlib`, `pyserial`, `scikit-learn` and `joblib`; no ESP-IDF is needed for offline work.

```
python3 tests/test_csi_core.py
python3 analyze_csi.py captures/<clip>.log
python3 train_fall.py --models
```

This is a code-review subset, not a runnable lab image: the full dataset, recordings and trained model bundles are intentionally excluded. See `documentation.md` for capture protocol, hardware setup and the current results.
