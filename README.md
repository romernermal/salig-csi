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
- `firmware_refs/` — copies of the two vendor firmware files that matter for the binary-output optimization (`csi_recv/` and `csi_send/`: `app_main.c` + `sdkconfig.defaults`). The `esp-csi/` checkout is a nested git repo and all of `esp-idf` are **not** included.
- `captures/` — `settings.json` plus a small sample of recent `.log` clips; `DATA_MANIFEST.txt` indexes all bulk data left out.
- `audit_data/` — the full training dataset compressed by room (`dataset_cluttered.tar.gz`, `dataset_non_cluttered.tar.gz`; quarantined jumps excluded) and `stat_fall_captures.tar.gz`. Extract with `tar -xzf <archive> -C <destination>`.
- `models/` — all four joblib bundles plus root `fall_model.joblib`. They are stale per `IMPORTANT! OPTIMIZATIONS.txt`, which is precisely why an audit needs them.
- `stat_fall_log.jsonl`, `stat_fall_log.jsonl.1`, `csi_stalls.log` — statistical-detector event logs and link diagnostics.

## Running

Host code needs system Python 3 with `numpy`, `matplotlib`, `pyserial`, `scikit-learn` and `joblib`; no ESP-IDF is needed for offline work.

```
python3 tests/test_csi_core.py
python3 analyze_csi.py captures/<clip>.log
python3 train_fall.py --models
```

This snapshot contains the code, full training dataset, model bundles and statistical-detector logs needed for a data/model audit. Still excluded: the bulk captures library, `RECORDINGS/`, quarantined jump clips, vendor SDKs, `.venv`, `node_modules` and transfer archives — `DATA_MANIFEST.txt` lists them all. See `documentation.md` for capture protocol, hardware setup and current results.
