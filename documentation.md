# Wi-Fi CSI Fall-Detection Project — Methodology & Replication Log

Living document for a school research paper. Records exactly what was built,
configured, and measured so the work can be replicated and cited honestly.
Last updated: 2026-12-08 (synced to `firmware_refs/` and `audit-fixes`).

## 1. System overview

Two-ESP32-S3 CSI sensing rig + laptop host. A wall-powered transmitter (TX)
broadcasts ESP-NOW packets at 100 Hz; a USB-tethered receiver (RX) extracts
Channel State Information per packet and streams it to the laptop, where it is
recorded, labeled (MARK intervals), analyzed, and plotted.

```
[TX: csi_send] --ESP-NOW ch11 HT20 100Hz--> [RX: csi_recv] --USB-Serial/JTAG--> [laptop: csi_recorder.py / analyze_csi.py]
```

## 2. Hardware (exact)

| Role | Board | Power | Host connection |
|---|---|---|---|
| TX (`csi_send`) | ESP32-S3 devkit | 5 V wall charger / power bank (standalone after flashing) | none |
| RX (`csi_recv`) | ESP32-S3 devkit, USB-Serial/JTAG (`303a:1001`) / CH34x (`1a86:55d3`) | USB from laptop | `/dev/ttyACM0` (Linux) / `COMx` (Windows) |

Board-to-body distance dominates raw amplitude variance — record environment and
subject details in every clip (`room=`, `subject=`, plus distance notes).

## 3. Firmware (exact, reproducible)

- ESP-IDF **v5.5.1**, `firmware_refs/csi_recv/app_main.c` and `sdkconfig.defaults`
  stored in this repo for auditability (`csi_send` TX + `csi_recv` RX).
- Verified RF & transport parameters (from `firmware_refs/csi_recv/`):
  channel **11**, TX MAC spoofed `1a:00:00:00:00:00` (RX filters on it),
  TX pacing **100 Hz nominal** (`CONFIG_SEND_FREQUENCY`), 4-byte sequence
  payload (`rx_id` for loss accounting), `compensate_gain = 1.0f`,
  `CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y`, `CONFIG_ESP_TASK_WDT_TIMEOUT_S=30`,
  `CONFIG_ESP_WIFI_AMPDU_TX_ENABLED=n`.
- **Two capture regimes in the repository:**
  - **Current `dataset/` & `captures/` (213 training clips):** **HT20 (`bw=0`),
    128 complex subcarriers (`len=256` signed `int8` values per frame)** at
    **~100 Hz effective rate (99.8 Hz median)** with **<0.6% packet loss (0.33% mean)**.
  - **Legacy `stat_fall_captures/fall_legacy/` (30 archived clips):** **HT40 (`bw=1`),
    192 complex subcarriers (`len=384` signed `int8` values per frame)** at
    **~70 Hz effective rate (69.6 Hz median)** with **~23.4% packet loss**
    from the earlier UART/HT40 capture setup.

## 4. Host software (workspace files)

| File | Purpose | Notes |
|---|---|---|
| `csi_core.py` | Serial reader, canonical CSV/JSON parser (`parse_csi_record` / `parse_log_records`), settings, features, marks | Single source of truth for all parsers |
| `csi_dashboard.py` | Web dashboard (`--host 127.0.0.1` default), live scoring & ReplaySerial (`hz=100.0`) | Shares `csi_core` + `train_fall` contracts |
| `csi_recorder.py` / `csi_recorder_v2.py` | Desktop UIs: Record/Library/Plot/Live tabs with optional `subject=` / `room=` stamps | Matplotlib + Tk / web |
| `analyze_csi.py` / `csi_viewer.py` / `audit_captures.py` / `diagnose_hairlines.py` / `statistical_fall_detection.py` | Analysis, viewer, QA audit, statistical detector | All parse logs through `csi_core.parse_log_records` |

## 5. Capture protocol (dataset discipline — learned the hard way)

1. Position bodies **before** pressing Record (first-second settling spikes
   contaminated early clips — confirmed by packet-20 maxima).
2. Confirm flat QUIET on the Live tab before recording.
3. Set "Start in" delay (default 5 s): press Record, walk away, recording
   starts automatically — kills settling-spike contamination.
4. Timer 15–20 s; single event mid-window; still bookends >=5 s.
5. MARK intervals via Spacebar: START at motion onset, END after
   (auto-closed on stop; `MARK,START|END,label,packets,wallclock[,mono=...][,subject=...][,room=...]`
   lines; backward compatible with `split(",", 4)`).
6. Label activities (`walk`, `sit`, `lie`, `bend`, `fall`, `crowd`, `baseline`),
   plus `subject=` and `room=` metadata so cross-subject and cross-room splits stay clean.

## 6. Data format (what to keep for ML)

- Canonical format id: `csv-int8-text` (`PARSER_VERSION = "2.1"`).
- `csi_core.parse_csi_record()` enforces esp-csi 25-column (S3) or 28-column (gain) rows,
  uses `rfind("CSI_DATA")` to salvage the intact second half of fused torn lines,
  and checks `len(raw) == int(row[-3])`:
  - Current HT20 frames: `256` `int8` integers -> **128 complex subcarriers** (`complex(raw[2i+1], raw[2i])`).
  - Legacy HT40 frames: `384` `int8` integers -> **192 complex subcarriers**.
- `parse_log()` / `parse_log_records()` return `(..., skipped, marks)` so every caller
  reports skipped/corrupt lines instead of silently dropping them.

## 7. Analysis pipeline (exact, shared offline + live)

`csi_core.feature_series` / `variance_of` — identical code for recorded plots and live scoring:
1. `normalize_ltf_scale()` repairs the hardware 0.5x HT-LTF half-buffer flip on bins `64:128` (and leaves HT40 bins `128:192` untouched).
2. `remove_hairlines()` suppresses isolated whole-packet amplitude spikes without altering phase.
3. Drop null/guard subcarriers (`mean(|z|) < 2`).
4. `unwrap(angle())` along time -> per-packet linear detrend.
5. Sliding windows normalized to **`rate_hz = 100.0` Hz**:
   - Fast statistical / feature-series window `W=20` (~0.20 s) and `W=8` fast trace.
   - Classifier window (`train_fall.window_params(100.0)`): `WIN=200` samples (2.0 s),
     `STEP=100` samples (1.0 s), `NORM_SPAN=500` windows (5.0 s), `POST_PEAK=(20, 150)`.

## 8. Statistical baseline calibration (`stat_calibration.json`)

- `stat_calibration.json` reflects HT20 128-subcarrier captures (`rate_hz=100`, `subcarriers=128`, `stat_fall_captures/` clips).
- `statistical_fall_detection.py` reads per-clip hardware metadata via `csi_core.parse_log_records`.

## 9. Known limitations (honest reporting rules)

1. `dataset/non_cluttered` currently lacks empty-room `baseline/` clips (`cluttered/baseline` has 5; `non_cluttered` has 0) and neither room yet has multi-person `crowd/` clips — see `RECORDING_PLAN.md`.
2. Cross-room generalization drops compared to in-room evaluation (`eval_cross_room_grouped.py` vs `eval_in_room_grouped.py`); real-only held-out evaluation is mandatory (synthetic copies may stay in training folds only).
3. Ambient RF bursts can trigger motion gates; calibration and OOF false-alarm thresholding mitigate this.

## 10. ML training & evaluation (`train_fall.py`, `eval_*.py`)

- Single factory `train_fall.make_rf()` + `train_fall.fit_rf()`:
  RandomForest (`n_estimators=200`, `max_depth=10`, `class_weight="balanced"`)
  wrapped in `CalibratedClassifierCV` using **explicit `GroupKFold` clip splits** (never window-level CV).
- Bundle provenance stored in every `.joblib`:
  `rate_hz` (`100.0`), `format` (`csv-int8-text`), `parser_version` (`2.1`),
  `train_date`, `classes`, `positive`, and derived `threshold` (`select_oof_threshold(max_far=0.10)`).
  `csi_dashboard.py` and `live_demo.py` reject format/parser mismatches and resolve the positive
  probability column from `classes_` (`resolve_pos_col`).
- Validation wording & protocol: **grouped N-fold clip CV (`GroupKFold` by clip)** — never window-level splitting, never mixing synthetic clips into held-out folds.
