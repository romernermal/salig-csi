# Wi-Fi CSI Fall-Detection Project — Methodology & Replication Log

Living document for a school research paper. Records exactly what was built,
configured, and measured so the work can be replicated and cited honestly.
Last updated: 2026-10-07. Workspace: `~/Desktop/esp32/`.

## 1. System overview

Two-ESP32-S3 CSI sensing rig + laptop host. A wall-powered transmitter (TX)
broadcasts ESP-NOW packets at a known rate; a USB-tethered receiver (RX)
extracts Channel State Information per packet and streams it to the laptop,
where it is recorded, labeled (MARK intervals), analyzed, and plotted.

```
[TX: csi_send] --ESP-NOW ch11 HT40 100Hz--> [RX: csi_recv] --USB 921600--> [laptop: csi_recorder.py / analyze_csi.py]
```

## 2. Hardware (exact)

| Role | Board | Power | Host connection |
|------|-------|-------|-----------------|
| TX (`csi_send`) | ESP32-S3 devkit | 5 V wall charger / power bank (standalone after flashing) | none |
| RX (`csi_recv`) | ESP32-S3 devkit, QinHeng CH34x USB-serial (USB ID `1a86:55d3`); also exposes native USB `303a:1001` | USB from laptop | `/dev/ttyACM0` (Linux) / `COMx` (Windows) |

Boards used in the 2026-09-24 and 2026-10-07 sessions: two generic ESP32-S3
devkits. Board-to-body distance dominates all results (hands centimeters from
the RX antenna outweigh whole-arm waves meters away) — record it in every
clip note (`desk-30cm`, `room-3m`).

## 3. Firmware (exact, reproducible)

- ESP-IDF **v5.5.1**, `esp-idf/` checkout in workspace, tool targets installed:
  `esp32`, `esp32s3`. System packages required on Arch: `git wget flex bison
  gperf cmake ninja ccache dfu-util libusb python python-pip
  python-virtualenv usbutils`. Host Python 3.14.7 works with IDF v5.5.1.
- CSI application: Espressif official **`esp-csi` get-started** (`csi_send`,
  `csi_recv` clones into workspace), **unmodified**. Provenance: vendor
  reference implementation — no custom RF code.
- Verified RF parameters, identical both sides (read from source):
  channel **11** (`WIFI_SECOND_CHAN_BELOW`), bandwidth **HT40**,
  ESP-NOW rate **MCS0 long-GI**, TX MAC spoofed `1a:00:00:00:00:00`
  (RX MAC-filters for it in the CSI callback), TX pacing `usleep` at
  **100 Hz nominal** (`CONFIG_SEND_FREQUENCY`, 10 ms/pulse), 4-byte counter
  payload (`rx_id`, enables loss accounting).
- RX CSI config: LLTF+HT-LTF, LTF merge, channel filter on; gain control on
  with open-loop compensation (`CONFIG_FORCE_GAIN=0`); console UART
  **921600 baud** (`sdkconfig.defaults`); TX console 115200.
- Linux serial permissions: user in `uucp` group + udev rule installed at
  `/etc/udev/rules.d/99-esp32-serial.rules`
  (`ATTRS{idVendor}=="1a86", MODE="0666"`) so replugs stay accessible.
- Build/flash (from an ESP-IDF shell, i.e. after `. ./export.sh` in `esp-idf/`):
  `idf.py set-target esp32s3 && idf.py build && idf.py -p PORT flash`.
- Output: 192-subcarrier HT40 frames (`len=384` ints), ~1.4 KB per line of
  decimal text. Effective rates measured: **~72 Hz via COM port**,
  ~47 Hz via native-USB port (use one port per comparison set — the window's
  time span changes with rate).

## 4. Host software (workspace files)

| File | Purpose | Deps |
|------|---------|------|
| `csi_core.py` | Serial reader, capture files, baseline pointer, settings, features, marks | pyserial 3.5, numpy 2.5.3 |
| `csi_recorder.py` | Tkinter UI: Record/Library/Plot/Live tabs | + matplotlib 3.11.2, Tk (`pacman -S tk` / ships with Windows Python) |
| `analyze_csi.py` | CLI: `analyze_csi.py a.log [b.log]` → stats + PNG | numpy, matplotlib |
| `instructions-when-on-windows-to-port.md` | Windows migration guide | — |
| `AGENTS.md` | Agent working notes for this workspace | — |
| `espectre-test/` | ESPectre reference repo (read-only comparison, not used in pipeline) | — |

Install: `pip install pyserial numpy matplotlib scikit-learn`. Recording needs no ESP-IDF
(serial direct). `analyze_csi.py` imports `csi_core` (must sit side by side).
`csi-project.tar.gz` is a dated transfer snapshot (2026-09-24), not current.

## 5. Capture protocol (dataset discipline — learned the hard way)

1. Position bodies **before** pressing Record (first-second settling spikes
   contaminated early clips — confirmed by packet-20 maxima).
2. Confirm flat QUIET on the Live tab before recording.
3. Set "Start in" delay (default 5 s): press Record, walk away, recording
   starts automatically — kills settling-spike contamination.
4. Timer 15–20 s; single event mid-window; still bookends ≥5 s.
5. MARK intervals via Spacebar: START at motion onset, END after
   (auto-closed on stop; `MARK,START|END,label,packets,wallclock` lines;
   reader-side packet counts equal file ordinals by construction).
5. Label activities, not intensities (`walk`, `sit`, `lie`, `bend`, `fall`,
   `typing`, `handwave`), plus distance/conditions in the note field
   (saved as `.json` sidecars).
6. Keep the serial port constant within a comparison set.

## 6. Data format (what to keep for ML)

**Keep full raw logs** (~1.4 MB per 15 s). Per `CSI_DATA` line, field roles:

- **Necessary for training:** `data` array (384 ints → 192 complex
  subcarriers; complex value *i* = `complex(raw[2i+1], raw[2i])` per esp-csi
  convention), `id` (ordering/loss gaps), `local_timestamp` (device µs clock
  for jitter/inter-arrival), `rssi`, `channel`, `rate`/`mcs`/`bandwidth`
  (must be constant across a dataset or the model learns settings, not motion).
- **Useful:** `noise_floor`, `fft_gain`/`agc_gain` (gain-step artifact
  diagnosis), `first_word_invalid` (drop/flag nonzero), MARK lines
  (supervision — the only labels).
- **The `mean` is NOT training input.** Mean phase variance is a derived
  detection scalar. ML trains on raw/normalized subcarriers (or engineered
  features), never on pre-aggregated means — aggregation destroys the
  burst-vs-sustained structure the model needs (proven: typing-vs-waving
  inverted on mean, separated on max/amp).
- Discardable: boot text, `ESP_LOGI` gain lines, monitor chatter
  (parsers skip non-`CSI_DATA` lines; malformed lines counted, never fatal).

## 7. Analysis pipeline (exact, shared offline + live)

`csi_core.feature_series` / `variance_of` — identical code for recorded plots
and the live feed, so numbers always match:

1. Drop null/guard subcarriers (mean amplitude < 2 — undefined phase).
2. `unwrap(angle())` along time (prevents ±π wraps reading ~30 rad² on still air).
3. Per-packet linear detrend (removes S3 per-packet timing/phase offset).
4. Sliding windows: **W=20** primary (`mean`, `max` across subcarriers,
   `amp` = amplitude max−min averaged) + parallel fast trace **W=8 (max)**
   for brief explosive events.
5. Threshold rule (event gate, not classifier): variance > 3 for >40% of
   recent windows = motion; live banner hysteresis (on after 2 over,
   off after 4 under); threshold editable, persisted, with median+3·MAD
   calibration proposal from 15 s quiet captures. Calibration saves its
   stream as `calib_<timestamp>.log` and offers "set as ★ baseline"
   (default on) — fresh same-session baselines beat stale ones.

## 8. Measured results

| Comparison | Result | Verdict |
|---|---|---|
| walk / still baseline (home) | means 3.76 / 0.51–1.54, duty 55% / 15% | separates |
| hand-wave / still (protocol-fixed) | 1.06 / 0.51, ratio 2.1× | separates, modest |
| typing / waving | mean 1.99 / 1.66 (inverted!) duty 24% / 14% (inverted); max 12.0 vs 10.2, amp 53 vs 28 correct | mean fails; max/amp succeed — the saturation lesson |
| rod1 / rod2 | 2.46 / 1.04, duty 30% / 5%, unanimous | separates |
| TEST MARK validation clip | marked span holds all activity, still outside | markers + protocol validated |
| alpha / beta / ceta | 2.09 / 2.05 / 0.52 | ceta clean still; alpha/beta both active (attribution needs marks) |

Link budget (measured): TX 100 Hz nominal → device RX ~90 Hz bursts
(median interval 11 ms, p95 22 ms, worst gap 132 ms, ~5–10% single-packet
gaps by `rx_id`) → host ~72 Hz on COM port. Full-line parse 0.14 ms
(1% of 13.9 ms budget — parsing exonerated). Motion→banner latency ~0.5–1 s
(20-packet window + 4 Hz refresh + hysteresis).

## 9. Known limitations (do not omit from the paper)

1. Single link, single room(s), single subject — no generality claims.
2. Ambient bursts in "empty" rooms, cause partly unresolved (home router moved
   to 2.4 GHz ch1; neighbor networks uncontrollable). Thresholds absorb the floor.
3. Mean-variance saturates: sustained moderate motion outscores brief explosive
   motion — the reason max/amp traces exist.
4. No held-out validation yet; split future data by session, never by window
   (sliding windows from one clip in both sets = leakage).
5. Fall-vs-fast-sit unproven — the core open experiment. Scope is
   motion/event detection only; no occupancy, counting, or safety claims.
6. Balance confusers (sit/lie/bend), not just falls; label activities + distance.

## 10. ML training (`train_fall.py`, stage 1 + model manager)

Clip-fed RandomForest (200 trees, balanced, `scikit-learn`): 2 s windows,
50% overlap, 10 shared-pipeline features per window
(mean/max/amp means+maxima, rise rate, duration>3, tail quiet, fast max).
Labels: filename prefix by default, or parent folder with `--by-folder`;
MARK spans override on overlap. Binary (`--pos fall`) or multiclass
(`--classes fall,adl,empty`).
Models: `models/<name>/{dataset/,config.json,model.joblib,report.txt}` —
self-contained copies, never overwritten.
`--models` lists, `--new NAME --from DATASET` creates,
`--train NAME` trains (leave-one-clip-out, per-class precision/recall),
`--delete NAME` removes. Predict: `--predict NAME file.log [--verbose]`
(verdict + confidence + peak location + measured ms/window + MARK self-check).
Model mismatch (features/win/classes) errors instead of mis-scoring.
Full workflow: `tutorial.md` (plain-language version of this section).
Validation: leave-one-clip-out (GroupKFold by file) — never window-split.
Usage: `python3 train_fall.py --pos fall [--by-folder --dir dataset/]
[--win 140] [--step 70]`; saves `fall_model.joblib`.
Status: pipeline proven (walk-proxy runs end to end); first real number
awaits ≥5 fall clips (single-positive runs score vacuous accuracy at 0 recall).

## 11. Dataset inventory (`captures/`, selected)
`★` = baseline pointer target at time of writing; `📝` = note sidecar.
Reference clips: `ceta_20260924_200544` (cleanest still),
`walk_20260924_184642`, `rod1/rod2_20261007_195459/195741` (unanimous
high/low pair), `TEST MARK_20260924_203011` +
`validating movement_20260924_204314` (mark validation),
`NEW TEST HIGH/LOW MOVEMENT_20261007_194812/194741` (burst-vs-sustained
lesson). Full listing: `ls -lat captures/`. Static plots sit beside their
logs (`*_plot.png`); `compare_plot.png` is overwritten per comparison.
