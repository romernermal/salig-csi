# AGENTS.md — esp32 CSI workspace

Hardware project (2× ESP32-S3, Wi-Fi CSI sensing). No build system of its own;
firmware lives in checkouts below. Human migration doc: `instructions.md`.

## Layout

- `esp-idf/` — ESP-IDF v5.5.1, do not modify. Installed targets: esp32, esp32s3.
- `esp-csi/` — Espressif CSI repo, do not modify except via normal build.
  Firmware: `examples/get-started/csi_recv` (RX) and `csi_send` (TX).
- `analyze_csi.py` — offline log analysis (ours, editable).
- `*.log` / `*.png` — captures and plots. `csi-project.tar.gz` is a transfer
  snapshot — stale whenever sources change; rebuild before sharing.

## Shell rules (all verified this session)

- Every shell needs the IDF env first:
  `. /home/cosmic/Desktop/esp32/esp-idf/export.sh && idf.py ...`
- Run clone/build/flash/monitor-capture in background; they take minutes.
  Never poll: end turn, continue on completion notice.
- `idf.py monitor` resets the board on connect — first ~5 s are boot text.
  Capture with `timeout 35 ... monitor > <name>.log 2>&1` (timeout exit 124
  is expected). `tail -N` on the background output file hides progress
  because of pipe buffering — don't bother.
- Serial port is `/dev/ttyACM0`, `crw-rw---- root:uucp` (mode 0660). `cosmic`
  was not in `uucp` (empty group) → fixed once with
  `sudo usermod -aG uucp cosmic` + one re-login (`newgrp uucp` covers the
  current shell). No `chmod 666` needed after a replug.
- Kill stale builds by PID (`idf.py`/`ninja`), not by guessing — a killed
  `set-target` build is safe, it fullcleans anyway.

## Firmware facts

- RX `csi_recv`: console baud 921600. Expects TX MAC `1a:00:00:00:00:00` on
  channel 11 (hardcoded in `main/app_main.c`), prints `CSI_DATA` CSV lines.
- TX `csi_send`: console baud 115200. Broadcasts ch11 @100 Hz, runs standalone
  on wall power after flashing.
- Effective capture rate is ~72 Hz, not 100 Hz (monitor overhead).
- Link check: RSSI pinned ≈ -40 dBm = healthy; fluctuating subcarrier
  amplitude/phase with stable RSSI = environment motion or interference.

## `analyze_csi.py` quirks (must preserve)

- Finds `CSI_DATA` substring per line (monitor adds prefixes/ANSI codes).
- Complex order is `complex(raw[2i+1], raw[2i])` — real part second, per esp-csi.
- Pipeline: drop zero-amplitude subcarriers → unwrap over time → per-packet
  linear detrend → variance over window 20 → mean across subcarriers.
  Raw phase without this reads ~30 rad² of wrap artifacts; don't "simplify".
- Usage: `python3 analyze_csi.py a.log` → `a_plot.png`;
  `python3 analyze_csi.py a.log b.log` → `compare_plot.png` + ratio.
- Deps: system python3 has numpy + matplotlib. Agg backend, no display needed.

## Current numbers (home room, 2026-09-24)

- Baseline mean 1.54 / walking mean 3.76 rad² (ratio 2.4×).
- Working rule: variance > 3 for >40% of recent windows = motion.
- Baseline bursts to 8–10 with nobody moving — cause unknown, see
  `instructions.md` §7. Don't tune thresholds until that's resolved.

## 🚨 CRITICAL: CSI Parsing Rule (Golden Rule)

**NEVER write a custom CSV/JSON parser for `.log` files.** 

All raw `.log` files contain two hardware artifacts:
1.  **HT-LTF 0.5x flips:** The ESP32 randomly halves the amplitude of the second half of the CSI buffer on ~5-6% of packets. 
2.  **`compensate_gain` distortion:** (On logs prior to Oct 21, 2026) The firmware multiplied the data by a fake gain trajectory.

**The ONLY correct way to read CSI data is via `csi_core.parse_log()`** (or `csi_core.Reader` for live data). 
*   `parse_log()` automatically runs `normalize_ltf_scale()` and divides out the gain distortion.
*   If you parse the CSV manually, you WILL introduce massive amplitude spikes into the ML model.
*   If you write a new tool, import `csi_core` and use its parser. Do not reinvent the wheel.
