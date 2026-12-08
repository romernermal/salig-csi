# ESP32-S3 CSI Project — Windows Migration Guide

> If you have `csi-project.tar.gz`, extract it — it already contains everything
> under "What to copy". Windows 11 opens .tar.gz natively (right-click →
> Extract All). Then start at "Windows setup".

## 0. Project overview (what this is)

Two ESP32-S3 boards doing Wi-Fi Channel State Information (CSI) sensing:

- **TX board** — flashes `csi_send`, then runs standalone on any 5V USB charger.
  Broadcasts ESP-NOW packets on Wi-Fi channel 11 @ ~100 Hz, MAC `1a:00:00:00:00:00`.
- **RX board** — flashes `csi_recv`, stays plugged into the PC. Listens for the
  TX's MAC on channel 11 and prints `CSI_DATA,<id>,<mac>,<rssi>,...,<json data>`
  lines over serial at 921600 baud.
- **Analysis (offline)** — capture serial output to a `.log`, run
  `analyze_csi.py` to get sliding-window phase-variance plots.

## 1. What to copy (portable) vs reinstall

**Copy** (in the tarball already): `instructions.md`, `analyze_csi.py`,
`baseline.log`, `motion.log`, `baseline_plot.png`, `motion_plot.png`,
`compare_plot.png`, `esp-csi/` source (or just
`git clone https://github.com/espressif/esp-csi.git` fresh).

**Do NOT copy**: `esp-idf/` and `~/.espressif/` (or any `export.sh` / venv) —
Linux binaries, symlinks, and a Python venv full of absolute paths. Dead on
Windows. Reinstall per section 3.

## 2. Dependencies to install on Windows

1. **Git for Windows** — https://git-scm.com/download/win (needed to clone
   esp-csi; also used by ESP-IDF tools). Accept defaults.
2. **Python 3.11–3.14, 64-bit** — https://www.python.org/downloads/
   (home setup ran Python 3.14.7 with ESP-IDF v5.5.1 fine). During install
   check **"Add python.exe to PATH"**. Verify: `python --version`.
3. **VSCode + ESP-IDF extension** (recommended path — handles the toolchain):
   install VSCode, then extension `espressif.esp-idf`, then run
   `ESP-IDF: Configure ESP-IDF extension` → **Express** → ESP-IDF **v5.5.1**.
   Install to a path **without spaces** (default `C:\Espressif` is good;
   `C:\Users\Name With Space\...` breaks builds).
   - Alternative: the official "ESP-IDF Windows Installer" (offline) — same
     result without VSCode.
4. **USB-serial driver** — our boards identify as QinHeng **1a86:55d3**.
   If Device Manager → Ports shows no new COM port when plugging a board in,
   install the **WCH CH34x driver** (search "WCH CH341SER.EXE", install, replug).
   (If a future board uses Silicon Labs instead, that's the CP210x driver.)
5. **Python analysis packages** (any terminal):
   `pip install numpy matplotlib`
   (Home versions: numpy 2.5.3, matplotlib 3.11.2. `analyze_csi.py` needs
   nothing else — no pandas, no PyQt.)

## 3. Windows setup, step by step

1. Extract/copy the project files somewhere simple, e.g. `C:\esp32\`
   (no spaces in the path).
2. Get esp-csi if not copied: `git clone https://github.com/espressif/esp-csi.git`
3. Open **"ESP-IDF PowerShell"** from the Start Menu (it sets up the toolchain
   env; plain PowerShell won't have `idf.py`). Or in VSCode press F1 →
   `ESP-IDF: Open ESP-IDF Terminal`.
4. Find your COM ports: Device Manager → Ports (COM & LPT), note the number
   (e.g. `COM3`). Each board gets its own COM port; if both are plugged in,
   unplug one to tell which is which.
5. Build + flash the **RX** board (`csi_recv`):
   ```powershell
   cd C:\esp32\esp-csi\examples\get-started\csi_recv
   idf.py set-target esp32s3
   idf.py build
   idf.py -p COM3 flash
   ```
6. Build + flash the **TX** board (`csi_send`) — same, in the `csi_send` folder,
   with the other board plugged in (its COM port).
7. TX goes on a wall charger / power bank from now on. RX stays on the PC.
8. Verify: `idf.py -p COM3 monitor` — expect `CSI_DATA` lines with mac
   `1a:00:00:00:00:00`. **Note:** opening the monitor resets the board, so the
   first ~5 s are boot text, not CSI. Quit with `Ctrl+]`.

## 4. Capturing data

```powershell
# 30 s still-room capture (sit still BEFORE starting)
idf.py -p COM3 monitor > baseline2.log
# stop after ~35 s with Ctrl+C (first seconds are boot text; parser skips them)
```

- Still baseline: be seated and motionless before the command starts.
- Motion capture: walk continuously (through the space between/around the
  boards if possible — sensitivity is highest there).
- Home captures ran at ~72 Hz effective (~2100 packets / 30 s).

## 5. Analysis usage (same on both OSes)

```bash
python analyze_csi.py baseline.log                 # single log -> <name>_plot.png
python analyze_csi.py motion.log baseline.log      # two logs -> compare_plot.png + ratio
```

What the script does (matches esp-csi's `csi_data_read_parse.py` format):
finds the `CSI_DATA` substring per line (monitor adds prefixes/ANSI codes),
CSV-parses the row, JSON-decodes the trailing `data` array, validates against
the `len` column, builds `complex(raw[2i+1], raw[2i])` per subcarrier
(note: real part comes second). Then: drops ~26 zero-amplitude null/guard
subcarriers, unwraps phase over time, applies per-packet linear detrend
(removes the per-packet timing/phase offset ESP32s add), computes variance
over a sliding window of 20 packets, averages across subcarriers, plots with
matplotlib (Agg backend — no window needed).

## 6. Current results & detection rule (from home)

- Ambient (still room): mean variance **1.54 rad²**, but bursts to 8–10 —
  cause unknown, this is the false-positive source.
- Walking: mean **3.76 rad²** (ratio 2.4×), sustained elevation.
- Working rule: **variance > 3 for >40% of recent windows = motion**
  (above-threshold duty: motion 55% vs baseline 15% at threshold 3).

## 7. Open issues / next steps

1. **Ambient bursts** — find what moves RF in the empty room (fan? pet? router
   traffic on ch11? board placement?). Re-capture baselines in the new room;
   a clean room should sit near 0% of windows above 3.
2. **Real-time detector** — current flow is capture-then-analyze. Next build:
   a live script reading serial + applying the duty-cycle rule.
3. **Fall detection** — the end goal (see the fall-detection PPTX). Walk-vs-still
   is done; fall-vs-walk needs labeled fall captures. Use crash mats, not people.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| No COM port in Device Manager | Install WCH CH34x driver, try another cable (must be data, not charge-only), another USB port |
| `idf.py` not recognized | Use "ESP-IDF PowerShell" from Start Menu, not plain PowerShell |
| Build errors about paths | Move project out of any folder with spaces; keep `C:\esp32\` style paths |
| Monitor shows garbage | Check baud 921600 for csi_recv (115200 for csi_send); wrong firmware for the board |
| Flash fails / stuck on "Connecting..." | Hold BOOT button while starting flash, release after it connects; replug USB |
| No `CSI_DATA` lines, only boot text | TX board powered? Same channel 11 / MAC `1a:00:00:00:00:00`? Boards within a few meters? |
| `pip install` fails on school laptop | Try `py -m pip install numpy matplotlib`; if no admin rights, add `--user` |
| Python too new, packages fail to build | numpy/matplotlib ship wheels for 3.11–3.14 — prefer those versions, avoid 3.15+ for now |
