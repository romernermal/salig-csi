# Recording Plan — Missing Baselines & Multi-Person Crowd Clips

Purpose: close two verified dataset gaps before retraining production models:
1. `dataset/non_cluttered/` currently has **0 empty-room baselines** (`cluttered/baseline/` has 5).
2. Neither room has multi-person **crowd** clips where non-fallers move continuously during a fall.

## Prerequisites (Every Clip)
- Hardware: TX (`csi_send`, ch11 HT20 100 Hz) + RX (`csi_recv`, USB-Serial/JTAG, `len=256` / 128 subcarriers).
- Verify RX rate ~100 Hz and packet loss <1% (`python3 audit_captures.py <file.log>`).
- Recorder UI (`csi_dashboard.py` on `127.0.0.1` or `csi_recorder.py` / `csi_recorder_v2.py`):
  set **Room** (`non_cluttered` or `cluttered`) and **Subject** (`none` for empty baselines; `p1`..`p5` for the designated faller/group) so `MARK` lines embed `subject=` and `room=`.
- Start delay: **5 s** preroll before every clip so operators exit / settle before packet 0.
- Clip duration: **15–20 s** (~1500–2000 packets @ 100 Hz).
- Hold all other RF parameters fixed (same TX/RX placement per room, same antennas).

---

## Batch A — Empty-Room Baselines (`non_cluttered`, 5 clips)
- **Target folder:** `dataset/non_cluttered/baseline/`
- **Count:** **5 clips** (`empty_nc_01` .. `empty_nc_05`)
- **Label:** `baseline` (empty room)
- **Room field:** `non_cluttered`, **Subject field:** `empty`
- **Protocol:**
  1. Clear the room completely (0 people inside the sensing zone; close door if normally closed).
  2. Arm 5 s preroll -> leave the room before recording begins -> capture **15–20 s** undisturbed.
  3. No `MARK` event needed (quiet baseline); verify flat Live trace before each clip.
  4. Space clips across normal ambient activity times (e.g., spaced 1–2 min apart or across two runs) so ambient RF noise is represented honestly.

---

## Batch B — Crowd + Fall Clips (`crowd`, 20 clips total: 10 per room)
- **Target folders:**
  - `dataset/non_cluttered/crowd/` (**10 clips**)
  - `dataset/cluttered/crowd/` (**10 clips**)
- **Participants:** **5 people total** — **4 walkers + 1 designated faller** per clip (rotate the faller across subjects `s01`..`s05`; `subject=` is recorded metadata for later subject-aware review — current CV groups by clip).
- **Room field:** `non_cluttered` or `cluttered` matching target folder.
- **Subject field:** faller ID (`s01`..`s05`; optionally tag group rotation in note sidecar).
- **Duration & Timing:**
  - **5 s preroll** before capture starts (walkers already in starting positions).
  - **15–20 s** capture window:
    - `0–6 s`: 4 walkers move naturally through the room at varied paces while the faller walks or stands naturally (background crowd motion).
    - `~6–10 s`: **Single fall event mid-window** (press Spacebar / `MARK START` at fall initiation, `MARK END` once motionless on the floor; stay down `>=3 s` so post-fall stillness is captured).
    - `10–20 s`: 4 walkers continue normal walking around/past without mimicking a fall (tests gait periodicity vs sudden impact + post-fall quiet).
- **Recommended Mix (10 clips per room):**
  - 8 crowd-with-fall clips (`MARK START/END` labeled `fall`, rotated across >=3 different faller `subject=` IDs and fall directions).
  - 2 crowd-ADL-only hard-negative clips (4 walkers + 1 person performing a fast `sit` or `bend` mid-window, `MARK START/END` labeled `adl` or no fall mark — verifies crowd motion + fast sit does not trigger false alarms).

## Post-Capture Verification
1. Inspect every clip before moving on:
   ```bash
   python3 audit_captures.py dataset/non_cluttered/baseline dataset/non_cluttered/crowd dataset/cluttered/crowd
   ```
   Confirm `skipped == 0`, `loss < 1%`, `len=256`, `rate ~100 Hz`, and valid `MARK START/END` spans with `subject=` and `room=` suffixes.
2. Never mix legacy HT40 clips into `dataset/`.
3. Re-run `python3 eval_in_room_grouped.py` and `python3 eval_cross_room_grouped.py` (grouped splits by clip; `subject=` is metadata, not yet a grouping key) before retraining bundles.
