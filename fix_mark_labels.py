#!/usr/bin/env python3
"""Copy LATEST clips into stat_fall_captures/fall/ with canonical MARK labels.

Filenames are preserved for forensic tracking; only the label field on
MARK,START/MARK,END lines changes (V3fallN -> fall). Read/write is bytes so
CRLF and every non-MARK line survive untouched.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "RECORDINGS" / "LATEST"
DST = HERE / "stat_fall_captures" / "fall"

MARK = re.compile(rb"(MARK,(?:START|END),)V3fall\d+(,)")


def main():
    logs = sorted(SRC.glob("*.log"))
    if not logs:
        raise SystemExit(f"no .log files under {SRC}")
    DST.mkdir(parents=True, exist_ok=True)
    files = marks = bad = 0
    for src in logs:
        data = src.read_bytes()
        out, n = MARK.subn(rb"\1fall\2", data)
        if n != 2:  # one START + one END per clip, or the patch missed
            print(f"WARN {src.name}: {n} labels patched (expected 2)")
            bad += 1
        (DST / src.name).write_bytes(out)
        files += 1
        marks += n
    print(f"{files} files -> {DST}, {marks} MARK labels patched, {bad} unexpected")


if __name__ == "__main__":
    main()
