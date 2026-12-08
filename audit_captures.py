#!/usr/bin/env python3
"""Read-only audit of CSI capture folders.

Usage: python3 audit_captures.py [DIR ...]     (default: stat_fall_captures)

Per folder: clips, packets, packet loss (rx_seq gaps), first_word_invalid
rate, residual hairline rate (isolated amplitude spikes still present
after csi_core.parse_log's LTF/gain cleanup), MARK pairing, hardware mix.
Writes nothing.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from csi_core import normalize_ltf_scale, parse_log_records

RATIO, AREA = 2.0, 0.10  # diagnose_hairlines.py: >2x isolated, 10% of bins


def hairline_rate(csi):
    amp = np.abs(csi)
    keep = amp.mean(axis=0) >= 2
    k = amp[:, keep]
    if len(k) < 3:
        return 0.0
    nb = np.median(np.stack([np.roll(k, 1, 0), np.roll(k, -1, 0)]), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = k / np.maximum(nb, 1e-9)
    r[0] = r[-1] = 1.0
    bad = (((r > RATIO).mean(axis=1) >= AREA) |
           ((r < 1 / RATIO).mean(axis=1) >= AREA))
    iso = bad[1:-1] & ~bad[:-2] & ~bad[2:]
    return float(iso.mean())


def scan_clip(path):
    frames, metas, skipped, marks = parse_log_records(path)
    csi = normalize_ltf_scale(np.array(frames)) if frames else np.empty((0, 0), complex)
    seqs = np.array([m["id"] for m in metas], dtype=np.int64)
    uniq = np.unique(seqs)
    lost = int(uniq[-1] - uniq[0] + 1 - len(uniq)) if len(uniq) else 0
    fwi = sum(1 for m in metas if m["fwi"] != 0)
    starts, ends = Counter(), Counter()
    for kind, label, _n in marks:
        (starts if kind == "START" else ends)[label] += 1
    return {
        "file": path.name,
        "packets": len(metas),
        "skipped": skipped,
        "lost": lost,
        "fwi": fwi,
        "hairline": hairline_rate(csi) if len(csi) else 0.0,
        "marks": len(marks),
        "unpaired": sum((starts - ends).values()) + sum((ends - starts).values()),
        "hw": Counter((str(m["channel"]), str(m["bw"]), m["len"])
                      for m in metas).most_common(1),
    }


def audit(folder):
    clips = [p for p in sorted(folder.glob("*.log")) if p.exists() and p.is_file()]
    if not clips:
        return None
    tot = Counter()
    hw = Counter()
    worst = []
    mark_problems = []
    for p in clips:
        try:
            s = scan_clip(p)
        except Exception as e:  # a broken clip must not stop the audit
            mark_problems.append(f"{p.name}: parse error {e}")
            continue
        tot["clips"] += 1
        tot["packets"] += s["packets"]
        tot["lost"] += s["lost"]
        tot["fwi"] += s["fwi"]
        tot["skipped"] += s["skipped"]
        tot["hairline_frames"] += s["hairline"] * s["packets"]
        tot["unpaired"] += s["unpaired"]
        if not s["marks"]:
            tot["unmarked"] += 1
        if s["unpaired"]:
            mark_problems.append(f"{p.name}: {s['unpaired']} unpaired MARK")
        for k, n in s["hw"]:
            hw[k] += n
        worst.append((s["lost"] / s["packets"] if s["packets"] else 0, p.name))
    return {"name": str(folder), "tot": tot, "hw": hw, "worst": worst,
            "problems": mark_problems}


def main():
    dirs = [Path(a) for a in sys.argv[1:]] or [Path("stat_fall_captures")]
    folders = []
    for d in dirs:
        subs = sorted(p for p in d.iterdir() if p.is_dir())
        folders += subs or [d]
    grand = Counter()
    for f in folders:
        r = audit(f)
        if not r:
            continue
        t, n = r["tot"], max(1, r["tot"]["packets"])
        grand.update(t)
        print(f"== {r['name']}")
        print(f"   clips={t['clips']} packets={t['packets']} "
              f"loss={100 * t['lost'] / n:.2f}% ({t['lost']}) "
              f"fwi={100 * t['fwi'] / n:.3f}% ({t['fwi']}) "
              f"hairline={100 * t['hairline_frames'] / n:.2f}% "
              f"skipped={t['skipped']}")
        print(f"   marks: unmarked={t['unmarked']} unpaired={t['unpaired']}"
              + (f"  {r['problems'][:3]}" if r["problems"] else ""))
        hw = ", ".join(f"ch{c}/bw{b}/{l}vals={k}" for (c, b, l), k in
                       r["hw"].most_common(3))
        print(f"   hardware: {hw}")
        top = sorted(r["worst"], reverse=True)[:3]
        if top and top[0][0] > 0.02:
            print("   worst loss: " + ", ".join(f"{n} {x:.1%}" for x, n in top))
    n = max(1, grand["packets"])
    print(f"\nTOTAL clips={grand['clips']} packets={grand['packets']} "
          f"loss={100 * grand['lost'] / n:.2f}% "
          f"fwi={100 * grand['fwi'] / n:.3f}% "
          f"hairline={100 * grand['hairline_frames'] / n:.2f}% "
          f"unmarked={grand['unmarked']} unpaired={grand['unpaired']}")


if __name__ == "__main__":
    main()
