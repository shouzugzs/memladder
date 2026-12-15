# -*- coding: utf-8 -*-
"""Summarize bench logs: cumulative tok/s and interval tok/s between log lines."""
import glob
import json
import os
import re
import sys

for outdir in sys.argv[1:]:
    print("====", outdir)
    for logp in sorted(glob.glob(os.path.join(outdir, "logs", "*.log"))):
        name = os.path.basename(logp)[:-4]
        txt = open(logp, encoding="utf-8", errors="replace").read()
        m = re.search(r"tok/step=(\d+)", txt)
        tps = int(m.group(1)) if m else 8192
        cols = []
        for mm in re.finditer(r"\[log (\d+)/\d+\].*?loss=(\S+) \| tok/s (\d+)", txt):
            step = int(mm.group(1)); toks = int(mm.group(3)); loss = mm.group(2)
            seen = step * tps
            cols.append((step, seen / toks, toks, loss))
        warns = len(re.findall(r"^\[warn\]", txt, re.M))
        ev = re.findall(r"\[eval\] step \d+ val_loss=(\S+)", txt)
        interval = None
        if len(cols) >= 2:
            s1, e1 = cols[-2][0], cols[-2][1]
            s2, e2 = cols[-1][0], cols[-1][1]
            if e2 > e1:
                interval = int((s2 - s1) * tps / (e2 - e1))
        last = cols[-1] if cols else (0, 0, 0, "-")
        print("%-34s tps=%-6d interval=%-6s cum=%-6d warns=%-2d eval=%s" %
              (name, tps, interval, last[2], warns, ev[-1] if ev else "-"))
