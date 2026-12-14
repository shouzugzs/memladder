# -*- coding: utf-8 -*-
"""UltraData-Code parquet -> plain-text corpus.

L2 (raw repo code): dataset/language/quality header + content
L3 (curated code instruction): task / analysis / solution / test concatenated with markers
Reads every parquet in D:\czsai\_tmp\codecorpus, writes one .txt per shard into ./txt,
prints per-shard char counts (no big memory: streams row groups).
"""
import glob
import io
import os

import pyarrow.parquet as pq

SRC = r"D:\czsai\_tmp\codecorpus"
DST = os.path.join(SRC, "txt")
os.makedirs(DST, exist_ok=True)


def stream_txt(path, out_f):
    pf = pq.ParquetFile(path)
    cols = set(pf.schema_arrow.names)
    n_rows = 0
    n_chars = 0
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg)
        d = table.to_pydict()
        if "repo_name" in cols:            # L2 raw code
            names = d["repo_name"]
            paths = d["relative_path"]
            contents = d["content"]
            quals = d.get("quality_score")
            for i, c in enumerate(contents):
                if not c:
                    continue
                head = "// repo: %s\n// path: %s\n" % (names[i], paths[i])
                s = head + c
                if not s.endswith("\n"):
                    s += "\n"
                out_f.write(s)
                n_rows += 1
                n_chars += len(s)
        else:                              # L3 instruction-style
            for i in range(len(d["content"])):
                parts = []
                for key in ("task", "analysis", "solution", "test"):
                    v = d.get(key, [None])[i]
                    if v:
                        parts.append("<%s>\n%s" % (key, v))
                if not parts:
                    continue
                s = "\n\n".join(parts).rstrip() + "\n\n"
                out_f.write(s)
                n_rows += 1
                n_chars += len(s)
    return n_rows, n_chars


total_rows = total_chars = 0
for p in sorted(glob.glob(os.path.join(SRC, "*.parquet"))):
    base = os.path.basename(p)[:-len(".parquet")]
    out_path = os.path.join(DST, base + ".txt")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        sz = os.path.getsize(out_path)
        print("skip (exists) %-58s %10.1f MB" % (base, sz / 1e6), flush=True)
        total_chars += sz
        continue
    with io.open(out_path, "w", encoding="utf-8", newline="\n") as f:
        rows, chars = stream_txt(p, f)
    total_rows += rows
    total_chars += chars
    print("done %-58s rows=%9d chars=%10d (%.2f GB)" % (base, rows, chars, chars / 1e9), flush=True)

print("TOTAL chars=%.3f GB, text files in %s" % (total_chars / 1e9, DST), flush=True)
