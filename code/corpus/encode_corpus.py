# -*- coding: utf-8 -*-
"""Encode selected UltraData-Code txt shards into uint16 id streams + held-out val.

Corpus mix: L2/py (raw code) up to LIMIT_L2 chars + L3/py (curated code) up to LIMIT_L3.
Every VAL_EVERY-th document goes to val. Newline is a normal vocab char; each doc
(file / instruction record) ends with </s> (id 1). OOV -> 0.
Output: D:\czsai\_tmp\codecorpus\ids\{train.u16, val.u16, meta.json, char_vocab_hex.txt}
"""
import io
import json
import os

import numpy as np

SRC = r"D:\czsai\_tmp\codecorpus\txt"
VOCAB = r"D:\czsai\_tmp\codecorpus\vocab\char_vocab_hex.txt"
OUT = r"D:\czsai\_tmp\codecorpus\ids"
LIMIT_L2 = 1_150_000_000
LIMIT_L3 = 300_000_000
VAL_EVERY = 50

os.makedirs(OUT, exist_ok=True)
ch2id = {}
for line in io.open(VOCAB, encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    if len(p) < 3 or p[1] != "char":
        continue
    ch2id[chr(int(p[2], 16))] = int(p[0])
unk, eos = 0, 1
print("vocab chars:", len(ch2id), flush=True)

FILES = [
    ("UltraData-Code-L2-py-part-00001-of-00119.txt", LIMIT_L2),
    ("UltraData-Code-L3-py-part-00001-of-00147.txt", LIMIT_L3),
]

train_buf = []
val_buf = []
tot = unk_n = doc_i = 0
for name, limit in FILES:
    path = os.path.join(SRC, name)
    used = 0
    with io.open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if used >= limit:
                break
            used += len(line)
            doc_i += 1
            ids = [ch2id.get(c, unk) for c in line]
            unk_n += ids.count(unk)
            ids.append(eos)
            tot += len(ids)
            (val_buf if doc_i % VAL_EVERY == 0 else train_buf).append(np.asarray(ids, dtype=np.uint16))
    print("scanned", name, "chars_used", used, "docs", doc_i, flush=True)

train = np.concatenate(train_buf) if train_buf else np.zeros(0, dtype=np.uint16)
val = np.concatenate(val_buf) if val_buf else np.zeros(0, dtype=np.uint16)
train.tofile(os.path.join(OUT, "train.u16"))
val.tofile(os.path.join(OUT, "val.u16"))
with io.open(os.path.join(OUT, "char_vocab_hex.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write(io.open(VOCAB, encoding="utf-8").read())
meta = {
    "train_tokens": int(train.size),
    "val_tokens": int(val.size),
    "unk_rate": unk_n / max(1, tot),
    "vocab_size": len(ch2id) + 6,
    "files": FILES,
    "val_every": VAL_EVERY,
    "dtype": "uint16",
    "source": "OpenBMB/UltraData-Code (L2/py raw, L3/py curated)",
}
with io.open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(meta, ensure_ascii=False, indent=2))
print(json.dumps(meta, ensure_ascii=False), flush=True)
