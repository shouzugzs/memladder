# -*- coding: utf-8 -*-
"""Build a code+wiki char vocabulary (16k) for the 100M production run.

Samples: L2 raw python, L3 curated code, wiki_zh.jsonl (completion field).
Output: D:\czsai\_tmp\codecorpus\vocab\{char_vocab_hex.txt,char_freq.tsv,meta.json}
"""
import collections
import io
import json
import os

SRC = r"D:\czsai\_tmp\codecorpus\txt"
WIKI = r"D:\czsai\data\wiki_zh.jsonl"
OUT = r"D:\czsai\_tmp\codecorpus\vocab"
MAX_CHARS = 16384
TARGET_COVERAGE = 0.99995
SENTINELS = ["<unk>", "</s>", "<end>", "</br>", "<s>", "<pad>"]

os.makedirs(OUT, exist_ok=True)
cnt = collections.Counter()


def feed_text(path, byte_limit):
    got = 0
    with io.open(path, "r", encoding="utf-8", errors="replace") as f:
        while got < byte_limit:
            line = f.readline()
            if not line:
                break
            got += len(line.encode("utf-8"))
            cnt.update(line)
    return got


def feed_wiki(path, byte_limit):
    got = 0
    with io.open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if got >= byte_limit:
                break
            got += len(line.encode("utf-8"))
            try:
                txt = json.loads(line).get("completion") or ""
            except Exception:  # noqa: BLE001
                continue
            cnt.update(txt)


feed_text(os.path.join(SRC, "UltraData-Code-L2-py-part-00001-of-00119.txt"), 300 * 2**20)
feed_text(os.path.join(SRC, "UltraData-Code-L3-py-part-00001-of-00147.txt"), 80 * 2**20)
feed_wiki(WIKI, 120 * 2**20)

total = sum(cnt.values())
print("counted chars:", total, "distinct:", len(cnt), flush=True)

items = sorted(cnt.items(), key=lambda kv: (-kv[1], ord(kv[0])))
sel, acc = [], 0
for ch, n in items:
    sel.append(ch)
    acc += n
    if len(sel) >= MAX_CHARS:
        break
    if acc / total >= TARGET_COVERAGE:
        break

vocab_lines, freq_lines = [], []
for i, ch in enumerate(SENTINELS):
    vocab_lines.append("%d\tsent\t%s" % (i, ch))
for j, ch in enumerate(sel):
    vocab_lines.append("%d\tchar\t%04X" % (6 + j, ord(ch)))
    freq_lines.append("%d\t%s\t%04X\t%d\t%.8f\t%.8f" % (
        j + 1, ch if ch.strip() else repr(ch), ord(ch), cnt[ch],
        cnt[ch] / total, acc / total))

with io.open(os.path.join(OUT, "char_vocab_hex.txt"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(vocab_lines) + "\n")
with io.open(os.path.join(OUT, "char_freq.tsv"), "w", encoding="utf-8", newline="\n") as f:
    f.write("rank\tchar\tcodepoint\tcount\tfreq\tcumulative\n")
    f.write("\n".join(freq_lines) + "\n")

meta = {
    "source": ["UltraData-Code-L2/py", "UltraData-Code-L3/py", "wiki_zh.jsonl"],
    "chars_counted": total,
    "distinct_chars": len(cnt),
    "vocab_chars": len(sel),
    "vocab_size": len(SENTINELS) + len(sel),
    "target_coverage": TARGET_COVERAGE,
    "coverage": acc / total,
    "newline_in_vocab": "\n" in sel,
    "code_chars_covered": {c: (c in sel) for c in "_{}[]()|@=<>+*/\\;:.,#'\"`~!$%^&"},
}
with io.open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(meta, ensure_ascii=False, indent=2))
print("vocab_size:", meta["vocab_size"], "coverage:", acc / total, flush=True)
print("newline in vocab:", meta["newline_in_vocab"], flush=True)
print(json.dumps(meta["code_chars_covered"], ensure_ascii=False), flush=True)
