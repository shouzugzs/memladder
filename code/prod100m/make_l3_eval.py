#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prod100m/make_l3_eval.py -- 从 UltraData-Code L3 parquet 抽前 N 条 (task/solution/test) 成 jsonl。

用途：给之后的 pass@1 执行器准备输入（本次不实现执行器）。只读 parquet，不联网。

    python make_l3_eval.py                      # 默认：抽前 300 条 -> l3_eval.jsonl
    python make_l3_eval.py --n 300 --out l3_eval.jsonl
    python make_l3_eval.py --parquet /path/to/UltraData-Code-L3-py-part-00004-of-00147.parquet

parquet 说明（本机实测 part-00004）：141160 行 / 9 个 row group，第 0 个 row group 有 17113 行，
只读 row group 0 的前若干行即可，`columns=[task,solution,test]` 只解这三列（约 30MB 内存，秒级）。
注意这是**本地副本**（D:\\czsai\\_tmp\\codecorpus 下那个文件只下载了尾部 64KB，是不可用的截断文件）；
SCNet 上请传自己完整下载的 parquet，或用本仓库的 l3_eval.jsonl。

输出每行一个 JSON 对象：
    {"id": 0, "source": "...parquet", "row_group": 0, "row": 0,
     "task": "...", "solution": "...", "test": "..."}
额外写一个 <out>.meta.json 记录来源路径 / 条数 / 大小 / 提取时间。
"""
import argparse
import json
import os
import sys
import time

DEFAULT_PQ = r"D:\czsai\_tmp\codecorpus\UltraData-Code-L3-py-part-00004-of-00147.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=os.environ.get("L3_PARQUET", DEFAULT_PQ))
    ap.add_argument("--n", type=int, default=int(os.environ.get("N", "300")))
    ap.add_argument("--out", default=os.environ.get("OUT", "l3_eval.jsonl"))
    ap.add_argument("--min-chars", type=int, default=0,
                    help="过滤掉 task/solution/test 任一低于该长度的样本（默认 0=不过滤）")
    a = ap.parse_args()

    if not os.path.exists(a.parquet):
        raise SystemExit("[l3] 找不到 parquet: %s\n     本地该文件只有尾部 64KB（截断），"
                         "请传完整文件并用 --parquet 指定，或直接用随仓库的 l3_eval.jsonl" % a.parquet)
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("[l3] 需要 pyarrow：pip install pyarrow")
    # 快速自检：截断文件只有页脚，读 metadata 后读列会失败，提前给出人话错误
    pf = pq.ParquetFile(a.parquet)
    nrows_total = pf.metadata.num_rows
    nrg = pf.metadata.num_row_groups
    print("[l3] %s rows=%d row_groups=%d" % (a.parquet, nrows_total, nrg), flush=True)

    rows, done = [], False
    for rg in range(nrg):
        tbl = pf.read_row_group(rg, columns=["task", "solution", "test"])
        d = tbl.to_pydict()
        for i in range(tbl.num_rows):
            task, sol, test = d["task"][i], d["solution"][i], d["test"][i]
            if task is None or sol is None or test is None:
                continue
            if len(task) < a.min_chars or len(sol) < a.min_chars or len(test) < a.min_chars:
                continue
            rows.append(dict(id=len(rows), source=os.path.abspath(a.parquet),
                             row_group=rg, row=i, task=task, solution=sol, test=test))
            if len(rows) >= a.n:
                done = True
                break
        if done:
            break

    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    meta = dict(parquet=os.path.abspath(a.parquet), requested=a.n, written=len(rows),
                bytes=os.path.getsize(a.out), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                fields=["task", "solution", "test"],
                note="pass@1 执行器输入：把 solution 写进函数体、拼 test、在子进程里跑 assert 收集 pass/fail")
    with open(a.out + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("[l3] wrote %d rows -> %s (%.1f KB)" % (len(rows), a.out, meta["bytes"] / 1024), flush=True)


if __name__ == "__main__":
    main()
