#!/usr/bin/env python3
"""忆阶实验臂统计：只读汇总 JSONL/GPU JSON；说明由可扩展的 Markdown 索引提取。"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import re
import sys
import tempfile
from pathlib import Path

# tools → code → project → vmlm → czsai；证据在 vmlm/project/evidence，外部结果在 vmlm/_opt。
ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT
PROJECT = REPO / "project"

# 可扩展的原文片段选择器：同一臂的多个 Markdown 命中里选最合适的定义，不写死说明。
# n 是命中列倒序优先级（例如 P94 的 S1A 最后一列才是 MFA，而不是前三列的数字/退火）。
RULES = {
    "T0s": (r"12\s*层全注意力\s*Transformer", 0, False), "S1FAMILY": (r"StateMix\s*\+\s*SSFA（无全息）", 0, True), "S1CL": (r"S1C \+ 2 层 Ledger", 0, False), "S1DG": (r"^\*{0,2}Qwen3\.5/Qwen4 GDN\s*3:1", 0, False),
    "S1A": (r"^\*\*MFA\*\*：", 3, False), "S1B": (r"^\*\*后验移除\*\*：", 3, False), "F1C": (r"局部窗\s*\+\s*SSFA\s*\+\s*全息", 0, True), "E0": (r"^\*\*?等\s*FLOPs\s*实跑确认", 0, False),
    "SSFA": (r"显著性", 0, False),
    "PROD": (r"同族的 \*\*3:1 层型混合\*\*：", 0, True),
    "S1C_PLUS": (r"S1\s*用分块向量化全息", 0, True), "S1C_FALLBACK": (r"S0\s*\+\s*全息", 0, False),
}
ALIASES = {"T0s": ("T0s",), "S1FAMILY": ("S0", "S1/S1C"), "S1A": ("S1A",), "S1B": ("S1B",), "S1CL": ("S1C + 2 层 Ledger", "S1CL（"), "S1DG": ("S1DG",), "F1C": ("F1", "F1/F1C"), "E0": ("E0",)}
PREFERRED = ("P83_组合架构判决_设计.md", "P89_反转归因与架构v2设计.md", "P94_MFA记忆脚手架退火与新颖性重定位.md", "P100_P98弹药落地与新增臂.md", "P106_架构优化波_层型混合比例与GDN2.md", "P88_夜间总结与架构判定修正.md")


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def doc_paths():
    project = [p for p in sorted(PROJECT.rglob("*.md")) if p.name != "ARCH_STATS_SAMPLE.md"]
    preferred = [REPO / "docs" / n for n in PREFERRED]
    docs = [p for p in sorted((REPO / "docs").glob("P*.md")) if p not in preferred]
    return project, [p for p in preferred + docs if p not in project]


def scan_docs():
    """返回正文字典和标题（索引取独立定义；正文检查原文提取）。"""
    project, external = doc_paths()
    docs = {}
    for p in dict.fromkeys(project + external):
        try:
            docs[p.resolve()] = p.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            continue
    return docs


def explain(arm, text):
    """只取 Markdown 原文定义片段：同名表格优先，不跨臂猜测或补写含义。"""
    if arm == "prod100m":
        arm = "PROD"
    if arm == "S1C_FALLBACK":
        arm = "S1C_PLUS"
    if arm == "S1C_PLUS":
        for source_line in text.splitlines():
            if source_line.strip().startswith("| S1/S1C"):
                return source_line.split("|")[2].strip(" `")
    if arm == "S1CL":
        pattern = r"Ledger"
        for source_line in text.splitlines():
            first = source_line.strip().strip("| ").split("|")[0].strip(" *`")
            cells = [c.strip() for c in source_line.split("|")]
            if first.startswith("S1C + 2 层 Ledger") and len(first) > 10:
                return first.split("（")[0]
            if first.startswith("S1CL（") and cells[2].replace(".", "", 1).isdigit():
                return first.removeprefix("S1CL（").split("，")[0]
    if arm == "S1DG":
        for source_line in text.splitlines():
            cells = [c.strip() for c in source_line.strip("|").split("|")]
            if source_line.startswith("| **S1DG**") and len(cells) > 1:
                return cells[1]
    if arm == "S1C":
        # 首轮 S1C 专用规则不复制 S0 家族说明；仅查 S1/S1C 显式定义的原文。
        return explain("S1C_FALLBACK", text) or explain("S1C_PLUS", text) or None
    if arm not in RULES:
        return None
    pattern, column, inline = RULES[arm]
    for source_line in text.splitlines():
        line = source_line.strip()
        if arm == "PROD":
            if re.search(pattern, line):
                return pattern.replace("\\", "").strip("^$")
            continue
        if not line.startswith("|"):
            continue
        if inline:
            matched = re.search(pattern, line)
            if matched:
                return matched.group(0)
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if not cells:
            continue
        first = cells[0].replace("*", "").replace("`", "").strip()
        if arm == "SSFA":
            if first == "SSFA":
                for matched in cells[1:]:
                    if re.search(pattern, matched, re.I):
                        desc = matched.replace("**", "").replace("`", "").strip().split("；")[0]
                        return desc if len(desc) <= 110 else desc[:110] + "…"
            continue
        if not any(first.startswith(alias) for alias in ALIASES[arm]):
            continue
        matches = [c for c in (cells[-1::-1] if column else cells[1:]) if re.search(pattern, c, re.I)]
        for matched in matches:
            desc = matched.replace("**", "").replace("`", "").strip()
            if len(desc) <= 110:
                return desc
    return None


def index_value(index, arm):
    return index.get(arm, ("未收录",))[0]


def make_index(docs):
    index = {}
    for key in [k for k in list(RULES) + ["prod100m"] if k != "S1C_PLUS"] + ["S1C_PLUS"]:
        for p, text in docs.items():
            desc = explain(key, text)
            if desc:
                targets = {"S1FAMILY": ("S0",), "S1C_PLUS": ("S1C",), "S1C_FALLBACK": ("S1C",), "PROD": ("prod100m",)}.get(key, (key,))
                for arm in targets:
                    index.setdefault(arm, (desc, p))
    for arm in ("prod100m", "S1C"):
        for p, text in docs.items():
            desc = explain(arm, text)
            if desc:
                index[arm] = (desc, p)
                break
    return index


def read_jsonl(path):
    """逐行隔离错误（包含 JSON 允许的非有限 NaN 值）；不静默吞掉坏行。"""
    records, errors = [], []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("arm"), str) or not row["arm"].strip():
                    raise ValueError("缺少有效 arm")
                metrics = ("best_val", "params_m", "tok_s", "hours")
                if not any(k in row for k in metrics):
                    raise ValueError("缺少指标")
                # Python 的 JSON 扩展允许 NaN；仅隔离该指标，缺值在每臂备注中计数。
                row["_bad"] = [k for k in metrics if k in row and row[k] is not None and not finite(row[k])]
            except (ValueError, TypeError) as e:
                errors.append(str(e))
                continue
            records.append(row)
    return records, errors


def load_gpu(directory):
    rows, skipped = [], []
    for file in sorted(directory.glob("*.json")):
        try:
            row = json.loads(file.read_text(encoding="utf-8-sig"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            if not isinstance(row, dict) or not finite(row.get("best_val")):
                continue
            config = row.get("config")
            tag = row.get("tag") or (config.get("model") if isinstance(config, dict) else None) or file.stem
            rows.append(dict(row, arm=tag, _source_name=file.name, _run_label=file.name.split("_")[-1].split(".")[0]))
        except (ValueError, OSError, UnicodeError) as e:
            skipped.append(f"{file.name}: {e}")
    return rows, skipped


def aggregate(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["arm"]].append(r)
    result = []
    for arm, group in groups.items():
        valid = [r for r in group if finite(r.get("best_val"))]
        best = min(valid, key=lambda r: r["best_val"], default=None)
        stat = {"arm": arm, "runs": len(group), "valid": len(valid), "best_val": best["best_val"] if best else None, "best_step": best.get("best_step") if best else None, "_best_step": best.get("steps_done", best.get("best_step")) if best else None, "_rows": group}
        for k in ("steps", "seed", "ref", "tag"):
            stat[f"best_{k}"] = best.get(k) if best else None
        for k in ("params_m", "tok_s", "hours"):
            v = [r[k] for r in group if finite(r.get(k))]
            stat[f"{k}_min"] = min(v, default=None)
            stat[f"{k}_max"] = max(v, default=None)
            stat[f"{k}_sum"] = sum(v) if v else None
        stat["hours_missing"] = sum(not finite(r.get("hours")) for r in group)
        stat["flags"] = "；".join(f"{k}×{n}" for k, n in sorted(collections.Counter(key for r in group for key, val in r.items() if val is True).items())) or "—"
        stat["_tags"] = sorted({r["tag"] for r in group if isinstance(r.get("tag"), str)})
        result.append(stat)
    return sorted(result, key=lambda r: (r["best_val"] is None, r["best_val"] or 0, r["arm"].lower()))


def num(x):
    return "—" if x is None else f"{x:g}"


def span(stat, key):
    a, b = stat[f"{key}_min"], stat[f"{key}_max"]
    return "—" if a is None else num(a) if a == b else f"{num(a)}–{num(b)}"


def display(stat, idx, fmt="md"):
    d, source = idx.get(stat["arm"], ("未收录", "—"))
    if source != "—":
        source = source.relative_to(ROOT.resolve()).as_posix()
    extra = ([f"best_val 无效×{stat['runs']-stat['valid']}"] if stat["valid"] != stat["runs"] else []) + ([f"hours 缺失×{stat['hours_missing']}"] if stat["hours_missing"] else [])
    if stat["arm"] == "E0":
        step = "；".join(stat["_tags"][:2]) or "—"  # 评测批次标签不当作架构名
    elif stat["arm"].startswith("prod100m"):
        smokes = sorted({r["_source_name"] for r in stat["_rows"] if "_source_name" in r})
        step = f"step {num(stat['best_step'])}；smoke {','.join(s.split('_')[-1].split('.')[0] for s in smokes)}"
    else:
        step = f"{num(stat['best_steps'])}/{num(stat['best_seed'])} → `{stat['best_ref'] or stat['best_tag'] or '—'}`"
        if "_run_label" in stat:
            step = f"step {num(stat['best_step'])}；smoke {','.join(sorted({r['_run_label'] for r in stat['_rows'] if '_run_label' in r}))}"
    minutes = None if stat["hours_sum"] is None else stat["hours_sum"] * 60
    output = {
        "arm": stat["arm"], "runs": stat["runs"], "valid_best_val": stat["valid"], "best_val": stat["best_val"], "best_steps": stat["best_steps"], "best_seed": stat["best_seed"], "best_ref": stat["best_ref"], "best_tag": stat["best_tag"],
        "gpu_best_step": stat["_best_step"] if any("_run_label" in r for r in stat["_rows"]) else None, "gpu_smoke_files": sorted({r["_source_name"] for r in stat["_rows"] if "_run_label" in r}) or None,
        "params_m_min": stat["params_m_min"], "params_m_max": stat["params_m_max"], "tok_s_min": stat["tok_s_min"], "tok_s_max": stat["tok_s_max"], "hours_sum": stat["hours_sum"], "hours_minutes": minutes, "hours_missing": stat["hours_missing"], "flags": stat["flags"],
        "has_missing": any(stat[f"{k}_{side}"] is None for k in ("params_m", "tok_s", "hours") for side in ("min", "max")) or bool(stat["hours_missing"]),
        "description": d, "description_source": None if source == "—" else source, "notes": extra,
    }
    count = str(stat["runs"]) + (f"（{'；'.join(extra)}）" if extra and fmt == "md" else "")
    hours = "—" if stat["hours_sum"] is None else f"{stat['hours_sum']:.2f}"
    cells = [stat["arm"], count, num(stat["best_val"]), step, span(stat, "params_m"), span(stat, "tok_s"), hours, stat["flags"], d.strip("*` "), source]
    return output, cells


def render(stats, idx, fmt, meta):
    cols = ["arm", "n", "best_val", "steps/seed → ref", "params_M", "tok/s", "hours", "true 标志计数", "说明（文档原文）", "说明来源"]
    cells = [display(stat, idx, fmt)[1] for stat in stats]
    def escaped(cell):
        return str(cell).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    if fmt == "tsv":
        return ["#" + escaped(line) for line in meta] + ["\t".join(cols)] + ["\t".join(escaped(c) for c in row) for row in cells]
    return ["# 架构臂证据摘要", ""] + [f"- {line}" for line in meta] + ["", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"] + ["| " + " | ".join(escaped(c).replace("|", "\\|") for c in row) + " |" for row in cells]


def selftest():
    ev = PROJECT / "evidence/results.jsonl"
    assert ev.is_file(), ev
    rows, errors = read_jsonl(ev)
    assert not errors and len(rows) == 43, (len(rows), errors)
    assert len({r["ref"] for r in rows}) == 43
    assert sum(not finite(r.get("best_val")) for r in rows) == 1 and sum("best_val" in r.get("_bad", []) for r in rows) == 1
    docs = scan_docs()
    idx = make_index(docs)
    stats = aggregate(rows)
    assert len(stats) == 8 and sum(s["runs"] for s in stats) == 43
    s1c = next(x for x in stats if x["arm"] == "S1C")
    assert s1c["runs"] == 15 and s1c["valid"] == 15
    assert s1c["best_val"] == 2.672020375728607 and s1c["best_steps"] == 2400 and s1c["best_seed"] == 1
    assert s1c["best_ref"] == "shouzugzs/vmlm-cpu-combo-s1c-wsd-lr24e3"
    assert abs(round(s1c["best_val"], 5) - 2.67202) < 1e-12
    assert abs(s1c["hours_sum"] - sum(r["hours"] for r in rows if r["arm"] == "S1C")) < 1e-9
    assert s1c["flags"] == "recency_degenerate×14"
    assert (s1c["params_m_min"], s1c["params_m_max"]) == (12.3, 12.56)
    assert s1c["tok_s_min"] == 810 and s1c["tok_s_max"] == 1075
    assert stats[0]["arm"] == "T0s" and stats[0]["best_val"] == 2.488925665616989
    dg = next(x for x in stats if x["arm"] == "S1DG")
    assert dg["runs"] == 4 and dg["valid"] == 3 and dg["best_val"] == 2.8217577040195465
    assert dg["params_m_min"] == 12.59 and dg["params_m_max"] == 12.6 and dg["hours_missing"] == 0 and dg["flags"] == "—"
    assert sum(r.get("recency_degenerate") is True for r in rows) == 27
    assert index_value(idx, "S1A").startswith("MFA") and index_value(idx, "S1B").startswith("后验移除")
    assert len([r for r in rows if r["arm"] == "S1DG" and math.isnan(r.get("best_val"))]) == 1
    assert all(arm in idx for arm in ["T0s", "S0", "S1A", "S1B", "S1CL", "S1DG", "F1C", "SSFA", "prod100m", "S1C"]), idx
    assert all(idx[arm][0] and idx[arm][0] != arm and len(idx[arm][0]) < 111 for arm in ["T0s", "S0", "S1A", "S1B", "S1CL", "S1DG", "F1C", "SSFA", "prod100m", "S1C"]), idx
    assert idx["S1DG"][0] != "S1DG" and idx["F1C"][0] != idx["S0"][0], idx
    assert "未收录" == index_value(make_index({}), "NO_SUCH_ARM")
    assert len(filter_stats(stats, ["S1DG"], 2)) == 1
    assert len(filter_stats(stats, ["S0", "S1B"], None)) == 2
    assert filter_stats(stats, ["NOT_FOUND"], 5) == []
    assert "recency_degenerate×14" in "\n".join(render(stats, idx, "md", ["自检", "x|y"])).replace("x\\|y", "x|y")
    with tempfile.TemporaryDirectory(prefix="archstats-") as tmp:
        folder = Path(tmp)
        sample = folder / "sample.jsonl"
        sample.write_text("\n".join(json.dumps(r, allow_nan=False) for r in rows[:2]) + "\n{\"arm\":\"S1C\",\"best_val\":NaN}\nnot json\n", encoding="utf-8")
        got, errs = read_jsonl(sample)
        assert len(got) == 3 and len(errs) == 1 and got[-1]["_bad"] == ["best_val"]
        gpu = PROJECT / "evidence/prod100m_gpu_smoke"
        g, skipped = load_gpu(gpu)
        assert len(g) == 3 and not skipped
        gs = aggregate(g)
        assert len(gs) == 1 and gs[0]["arm"] == "prod100m" and gs[0]["runs"] == 3
        assert gs[0]["params_m_min"] == 149.718 and gs[0]["tok_s_min"] == 1407 and gs[0]["tok_s_max"] == 1935
        assert gs[0]["best_val"] == 9.177232503890991 and gs[0]["best_step"] == 20
        assert "未收录" not in render(gs, idx, "md", ["GPU"])[0]
        old_repo = REPO
        try:
            for_test = folder / "vmlm"
            (for_test / "docs").mkdir(parents=True, exist_ok=True)
            (for_test / "docs/P99.md").write_text("| S0 | StateMix + SSFA（无全息） | 12.28M |\n", encoding="utf-8")
            globals()["REPO"] = for_test
            missing = make_index(scan_docs())
            assert index_value(missing, "S0").startswith("StateMix + SSFA"), missing
            assert index_value(missing, "NOT_A_REAL_ARM") == "未收录"
        finally:
            globals()["REPO"] = old_repo
    print("SELFTEST OK: 43 条主证据 / 8 个臂；S1C 15 条最低 best_val=2.672020375728607（旧 wsd-lr24e3，2400 步 seed1）；S1DG 4 条中 1 条 NaN 不参与选优（总有效 best_val=42/43）；GPU 3 JSON；说明索引/过滤/Markdown 转义/坏行隔离通过。")
    return 0


def filter_stats(stats, arms, top):
    if arms:
        wanted = set(arms)
        stats = [s for s in stats if s["arm"] in wanted]
    return stats[:top]


def positive_int(value):
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("应为正整数")
    if n < 1:
        raise argparse.ArgumentTypeError("应为正整数")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="JSONL 路径；单独使用则替代主证据；加 --external 时替代外部默认路径")
    parser.add_argument("--external", nargs="?", const=REPO / "_opt/results.jsonl", type=Path, metavar="PATH", help="另读 vmlm/_opt/results.jsonl（可指定路径；不合并则用 --results 代替）")
    parser.add_argument("--gpu-dir", type=Path, default=PROJECT / "evidence/prod100m_gpu_smoke", help="GPU JSON 目录")
    parser.add_argument("--include-gpu", action="store_true", help="附加有有限 best_val 的 GPU *.json")
    parser.add_argument("--arm", action="append", help="按臂精确过滤（可重复）")
    parser.add_argument("--top", type=positive_int, help="只取按最佳 best_val 升序的前 N 臂")
    parser.add_argument("--format", choices=("md", "tsv", "json"), default="md", help="Markdown / JSONL 兼容 TSV / JSON")
    parser.add_argument("--out", type=Path, help="写入文件（UTF-8）；默认 stdout")
    parser.add_argument("--selftest", action="store_true", help="内置自检")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if not args.out and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sources = [args.results] if args.results else ([] if args.external else [PROJECT / "evidence/results.jsonl"])
    if args.external:
        sources.append(args.external)
    if args.include_gpu and not args.gpu_dir.is_dir():
        print(f"提示：找不到 GPU JSON 目录 {args.gpu_dir}", file=sys.stderr)
    rows, problems = [], []
    for source in sources:
        if not source.is_file():
            print(f"错误：找不到 {source}", file=sys.stderr)
            return 2
        loaded, errors = read_jsonl(source)
        rows += [dict(r, _source_name=str(source.relative_to(REPO) if source.is_relative_to(REPO) else source)) for r in loaded]
        problems += [f"{source}: {e}" for e in errors]
    gpu_rows, gpu_skipped = load_gpu(args.gpu_dir) if args.include_gpu and args.gpu_dir.is_dir() else ([], [])
    gpu_count = len(gpu_rows)
    rows += gpu_rows
    problems += gpu_skipped
    refs = collections.Counter(r.get("ref") for r in rows if r.get("ref"))
    for ref, count in sorted(refs.items()):
        if count > 1:
            print(f"注意：重复 ref×{count}: {ref}（保留原记录，未去重）", file=sys.stderr)
    for problem in problems:
        print(f"跳过：{problem}", file=sys.stderr)
    stats = aggregate(rows)
    all_arms, all_valid = len(stats), sum(s["valid"] for s in stats)
    shown = filter_stats(stats, args.arm, args.top)
    stamp = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    docs = scan_docs()
    idx = make_index(docs)
    outputs = [display(s, idx)[0] for s in shown]
    rmeta = [f"生成时间：{stamp}", f"记录：{all_valid}/{len(rows)} 条含有效 best_val；显示 {len(shown)}/{all_arms} 个臂" + ("（含 GPU smoke）" if gpu_count else ""),
             "来源：" + "；".join([str(s) for s in sources] + ([str(args.gpu_dir)] if gpu_count else [])),
             "口径：best_val 越小越好；同臂取最低有效值并保留最佳 steps/seed/ref；params_m/tok_s 是原记录范围，hours 仅累加有限数值；缺值不补。flags 显示 true 的布尔字段计数。GPU 只作 smoke，不能与 12M 混排；E0 是评测批次而非架构名。说明扫描文档的原文定义，未找到显示未收录。",
             "注意：runs 是全组记录数，best_val 只选有限最佳；不同臂不保证训练步数/预算相同，hours 为已记录 CPU 运行时长之和。" + ("检出解析问题/重复 ref，详见 stderr。" if problems or any(c > 1 for c in refs.values()) else "")]
    if args.format == "json":
        text = json.dumps({"generated_at": stamp, "sources": [str(s) for s in sources] + ([str(args.gpu_dir)] if gpu_count else []), "valid_records": all_valid, "total_arms": all_arms, "shown_arms": len(shown), "skipped": problems, "stats": outputs}, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    else:
        lines = render(shown, idx, args.format, rmeta)
        text = "\n".join(lines) + "\n"
    if args.out:
        try:
            args.out.write_text(text, encoding="utf-8", newline="\n")
        except OSError as e:
            print(f"错误：无法写入 {args.out}: {e}", file=sys.stderr)
            return 2
        print(f"已写入 {args.out}（{len(shown)} 个臂）", file=sys.stderr)
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
