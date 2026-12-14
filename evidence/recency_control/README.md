# SSFA recency 修复控制臂（Kaggle，12M CPU）

> 归档：2026-12-15 03:20 +08。对应 `evidence/results.jsonl` 第 42–43 条与 `docs/P116_Kaggle收数.md`（内部）。
> **结论：两条控制臂均未显示可分辨的 recency 收益（略差/打平，单 seed、效应 <~0.02 噪声量级）；主结果仍以旧实现（recency-off）为准。**

## 1. 背景

历史 12M SSFA 臂（S0/S1A/S1B/S1C/S1CL）的 recency 距离项为 `relu(key−query)`；对因果可见键 `key<query` 恒为 0，`slope` 是死参数 → 历史 27 条 SSFA 记录（23 主 bench + E0 4）应读作 **SSFA-without-recency**。
修复（`code/bench/mk_cpu_combo.py`，P111）改为 `relu(query−key)`，并让 `slope` 参与 `sal -= softplus(slope)·dist`。两条 Kaggle 控制臂与旧基线同 seed / 初始化 / 数据顺序 / 配方，唯一活跃差异是 recency 项。

## 2. 配对结果（全精度来自 `raw/eval_*.json`；Δ = 新 − 旧，负值更好）

| 控制臂 | 旧（recency-off） | 新（recency-fixed） | Δ | `copy.gt256` 旧→新 |
|---|---|---|---|---|
| S1C, WSD 2.4e-3, seed 1, 2400 步 | `s1c-wsd-lr24e3` **2.6720203757** | `s1c-recfix` **2.6782707870** | **+0.0062504**（+0.23%） | 0.2844 → 0.2762（−0.0082） |
| S0, cos 3e-4, seed 2, 2400 步 | `s0-s2n` **3.1798155010** | `s0-recfix-s2` **3.1995256841** | **+0.0197102**（+0.62%） | 0.2534 → 0.2467（−0.0067） |

- S1C：`pos_ce` 三段均略高（+0.0023/+0.0002/+0.0075）；`copy` le64 −0.0030、65_256 +0.0034、gt256 −0.0082；`tok_s` 910 vs 935；`hours` 6.00 vs 5.84。
- S0：`pos_ce` 三段均略高（+0.0078/+0.0243/+0.0199）；`copy` 三桶均略降（−0.0069/−0.0086/−0.0067）；`tok_s` 930 vs 984；`hours` 5.88 vs 5.55。
- `params_m` 不变（S1C 12.30 / S0 12.28）；两臂均 2400/2400 步、`truncated:false`、`device:cpu`。
- **判读边界**：两臂均“略差或打平”，没有一臂显示可分辨收益，也没有一臂超出噪声量级；单 seed（S1C seed1、S0 seed2），不能给因果结论，不能外推；`tok_s/hours` 差可能含机器抖动。**不能据此说 recency 有害，也不能说 SSFA/recency 有效。**
- 本地另跑了两条补充臂（`s1c_recfix_s2`：S1C seed2 默认 cos，配对旧 `s1c-s2n` 3.06281；`s1c_recfix_lre`：S1C seed1 WSD 1.2e-3，配对旧 `s1c-wsd-lre` 2.68909），不在这份 Kaggle 归档内；结果见内部 P113（完成后）。

## 3. 文件与校验

`raw/`（4 个文件，`MANIFEST.sha256` 覆盖）：

| 文件 | 内容 | sha256 |
|---|---|---|
| `eval_s1c_recfix.json` | Kaggle `out_vmlm-cpu-combo-s1c-recfix/eval.json` 原始副本 | `8a3983d3…155d11` |
| `eval_s0_recfix_s2.json` | Kaggle `out_vmlm-cpu-combo-s0-recfix-s2/eval.json` 原始副本 | `a7c4218c…1da233` |
| `s1c_recfix.log` | 训练日志（`[env]`/`[eval]`/`[done]`/probe） | `e3d2c3db…f6aae7` |
| `s0_recfix_s2.log` | 训练日志 | `8d32726c…63322c` |

校验（在 `project/evidence/recency_control/` 下）：

```powershell
Get-Content MANIFEST.sha256 | ForEach-Object {
  $h,$p = $_ -split '  ',2
  $got = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
  "{0}  {1}" -f $(if($got -eq $h){'OK'}else{'FAIL'}), $p
}
```

- 原始日志/`eval.json` 由 Kaggle 官方 output 获取（`_opt/kaggle_watch_out/` 留档）；`results.jsonl` 第 42/43 条由 `fetch_results.py` 读取 `eval.json` 后追加标准 11 字段，再由 `_opt/finalize_recfix_kaggle.py` 仅追加 recency 注解（旧 41 条字节不变）。`results.jsonl` 当前 sha256 `8c88af42…78f31d`（43 条，`_opt` 与 `evidence` 同哈希）。
- 两臂的 `kernel_train_sha256`：S1C `24d0c0b3…a7e2fa`、S0 `00229214…bf34d9`；生成器与自测见 `code/bench/`。
- **边界**：这是本地保存的 Kaggle output 副本，未重跑；单 seed；解析 FLOPs 口径/recency 距离项解释见 `docs/P111_SSFA_recency修复.md`/`P116_Kaggle收数.md`（内部）。
