# SSFA recency 修复控制臂（12M：Kaggle 2 条 + 本机 2 条）

> 归档：2026-12-15 04:55 +08。对应 `evidence/results.jsonl` 第 42–43 条（Kaggle 两臂）与内部 `docs/P116_Kaggle收数.md` / `P113_本地recfix补充臂.md`。
> **结论：4 条控制臂均未显示可分辨的 recency 收益——Δ 全为正（+0.0037 … +0.0251，即全部略差或接近打平），无一条变好；单 seed、效应 ≲0.026。主结果仍以旧实现（recency-off）为准，不能据此宣称 SSFA/recency 有效，也不能据此断言 recency 有害。**

## 1. 背景

历史 12M SSFA 臂（S0/S1A/S1B/S1C/S1CL）的 recency 距离项为 `relu(key−query)`；对因果可见键 `key<query` 恒为 0，`slope` 是死参数 → 历史 27 条 SSFA 记录（23 主 bench + E0 4）应读作 **SSFA-without-recency**。
修复（`code/bench/mk_cpu_combo.py`，P111）改为 `relu(query−key)`，并让 `slope` 参与 `sal -= softplus(slope)·dist`。每条控制臂与各自旧基线同 seed / 初始化 / 数据顺序 / 配方，唯一活跃差异是 recency 项。

## 2. 四条配对结果（全精度来自 `raw*/eval_*.json`；Δ = 新 − 旧，负值更好）

| 控制臂 | 运行位置 | 旧（recency-off） | 新（recency-fixed） | Δ（新−旧） | `copy.gt256` 旧→新 |
|---|---|---|---|---|---|
| S1C, WSD 2.4e-3, seed 1 | Kaggle | `s1c-wsd-lr24e3` **2.6720203757** | `s1c-recfix` **2.6782707870** | **+0.0062504** | 0.2844 → 0.2762（−0.0082） |
| S0, cos 3e-4, seed 2 | Kaggle | `s0-s2n` **3.1798155010** | `s0-recfix-s2` **3.1995256841** | **+0.0197102** | 0.2534 → 0.2467（−0.0067） |
| S1C, WSD 1.2e-3, seed 1 | 本机 CPU | `s1c-wsd-lre` **2.6890923679**（Kaggle；本机旧实现参照 2.6888841093） | `s1c-recfix-lre` **2.6927524805** | **+0.0036601**（对 Kaggle；对本机旧 +0.0038684） | 0.2756 → 0.2767（+0.0011） |
| S1C, cos 3e-4, seed 2 | 本机 CPU | `s1c-s2n` **3.0628069639**（Kaggle） | `s1c-recfix-s2` **3.0879431665** | **+0.0251362**（含跨机项） | 0.2553 → 0.2467（−0.0086） |

补充读数：
- S1C Kaggle：`pos_ce` 三段 +0.0023/+0.0002/+0.0075；`copy` le64 −0.0030、65_256 +0.0034、gt256 −0.0082。
- S0 Kaggle：`pos_ce` 三段 +0.0078/+0.0243/+0.0199；`copy` 三桶均略降（−0.0069/−0.0086/−0.0067）。
- S1C lre 本地：`pos_ce` Δ [−0.00066, +0.00965, +0.00307]；`copy` Δ {le64 −0.0010, 65_256 +0.0004, gt256 +0.0011}；12 个中间档中 11 档 Δval>0。
- S1C s2 本地：`pos_ce` Δ [+0.00742, +0.02785, +0.02608]；`copy` 三桶均降（−0.0096/−0.0149/−0.0086）。
- `params_m` 不变（S1C 12.30 / S0 12.28）；所有臂 2400/2400 步、`truncated:false`、`device:cpu`。本机两臂 23:25 启动、约 04:45 完成（tok/s 1041–1045，hours 5.22–5.24），**未写任何 checkpoint/权重**（`ckpt=-`，`*.pt` 数量 0），只读既有 `chars.u2` 数据集，输出仅小 `eval.json`/日志。

## 3. 判读边界

- **四条臂无一变好**：S1C-Kaggle +0.0063、S0-Kaggle +0.0197、S1C-lre 本地 +0.0037、S1C-s2 本地 +0.0251；均为单 seed 配对，效应量 ≲0.026，与单 seed 噪声同一量级。**只能写“修复后未显示可分辨收益，方向略差/打平”，不能写“证明 recency 有效”或“证明 recency 有害”。**
- 每条控制臂只配自己的旧基线（不混 LR/seed）：S1C-Kaggle 配 seed1 WSD 2.4e-3；S0 配 seed2 cos；本地 lre 配 seed1 WSD 1.2e-3（兼有同机旧实现参照）；本地 s2 配 seed2 cos（旧基线只有 Kaggle 终值，Δ 含跨机项）。
- 同配方跨机差约 2e-4（旧实现 `s1c_wsd_lre` 本机 2.6888841 vs Kaggle 2.6890924），远小于多数 Δ，但不能被“精确抵销”；本地并发两进程（各约 2.8 核、~4–5GB 内存）tok/s 约 1041–1045，低于单跑旧参照 1225。
- `probe` 仅新臂有；旧基线无 `probe` 字段，不能做新旧对照；**无权重/注意力落盘，未做 top-k 偏向诊断**。
- 不能外推到其它 seed / 尺度 / recency 斜率初值（0.1269/位置）；如果未来试更弱 slope（如初值 -4.6）需另开新臂，不属本归档。

## 4. 文件与校验

`MANIFEST.sha256` 覆盖 8 个文件：

| 文件 | 内容 |
|---|---|
| `raw/eval_s1c_recfix.json` | Kaggle `s1c-recfix` 原始 `eval.json` |
| `raw/eval_s0_recfix_s2.json` | Kaggle `s0-recfix-s2` 原始 `eval.json` |
| `raw/s1c_recfix.log`、`raw/s0_recfix_s2.log` | 两 Kaggle 臂训练日志 |
| `raw_local/eval_s1c_recfix_lre.json`、`raw_local/eval_s1c_recfix_s2.json` | 本机两补充臂 `eval.json` |
| `raw_local/train_s1c_recfix_lre.log`、`raw_local/train_s1c_recfix_s2.log` | 本机两臂训练日志（`ckpt=-`） |

校验（在 `project/evidence/recency_control/` 下）：

```powershell
Get-Content MANIFEST.sha256 | ForEach-Object {
  $h,$p = $_ -split '  ',2
  $got = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
  "{0}  {1}" -f $(if($got -eq $h){'OK'}else{'FAIL'}), $p
}
```

- Kaggle 两臂由官方 output 下载（`_opt/kaggle_watch_out/` 留档）；`results.jsonl` 第 42/43 条由 `fetch_results.py` 读取 `eval.json` 追加标准 11 字段，再由 `_opt/finalize_recfix_kaggle.py` 仅追加 recency 注解（旧 41 条字节不变）。`results.jsonl` 当前 sha256 `8c88af42…78f31d`（43 条，`_opt` 与 `evidence` 同哈希）。
- 本机两臂 2400 步对照为 `P113_本地recfix补充臂.md`（内部），未写入 `results.jsonl`（只入本目录 `raw_local/`）。
- 两 Kaggle 臂 `kernel_train_sha256`：S1C `24d0c0b3…a7e2fa`、S0 `00229214…bf34d9`；生成器与自测见 `code/bench/`。
- **边界**：本地保存的原始 output/日志副本，未重跑；单 seed；解析 FLOPs 口径/recency 语义见内部 P111/P113/P116。
