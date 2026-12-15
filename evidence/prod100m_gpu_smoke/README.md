# 150M（149.72M）生产模型 GPU smoke — 实测结果（2026-12-15 05:30）

> **状态：20 步 smoke 在 Kaggle Tesla T4 上跑完（无 OOM，ckpt/eval 已落盘）。fp16 下 4/20 步因非有限 loss/grad 跳过更新（1937 tok/s 稳态）；bf16 下 20/20 步干净、无跳过（1476 tok/s 稳态）。T4 太慢，只作 smoke：1.42B token 在 1937 tok/s 下≈204h、在 1476 tok/s 下≈267h；正式训练必须上 A100/H100 并优化内核；`run_scnet.md` 里的 `tok/s 34000` 是示例值、不是实测。** 正式 1.42B token 训练尚未开始。
> 原始输出：`smoke.json` / `train.log`（fp16 v9）、`smoke_bf16.json` / `train_bf16.log`（bf16 v10）、`smoke_v8.json` / `train_v8.log`（v8 复现）。

## 1. 实测结果（v9：`shouzugzs/vmlm-prod100m-smoke-c`）

| 项 | 值 |
|---|---|
| GPU | **Tesla T4**，15.636 GB，cc 7.5（Kaggle 14.56GiB 可用档） |
| 训练配置 | 149.72M（实测 `params=149,718,048`）；16 层 `G,G,G,A`×4；D=768，FFN 2048，12 头；12 GDN(dk=dv=128, chunk64) + 4 SWA(win128+sink)；vocab 9403；SEQ=1024；**BS=2×ACC=4（8192 tok/step）**；**fp16 + GradScaler**；WSD（warm 1735，目标 173,507 步）；smoke 20 步 |
| 数据 | `vmlm-code-ids-prep`：train 1,421,374,609 token；val 28,951,576 token（8 窗口）；`seen_tokens=163,840` |
| 步数 | **20/20 完成**，`truncated=false`；CKPT 落盘 2×1,797MB（`ckpt_smoke.pt`/`ckpt_smoke_best.pt`）；`[eval] step 20 val_loss=9.17723 val_bpc=13.2399` |
| 显存 | **峰值分配 6.378 GB**；峰值保留 6.556 GB（PyTorch）；第 20 步常驻 2.44GB（含优化器） |
| 吞吐 | 稳态日志（step 20）**1,937 tok/s**；端到端 `tok_s=1823`（含第 20 步 ckpt 保存与 eval；`train_tok_s=1823`） |
| loss | step1 9.2499（但 gnorm=nan 跳过）→ step5 9.2338 → step15 9.2059 → step20 9.1778；`best_val=9.1772325`（eval 9 步里只更新了 16 次，含 step1 跳过） |
| 环境 | torch `2.11.0+cu130`；`amp=fp16`、`scaler=true`；GPU 日志 `[gpu] Tesla T4 | total=15.64GB | cc=7.5` |
| 跳过步 | **step 1（loss 9.2499 有限，但 gnorm=nan）、step 10、13、16（loss=nan）→ 共 4/20 步跳过优化器更新**；`[warn] 非有限值 ... -> skip update` |

**v8 复现**（`vlm-prod100m-smoke`，无 `[gpu]` 日志字段）：同样 20/20 步、同样的 4 个跳过步（1/10/13/16）、同样 loss 轨迹与 `best_val=9.1772325`；`tok_s=1935`、`train_tok_s=1935`、峰值同样 6.378GB；稳态 step20 日志 2,069 tok/s。两版一致 → 跳过步不是偶发抖动，而是该 fp16 配置的可复现行为。

## 2. 怎么读

- **已证明**：149.72M 模型能在 15.64GB Tesla T4 上以 BS=2×ACC=4/fp16 完成 20 步前向+反向+评测+ckpt 保存；峰值显存 6.38GB；稳态 ~1.9k tok/s。v5 的 bs8 OOM 与 v6/v7 的 fp16 Half 溢出（`_sink_attn` 的 `-1e9` 掩码；v8 起 attention 改 fp32 并显式关内层 autocast）均已解决（见 `attempts.md`）。
- **未通过**：fp16 下 **4/20 步跳过更新**（含第 1 步），loss 下降幅度很小（9.2499→9.1778）；“跑完 20 步”不等于“训练稳定/收敛”。可能原因：GradScaler 初始 scale 65536 对 150M 模型偏高、fp16 前向/反向偶发溢出，以及非有限步只 `scaler.update()` 不放大的处理；**尚未针对 fp16 稳定性做修复/重跑**（T4 无原生 bf16，正式训练建议用 A100/H100 的 bf16，或降低 init scale 后重测）。
- **T4 只适合作 smoke**：按稳态 1,937 tok/s，1.42B token 纯训练约 **204 小时**（加 eval/ckpt 约 216h），免费 T4 周配额不现实；正式训练需要更大显存/bf16 卡（A100/H100 等）。尚未开始 1.42B 正式训练。
- bf16 smoke（`vmlm-prod100m-smoke-bf16`，同样 BS=2×ACC=4、DTYPE=bf16、无 scaler，新 slug）已完成：**20/20 步、无 `[warn]`、无跳过**；稳态 1476 tok/s、端到端 1407、峰值 6.382GB、`best_val=9.17923`。即 fp16 的跳过步是 fp16 特有；但 T4 上 bf16 更慢（T4 无原生 bf16）。**T4 仍只作 smoke，正式训练需 A100/H100。**

## 3. 失败链回顾（旧版本；详见 `attempts.md`）

| 版本 | 配置 | 结果 |
|---|---|---|
| v5 | bf16, BS=8, ACC=1 | step1 完成（loss 9.2489，tok/s 1363 含预热）；step2 **OOM**（14.56GiB） |
| v6 | fp16, BS=2×ACC=4, +GradScaler | `_sink_attn` `masked_fill(..., -1e9)` → Half overflow |
| v7 | attention 输入转 fp32 但未关 autocast | 同处仍 Half overflow（einsum 被 autocast 降 fp16） |
| v8 | attention 在 fp32 + 显式 `autocast(enabled=False)` 内层 | **20/20 步完成，4/20 跳过更新**；tok_s 1935、峰值 6.38GB |
| v9 | v8 + `[gpu]` 型号/显存日志 + 输出字段；显式请求 `machineShape=NvidiaTeslaP100`（实际分到 **Tesla T4**） | **20/20 步完成，4/20 跳过更新**；稳态 1937 tok/s、峰值 6.378GB；本文主证据 |
| v10 | bf16, BS=2×ACC=4（新 slug `vmlm-prod100m-smoke-bf16`） | **20/20 步完成**，无 `[warn]`；稳态 1476 tok/s、端到端 1407；峰值 6.382GB；`best_val=9.17923` | 不跳过但比 T4 上 fp16 慢（T4 无原生 bf16）；见 `smoke_bf16.json` |

## 4. 文件

```
evidence/prod100m_gpu_smoke/
├── README.md              本文件
├── attempts.md            v5/v7 失败摘录（v8/v9 实测已补）
├── config.json            配置 + gpu_measured 实测字段
├── smoke.json             v9 官方输出（/kaggle/working/smoke.json，1520 B）
├── train.log              v9 解码日志（2383 B）
├── smoke_v8.json          v8 官方输出（1476 B）
├── train_v8.log           v8 解码日志（2510 B）
├── smoke_bf16.json        v10 bf16 官方输出（1561 B）
├── train_bf16.log         v10 bf16 解码日志（2289 B）
└── code_snapshot/train.py v9 内核代码快照（= _opt/prod100m/k2_smoke_c/train.py）
```

- sha256（前 16 位）：`smoke.json 511c14ea…`、`train.log 53cd9b51…`、`smoke_v8.json 31d0691a…`、`train_v8.log ec3825be…`、`smoke_bf16.json 9b855b38…`、`train_bf16.log 496700df…`；内核代码 `a172e78c…`（v9）。
- 命令复算：在 `config.json` 的 `smoke_env` 下运行 `code/prod100m/train.py`（T4：`BS=2 ACC=4 DTYPE=fp16 SMOKE=20`）；`smoke.json` 的 `gpu_name/tok_s/train_tok_s/peak_alloc_gb/peak_reserved_gb` 为直接字段。
- 边界：20 步 smoke 只验证“能跑/显存/吞吐/存盘”，不是收敛或稳定性证明；正式训练未开始。
