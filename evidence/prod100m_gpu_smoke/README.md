# 150M（149.72M）生产模型 GPU smoke — 修复记录与状态

> 更新：2026-12-14 21:25 +08。**状态：修复已提交 Kaggle，GPU 内核仍在排队（queued）；尚无实测 tok/s / 峰值显存 / 完整 20 步结果，不能视为“GPU 已跑通”。**
> 详细上下文见 `docs/P112_状态快照_20261214晚.md`（内部）；原始日志与 `smoke.json` 待 GPU 内核完成后补入本目录。

## 1. 结论

- 149.72M 生产配方（16 层 3:1，12 GDN + 4 SWA，vocab 9403，seq 1024）在 **Kaggle 14.56GiB GPU** 上：
  - v5（bf16, BS=8, ACC=1）第 1 步通过、第 2 步 **OOM**；
  - 改为 **BS=2×ACC=4（仍 8192 tok/step）+ fp16 + GradScaler** 后，v6/v7 在 `_sink_attn` 的 `-1e9` 掩码触发 **Half 溢出**；
  - v8 修复（attention logits/softmax 改 fp32，并显式关闭内层 autocast）已 push；v9 增加 GPU 型号/显存日志并请求 `machineShape=NvidiaTeslaP100`，已 push；
  - **截至快照时 v8/v9 均 queued，无 GPU 实测数字**。
- 本机已验证（不等同 GPU）：CPU 全尺寸 149.72M 单步 forward/backward+eval 通过（loss=9.3153，val_loss=9.29587，bpc=13.4111，梯度有限）；小尺寸 CPU 2 步含 checkpoint 通过；`_sink_attn` 在 CPU fp16 autocast 下有限。
- **未验证**：CUDA fp16 autocast + GradScaler 的 20 步、峰值显存、真实 tok/s、bf16 GPU 路径。正式 1.42B token 训练尚未开始。

## 2. 代码与配置

| 项 | 值 |
|---|---|
| 训练本体 | `code/prod100m/train.py`（sha256 `28e3fba196d9b081e4d611f3d63eabfd1d597bcb56e0493ea40a51753e6dda5c`） |
| v8 Kaggle 内核代码（`_opt/prod100m/k2_smoke/train.py`，含 `/kaggle/input` 发现头） | sha256 `607c91a18a8bf837df24bddfc74bc791e3eedc5265eaf6b54df94a35dc258816`（34,893 B） |
| v9 Kaggle 内核代码（`_opt/prod100m/k2_smoke_c/train.py`，同 v8 + `[gpu]` 日志/输出字段） | sha256 `a172e78cb7798e436d88f27ccdd9b3146bb1fe925124e70841fccccc8cd099fc`（35,509 B）；已快照到本目录 `code_snapshot/train.py` |
| 模型 | 16 层 `G,G,G,A`×4；D=768，FFN 2048，12 头；12 GDN(dk=dv=128, chunk 64) + 4 SWA(win 128 + sink)；vocab 9403；tied emb；可学位置嵌入；**149.72M** |
| 数据 | Kaggle K1 `shouzugzs/vmlm-code-ids-prep` 输出：train.u16 1,421,374,609 token，val.u16 55MB（8 个固定窗口） |
| smoke 环境变量 | `DEVICE=cuda BS=2 ACC=4 DTYPE=fp16 SEQ=1024 LR=4e-4 MIN_LR=3e-5 SCHED=wsd SMOKE=20 LOG_EVERY=5 EVAL_EVERY=20 CKPT_EVERY=20 CKPT=/kaggle/working/ckpt_smoke.pt OUT=/kaggle/working/smoke.json` |
| 随机种子 | 1 |

## 3. 失败链与修复

| 版本 | 配置/代码 | 结果 | 根因 → 修复 |
|---|---|---|---|
| v5 | bf16，BS=8，ACC=1，SEQ=1024 | step 1 `loss=9.2489`，`tok/s 1363`（含预热）；step 2 `torch.OutOfMemoryError`（GPU 0 总量 14.56 GiB，PyTorch 已分配 14.33 GiB） | 激活显存不够 → BS=2×ACC=4（token/step 不变） |
| v6 | +fp16 +GradScaler | `_sink_attn`: `s.masked_fill(..., -1e9)` → `RuntimeError: value cannot be converted to type c10::Half without overflow` | fp16 无法表示 -1e9 → 改 attention 在 fp32 计算 |
| v7 | `_sink_attn` 输入 `.float()` 但未关 autocast | 同处仍 Half 溢出 | einsum 仍被 autocast 降为 fp16 → `with torch.autocast(device_type=q.device.type, enabled=False)` 包住 attention |
| v8 | 完整修复（`shouzugzs/vmlm-prod100m-smoke` v8） | **queued**（21:25） | — |
| v9 | v8 + GPU 日志/输出字段，`machineShape=NvidiaTeslaP100`（`shouzugzs/vmlm-prod100m-smoke-c`） | **queued**（21:16 推，21:25 仍 queued） | — |

- Kaggle 账号 batch GPU 并发上限 2；21:24 查询 v8、v9 均 `queued`；同期 CPU 控制臂约 1 分钟即 RUNNING。Kaggle 论坛 2026-12 有 batch GPU 长时间 queued 的公开反馈，疑似平台侧拥堵/故障，不是代码错误。
- 曾误建重复内核 `shouzugzs/vmlm-prod100m-smoke-b`，已通过 Kaggle 删除接口删除，不占槽位。

## 4. 本机验证（CPU）

- 全尺寸单步（149.72M，`SEQ=1024 BS=1 ACC=1`，fp32）：`loss=9.3153`，`val_loss=9.29587`，`val_bpc=13.4111`，`params=149.718M`；梯度/loss 有限。
- 小尺寸 2 步（`LAYERS=2 D=64 HID=128 HEADS=4 GDN_DIM=16 SEQ=32 BS=2 ACC=2 PAT=GA`）：训练、`ckpt` 保存、eval 通过。
- `_sink_attn`：CPU fp16 autocast 下输入/输出 fp16、输出有限；fp32 内层逻辑单独覆盖。

## 5. GPU 完成后如何补齐（验收）

1. 查 `shouzugzs/vmlm-prod100m-smoke-c`（优先，带 GPU 型号）或 `shouzugzs/vmlm-prod100m-smoke` 状态为 `complete`。
2. 取训练日志与 `/kaggle/working/smoke.json`（不要整包下载 ckpt，约 2×1.8GB）；放入本目录 `train.log`、`smoke.json`。
3. 把实测 `gpu_name / gpu_total_gb / tok_s / train_tok_s / peak_alloc_gb / peak_reserved_gb / steps_done / best_val` 回填到本 README 与 P112；用实测 tok/s 估 1 epoch（1.42B token）墙钟。
4. 若再次 OOM/NaN：保留日志，继续修（如梯度检查点/进一步降 BS/换更大显存卡）；**不要**在无实测时写“已跑通”。

## 6. 文件

```
evidence/prod100m_gpu_smoke/
├── README.md              本文件
├── attempts.md            v5/v7 关键报错摘录
├── config.json            smoke 配置
└── code_snapshot/train.py v9 内核代码快照（= _opt/prod100m/k2_smoke_c/train.py）
```

> 本目录当前是“修复与排队记录”，不是“成功实测”；等 `smoke.json` 入目录后才算闭环。
