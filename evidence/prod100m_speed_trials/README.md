# prod100m 速度短试（Tesla T4，2026-12-15）

目的：不回滚架构（保持层型混合 GDN+SWA），只在当前 `prod100m` 训练器上试 1–5 项提速手段。所有试验都是 **12 步以内的短跑**，只用于看 tok/s、显存和是否立刻出现非有限值；**不是收敛或质量结论**。

- GPU：Tesla T4 15.64GB，torch 2.11.0+cu130
- 数据：`vmlm-code-ids-prep` 的 `ids/train.u16`（1,421,374,609 token）、`val.u16`，SEQ=1024
- 默认：`DTYPE=fp16` + GradScaler；`SMOKE=12`、`LOG_EVERY=4`、不存 ckpt；默认 WSD 的 warmup 为整 epoch 的 1%，因此短跑前 12 步 LR 只有约 4.6e-7→3.0e-6（等价于 warmup 初段）。标了 `WARM=1` 的 2 条是从第 1 步就用 LR=4e-4。
- 代码：本目录 `train_opt.py` 是加了实验开关的副本；原 `code/prod100m/train.py` 未改。
- 原始件：`round_a/` … `round_f/` 下各有 `bench_summary.json` 与 `logs/*.log`；`summarize.py` 从日志里的累计 tok/s 反推相邻日志点之间的区间 tok/s。

## 结果表（区间 tok/s 为相邻日志点计算；累计是训练脚本 `train_tok_s`）

`CKPT_MODE` 在 a–d 轮的配置里写作环境变量 `CKPT_ACT=1`，等价于同时 checkpoint mixer 与 FFN；e 轮起用 `CKPT_MODE=1`(两者)/`2`(仅 FFN)/`3`(仅 mixer)。`warns` 是 `[warn]` 行数（非有限 loss/gnorm → 跳过 optimizer step）；`eval` 是该短跑末尾固定 val 窗口的 loss。

| round | run | BS/ACC | ckpt/chunk/dim/pat | params M | 区间 tok/s | 累计 tok/s | peak GB | warns / eval |
|---|---|---|---:|---:|---:|---:|---:|---|
| a | 01_baseline | 2/4 | off/64/128/GGGA | 149.718 | 2322 | 2161 | 6.378 | 2 / 9.23101 |
| a | 02_ckpt_bs8_acc1 | 8/1 | 1/64/128/GGGA | 149.718 | 3626 | 3537 | 3.707 | 6 / 9.24249 |
| a | 03_ckpt_bs8_acc1_norm_swa | 8/1 | 1/64/128/GGGA | 149.718 | 4042 | 3909 | 3.662 | 3 / 9.24564 |
| a | 04_ckpt_bs8_acc2_norm_swa | 8/2 | 1/64/128/GGGA | 149.718 | 3200 | 3568 | 4.214 | 6 / nan |
| a | 05_ckpt_bs16_acc1_norm_swa | 16/1 | 1/64/128/GGGA | 149.718 | 4165 | 4092 | 5.376 | 3 / nan |
| c | 31_c128 | 8/1 | 1/128/128/GGGA | 149.718 | 4533 | 4436 | 3.619 | 4 / 9.24049 |
| c | 32_c128_gdnfp32 | 8/1 | 1/128/128/GGGA | 149.718 | 3849 | 3850 | 3.839 | 6 / 9.24967 |
| c | 30_gdnfp32_c64 | 8/1 | 1/64/128/GGGA | 149.718 | 3096 | 2891 | 3.828 | 2 / 9.23946 |
| b | 21_chunk256 | 8/1 | 1/256/128/GGGA | 149.718 | 5353 | 5118 | 2.500 | 12 / 9.26583 |
| d | 40_c256 | 8/1 | 1/256/128/GGGA | 149.718 | 3727 | 3412 | 2.500 | 12 / 9.26583 |
| d | 41_c128_gdndim64 | 8/1 | 1/128/64/GGGA | 121.406 | 6904 | 6660 | 2.602 | 11 / nan |
| c | 34_gdndim64_c128_gdnfp32 | 8/1 | 1/128/64/GGGA | 121.406 | 6086 | 5839 | 2.609 | 11 / nan |
| d | 44_combo_c256_dim64_l12 | 8/1 | 1/256/64/GGGA(12层) | 93.057 | 9160 | 8608 | 1.974 | 12 / nan |
| d | 43_c128_layers12 | 8/1 | 1/128/128/GGGA(12层) | 114.291 | 6415 | 6127 | 2.994 | 2 / 9.21049 |
| e | 55_c128_l12_ckmode2 | 8/1 | 2/128/128/GGGA(12层) | 114.291 | 7232 | 6891 | 9.246 | 2 / 9.21049 |
| e | 50_c128_dim64_ckmode2 | 8/1 | 2/128/64/GGGA | 121.406 | 6017 | 5451 | 7.985 | 11 / nan |
| e | 53_c128_dim64_nockpt_bs2acc4 | 2/4 | 0/128/64/GGGA | 121.406 | 4917 | 4651 | 4.777 | 10 / nan |
| e | 57_c128_dim64_ckmode2_noswafp16 | 8/1 | 2/128/64/GGGA | 121.406 | 7599 | 7250 | 9.031 | 10 / nan |
| f | 60_16l_c128_ffnonly | 8/1 | 2/128/128/GGGA | 149.718 | 4413 | 5000 | 11.958 | 4 / 9.24049 |
| f | 61_12l_hid3328_ffnonly | 8/1 | 2/128/128/GGGA(12层, HID3328) | 149.680 | 6657 | 6362 | 9.709 | 4 / 9.20376 |
| f | 62_12l_hid3328_ckboth | 8/1 | 1/128/128/GGGA(12层, HID3328) | 149.680 | 5644 | 5433 | 3.449 | 4 / 9.20376 |
| f | 63_12l_hid3328_warm1 | 8/1 | 2/128/128/GGGA(12层, HID3328), WARM=1 | 149.680 | 6848 | 6488 | 9.709 | 8 / nan |
| f | 64_12l_hid2048_warm1 | 8/1 | 2/128/128/GGGA(12层), WARM=1 | 114.291 | 7686 | 7177 | 9.246 | 8 / 8.32397 |
| f | 65_12l_hid3328_bs16_ckboth | 16/1 | 1/128/128/GGGA(12层, HID3328) | 149.680 | 4542 | 5076 | 4.977 | 9 / 9.21659 |

未列入上表的其余配置（含 b 轮 `20/22/23/24`、d 轮 `42/45/46/47`、e 轮 `51/52/54/56/58`、f 轮 `59`）都在各自的 `bench_summary.json` 与日志里；`train_opt.py` 的开关说明见下表。

## 五个方向分别看到了什么

1. **剖析（profile）**：`torch.profiler(record_shapes=True)` 的 6 步 trace 长到 2.77GB，进程在约 21.9 分钟后被 kill（rc -9），没有拿到可用的 key-average 表，tok/s 只有 1146 不能当基线。随后改用**同内核、同节点上的配置消融**来间接判断占比。因此本文没有逐算子耗时占比，只有消融结论。
2. **activation checkpoint + 放大 microbatch**：基线 BS2×ACC4 区间 2322；改成每个 mixer+FFN 子块 checkpoint、BS8×ACC1 区间 3626（约 +56%），峰值 6.378→3.707GB；BS16×ACC1 到 4165；BS8×ACC2 反而 3200。`CKPT_MODE=2`（只 checkpoint FFN）比两者都 checkpoint 更快但吃显存：12 层 114.291M 是 7232 tok/s / 9.246GB，12 层 149.680M 是 6657 tok/s / 9.709GB。
3. **少走 fp32 路径/融合**：`FUSED_NORM=1`（`F.rms_norm`）+ `SWA_FP16=1`（QK/AV 在 fp16、softmax 与 sink 归约 fp32）让 a 轮 02→03 从 3626 到 4042（约 +11%），eval 仍有限。`GDN_FP32=1`（递推部分关 autocast 全 fp32）在 c 轮 31→32 从 4533 掉到 3849（约 -15%），并且没有消掉 `[warn]`，不采用。
4. **GDN chunk/编译**：`CHUNK=128` 相比默认 64 在 c 轮 31（4533）比 a 轮 03（4042）更快（跨轮，仅作方向参考）；`CHUNK=256` 在 b 轮 21 到 5353、d 轮 42 到 7096，但所有测到的 256 配置都 12/12 步 warn。`COMPILE=1`（整模型 torch.compile）在 T4 上首步 20.4 分钟仍未完成，被 kill（rc -9），日志只有 Inductor 的 `Not enough SMs to use max_autotune_gemm mode`，没有 step 日志。本短试不采用 compile。
5. **GDN 内部维度/层数**：`GDN_DIM=64` 很快（41：6904；44：9160；56：10630），但**所有** GDN_DIM=64 配置无论是否 checkpoint、是否 SWA_FP16、是否 GDN_FP32、甚至不 checkpoint 的 BS2×ACC4，都 10–12 步 `[warn]`、eval 多为 nan，当前不可用。`LAYERS=12`（PAT 仍 `G G G A` 重复 3 次 = 9 GDN + 3 SWA）保持 dim=128、chunk=128 时：114.291M 的 43 是 6415 tok/s、2 条 warn、eval 9.21049；`HID=3328` 补回参数到 **149.680M** 的 61 是 6657 tok/s、4 条 warn、eval 9.20376；用 `WARM=1` 真 LR 从第 1 步跑，114.291M 的 64 在 12 步后 val=8.32397（从随机初始化约 9.26 降下来），说明这条配置短程确实在学；同条件 149.680M 的 63 val=nan，说明大 HID 在真 LR 下的数值风险仍在。

## 怎么读这些数（重要限制）

- **跨轮/跨节点噪声很大**：同一配置 `c128, BS8, 16 层` 在 b 轮 20 是 3381，在 c 轮 31 是 4533；`c256, BS8, 16 层` 在 b 轮 21 是 5353，在 d 轮 40 是 3727。每个 kernel 的第一个配置通常偏慢（GPU 未热身），且不同 T4 节点/共享负载有差异。表里的区间 tok/s 只适合看**同一轮内**的相对变化；绝对值误差可能到几十个百分点。
- 短跑第 1 步大多带 `gnorm=nan` 或 `loss=nan`，这是原 `prod100m` 的 fp16/混合精度数值问题，不是本试验新引入；`[warn]` 多意味着跳过 optimizer step，等于白算，所以高 tok/s 若伴 10+ warns 不可直接当作有效训练吞吐。GDN_DIM=64 与 CHUNK=256 的 warn 问题在后续正式训练前必须先修。
- 12 步的 eval loss 都在随机初始化附近，**不能**用来比较架构质量；64 的 8.324 只说明优化器在 12 步里确实降低了验证 CE（同一固定 val 窗口），不是收敛证据。
- 这些试验没有修改 `code/prod100m/train.py`，也没有开始正式 1.42B token 训练。

## 可复用命令（Kaggle 离线/T4，单文件封装见 `_opt/prod100m/speed/build_bench_*.py`）

在 Kaggle T4 上用本目录 `train_opt.py`，设置 `DATA_DIR` 指向 `train.u16` 后例如：

```bash
DEVICE=cuda DTYPE=fp16 SMOKE=12 LOG_EVERY=4 BS=8 ACC=1 SEQ=1024 \
CKPT_MODE=2 FUSED_NORM=1 SWA_FP16=1 CHUNK=128 LAYERS=12 PAT="G G G A" HID=3328 \
TRAIN_BIN=/kaggle/input/.../ids/train.u16 VAL_BIN=/kaggle/input/.../ids/val.u16 \
CKPT= OUT=/kaggle/working/eval.json python train_opt.py
```

`train_opt.py` 新增环境变量（默认 0=原行为）：`CKPT_ACT/CKPT_MODE`、`FUSED_NORM`、`SWA_FP16`、`GDN_FP32`、`PROFILE/PROFILE_DIR`；`CHUNK` 现在真正传到 `GDNMix`（原 `train.py` 虽打印 chunk，但构造时用了默认 64；本副本修了这个传参）。
