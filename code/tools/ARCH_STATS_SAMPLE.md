# 架构臂证据摘要

- 生成时间：2026-12-15T18:45:54+08:00
- 记录：45/46 条含有效 best_val；显示 9/9 个臂（含 GPU smoke）
- 来源：D:\czsai\vmlm\project\evidence\results.jsonl；D:\czsai\vmlm\project\evidence\prod100m_gpu_smoke
- 口径：best_val 越小越好；同臂取最低有效值并保留最佳 steps/seed/ref；params_m/tok_s 是原记录范围，hours 仅累加有限数值；缺值不补。flags 显示 true 的布尔字段计数。GPU 只作 smoke，不能与 12M 混排；E0 是评测批次而非架构名。说明扫描文档的原文定义，未找到显示未收录。
- 注意：runs 是全组记录数，best_val 只选有限最佳；不同臂不保证训练步数/预算相同，hours 为已记录 CPU 运行时长之和。

| arm | n | best_val | steps/seed → ref | params_M | tok/s | hours | true 标志计数 | 说明（文档原文） | 说明来源 |
|---|---|---|---|---|---|---|---|---|---|
| T0s | 10 | 2.48893 | 2400/1 → `shouzugzs/vmlm-cpu-combo-t0s-wsd-lre` | 12.33 | 586–1071 | 56.39 | — | 12 层全注意力 Transformer | docs/P89_反转归因与架构v2设计.md |
| S1C | 15 | 2.67202 | 2400/1 → `shouzugzs/vmlm-cpu-combo-s1c-wsd-lr24e3` | 12.3–12.56 | 810–1075 | 93.51 | recency_degenerate×14 | S0+全息 | docs/P89_反转归因与架构v2设计.md |
| S1CL | 3 | 2.81934 | 2400/1 → `shouzugzs/vmlm-cpu-combo-s1cl-w512` | 12.83 | 752–775 | 21.49 | recency_degenerate×3 | S1C + 2 层 Ledger | docs/P106_架构优化波_层型混合比例与GDN2.md |
| S1DG | 4（best_val 无效×1） | 2.82176 | 2400/1 → `shouzugzs/vmlm-cpu-combo-s1dg-g9a3` | 12.59–12.6 | 860–1061 | 23.55 | — | Qwen3.5/Qwen4 GDN 3:1 | docs/P100_P98弹药落地与新增臂.md |
| F1C | 2 | 3.01044 | 2600/1 → `shouzugzs/vmlm-cpu-combo-f1c-e2600` | 12.56–12.82 | 811–884 | 13.20 | recency_degenerate×2 | 局部窗+SSFA+全息 | docs/P89_反转归因与架构v2设计.md |
| S1A | 3 | 3.04093 | 2400/2 → `shouzugzs/vmlm-cpu-combo-s1a-s2n` | 12.3 | 835–944 | 15.31 | recency_degenerate×3 | MFA：训练期用、后期断奶 | docs/P94_MFA记忆脚手架退火与新颖性重定位.md |
| S1B | 3 | 3.0876 | 2400/2 → `shouzugzs/vmlm-cpu-combo-s1b-s2n` | 12.3 | 804–946 | 16.45 | recency_degenerate×3 | 后验移除：直接测"训练完拔掉记忆"的净效果 | docs/P94_MFA记忆脚手架退火与新颖性重定位.md |
| S0 | 3 | 3.17982 | 2400/2 → `shouzugzs/vmlm-cpu-combo-s0-s2n` | 12.28 | 794–984 | 14.87 | recency_degenerate×2 | StateMix+SSFA（无全息） | docs/P89_反转归因与架构v2设计.md |
| prod100m | 3 | 9.17723 | step 20；smoke smoke,bf16,v8 | 149.718 | 1407–1935 | 0.09 | scaler×2 | 同族的 **3:1 层型混合**： | project/ARCHITECTURE.md |
