# 忆阶 MemLadder

> **一份记忆，层层读取。** 序列混合只算一次，深度全部留给 FFN。
> 独立项目 · 2026-12-14 · 所有数字带实验、可复现

---

## 1. 一句话

主流大模型每层都放一个序列混合器（注意力/SSM），同一份"把别处信息搬过来"的活被重复算了 12–16 遍。
**忆阶把序列混合压到深度 0 算一次，之后每层只用两个可学标量读取同一份记忆读出，深度全部留给 FFN。**
结果：每 token 算力（名义口径）降到同等 Transformer 的 **1/1.5**，而 12M 上仍优于"逐层 GDN 混合栈"（同参数、同配方：忆阶 **2.689 / 74.3 MFLOP/tok** vs 逐层 GDN **2.822 / ≈84.9 MFLOP/tok**；是整套配置对比，不是单变量共享消融，见 §3 脚注）。

## 2. 架构（详见 `ARCHITECTURE.md`）

```
x0 ──► [StateMix 长期状态] ─┬─► A ──► 每层: x = x + α_l·A + β_l·R  ──► FFN ──► …（12 层）
     └► [HoloScan 联想记忆] ─┴─► R              深度 6 额外: x = x + γ·SSFA(x)
```

- **跨层共享记忆**（我们的核心设计）：StateMix（对角门控递归）+ HoloScan（±1 码联想记忆）在深度 0 计算一次，逐层标量读取；
- **中层一次稀疏精确读**（SSFA）：显著性 top-k + recency bias，只在深度 6 读一次。⚠️ 审计口径：SSFA 在真实文本上尚未成立；历史 23 条主 bench + E0 的 4 条 S1C/F1C 臂中 recency 距离项恒为 0（bug 已修）。4 条控制臂（Kaggle 2 + 本机 2）已出：S1C-Kaggle 2.67827 vs 旧 2.67202（+0.0063）、S0-Kaggle 3.19953 vs 旧 3.17982（+0.0197）、S1C-lre 本机 2.69275 vs 旧 2.68909（+0.0037）、S1C-s2 本机 3.08794 vs 旧 3.06281（+0.0251）；**全部略差或接近打平、单 seed、效应 ≲0.026，无一条变好，未显示收益**。历史数字应读作“SSFA-without-recency”，不得当作 SSFA/recency 有效的证据。
- **记忆脚手架退火（MFA，训练技巧，非原创机制）**：训练期记忆权重 1→0 余弦退火，服务形态可丢弃记忆（12M 两 seed −0.026 nats 水平增益；100M 上未见收益；与深度监督/蒸馏类方法近亲，不主张首创）。

## 3. 证据（12M，同语料/同 token/同评测）

> **证据入口**：`evidence/results.jsonl` 共 **43 条** = 35 条主 bench + 6 条 iso-FLOP E0 补录（4 条判定臂 + 2 条基准；原始 eval/日志/MANIFEST 见 `evidence/isoFLOP_E0/`）+ 2 条 Kaggle recency 修复控制臂（`s1c_recfix` / `s0_recfix_s2`）。`evidence/recency_control/` 另归档 4 条 recency 控制臂原始 eval/日志/MANIFEST（2 Kaggle 在 `raw/`、2 本机补充臂在 `raw_local/`，本机臂未入 `results.jsonl`）。`evidence/results_summary.md` 是汇总。
> **成本口径（审计后补注）**：T=1024 的 r=1.50 用名义参数 12.30M vs 12.33M，成立。T=2048 的“r=2.01”沿用固定名义参数表（S1C 12.30M / F1C 12.56M）；但 `eval.json` 实测参数量为 S1C **12.56M** / F1C **12.82M** / T0s 12.33M（位置参数随 T 增加 0.262M）。按实际参数复算 r≈**1.97 / 1.89**，总 FLOPs 比基准多约 +2.1% / +2.2%（F1C@2317 步数按 77.4 而非 77.6 计）。**4/4 PASS 方向不变（−0.68 nats 远超 2% 成本差）**，详见 `evidence/isoFLOP_E0/README.md`。
> **74.3 / 111.7 怎么来（解析口径，纸面近似）**：训练 FLOPs≈前向×3。T=1024、D=256、L=12：S1C = 6P(12.30M)=**73.80** + SSFA `3·(2·T·dk+4·k·D)`=**0.393** + holo **0.068** = **74.26≈74.3**；T0s = 6P(12.33M)=**73.98** + 全注意力 `3·4·T·D·L`=**37.75** = **111.73≈111.7**。S1C **没有逐层全注意力**，不能把全注意力项加到 S1C 上。`6P` 为统一纸面近似（embedding 查找按 0 计、但参数计入 P）；复算脚本见 `evidence/isoFLOP_E0/flops_analysis.py` 与 `evidence/isoFLOP_E0/README.md` §3。

| # | 主张 | 数字 |
|---|---|---|
| A1 | **等算力下更优**（我们的核心主张） | 状态架构 @2705 步 **3.0120** vs Transformer @1800 步 3.2588（T=1024，**−0.25 nats**）；T=2048：3.0976 vs 3.7777（**−0.68**）。名义 r=1.50/2.01；T=2048 实际参数口径 r≈1.97，方向不变（见上） |
| A2 | 名义每 token 成本 **1/1.50** | 忆阶 74.3 MFLOP/tok vs Transformer 111.7（解析计算 + tok/s 交叉核对） |
| A3 | **跨层共享 > 逐层混合** | 同参数同配方：忆阶 12.31M/74.3 → **2.689**；逐层 GDN 混合 12.59M/≈84.9 → 2.822。**更准且更便宜** |
| A4 | 注意力比例 3:1 最优（生产配方依据） | 剂量扫描：12G 2.940 / **9G+3A 2.822** / 6G+6A 2.879 / 12A 2.489 |
| A5 | 剩余缺口随**位置递增** | 分位置 CE（桶 = 0–63 / 64–191 / 192–1023）：+0.04 / +0.17 / **+0.28**；copy 差距在 65–256 与 >256 距离各差 0.04–0.05 |
| A6 | 单点对比不可信 | LR 单臂可移动 **0.5–0.6 nats** → 所有结论 best-vs-best + iso-FLOP/iso-token 双口径 |

> **归因与口径边界（P107/P110/P111）**：
> - A3 是整套 S1C 配置（StateMix + HoloScan + 中层一次 SSFA）与逐层 GDN 混合栈（9 GDN + 3 全注意力）的同配方对比，**不是只改“共享方式”的单变量消融**；GDN 栈未扫 2.4e-3，且为单 seed。它支持“这套配置在同配方下的质量/成本位置”，不能把 0.13 全归因于“共享”。
> - **SSFA recency bug**：历史 23 条主 bench SSFA 臂（S0/S1A/S1B/S1C/S1CL）与 E0 的 4 条 S1C/F1C 臂（合计 27 条记录）的 recency 距离项 `relu(key−query)` 对因果可见键恒为 0，`slope` 是死参数；修复为 `relu(query−key)`（`code/bench/mk_cpu_combo.py`，自测 `code/bench/_ssfa_recency_selftest.py`）。**4 条配对控制臂（单 seed、同 seed/初始化/数据/配方，唯一活跃差异=recency）**：① S1C-Kaggle `s1c_recfix` **2.678271** vs 旧 `s1c-wsd-lr24e3` 2.672020（**Δ +0.00625**），`copy.gt256` −0.0082；② S0-Kaggle `s0_recfix_s2` **3.199526** vs 旧 `s0-s2n` 3.179816（**Δ +0.01971**），`copy.gt256` −0.0067、三桶均略降；③ 本机 S1C-lre（seed1 WSD 1.2e-3）**2.692752** vs 旧 `s1c-wsd-lre` 2.689092（**Δ +0.00366**；同机旧参照 2.688884 → +0.00387），`gt256` +0.0011；④ 本机 S1C-s2（seed2 cos 3e-4）**3.087943** vs 旧 `s1c-s2n` 3.062807（**Δ +0.02514**，含跨机项约 2e-4），`gt256` −0.0086、三桶均降。**4 条 Δ 全为正（+0.0037…+0.0251），全部略差或接近打平，无一条变好；修复未带来可分辨收益**（单 seed、效应 ≲0.026，不能断言有害或有效）。**主结果仍以旧实现（recency-off）为准**；旧数保留为“recency-off”基准，不与修复版混称。本机两臂 23:25–04:45 运行、`ckpt=-` 无权重、只读 `chars.u2`（内部 P113）。
> - MFA 是训练技巧（−0.026，两 seed；100M 上无收益），不是原创机制；3:1 层型混合借鉴 Qwen4/GLM-5.3；Ledger 是前人 last-occurrence KV 访问，只作对照。
> - “缺口 84% 在 512–1024 位”是错误旧表述，已下架；实际位置桶为 0–63 / 64–191 / 192–1023（+0.04 / +0.17 / +0.28）。

## 4. 现在有什么 / 缺什么

| 产物 | 状态 |
|---|---|
| 35 主 bench + 6 E0 + 2 recency 控制臂 = 43 条（全部在 Kaggle 免费 CPU 上跑，**0 GPU 配额**） | ✅ `evidence/results.jsonl`（43 条）；E0 原始件 `evidence/isoFLOP_E0/`；另 2 条本机 recency 补充臂在 `evidence/recency_control/raw_local/`（未入 results） |
| 150M 生产配方（16 层 3:1，149.72M，vocab 9403） | ⚠️ **GPU 20 步 smoke 已在 Tesla T4 跑完**：无 OOM、峰值分配 **6.38GB**、稳态 **~1937 tok/s**（端到端 1823）、ckpt/eval 落盘；**但 fp16 下 4/20 步跳过更新（step 1/10/13/16）**；bf16 干净 20/20 步、稳态 1476 tok/s（端到端 1407）。**T4 上 1937 tok/s 下 1 epoch≈204h，太慢，只作 smoke；正式训练需 A100/H100 + 内核优化**；本机 CPU 全尺寸单步通过。正式 1.42B 训练未开始；证据 `evidence/prod100m_gpu_smoke/`。**2026-12-15 速度短试（P117 / `evidence/prod100m_speed_trials/`）**：不回滚 3:1 架构，每子块 checkpoint+BS8、FUSED_NORM、SWA fp16、CHUNK=128 后，16 层 149.72M 约 4.5k tok/s；12 层 9G+3A HID=3328（149.68M）约 6.4–6.8k tok/s；12 层 114.29M 约 7.2–7.7k、真实 LR 12 步 val 9.26→8.32。**但 fp16 非有限梯度/跳过步仍未解决，compile 与 profiler 超时，未开始正式训练**。 |
| 代码域语料 1.42B token（char 9403，unk 3.27e-5） | ✅ 已编码（Kaggle 侧，不落本机） |
| 100M→300M→1B 从零验证 | ⛔ **算力不够**（≈25 / 80 / 180 GPU 小时） |

## 4.5 规模路线图

从 150M 到 24B 的分级目标、每级需要的 token/算力/成本、阶段门与数据路线，见 [ROADMAP.md](ROADMAP.md)。
一句话：**十万以下能打到 8B-MoE 打 24B（≈¥89k：150M→500M→1B-MoE→8B-MoE）；路线图终点 24B-MoE 打 128B 需要十万以上（申请上限 ≈¥100 万等值 ≈ 8×H800×15 个月）。** 本次向奇绩提交的申请档位是 **科研项目 + 十万人民币等值算力以内**（G1–G4）；G5 待 G1–G4 出结果后申请增额。

## 5. 算力档位（十万人民币等值算力以上 / 以下）

| 阶段 | 内容 | 卡时 |
|---|---|---|
| 1 | 150M 从零 × 1.42B token | ~25 GPU 小时 |
| 2 | 300M 从零（需扩语料到 3–5B token） | ~80 |
| 3 | 1B 从零（10–20B token） | ~180–350 |
| 合计 | | **≈285–455 A100 小时 ≈ ¥3–7k** → 落在 **"十万人民币以下"** 档 |

## 6. 复现

```bash
# 在仓库根目录（project/）运行；生成器 ROOT 默认取当前目录，可用 MEMLADDER_ROOT 覆盖
python code/bench/mk_cpu_combo.py S1C env="HK_SCHED=wsd;HK_LR=1.2e-3" steps=2400   # 12M 单臂（CPU ~5h）
python code/bench/_ssfa_recency_selftest.py                                       # recency 修复最小自测（exit 0；旧实现见 git 68cb4f8）
python code/bench/ledger.py                                                        # 前人 Ledger 对照的最小实现（仅对照）
python code/tools/arch_stats.py --selftest                                         # 历史架构臂自动统计工具自检
python code/tools/arch_stats.py --top 20 --include-gpu                            # Markdown 汇总（可 --format tsv/json / --out）
# 生产模型 GPU smoke（Tesla T4）：BS=2 ACC=4 SMOKE=20；fp16 稳态 1937 tok/s（4/20 步跳过）；bf16 干净 1476 tok/s；T4 仅 smoke，正式训练需 A100/H100（见 evidence/prod100m_gpu_smoke/）
python code/prod100m/train.py
```

## 7. 目录

```
project/
├── README.md              项目主页（本文件）
├── ARCHITECTURE.md        忆阶架构规格：组件、为什么跨层共享、成本账、与前人工作的边界
├── PAPER.md               技术报告（英文摘要 + 中文正文）
├── evidence/              43 条记录 + 本机 2 条补充臂；isoFLOP_E0/ 与 recency_control/ 原始件与哈希
├── RELATED_WORK.md        最接近的 prior work（uTTT / LPT / Reuse / LISA / Perceiver / DenseFormer / CLA / YOCO…）与差异边界
└── code/
    ├── bench/             12M 裁决内核 + ledger.py（前人工作对照实现）
    ├── prod100m/          150M 生产训练 + CPU 评测
    ├── tools/             历史架构臂自动统计（arch_stats.py）
    └── corpus/            代码语料词表/编码
```

## 8. 诚实边界

1. iso-FLOP 优势只在 **9.8–19.7M token 窗口**实测（单 seed、解析 FLOPs）；T=2048 按实际参数量 r≈1.97/1.89；斜率是否持续需 4 点预算梯子（需算力）；
2. 100M 上目前是负结果（3:1 混合 2.1410 vs 1.9104），但参数/token/注意力配比三混杂，**不可归因**，需统一配方重跑；
3. "跨层共享"目前只有 12M 证据、且同配方对照不是单变量消融；规模化未验证。最接近的 prior work 是 uTTT / LPT / Reuse Transformers / LISA / Perceiver / DenseFormer，**不能宣称首创**（见 `RELATED_WORK.md`）；`corpus/` 下三个数据准备脚本仍保留本机绝对路径，迁移时需改路径（不影响 bench 复现）；
4. SSFA 真实文本未成立；历史 recency 项从未生效（已修）。**4 条控制臂**（Kaggle：`s1c_recfix` +0.0063、`s0_recfix_s2` +0.0197；本机：`s1c_recfix_lre` +0.0037、`s1c_recfix_s2` +0.0251）相对旧基线全部略差或接近打平，**未显示修复收益**；修复前的 27 条 SSFA 记录（23 主 bench + 4 E0）只能读作 SSFA-without-recency，修复后的记录也不得当作 SSFA/recency 有效的证据；
5. 逐 token 门控的对照实现（GDN-v2）在高 LR 下发散（NaN）：P114/P114b 在小模型上把第一现场定位到 `GatedLinearAttn2` 的 `wdec` 未来位 `exp` 溢出 → `inf×keep(0)=NaN`；数值保护（指数先 `clamp(max=0)` 再乘 `keep`）因果区逐位不变，8 seed 命中率 4/8→0/8（p≈0.077），生成器已应用；**原尺寸 g9a3_g2 尚未用新 tag 重跑，旧结果仍 NaN/作废**；
6. 150M 的 GPU 20 步 smoke 已在 Tesla T4 上跑完（无 OOM、峰值 6.38GB；fp16 稳态 1937 tok/s 但 4/20 步跳过；bf16 干净 1476 tok/s）；**T4 1 epoch≈204h（bf16≈267h），确实训不完，只作 smoke**；正式训练需 A100/H100 bf16 + 优化内核（GDN/SWA 的 Python 循环、BS=2 太小）；1.42B 正式训练尚未开始。
7. 2026-12-15 的 prod100m 速度短试只有 12 步、低 LR（warmup 初段）或 WARM=1 的 12 步；tok/s 只能看同轮相对量级（跨节点差异可达数十个百分点），**不是质量/收敛结论**。GDN_DIM=64 与 CHUNK=256 出现大量非有限梯度/跳过步，当前不可用；最好的干净候选仍有 2–8/12 步 warn，数值稳定性未解决；compile 与 torch.profiler 在 T4 上超时。详见 `evidence/prod100m_speed_trials/README.md`。

## 9. 许可

本仓库代码与文档以 **MPL-2.0**（Mozilla Public License 2.0）发布，全文见 [LICENSE](LICENSE)，集中通知与说明见 [LICENSE-NOTICE](LICENSE-NOTICE)。
