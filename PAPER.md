# 忆阶 MemLadder：把序列混合压到一次，深度留给 FFN

> 技术报告 v0.2 · 2026-12-14 · 忆阶项目组
> 状态：公开技术报告 v0.2（未经同行评审）；代码与证据见仓库 `code/`、`evidence/`

> **修订说明（2026-12-14 晚，P107 审计后）**
> 1. **iso-FLOP 证据**：4/4 PASS 的数字已补录进 `evidence/results.jsonl`（共 43 条 = 35 主 bench + 6 条 E0 + 2 条 recency 控制臂），原始 `eval.json`/日志/哈希见 `evidence/isoFLOP_E0/`。T=1024 名义 r=1.50 成立；T=2048 名义 r=2.01 沿用固定参数表，但按 `eval.json` 实际参数量（S1C 12.56M / F1C 12.82M）复算 r≈1.97/1.89，总 FLOPs 多约 2.1%/2.2%；结论方向不变。
> 2. **SSFA**：真实文本上未成立（合成/免费标签与真实文本结论相反，真实文本差 0.29 bpc）；历史 23 条主 bench SSFA 臂与 E0 的 4 条 S1C/F1C 臂中，recency 距离项 `relu(key−query)` 对因果可见键恒为 0（`slope` 为死参数）。本文旧结果应读作 **SSFA-without-recency**；修复为 `relu(query−key)` 后 **4 条控制臂**（2 Kaggle + 2 本机）Δ 全为正：+0.00625、+0.01971、+0.00366、+0.02514，**全部略差或接近打平、单 seed、效应 ≲0.026，无一条变好，未显示收益**（§4.7）。不主张 SSFA/recency 有效，也不能据此断言有害。
> 3. **归属**：MFA 是训练技巧（12M 两 seed −0.026；100M 上无收益；与深度监督/蒸馏近亲），不主张原创机制；3:1 层型混合借鉴 Qwen3-Next/Qwen4/GLM-5.3；GDN、HoloScan、SSFA、Ledger 等底层机制均为前人工作，Ledger 仅作对照。
> 4. **归因边界**：2.689 vs 2.822 是整套 S1C 配置与逐层 GDN 混合栈的同配方对比，不是“只改共享方式”的单变量消融；最接近 prior work 为 uTTT / LPT / Reuse Transformers / LISA / Perceiver / DenseFormer，详见 `RELATED_WORK.md`，不得宣称首创。

---

## Abstract

Standard language models place a sequence mixer (attention or state-space recurrence) in
every layer, so the same "fetch information from other positions" computation is paid once per
layer. We propose **MemLadder**: compute the sequence-mixing state **once at depth 0**
(a diagonal gated recurrence plus a fixed-code associative memory), then let every layer read
that shared memory through two learned scalars, leaving all depth to the FFN. At 12M parameters
and matched corpus/recipe/token budget, MemLadder (12.31M params, **74.3 MFLOP/token**) is
**more accurate and cheaper** than a per-layer Gated-DeltaNet-style hybrid (12.59M,
≈84.9 MFLOP/token): val CE **2.689 vs 2.822**. Against a parameter-matched Transformer
(111.7 MFLOP/token), MemLadder reaches **3.0120** in the iso-FLOP regime where the Transformer
reaches 3.2588 (T=1024, **−0.25 nats**), and 3.0976 vs 3.7777 at T=2048 (**−0.68 nats**).
At equal token budget the Transformer is still 0.19 nats better; position-bucketed evaluation
localizes that gap as **increasing with position** (+0.04 / +0.17 / +0.28 for the 0–63 / 64–191 / 192–1023 buckets), i.e. mid/long-range retrieval. A 3:1
state:attention ratio is the optimum inside a per-layer hybrid stack, which we use for the
deployable 150M recipe. We report both regimes honestly: MemLadder's claim is a **cost-frontier
claim**, not a free-quality claim.

## 1. 引言

每 token 的算力可以拆成两类：

- **通道混合**（FFN）：逐 token 的非线性变换，必须逐层不同；
- **序列混合**（注意力 / SSM / 记忆）：把其他位置的信息搬到当前位置。

主流设计把两者都做成"逐层"的。但序列混合提供的是一份**位置间的信息路由**，它并不需要每层重新计算一遍：
在深度 0 算一份"记忆读出"，让每层用可学标量去取，理论上即可保留深度带来的组合能力，同时把序列混合成本从
`L ×` 降到 `1 ×`。

这带来一个可验证的问题：**省掉逐层序列混合，质量真的不掉吗？** 我们用 12M 规模的受控实验回答，并给出一个
必须在"等算力"口径下读的结论——因为我们的结构每 token 更便宜（r = 1.50），只在等 token 口径下比较等于让对手
白拿 50% 算力。

## 2. 方法

### 2.1 跨层共享记忆

```
x0 = LN(emb + pos)
A = StateMix(x0)          # 对角门控线性递归：s_t = a_t ⊙ s_{t-1} + (1-a_t) ⊙ W x_t
R = HoloScan(x0, prev_id) # 固定随机 ±1 码联想记忆：S ← dec·S + η·code[prev]⊗v，读 = code[prev]·S
for l in 0..L-1:
    x = x + α_l · A + β_l · R          # 逐层可学标量；无逐层序列混合
    if l == L//2: x = x + γ · SSFA(x)  # 中层一次稀疏精确读
    x = x + FFN_l(x)                   # 深度全在 FFN
```

三个组件分工：StateMix 管长期累积，HoloScan 管单跳精确复制，SSFA（显著性 top-k + recency bias，
只在深度 6 读一次）原意管尖峰检索。⚠️ 审计口径：SSFA 在真实文本上尚未成立，且历史实现的 recency
距离项恒为 0（见卷首修订说明）；下面 12M 主结果均为旧实现（SSFA-without-recency）。修复后的控制臂见 §4.7。

### 2.2 记忆脚手架退火（MFA）

训练早期记忆注入增益=1（模型借记忆走捷径），从 50% 进度起余弦退火到 0；推理/服务可完全去掉记忆注入。
12M 两 seed 实测 **−0.026 nats** 水平增益（100M 上未见收益），说明记忆可能是训练期脚手架、FFN 是主体；
这是训练技巧，与深度监督/蒸馏类方法近亲，**不主张原创机制**。

### 2.3 双口径裁决协议

所有对比取**双方各自最优配方**（best-vs-best），并同时报告等 token 与等 FLOPs 两个口径。
理由：LR 从 1.5e-4 到 2.4e-3，单臂可移动 **0.5–0.6 nats**，远超架构间差异；单点对比会给出相反结论
（我们在同一份数据上见过：未调平时状态臂"微赢 0.008"，调平后输 0.19）。

## 3. 实验设置

| 项 | 设置 |
|---|---|
| 规模 | D=256，12 层，FFN 1024，词表 8,195，seq 1024，bs 8，seed 1（关键点 seed 2） |
| 训练 | 2400 步（19.7M token），AdamW，clip 1.0，fp32，**Kaggle 免费 CPU**（单臂 ~5h） |
| 调度 | WSD（warm 100 → 恒定 → 末 10% 余弦到 3e-5），cos 作对照 |
| 评测 | val CE、分位置 CE、距离分桶（≤64 / 65–256 / >256）next-token exact-match |
| 成本 | 每 token MFLOP 解析计算 + 实测 tok/s 交叉核对 |

## 4. 结果

### 4.1 跨层共享 vs 逐层混合（同参数、同配方、同 token；整套配置对比，非单变量共享消融）

| 结构 | 参数 | MFLOP/tok | val CE |
|---|---|---|---|
| 逐层 GDN 混合栈 9G+3A | 12.59M | ≈84.9 | 2.822 |
| 逐层 GDN 混合栈 12G | 12.59M | ≈83.3 | 2.940 |
| **忆阶（跨层共享）** | 12.31M | **74.3** | **2.689** |

即：**S1C 配置同时更准（−0.13）且更便宜（−12%）**。这是本项目最核心的 12M 架构对照；注意 S1C 整套含
StateMix + HoloScan + 中层一次 SSFA，逐层 GDN 对照含 9 GDN + 3 全注意力，且 GDN 栈未扫 2.4e-3（单 seed），
因此不能把 0.13 全归因于“共享方式”。

### 4.2 等 token：Transformer 仍领先 0.19

| 臂 | 最优配方 | val CE |
|---|---|---|
| T0s（12×全注意力，12.33M，111.7 MFLOP/tok） | WSD 1.2e-3 | **2.4889** |
| 忆阶（12.31M，74.3 MFLOP/tok；旧 SSFA-without-recency） | WSD 2.4e-3 | 2.6891 |
| 差 | | **+0.19** |

另有 LR 网格佐证"调参状态支配结论"：忆阶 3e-4→6e-4→1.2e-3→2.4e-3 单调改善
（2.906→2.756→2.689→**2.672**），而 Transformer 在 2.4e-3 发散（3.2457）。

### 4.3 等算力：忆阶赢 0.25–0.68

| 场景 | 忆阶（74.3 MFLOP/tok） | Transformer（111.7） | 差 |
|---|---|---|---|
| T=1024 | @2705 步：**3.0120** | @1800 步：3.2588 | **−0.25** |
| T=2048 | @2409 步：**3.0976** | @1200 步：3.7777 | **−0.68** |

> **成本口径**：表中 74.3/111.7（T=1024）与 74.5/149.5（T=2048）来自解析公式 + 名义参数（S1C 12.30M / F1C 12.56M / T0s 12.33M），对应名义 r=1.50（T=1024）、2.01（T=2048）。但 T=2048 的 `eval.json` 实测参数量为 S1C **12.56M** / F1C **12.82M**（多出随 T 增长的位置参数 0.262M），按实际参数复算 r≈**1.97 / 1.89**，总 FLOPs 比基准多约 +2.1% / +2.2%（F1C@2317 步数按 77.4 而非 77.6 计）。−0.68 nats 的差距远大于 ~2% 成本偏差，**4/4 PASS 方向不变**；严格等 FLOPs 的复算/重跑留待后续。F1C 全精度差 −0.6801569（4 位为 −0.6802），S1C −0.6801121（−0.6801）。

> **74.3 / 111.7 的分解（解析口径，纸面近似；训练 FLOPs≈前向×3）**：T=1024、D=256、L=12 时，S1C = 6P(12.30M)=73.80 + SSFA `3·(2·T·dk+4·k·D)`=0.393 + holo 0.068 = **74.26≈74.3**；T0s = 6P(12.33M)=73.98 + 全注意力 `3·4·T·D·L`=37.75 = **111.73≈111.7**。S1C 没有逐层全注意力，不能把全注意力项套在 S1C 上；`6P` 是统一纸面近似（embedding 查找按 0 计、参数仍计入 P）。复算脚本：`evidence/isoFLOP_E0/flops_analysis.py`；口径讨论见 `evidence/isoFLOP_E0/README.md` §3。

### 4.4 缺口定位：随位置递增（桶 = 0–63 / 64–191 / 192–1023）

| | 0–63 位 | 64–191 位 | 192–1023 位 | copy ≤64 | 65–256 | >256 |
|---|---|---|---|---|---|---|
| Transformer | 3.033 | 2.629 | **2.448** | 0.315 | 0.373 | 0.318 |
| 忆阶 | 3.075 | 2.800 | **2.724** | 0.299 | 0.327 | 0.277 |
| 差 | +0.042 | +0.171 | **+0.276** | −0.016 | −0.046 | −0.041 |

不是局部建模差异，是**中远距精确检索**缺失——这决定了下一步要买的是"检索通道"而不是"更多参数"。

### 4.5 注意力比例剂量扫描（生产配方依据）

同一 GDN 栈（12.59M，WSD 1.2e-3）：12G **2.940** / 9G+3A **2.822** / 6G+6A 2.879 / 12A **2.489**。
最优在 3:1，但整条曲线仍落后纯注意力 0.33 → **混合架构的代价是结构性的**，与 r=1.50 的成本优势同源。

### 4.6 前人工作对照：last-occurrence 精确访问

前人提出过"每个 query 读取局部窗 + 每种 token 最近一次出现位置"的稀疏 KV 访问（Ledger 类工作）。
我们把它作为**对照实验**而非本架构的一部分：在忆阶上加 2 层该访问通道（W=512），
读量/query 512→410.5（W=128 版 225.2，−56%），val 2.8193，同位置全注意力对照 2.8215（差 0.002，噪声内）。
结论只说明"多一条精确访问通道能补远距"，**不构成我们的创新点**；后续会把它替换成我们自己的检索通道方案。

### 4.7 SSFA recency 修复控制臂：未显示收益

历史 23 条主 bench SSFA 臂 + E0 的 4 条 S1C/F1C 臂的 recency 距离项对因果可见键恒 0（`relu(key−query)` 恒 0、`slope` 为死参数）。修复为 `relu(query−key)` 后跑了同 seed/初始化/数据/配方的配对控制臂（唯一活跃差异 = recency 项；单 seed）：

| 控制臂 | 运行 | 旧（recency-off） | 新（recency-fixed） | Δ（新−旧） | copy.gt256 旧→新 |
|---|---|---|---|---|---|
| S1C，WSD 2.4e-3，seed 1，2400 步 | Kaggle | 2.672020 | **2.678271** | **+0.00625** | 0.2844 → 0.2762（−0.0082） |
| S0，cos 3e-4，seed 2，2400 步 | Kaggle | 3.179816 | **3.199526** | **+0.01971** | 0.2534 → 0.2467（−0.0067） |
| S1C，WSD 1.2e-3，seed 1，2400 步 | 本机 | 2.689092（Kaggle；同机旧 2.688884） | **2.692752** | **+0.00366**（同机 +0.00387） | 0.2756 → 0.2767（+0.0011） |
| S1C，cos 3e-4，seed 2，2400 步 | 本机 | 3.062807（Kaggle） | **3.087943** | **+0.02514**（含跨机项 ~2e-4） | 0.2553 → 0.2467（−0.0086） |

**4 条臂 Δ 全为正（+0.0037 … +0.0251），无一条变好**；效应量 ≲0.026，与单 seed 噪声同一量级（S0 与 S1C-s2 略超 0.02，但单 seed、S1C-s2 含跨机项）。**修复未带来可分辨的收益**，主结果仍以旧实现（recency-off）为准；不能据此宣称 recency 有害，也不能宣称 SSFA/recency 有效。原始 eval/日志：`evidence/recency_control/`。

## 5. 生产配方（部署形态，150M）

| 项 | 配置 |
|---|---|
| 结构 | 16 层 `G,G,G,A`×4 = 12 GDN（dk=dv=128，chunk 64，逐 token 门控）+ 4 SWA（win128 块局部 + attention sink），D=768，FFN 2048，**149.72M**，绑权 |
| 数据 | 代码域 1.42B token（UltraData-Code L2/L3；char 级 9,403 词表，unk 3.27e-5） |
| 训练 | WSD：LR 4e-4 → 3e-5，AdamW，clip 1.0，bf16，1 epoch ≈ 173,507 步 |
| 评测 | 全部在 CPU 上 fp32 复算（与训练解耦），保留 eval 集与脚本 hash |

> **GPU smoke 实测（2026-12-15，Tesla T4）**：BS=2×ACC=4、20 步；无 OOM，峰值分配 **6.38GB**。**fp16**：稳态 **1937 tok/s**（端到端 1823），但 4/20 步因非有限 loss/gnorm 跳过更新（step 1/10/13/16，v8 复现），`best_val=9.17723`。**bf16**：20/20 步干净无跳过，稳态 **1476 tok/s**（端到端 1407），`best_val=9.17923`。**T4 上 1 epoch≈204h（fp16）/267h（bf16），确实太慢，只作 smoke**；`run_scnet` 的 `34000 tok/s` 是示例值非实测。正式 1.42B 训练需 A100/H100 bf16 + 优化内核（GDN/SWA Python 循环、BS=2 太小、无 compile/fused kernel）；尚未开始。证据 `evidence/prod100m_gpu_smoke/`。

## 6. 局限

1. iso-FLOP 优势仅覆盖 9.8–19.7M token 窗口（单 seed、解析 FLOPs），斜率是两点连线而非渐近指数；T=2048 按实际参数 r≈1.97/1.89，非严格等 FLOPs；
2. 100M 目前为负结果（3:1 混合 2.1410 vs Transformer 1.9104），但参数（96.4M vs 119.6M）、token（93.3M vs 65.5M）、注意力配比（0% vs 100%）三混杂，**不可归因**，需统一配方重跑；
3. "跨层共享"仅 12M 证据；同配方对照非单变量共享消融；最接近 prior work 是 uTTT / LPT / Reuse Transformers / LISA / Perceiver / DenseFormer，我们只是固定大小 depth-0 读出 + 两标量读的受限配置，不能宣称首创，也未与其做对照（见 `RELATED_WORK.md`）；
4. 语料为代码域 char 级，外推到自然语言需重测；
5. SSFA 真实文本未成立；历史 recency 距离项恒 0（已修）。4 条控制臂（2 Kaggle + 2 本机）相对旧基线 Δ +0.0037…+0.0251，全部略差/打平，未显示修复收益；修复前 27 条 SSFA 记录（23 主 bench + 4 E0）只能读作 SSFA-without-recency，修复后的记录也不得当作 SSFA/recency 有效的证据；
6. 150M 的 GPU 20 步 smoke 已在 Tesla T4 上跑完（fp16 1937 tok/s 但 4/20 步跳过；bf16 干净 1476 tok/s）；**T4 1 epoch≈204h/267h，太慢，只作 smoke；正式训练需 A100/H100 + 优化内核**；1.42B 正式训练尚未开始。

## 7. 需要的实验（按信息量排序）

1. 150M 从零（1.42B token）验证跨层共享是否保持优势；
2. 预算梯子 2400/4800/9600 步，测斜率是否持续；
3. 长 T（2048/4096）下"中层一次稀疏读"能否把远距缺口补上；
4. 300M → 1B 从零（≈180–350 卡时）。

## 参考文献（待补全）

- [L] 前人 last-occurrence KV 访问工作（Ledger 类），**仅作对照实验引用**，待补全正式文献信息。
- [M] Mamba / GLA / Gated DeltaNet：对角门控线性递归与线性注意力。
- [H] Holographic Reduced Representations：随机码联想记忆。
- [S] 稀疏/检索注意力：top-k 选择与 recency bias。
