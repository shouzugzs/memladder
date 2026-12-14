# 相关最接近工作与差异边界（查新一页纸）

> 2026-12-14 公开网络定向检索（arXiv / 官方博客），访问日期均为 2026-12-14。**不是系统综述，也不是专利检索**；2026 年预印本均未经同行评审。

## 0. 先给结论

1. **“跨层共享 / 算一次多层复用”不新。** Universal Transformer、ALBERT 共享权重/整层参数；Perceiver 共享 latent 工作区；Reuse Transformers、LISA 复用已算出的注意力；CLA、YOCO 共享 KV；2026 年 10 月的 **uTTT** 让所有层共享并读写同一份 fast-weight 记忆，**LPT** 只让第一轮写 KV、后续轮读共享 cache。
2. **我们能辩护的只是一个窄配置 + 12M 同配方剂量/成本证据**：共享对象是深度 0 算出的**固定大小状态读出 `(A, R)`**（StateMix 长程状态读出 + HoloScan 单跳联想读出），只在 depth 0 写一次、之后冻结；每层只用两个可学标量 α_l、β_l 读取；除中层一次 SSFA 外逐层无序列混合，深度全给逐层 FFN。
3. **不能宣称**：首次跨层共享记忆 / 首次 attention 只算一次 / 首次共享 KV / 首次层参数共享；也不能说我们优于 uTTT / LPT / Perceiver / Reuse 类方法——**没有做过对照**。若只点一篇最危险的工作，是 **uTTT**；按“先写一次、后续读”看，**LPT** 更近；按“注意力只算一次、多层复用”看，**Reuse Transformers** 更早。

## 1. 对照表：共享什么、在哪算、是否逐 token 重算

| 方法（年份） | 共享什么 | 序列混合在哪算、是否逐 token 重算 | 与我们的关键差异 | 来源 |
|---|---|---|---|---|
| **uTTT**（2026-10，预印本） | 所有层共享一份 fast-weight 记忆；层私有 backbone、q/k/v | 每层每个 chunk 都读、都写；记忆沿时间 × 深度在线更新（test-time optimization） | **概念最近**：我们只让 depth 0 写一次、之后冻结，深层仅两个标量读。它在 124M/760M、等状态等激活算力下 RULER 比层私有高 2.6/2.1 分；我们未做“只写一次”消融，也未与它对照 | [1] |
| **LPT**（2026-10，预印本） | looped Transformer 仅第一轮写 KV cache；后续轮读共享 cache + 短滑窗 | 每层每轮仍做 attention；只是后续轮不再写新 KV | 同为“先写一次、后续读”；它共享按层 KV，我们共享固定大小读出、省每层混合算力。150M–1B、5 轮时 hybrid PPL 比同规模标准 Transformer 低 1.12–1.82、context memory 少 76–79% | [2] |
| **Reuse Transformers**（2021）/ **LISA**（2024–25） | Reuse：复用之前层算出的 attention scores（部分 heads）；LISA：共享 attention 权重 + 低秩校正 | 分数/权重只算一次或少量层；每层仍有自己的 V/O、加权聚合与 FFN | 直接占住“注意力只算一次、多层复用”；我们共享整份状态读出，除中层一次 SSFA 外无逐层 attention，只 α_l、β_l 标量注入 | [3][4] |
| **Perceiver / Perceiver IO**（2021 / 2022） | 固定长度 latent 数组（共享工作区） | 在 latent 空间迭代 self-attention（原版交替 cross-attention；IO 用 query 解码）；计算随层数增加 | 共享工作区但逐层重算；无逐 token 标量注入；有 latent bottleneck / output query | [5][6] |
| **DenseFormer**（2024） | 当前 + 历史层表示，经逐层可学标量 DWA 加权平均回送 | 每层仍完整 attention + FFN；DWA 不省混合算力 | 最接近“逐层标量读共享表示”；读的是逐层激活的加权和，不是一份 depth 0 固定读出 | [7] |
| **CLA / YOCO**（2024） | CLA：相邻层共享 K/V heads；YOCO：全局 KV 只缓存一次，各层 cross-attend | 每层仍逐 token 算 attention / cross-attention | 共享 O(T) KV cache，不共享固定大小状态读出；深层仍有内容寻址注意力 | [8][9] |
| **UT / ALBERT**（2018–2020） | UT 共享整块权重；ALBERT 共享整层参数 | 每层/每循环重算 | 共享慢参数 ≠ 共享一份冻结读出；不省每层混合 | [10][11] |
| **现代逐层混合 + 线性注意力/SSM**（2025–2026） | 层私有：据 vLLM Day-0 博客，Qwen4-35B-A3B 为 30 层 GDN + 10 层 QSA；GLM-5.3-Flash 为线性 + 稀疏；DeepSeek DSA 稀疏读 KV；GDN/Mamba-2/GLA 逐层递归状态 | 每层逐 token 算自己的 mixer / 状态 / 稀疏读；KV 或索引可复用，但非单份 depth 0 读出 | 方向相反/互补：它们逐层混合 + 少量精确注意；我们单次共享混合 + 中层一次稀疏读。3:1 层型混合借鉴 Qwen3-Next / Qwen4 / GLM-5.3，组件均非自研 | [12][13][14][15][16][17][18] |

> 相邻但不入表：Rae & Razavi（ACL 2020）报告限制低层注意力范围/减少 long-range memory 可保持性能，支持“非每层都要长程记忆”，但未提出共享同一读出；Hyper-Connections 只是多流残差，不共享 mixer/记忆读出。

## 2. 最常被问的 3 个问题

**Q1：这不就是 Universal Transformer / 层共享 / Perceiver 吗？**
有一半对：亲缘真实，但共享对象不同。UT/ALBERT 共享慢参数，每层每 token 仍重算 attention 与 FFN；我们共享已算好的记忆读出，FFN 逐层独立。Perceiver 共享 latent 工作区并在 latent 上迭代；我们是逐 token 残差上的标量调制。更接近的是 Reuse/LISA（复用注意力）与 uTTT/LPT（共享记忆/KV），它们占住了“复用计算/共享记忆”；我们只能说共享的是固定大小状态读出、单写、两标量读、深层全 FFN。

**Q2：共享记忆是不是只是线性重加权 / 容量瓶颈？**
读侧**是的，直说**：`x_l ← x + α_l·A + β_l·R` 是两份固定读出的逐层标量线性混合；没有内容自适应的逐层查询，不用包装成“深层可微记忆寻址”。容量上 StateMix 状态 O(d)、HoloScan O(dc·dv) 均固定大小，中层仅一次 SSFA。等 token 仍落后全注意力约 0.19 nats（best-vs-best 0.183），差距随位置递增（+0.04/+0.17/+0.28），与精确检索容量不足一致；SSFA 真实文本尚未成立、历史 recency 项从未生效。

**Q3：为什么只在 depth 0 算？这个设计验证了吗？**
这是设计赌注：把序列混合当作“把别处信息搬过来”的路由，认为它可由词嵌入 + 位置直接算出；把非线性组合留给深度。12M 同配方下 S1C 整套配置 2.689 优于逐层 GDN 混合 2.822，**但这不是“只改共享方式”的单变量消融**（S1C 含 StateMix+HoloScan+一次 SSFA；GDN 对照含 9 GDN+3 全注意力；GDN 未扫 2.4e-3；单 seed），不能把 0.13 全归因于共享。**“只 depth 0”是必要的还是保守的，我们不知道**：uTTT 的深层写/逐层读、Perceiver 的逐层 latent 迭代、Reuse/LISA 的逐层复用都提示深层逐层混合可能有用。下一步需要同一种 mixer 的 shared vs per-layer、写深度 0/1/3/6/11、冻结读出 vs 每层查询读的消融，并直接对比 uTTT/LPT/Reuse 等算力基线。

## 3. 查新边界与待补

- 本轮为 2026-12-14 的定向公开检索 + 部分一手核对；未做 OpenReview/ACL Anthology/IEEE/专利检索，未做引文追踪；未搜到同构组合 ≠ 不存在。下一步应以 uTTT、LPT、Reuse、LISA、Perceiver 的 references/citing 为入口，并补查 “shared fast weights”“attention reuse”“write-once memory”“cross-layer memory” 等命名变体。
- uTTT / LPT 是 2026-10 预印本（仅 v1，未经同行评审）；LISA 为 TACL 接收版；Qwen4 逐层结构取自 vLLM 技术博客而非 Qwen 官方仓库；GLM-5.3-Flash 官方只确认线性 + 稀疏混合，3:1 具体层比未一手核实。
- 内部旧查新 P92 漏了 Reuse Transformers、LPT 与跨层注意力共享版 LISA（`2408.01890`；P92 里的 LISA 是另一篇 Linear-Indexed Sparse Attention），并把 Rae & Razavi（2020）误记为 Fan et al.（2020）；本文件为准。

## 4. 来源（访问日期：2026-12-14；2026 预印本均未经同行评审）

1. Zefan Cai, Qinzhe Hu, Ziqiao Ma, Hao Tan, Junjie Hu. *Universal Test-Time Training* (uTTT). arXiv:2610.05484v1, 2026. <https://arxiv.org/abs/2610.05484>
2. Giovanni Monea, Keshav Ramji, Yousef El-Kurdi, Luis A. Lastras, Yoav Artzi, Nathan Godey, Ramón Fernandez Astudillo. *The Surprising Effectiveness of Shared Memory in Looped Transformers* (LPT). arXiv:2610.02383v1, 2026. <https://arxiv.org/abs/2610.02383>
3. Srinadh Bhojanapalli et al. *Leveraging Redundancy in Attention with Reuse Transformers*. arXiv:2110.06821, 2021. <https://arxiv.org/abs/2110.06821>
4. Yongyu Mu et al. *Cross-layer Attention Sharing for Pre-trained Large Language Models* (LISA). arXiv:2408.01890v2, TACL. <https://arxiv.org/abs/2408.01890>
5. Andrew Jaegle et al. *Perceiver: General Perception with Iterative Attention*. ICML 2021; arXiv:2103.03206. <https://arxiv.org/abs/2103.03206>
6. Andrew Jaegle et al. *Perceiver IO: A General Architecture for Structured Inputs & Outputs*. ICLR 2022; arXiv:2107.14795. <https://arxiv.org/abs/2107.14795>
7. Matteo Pagliardini et al. *DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging*. arXiv:2402.02622, 2024. <https://arxiv.org/abs/2402.02622>
8. William Brandon et al. *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention* (CLA). NeurIPS 2024; arXiv:2405.12981. <https://arxiv.org/abs/2405.12981>
9. Yutao Sun et al. *You Only Cache Once: Decoder-Decoder Architectures for Language Models* (YOCO). arXiv:2405.05254, 2024. <https://arxiv.org/abs/2405.05254>
10. Mostafa Dehghani et al. *Universal Transformers*. ICLR 2019; arXiv:1807.03819. <https://arxiv.org/abs/1807.03819>
11. Zhenzhong Lan et al. *ALBERT: A Lite BERT for Self-supervised Learning of Language Representations*. ICLR 2020; arXiv:1909.11942. <https://arxiv.org/abs/1909.11942>
12. Qwen Team. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency*. 2025-10-14. <https://www.alibabacloud.com/blog/602580>
13. vLLM Team & Inferact. *Qwen4-35B-A3B on vLLM: Day-0 Support*. 2026-12-04. <https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html>
14. Z.AI. *New Released* (GLM-5.3 / GLM-5.3-Flash). 2026-08. <https://docs.z.ai/release-notes/new-released>
15. DeepSeek. *Introducing DeepSeek-V3.2-Exp* (DSA). 2025-09-29. <https://api-docs.deepseek.com/news/news250929.md>
16. Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025; arXiv:2412.06464. <https://arxiv.org/abs/2412.06464>
17. Tri Dao, Albert Gu. *Transformers are SSMs* (Mamba-2). arXiv:2405.21060, 2024. <https://arxiv.org/abs/2405.21060>
18. Songlin Yang et al. *Gated Linear Attention Transformers with Hardware-Efficient Training*. arXiv:2312.06635, 2023. <https://arxiv.org/abs/2312.06635>
19. Jingyang Yuan et al. *Native Sparse Attention* (NSA). arXiv:2502.11089, 2025. <https://arxiv.org/abs/2502.11089>
20. Tony A. Plate. *Holographic Reduced Representations*. IEEE TNN 6(3), 1995. <https://doi.org/10.1109/72.377968>
