# Kaggle 结果汇总（自动生成）

- 生成时间（本地）：2026-12-15 03:14:12+0800
- 数据来源：`_opt/results.jsonl`（由 `_opt/fetch_results.py` 从 kernel output 的 `eval.json` 解析；同一 ref 以最后一条记录为准）
- 排序：arm → steps → seed；判定口径：best_val 越低越好，pos_ce 为位置分段 CE。
- 记录数：43

| arm | steps | seed | best_val | pos_ce | params_m | tok_s | hours | ref |
|---|---|---|---|---|---|---|---|---|
| F1C | 2317 | 1 | 3.09757 | [3.1955, 3.2711, 3.0822] | 12.82 | 811 | 6.51 | shouzugzs/vmlm-cpu-combo-f1c-k2317 |
| F1C | 2600 | 1 | 3.01044 | [3.2849, 3.0769, 2.9791] | 12.56 | 884 | 6.69 | shouzugzs/vmlm-cpu-combo-f1c-e2600 |
| S0 | 1200 | 2 | 3.59265 | [3.7838, 3.6497, 3.5692] | 12.28 | 794 | 3.44 | shouzugzs/vmlm-cpu-combo-s0-s2 |
| S0 | 2400 | 2 | 3.19953 | [3.4306, 3.2533, 3.1735] | 12.28 | 930 | 5.88 | shouzugzs/vmlm-cpu-combo-s0-recfix-s2 |
| S0 | 2400 | 2 | 3.17982 | [3.4228, 3.2290, 3.1536] | 12.28 | 984 | 5.55 | shouzugzs/vmlm-cpu-combo-s0-s2n |
| S1A | 1200 | 1 | 3.41469 | [3.6102, 3.4687, 3.3913] | 12.30 | 944 | 2.90 | shouzugzs/vmlm-cpu-combo-s1a-e1200 |
| S1A | 2400 | 1 | 3.05552 | [3.3031, 3.0988, 3.0298] | 12.30 | 835 | 6.54 | shouzugzs/vmlm-cpu-combo-s1a |
| S1A | 2400 | 2 | 3.04093 | [3.3132, 3.0890, 3.0126] | 12.30 | 930 | 5.87 | shouzugzs/vmlm-cpu-combo-s1a-s2n |
| S1B | 1200 | 1 | 3.47770 | [3.6543, 3.5241, 3.4570] | 12.30 | 946 | 2.89 | shouzugzs/vmlm-cpu-combo-s1b-e1200 |
| S1B | 2400 | 1 | 3.10080 | [3.3305, 3.1356, 3.0778] | 12.30 | 804 | 6.79 | shouzugzs/vmlm-cpu-combo-s1b |
| S1B | 2400 | 2 | 3.08760 | [3.3435, 3.1240, 3.0623] | 12.30 | 806 | 6.77 | shouzugzs/vmlm-cpu-combo-s1b-s2n |
| S1C | 2400 | 1 | 3.07931 | [3.3238, 3.1266, 3.0532] | 12.30 | 810 | 6.74 | shouzugzs/vmlm-cpu-combo-s1c-lrb |
| S1C | 2400 | 1 | 3.40756 | [3.6110, 3.4612, 3.3837] | 12.30 | 811 | 6.74 | shouzugzs/vmlm-cpu-combo-s1c-lrc |
| S1C | 2400 | 1 | 2.84577 | [3.1458, 2.8909, 2.8158] | 12.30 | 987 | 5.53 | shouzugzs/vmlm-cpu-combo-s1c-lrd |
| S1C | 2400 | 1 | 2.75330 | [3.0952, 2.7905, 2.7213] | 12.30 | 846 | 6.46 | shouzugzs/vmlm-cpu-combo-s1c-lre |
| S1C | 2400 | 1 | 3.22285 | [3.4477, 3.2806, 3.1967] | 12.30 | 842 | 6.49 | shouzugzs/vmlm-cpu-combo-s1c-lrh |
| S1C | 2400 | 1 | 2.67827 | [3.0401, 2.7182, 2.6443] | 12.30 | 910 | 6.00 | shouzugzs/vmlm-cpu-combo-s1c-recfix |
| S1C | 2400 | 1 | 2.90563 | [3.2056, 2.9465, 2.8763] | 12.30 | 946 | 5.77 | shouzugzs/vmlm-cpu-combo-s1c-wsd |
| S1C | 2400 | 1 | 2.75559 | [3.0749, 2.8000, 2.7242] | 12.30 | 810 | 6.74 | shouzugzs/vmlm-cpu-combo-s1c-wsd-l6 |
| S1C | 2400 | 1 | 2.67202 | [3.0377, 2.7180, 2.6368] | 12.30 | 935 | 5.84 | shouzugzs/vmlm-cpu-combo-s1c-wsd-lr24e3 |
| S1C | 2400 | 1 | 2.68909 | [3.0355, 2.7257, 2.6568] | 12.30 | 928 | 5.89 | shouzugzs/vmlm-cpu-combo-s1c-wsd-lre |
| S1C | 2400 | 1 | 2.90070 | [3.1874, 2.9375, 2.8730] | 12.30 | 862 | 6.34 | shouzugzs/vmlm-cpu-combo-s1c-wsdm |
| S1C | 2400 | 1 | 2.90985 | [3.2063, 2.9526, 2.8805] | 12.30 | 843 | 6.48 | shouzugzs/vmlm-cpu-combo-s1c-wsdm-ctl |
| S1C | 2400 | 2 | 3.06281 | [3.3415, 3.1132, 3.0336] | 12.30 | 821 | 6.65 | shouzugzs/vmlm-cpu-combo-s1c-s2n |
| S1C | 2409 | 1 | 3.09761 | [3.2165, 3.2821, 3.0808] | 12.56 | 898 | 6.11 | shouzugzs/vmlm-cpu-combo-s1c-k2409 |
| S1C | 2705 | 1 | 3.01200 | [3.2757, 3.0560, 2.9849] | 12.30 | 1075 | 5.73 | shouzugzs/vmlm-cpu-combo-s1c-e2705 |
| S1CL | 2400 | 1 | 2.82147 | [3.1434, 2.8706, 2.7892] | 12.83 | 752 | 7.26 | shouzugzs/vmlm-cpu-combo-s1cl-attn |
| S1CL | 2400 | 1 | 2.82169 | [3.1310, 2.8711, 2.7903] | 12.83 | 775 | 7.05 | shouzugzs/vmlm-cpu-combo-s1cl-w128 |
| S1CL | 2400 | 1 | 2.81934 | [3.1444, 2.8645, 2.7874] | 12.83 | 761 | 7.18 | shouzugzs/vmlm-cpu-combo-s1cl-w512 |
| S1DG | 2400 | 1 | 2.94004 | [3.2248, 3.0029, 2.9085] | 12.59 | 1061 | 5.15 | shouzugzs/vmlm-cpu-combo-s1dg-g12 |
| S1DG | 2400 | 1 | 2.87868 | [3.2282, 2.9632, 2.8388] | 12.59 | 907 | 6.03 | shouzugzs/vmlm-cpu-combo-s1dg-g6a6 |
| S1DG | 2400 | 1 | 2.82176 | [3.2127, 2.9232, 2.7761] | 12.59 | 908 | 6.02 | shouzugzs/vmlm-cpu-combo-s1dg-g9a3 |
| S1DG | 2400 | 1 | nan | [nan, nan, nan] | 12.60 | 860 | 6.35 | shouzugzs/vmlm-cpu-combo-s1dg-g9a3-g2 |
| T0s | 1200 | 1 | 3.77772 | [4.0061, 3.9857, 3.7555] | 12.33 | 864 | 3.16 | shouzugzs/vmlm-cpu-combo-t0s-k2k |
| T0s | 1800 | 1 | 3.25880 | [3.5769, 3.3185, 3.2252] | 12.33 | 999 | 4.10 | shouzugzs/vmlm-cpu-combo-t0s-e1800 |
| T0s | 2400 | 1 | 3.08752 | [3.4136, 3.1516, 3.0526] | 12.33 | 985 | 5.55 | shouzugzs/vmlm-cpu-combo-t0s-lrb |
| T0s | 2400 | 1 | 3.58321 | [3.9188, 3.6520, 3.5468] | 12.33 | 1071 | 5.10 | shouzugzs/vmlm-cpu-combo-t0s-lrc |
| T0s | 2400 | 1 | 2.72269 | [3.1748, 2.8083, 2.6747] | 12.33 | 844 | 6.47 | shouzugzs/vmlm-cpu-combo-t0s-lrd |
| T0s | 2400 | 1 | 3.23778 | [3.5745, 3.3034, 3.2018] | 12.33 | 916 | 5.96 | shouzugzs/vmlm-cpu-combo-t0s-lrh |
| T0s | 2400 | 1 | 2.78259 | [3.1871, 2.8569, 2.7400] | 12.33 | 857 | 6.38 | shouzugzs/vmlm-cpu-combo-t0s-wsd |
| T0s | 2400 | 1 | 2.50696 | [3.0331, 2.6289, 2.4477] | 12.33 | 1068 | 5.12 | shouzugzs/vmlm-cpu-combo-t0s-wsd-l6 |
| T0s | 2400 | 1 | 3.24574 | [3.4857, 3.2954, 3.2196] | 12.33 | 586 | 9.33 | shouzugzs/vmlm-cpu-combo-t0s-wsd-lr24e3 |
| T0s | 2400 | 1 | 2.48893 | [3.0267, 2.6385, 2.4246] | 12.33 | 1047 | 5.22 | shouzugzs/vmlm-cpu-combo-t0s-wsd-lre |

