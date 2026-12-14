# iso-FLOP E0 原始证据归档

归档日期：2026-12-14（task-5）。本目录是 **12M 等 FLOPs 对照（E0）** 的原始机器可读证据副本，随 `results.jsonl` 的 6 条补录记录一并入仓。说明与执行记录见 `vmlm/docs/P110_isoFLOP证据核查.md`（§2 数字核对、§4 FLOP 复算、§9 执行记录）。

## 1. 来源与证据级别

- **来源**：`D:\czsai\vmlm` 本地保存的 Kaggle kernel output / 日志副本，逐字节复制、未修改：
  - `kaggle/out_e0_<tag>/eval.json`（5 个 E0 臂）与 `kaggle/out_k2k_t0s/eval.json`（T=2048 基准 T0s@1200）；
  - `_opt/logs_kaggle/e0_<tag>.log`（5 个）与 `_opt/logs_kaggle/vmlm-cpu-combo-t0s-k2k.log`（基准）；
  - `_opt/e0_results.json`、`_opt/e0_report.md`（2026-12-12 02:02:58 由 `_opt/e0_pipeline.py` 生成的聚合/判定）。
- **证据级别**：**本地原始记录（raw）**——6 个 `eval.json` 是训练进程直接写出的结构化结果，6 个日志含 `[env]`、逐步 `[eval]`、`[done]`，聚合文件由 `e0_pipeline.py` 从它们生成并做过 steps/arm/曲线一致性校验（`errors` 全空）。它足以支撑“P90/P104 的 E0 数字来自这批原始输出”。
- **边界（不夸大）**：这些是本地保存的 Kaggle output 副本，**本次归档未重新向 Kaggle 下载核对，也没有独立重跑/第三方签名**；单 seed；`r=1.50/2.01` 是名义参数口径的纸面 FLOPs（详见 P110 §4.1 的实际参数口径注：T=2048 实测参数多 0.26M，r≈1.97/1.89，总 FLOPs 约 +2.1–2.2%）。
- **隐私**：归档的 14 个原始 payload 已做敏感模式扫描（API token、access_token、Authorization、Bearer、password、secret、api_key、credential、常见 key 前缀、邮箱），命中 0；无凭据/密钥/个人数据。`e0_report.md` 中 `token` 仅出现在“每 token 训练 FLOPs / FLOPs per token”。

## 2. 文件清单（`raw/` 下 14 个；哈希见 `MANIFEST.sha256`）

| 归档相对路径（`raw/...`） | 原始路径（相对 `vmlm/`） | 说明 |
|---|---|---|
| `kaggle/out_e0_t0s_e1800/eval.json` | `kaggle/out_e0_t0s_e1800/eval.json` | T=1024 基准 T0s@1800：best_val 3.2588000893592834 |
| `kaggle/out_e0_s1c_e2705/eval.json` | `kaggle/out_e0_s1c_e2705/eval.json` | T=1024 判定 S1C@2705：3.012000173330307 |
| `kaggle/out_e0_f1c_e2600/eval.json` | `kaggle/out_e0_f1c_e2600/eval.json` | T=1024 判定 F1C@2600：3.010439097881317 |
| `kaggle/out_e0_s1c_k2409/eval.json` | `kaggle/out_e0_s1c_k2409/eval.json` | T=2048 判定 S1C@2409：3.0976116061210632 |
| `kaggle/out_e0_f1c_k2317/eval.json` | `kaggle/out_e0_f1c_k2317/eval.json` | T=2048 判定 F1C@2317：3.0975667536258698 |
| `kaggle/out_k2k_t0s/eval.json` | `kaggle/out_k2k_t0s/eval.json` | T=2048 基准 T0s@1200：3.7777236700057983 |
| `_opt/logs_kaggle/e0_t0s_e1800.log` | `_opt/logs_kaggle/e0_t0s_e1800.log` | `[env]` L1 / 末次 `[eval]` L29 / `[done]` L34 |
| `_opt/logs_kaggle/e0_s1c_e2705.log` | `_opt/logs_kaggle/e0_s1c_e2705.log` | L1 / L46 / L59 |
| `_opt/logs_kaggle/e0_f1c_e2600.log` | `_opt/logs_kaggle/e0_f1c_e2600.log` | L1 / L44 / L57 |
| `_opt/logs_kaggle/e0_s1c_k2409.log` | `_opt/logs_kaggle/e0_s1c_k2409.log` | L1 / L42 / L55 |
| `_opt/logs_kaggle/e0_f1c_k2317.log` | `_opt/logs_kaggle/e0_f1c_k2317.log` | L1 / L40 / L53 |
| `_opt/logs_kaggle/vmlm-cpu-combo-t0s-k2k.log` | `_opt/logs_kaggle/vmlm-cpu-combo-t0s-k2k.log` | L1 / L20 / L25（T=2048 基准） |
| `_opt/e0_results.json` | `_opt/e0_results.json` | 5 臂聚合、evals 曲线、decisions、overall=PASS |
| `_opt/e0_report.md` | `_opt/e0_report.md` | 自动生成报告（结果/FLOPs/判定/曲线） |

`MANIFEST.sha256` 为 `sha256sum -c` 兼容格式（`<sha256>  <相对本目录路径>`，小写十六进制），覆盖 `raw/` 下全部 14 个文件。`README.md` 与 `MANIFEST.sha256` 自身哈希见 P110 §9。

## 3. 如何复算

在 `project/evidence/isoFLOP_E0/` 下：

```powershell
# 1) 校验归档完整性（Git Bash / WSL：sha256sum -c MANIFEST.sha256；PowerShell 等价写法如下）
Get-Content MANIFEST.sha256 | ForEach-Object {
  $h,$p = $_ -split '  ',2
  $got = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
  "{0}  {1}" -f $(if($got -eq $h){'OK'}else{'FAIL'}), $p
}

# 2) 从 eval.json 读 best_val（全精度；日志 [eval] 只打印 5 位小数、[done] 为同值 JSON）
python -c "import json; print(json.load(open(r'raw/kaggle/out_e0_s1c_e2705/eval.json'))['best_val'])"
```

- **差值**：T=1024 对照 `3.2588000893592834`；T=2048 原始对照 `3.7777236700057983`。
  - S1C@2705 − T0s@1800 = −0.2467999160；F1C@2600 − T0s@1800 = −0.2483609915。
  - S1C@2409 − T0s@1200 = −0.6801120639；F1C@2317 − T0s@1200 = −0.6801569164。
  - 注：`e0_results.json` / P90 / P104 用截断基准 `3.7777`，算得 −0.6800883939 / −0.6801332464，4 位为 −0.6801；全精度下 F1C 的差 4 位为 −0.6802（S1C 仍 −0.6801）。两种口径差约 2.4e-5，不影响 4/4 PASS。
- **FLOPs/步数**：公式在随档案附带的 `flops_analysis.py`（L4-10、L18-29；原 `_opt/flops_analysis.py` 逐字节副本）；名义参数固定为 T0s 12.33M / S1C 12.30M / F1C 12.56M，对应 `111.7 / 74.3 / 77.4 / 149.5 / 74.5 / 77.6 MFLOP/tok`、`r=1.5045/2.0076`（≈1.50/2.01）。直接复算：S1C = 6P 73.80 + SSFA 0.393216 + holo 0.067584 = **74.2608**；T0s = 6P 73.98 + 全注意力 37.748736 = **111.7287**；F1C = 6P 75.36 + local 1.572864 + SSFA 0.393216 + holo 0.067584 = 77.3937。T=2048 的 `eval.json` 实测 `params_m` 为 12.56/12.82（含 `self.pos` 位置参数 +0.262M）：按实际参数 r≈1.97/1.89，S1C@2409/F1C@2317 总 FLOPs 比基准多约 +2.09%/+2.24%；F1C@2317 的步数实际按 77.4 算得（严格按 77.6 约 2312 步）。结论方向不变，引用时注明口径（P110 §4.1）。
- **与 `results.jsonl` 对应**：`evidence/results.jsonl` 末尾 6 条新增记录的 `tag` 依次为 `t0s_e1800 / s1c_e2705 / f1c_e2600 / t0s_k2k / s1c_k2409 / f1c_k2317`（完整 `ref` 为 `shouzugzs/vmlm-cpu-combo-` + tag 中下划线换连字符）；其 `source_eval_json` 即上表原始路径，`source_eval_sha256` 应与 `MANIFEST.sha256` 中对应 `raw/...eval.json` 的哈希相同；`source_log_sha256` 同理。`fetched_at` 为 `null`（当时未记录采集时间），`ingested_at` 为补录时间 `2026-12-14 20:59:37+0800`；`flops_basis="nominal"` 标明 `flops_tok_mflop` 的口径。
- **旧记录未变**：补录前 35 条 `results.jsonl` 的备份在 `vmlm/_opt/_backup/results.jsonl`（sha256 `EB91A77B…21DD8925`），新文件前 11747 字节与该备份逐字节相同；详见 P110 §9。

## 4. 注意

- 本目录是只读证据副本，**不要原地修改** `raw/` 下文件或 `MANIFEST.sha256`；若未来从 Kaggle 重新下载，请放新目录并与本 MANIFEST 对账。
- 归档时（2026-12-14 20:59）未做 Kaggle 联网重下/重跑；本目录后随公开仓库提交 `0969163` 入仓并 push（未改动 `raw/` 与 `MANIFEST.sha256`）。`flops_analysis.py` 为随后附加的复算脚本，不在 `raw/` 的 14 项 MANIFEST 内。
