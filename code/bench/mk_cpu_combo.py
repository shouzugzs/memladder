"""组合架构判决（Kaggle CPU，11.76M char，seq1024，1200 步，零 GPU 配额）。

与 vmlm-holo-* 完全同配置（D=256, L=12, HID=1024, V=8195, SEQ=1024, BS=8,
LR 3e-4->3e-5, 1200 步），所以可直接对齐：
  H0(=L0) 3.6319 | H1(+全息) 3.5145 | A0(+1层局部attn) 3.6218 | A1(+局部+全息) 3.4938

本 kernel 五臂：
  T0   纯 Transformer 基线（12 层 RoPE 全注意力 + 门控 MLP, HID=1024, 14.69M）—— 主流上限锚点
  T0s  参数对齐 Transformer（HID=768, 12.32M）—— 同参数量公平锚点
  S0   StateMix + SSFA（mid-depth, topk=64, 显著性读出）
  S1   StateMix + SSFA + 全息
  F1   StateMix + 局部注意力(win512) + SSFA + 全息 —— 全栈

指标：val、分位置 CE、距离分桶 copy 命中率（所有臂可比）、线性探针（A/R/h）。
只写 eval.json，不存权重。

用法: python _opt\\mk_cpu_combo.py T0 --push
自检: $env:SMOKE=1; $env:HK_FAKE=1; python kaggle\\vmlm_cpu_combo_t0\\train.py
"""
import os
import py_compile
import subprocess
import sys
import time

ROOT = os.environ.get("MEMLADDER_ROOT", os.getcwd())

BODY = r'''
import glob
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARM = "__ARM__"
STEPS = int(os.environ.get("HK_STEPS", "__STEPS__"))
SEED = int("__SEED__")
WORK = os.environ.get("HK_WORK", "/kaggle/working")
D, LAYERS, V = 256, 12, int(os.environ.get("HK_V", "8195"))
HID = int(os.environ.get("HK_HID", "768" if ARM == "T0s" else "1024"))
SEQ = int(os.environ.get("HK_SEQ", 1024))
BS = int(os.environ.get("HK_BS", 8))
LR = float(os.environ.get("HK_LR", "3e-4"))
MIN_LR = float(os.environ.get("HK_MIN_LR", "3e-5"))
WARM = int(os.environ.get("HK_WARM", "100"))
CLIP, EVAL_EVERY = 1.0, 200
PROBE_DS = (1, 8, 64, 512)
N_SAMPLES = 64_000
MID = LAYERS // 2
# ---- 成本前沿（P104 杠杆A）：SSFA/HoloMem 超参环境变量化 ----
# 默认值 = 原硬编码值（HK_TOPK=64, HK_DK=32, HK_ATTN_WIN=512, HK_DC=96, HK_DEC=0.999），
# 未设置时生成的代码与旧版逐位一致；设置了才改计算图/参数量。
# HK_ATTN_WIN 只影响有 AttnLocal 的臂（LOCAL_ON）；HK_DC/HK_DEC 见下方同一段。
TOPK = int(os.environ.get("HK_TOPK", "64"))         # SSFA 显著性 top-k
DK = int(os.environ.get("HK_DK", "32"))             # SSFA 显著性 key 维度
ATTN_WIN = int(os.environ.get("HK_ATTN_WIN", "512"))
LAM_AUX = 0.05
FAKE = os.environ.get("HK_FAKE") == "1"

# ---- GPU / 断点续跑开关（默认全部关闭，CPU 数值路径与旧版完全一致）----
# HK_DEVICE=cpu|cuda：模型/batch/评测张量全部 .to(device)；cuda 时 TF32 全关保 parity。
# HK_CKPT=路径 + HK_RESUME=1：每 HK_CKPT_EVERY 步或每 5 分钟（先到者）存 checkpoint，
#   启动时若文件存在且 HK_RESUME=1 则恢复（含 CPU/CUDA RNG，续跑序列连续）。
# HK_MAX_MIN=分钟（默认 0=不限）：到时主动收尾写 eval.json，字段加 "truncated": true。
DEVICE = os.environ.get("HK_DEVICE", "cpu")
if DEVICE.startswith("cuda"):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False   # 数值 parity：TF32 全关
        torch.backends.cudnn.allow_tf32 = False
    else:
        print("[device] HK_DEVICE=cuda but torch.cuda.is_available()=False -> cpu", flush=True)
        DEVICE = "cpu"
CKPT = os.environ.get("HK_CKPT", "")
CKPT_EVERY = int(os.environ.get("HK_CKPT_EVERY", "200"))
CKPT_SECS = 300.0
DO_RESUME = os.environ.get("HK_RESUME") == "1"
MAX_MIN = float(os.environ.get("HK_MAX_MIN", "0") or 0)
SMOKE_STEPS = int(os.environ.get("HK_SMOKE", "0") or 0)
# ---- EMA（权重指数滑动平均，P104 杠杆B）----
# HK_EMA=1 才启用（默认 0 = 完全关闭，数值路径与旧版逐位一致：不建 shadow、不动参数）。
# 进度 st/end_step >= HK_EMA_FRAC（默认末 20% 才开）后开始累积：shadow <- d*shadow + (1-d)*p，
# d = min(HK_EMA_DECAY, (1+k)/(10+k))（k=EMA 更新计数，warmup 让早期平均不掉队）。
# 求值时若 EMA 已生效则临时把 shadow 换进 model 评估（eval_with="ema"），best_val 记 EMA 评估值。
HK_EMA = os.environ.get("HK_EMA") == "1"
EMA_DECAY = float(os.environ.get("HK_EMA_DECAY", "0.999"))
EMA_FRAC = float(os.environ.get("HK_EMA_FRAC", "0.8"))

TRANS = ARM in ("T0", "T0s")
EXT = ("S1E", "S0E", "S1D", "S1M", "S1T", "S1DC", "S1H2", "S1E2", "S1M2", "S1C", "S1CL", "F1C")
SSFA_ON = ARM in ("S0", "S1", "F1") + EXT
LOCAL_ON = ARM in ("F1", "F1C")
HOLO = ARM in ("S1", "F1", "S1E", "S1D", "S1M", "S1T", "S1DC", "S1H2", "S1C", "S1CL", "F1C")
ENGRAM = ARM in ("S1E", "S0E", "S1E2")
DELTA = ARM == "S1D"
MTS = ARM == "S1T"
MOE = ARM in ("S1M", "S1M2")
DC, DEC = 96, 0.999
if ARM == "S1DC":
    DC = 256
if ARM == "S1H2":
    DC = 128
# ---- 成本前沿（P104 杠杆A）：HoloMem 维度/衰减环境变量化 ----
# 语义：env 显式设置时覆盖（HK_DC 覆盖上面含各 ARM 特例分支的最终值；HK_DEC 覆盖默认 0.999）；
#       未设置时完全保持原逻辑（DC 走上面的 ARM 特例，DEC=0.999）。未设置 ⇒ 数值不变。
_DC_ENV = os.environ.get("HK_DC", "")
if _DC_ENV.strip():
    DC = int(_DC_ENV)
_DEC_ENV = os.environ.get("HK_DEC", "")
if _DEC_ENV.strip():
    DEC = float(_DEC_ENV)
del _DC_ENV, _DEC_ENV
# MoE 超参（按 Qwen4/DeepSeek 风格缩到 12M 级；激活算力≈稠密，总参数 3.3×）
# HK_N_EXP/HK_TOPK_MOE/HK_EXP_HID/HK_MOE_AUX 可覆盖：用来测"激活算力 < 稠密"的成本前沿（杠杆 A 真路径）
N_EXP = int(os.environ.get("HK_N_EXP", "8"))
TOPK_MOE = int(os.environ.get("HK_TOPK_MOE", "2"))
EXP_HID = int(os.environ.get("HK_EXP_HID", "512"))
MOE_AUX = float(os.environ.get("HK_MOE_AUX", "0.01"))
if ARM == "S1M2":
    EXP_HID = int(os.environ.get("HK_EXP_HID", "256"))
# Engram 超参（DeepSeek-V4.1 §2.4.2 缩小版：learned 哈希 n-gram 表，O(1) 读）
ENG_ORDERS, ENG_HEADS, ENG_TABLE, ENG_DIM = (2, 3), 4, 1 << 14, 16
if ARM == "S1E2":
    ENG_ORDERS = (2, 3, 4)

# ---- 新架构臂（S1X/S1Z/S1W/S1Q/S1P/S1XZ）：只对新 ARM 生效，旧臂开关全部为 False ----
# 只做追加式赋值（不修改上面旧臂的判定行），保证旧臂生成代码/行为不变。
NEWARMS = ("S1X", "S1Z", "S1W", "S1Q", "S1P", "S1XZ")
SSFA_ON = SSFA_ON or ARM in NEWARMS
HOLO = HOLO or ARM in NEWARMS
GLA_ON = ARM in ("S1X", "S1XZ")             # A. GLA 门控线性注意力全局通道
SOFT_TOPK = ARM in ("S1Z", "S1P", "S1XZ")   # B. ASR 可微软 top-k 退火
SLOT_ON = ARM == "S1W"                      # C. 内容寻址槽记忆 + mismatch 写门
MSA_ON = ARM == "S1Q"                       # D. 多尺度摘要全局注意力
SCAFFOLD_ON = ARM == "S1P"                  # E. DSD 稠密教师脚手架 + MID 蒸馏
SOFT_K = 256                                # ASR 候选数 K2 = min(256, T)
TAU_HI, TAU_LO, TAU_F0, TAU_F1 = 1.5, 0.2, 0.40, 0.85   # τ 退火：前 40% 1.5 → 85% 0.2
DSD_F1, DSD_F2, LAM_D_MAX, LAM_COV = 0.50, 0.80, 0.10, 0.5  # DSD 课程 / 蒸馏
DTEACH_D = 64                               # MID 稠密教师每头维度（D/4）
# ---- MFA：全息记忆当训练期脚手架，注入增益按调度退火，服务/评估形态=无 holo ----
# S1A 退火臂（训练 1→0 余弦，eval 恒 0）；S1B 后验移除对照（训练恒 1，eval 恒 0）。
MFA = ARM in ("S1A", "S1B")
SSFA_ON = SSFA_ON or MFA
HOLO = HOLO or MFA
FADE_A = float(os.environ.get("HK_FADE_A", "0.50"))
FADE_B = float(os.environ.get("HK_FADE_B", "0.85"))
HOLO_CONST_ENV = os.environ.get("HK_HOLO_CONST")
HOLO_CONST = float(HOLO_CONST_ENV) if HOLO_CONST_ENV else None
HOLO_SCALE = 1.0        # 全息注入全局增益（旧臂恒 1.0 → 与原式等价）
HOLO_FORCE = None       # 诊断覆盖：None / 1.0 / 0.0


def holo_scale_at(step):
    """S1A：训练期 holo 注入增益 1.0（<A）→ 余弦 1→0（A~B）→ 0（>B）；
    S1B 训练恒 1.0（与 S1C 完全一致，仅评估时移除）。
    S1AA/AUTO：未触发前恒 1.0；触发后从 AUTO_START 到 STEPS 余弦 1→0。"""
    if ARM == "S1B":
        return 1.0
    if AUTO_FADE:
        if AUTO_START is None:
            return 1.0
        fa = AUTO_START / max(1, STEPS)
        fr = step / max(1, STEPS)
        if fr <= fa:
            return 1.0
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (fr - fa) / max(1e-9, 1.0 - fa))))
    fr = step / max(1, STEPS)
    if fr < FADE_A:
        return 1.0
    if fr < FADE_B:
        return 0.5 * (1.0 + math.cos(math.pi * (fr - FADE_A) / (FADE_B - FADE_A)))
    return 0.0


# ---- 波 2 机制臂（S1R/S1Y/S1O，均为 S1C + 单机制）----
DAM_ON = ARM == "S1R"                       # W2-1 DAM 深读记忆
DAM_MODE = os.environ.get("HK_DAM_MODE", "replace")
DAM_REPLACE = DAM_ON and DAM_MODE != "add"
HOLO_INJ = 0.0 if DAM_REPLACE else 1.0      # replace: 关掉原标量注入；add: 保留
FSM_ON = ARM == "S1Y"                       # W2-2 全秩状态矩阵
FHP_ON = ARM == "S1O"                       # W2-3 未来隐状态预测辅助目标
SSFA_ON = SSFA_ON or DAM_ON or FSM_ON or FHP_ON
HOLO = HOLO or DAM_ON or FSM_ON or FHP_ON

# ---- 第 3 批：WSD / S1IG / S1AC / S1PLE / S1AR / 层型混合 / S1AA ----
SCHED = os.environ.get("HK_SCHED", "cos")   # cos（默认）| wsd：warmup 后恒 LR，最后 10% 余弦降
IG_ON = ARM == "S1IG"                       # 归纳门控记忆：holo 注入按重复距离桶逐位置门控
AC_ON = ARM == "S1AC"                       # MFA-C 能力门控退火（token 级门 + BCE 辅助）
PLE_ON = ARM == "S1PLE"                     # per-layer embedding（Gemma4/Qwen4 风格 v1）
AR_ON = ARM in ("S1AR", "S1AR_C")           # AttnRes 残差聚合
AR_UNIFORM = ARM == "S1AR_C"                # 等容量对照：聚合权重恒均匀
AUTO_FADE = ARM == "S1AA" or os.environ.get("HK_FADE_MODE") == "auto"
AUTO_START = None                           # 自动退火触发步（AUTO_FADE 用）
MFA = MFA or ARM in ("S1AC", "S1AA")
SSFA_ON = SSFA_ON or ARM in ("S1IG", "S1AC", "S1PLE", "S1AR", "S1AR_C", "S1AA")
HOLO = HOLO or ARM in ("S1IG", "S1AC", "S1PLE", "S1AR", "S1AR_C", "S1AA")
LAYERMIX = ARM in ("S1DG", "S1WA")          # 层型混合框架（pattern 由 HK_PATTERN 给）
GDN2 = os.environ.get("HK_GDN2") == "1"     # G 层用 G2（逐 token 逐头可学衰减，对齐生产 GDN）
PATTERN = os.environ.get("HK_PATTERN", "")
PAT = [p.strip().upper() for p in PATTERN.split(",")] if LAYERMIX and PATTERN else []
if LAYERMIX:
    assert len(PAT) == LAYERS, "HK_PATTERN 需要 %d 层" % LAYERS
# ---- Ledger 稀疏注意力层（S1CL = S1C + 若干 Ledger 层）----
# 借鉴 Ledger "Sublinear KV-Cache Attention via Token Last Occurrences"：
# 查询 t 读取「局部窗 W」∪「前缀里每种 token 类型的最近一次出现位置」，
# 位置 s 在 t > max(n(s), s+W) 后永久不可读（n(s) = s 之后同类型下一次出现位置）。
# 默认关闭：LEDGER_ON=False 时不建模块、不消耗 RNG、数值路径与旧版逐位一致。
# HK_LED_MODE=led（主实验）| attn（2 层全注意力对照）| win（只窗口对照）
LEDGER_ON = ARM == "S1CL"
LED_W = int(os.environ.get("HK_LED_W", "512"))
LED_MODE = os.environ.get("HK_LED_MODE", "led")     # led | attn | win
LED_AT = [int(x) for x in os.environ.get("HK_LED_AT", "3,7").split(",") if x.strip()]
if LEDGER_ON:
    assert LED_MODE in ("led", "attn", "win"), "HK_LED_MODE 只能是 led/attn/win"
    assert len(LED_AT) >= 1 and min(LED_AT) >= 0 and max(LED_AT) < LAYERS, \
        "HK_LED_AT 必须是 [0, LAYERS) 内的层号"


def set_auto_fade(start):
    global AUTO_START
    AUTO_START = start


def ig_buckets(ids_np):
    """S1IG：按 "当前 token 的前一 token" 在上下文中的上次出现距离分桶。
    0=无匹配，1=<=64，2=65~256，3=>256。位置 t 的桶由 idx[t-1] 的上次出现距离决定
    （holo 的写 key 正是 prev-token id）。O(B*T) 纯 numpy，训练/评测同源。"""
    B, T = ids_np.shape
    out = np.zeros((B, T), dtype=np.int64)
    rows = ids_np.tolist()
    for b in range(B):
        last = {}
        row = rows[b]
        for s in range(T - 1):
            v = row[s]
            pos = last.get(v)
            if pos is not None:
                d = s - pos
                out[b, s + 1] = 1 if d <= 64 else (2 if d <= 256 else 3)
            last[v] = s
    return out


def ledger_expiry(ids, W):
    """e[b, j] = 位置 j 最后一次可被读取的查询位置（含），clamp 到 T-1。
    n(j) = j 之后同类型下一次出现位置（无则 T）；e(j) = min(T-1, max(n(j), j+W))"""
    B, T = ids.shape
    e = np.full((B, T), T, dtype=np.int64)
    rows = ids.tolist()
    for b in range(B):
        row = rows[b]
        last = {}
        for j in range(T - 1, -1, -1):
            v = row[j]
            pos = last.get(v)
            e[b, j] = T if pos is None else pos
            last[v] = j
    # 闭式：e = clamp(max(n, j+W), max=T-1)（j+W 用 int64 算，避免 int32 溢出 W>=T 的边界）
    e = np.maximum(e, np.arange(T, dtype=np.int64)[None, :] + np.int64(W))
    np.minimum(e, T - 1, out=e)
    return torch.from_numpy(e).to(ids.device)


def ledger_vis(ids, mode, W):
    """bool [B,T,T]：vis[b,i,j] = 查询 i 可读位置 j。
    led:  j<=i & i<=e(j)
    win:  j<=i & i-j<W        （只窗口对照，含对角）
    attn: 返回 None（调用方用 is_causal=True）"""
    if mode == "attn":
        return None
    T = ids.shape[1]
    i = torch.arange(T, device=ids.device).view(1, T, 1)
    j = torch.arange(T, device=ids.device).view(1, 1, T)
    if mode == "win":
        return (j <= i) & ((i - j) < W)
    e = ledger_expiry(ids, W).view(ids.shape[0], 1, T)
    return (j <= i) & (i <= e)


def tau_at(step):
    """ASR 温度退火：前 40% 固定 1.5；40%→85% 线性降到 0.2；之后恒 0.2。"""
    fr = step / max(1, STEPS)
    if fr < TAU_F0:
        return TAU_HI
    if fr < TAU_F1:
        return TAU_HI + (TAU_LO - TAU_HI) * (fr - TAU_F0) / (TAU_F1 - TAU_F0)
    return TAU_LO


def dsd_at(step):
    """DSD 课程 → (教师权重 tw, 蒸馏权重 lam)。
    阶段1 [0,50%) tw=1.0/λ=0.05；阶段2 [50%,80%) tw 线性 1→0/λ=0.1；
    阶段3 [80%,100%] tw=0/λ=0（教师全关，学生独立跑，与 eval 服务形态一致）。"""
    fr = step / max(1, STEPS)
    if fr < DSD_F1:
        return 1.0, 0.05
    if fr < DSD_F2:
        return 1.0 - (fr - DSD_F1) / (DSD_F2 - DSD_F1), LAM_D_MAX
    return 0.0, 0.0


def log(s):
    print(s, flush=True)


def find_data():
    env = os.environ.get("HK_DATA")
    if env:
        return env
    for c in ("/kaggle/input/vmlm-scan-prep/chars.u2",
              "/kaggle/input/notebooks/shouzugzs/vmlm-scan-prep/chars.u2"):
        if os.path.exists(c):
            return c
    g = sorted(glob.glob("/kaggle/input/**/chars.u2", recursive=True))
    if g:
        return g[0]
    # 非 Kaggle 平台后备：HK_KAGGLE_DOWNLOAD=1 时用 Kaggle API 下载到 ~/.cache/vmlm 并复用
    cache = os.path.join(os.path.expanduser("~"), ".cache", "vmlm", "chars.u2")
    if os.path.exists(cache):
        return cache
    if os.environ.get("HK_KAGGLE_DOWNLOAD") == "1":
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        cmd = ["kaggle", "datasets", "download", "-d", "shouzugzs/vmlm-scan-prep",
               "-p", os.path.dirname(cache), "--unzip"]
        log("[data] downloading shouzugzs/vmlm-scan-prep -> %s" % os.path.dirname(cache))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(cache):
            return cache
        raise SystemExit("[data] kaggle download failed rc=%d: %s\n"
                         "需要 ~/.kaggle/access_token 或环境变量 KAGGLE_API_TOKEN；"
                         "也可手动下载后用 HK_DATA 指定路径。detail: %s"
                         % (r.returncode, (r.stderr or r.stdout or "")[-400:], cmd))
    raise SystemExit("[data] not found. 设置 HK_KAGGLE_DOWNLOAD=1 自动下载"
                     "（需 Kaggle token），或用 HK_DATA=/path/to/chars.u2 指定。")


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def scan_affine(a, b):
    aa, bb = a, b
    T = a.shape[1]
    sh = 1
    while sh < T:
        pa = (0, 0) * (aa.ndim - 2) + (sh, 0)
        pb = (0, 0) * (bb.ndim - 2) + (sh, 0)
        aa_s = F.pad(aa[:, :-sh], pa, value=1.0)
        bb_s = F.pad(bb[:, :-sh], pb, value=0.0)
        bb = aa * bb_s + bb
        aa = aa * aa_s
        sh *= 2
    return bb


class StateMix(nn.Module):
    def __init__(self, d, p_lo=-4.0, p_hi=2.5):
        super().__init__()
        self.o = nn.Linear(d, d, bias=False)
        self.w = nn.Linear(d, d, bias=False)
        self.wd = nn.Linear(d, d, bias=True)
        self.logA = nn.Parameter(torch.linspace(p_lo, p_hi, d))
        nn.init.constant_(self.wd.bias, -2.0)

    def forward(self, x):
        A = F.softplus(self.logA) + 1e-4
        dt = F.softplus(self.wd(x))
        a = torch.exp(-dt * A)
        b = (1.0 - a) * self.w(x)
        return self.o(scan_affine(a, b))


class HoloMem(nn.Module):
    """固定随机 +-1 码；状态 S[dc,dv] 与上下文长度无关；读=码相关。"""

    def __init__(self, d, dc=DC, dv=32, dec=DEC):
        super().__init__()
        self.dc, self.dv = dc, dv
        code = torch.sign(torch.randn(V, dc))
        code[code == 0] = 1.0
        self.register_buffer("code", code)
        self.wv = nn.Linear(d, dv, bias=False)
        self.wo = nn.Linear(dv, d, bias=False)
        self.log_dec = nn.Parameter(torch.tensor(math.log(dec / max(1e-6, 1 - dec))))
        self.log_eta = nn.Parameter(torch.tensor(0.0))

    def forward(self, h, prev_id):
        B, T, _ = h.shape
        dec = torch.sigmoid(self.log_dec)
        eta = torch.sigmoid(self.log_eta)
        S = torch.zeros(B, self.dc, self.dv, device=h.device)
        outs = []
        codes = self.code.to(h.dtype)
        for t in range(T):
            cp = codes[prev_id[:, t]]
            r = torch.einsum("bd,bdv->bv", cp, S)
            outs.append(r)
            v = self.wv(h[:, t])
            S = dec * S + eta * cp.unsqueeze(-1) * v.unsqueeze(1)
        return self.wo(torch.stack(outs, 1))


class HoloScan(nn.Module):
    """分块向量化全息记忆（与逐 token 循环版数值等价 ~1e-6，快一个量级）。
    状态 S[dc,dv] 与上下文长度无关；读=码相关，写=学习门控外积 + 衰减。"""

    def __init__(self, d, dc=DC, dv=32, dec=DEC, chunk=256):
        super().__init__()
        self.dc, self.dv, self.chunk = dc, dv, chunk
        code = torch.sign(torch.randn(V, dc)).float()
        self.register_buffer("code", code)
        self.wv = nn.Linear(d, dv, bias=False)
        self.wo = nn.Linear(dv, d, bias=False)
        self.log_dec = nn.Parameter(torch.tensor(math.log(dec / max(1e-6, 1 - dec))))
        self.log_eta = nn.Parameter(torch.tensor(0.0))

    def _scan(self, Cpre, Vv, T):
        B = Cpre.shape[0]
        dec = torch.sigmoid(self.log_dec)
        eta = torch.sigmoid(self.log_eta)
        C = min(self.chunk, T)
        out = torch.zeros(B, T, self.dv, device=Cpre.device, dtype=torch.float32)
        S = torch.zeros(B, self.dc, self.dv, device=Cpre.device, dtype=torch.float32)
        ar = torch.arange(C, device=Cpre.device)
        causal = ar.view(1, C) < ar.view(C, 1)
        e_intra = (ar.view(C, 1) - 1 - ar.view(1, C)).clamp(min=0).float()
        for s in range(0, T, C):
            e = min(s + C, T)
            c = e - s
            Cc, Vc = Cpre[:, s:e], Vv[:, s:e]
            w = (Cc @ Cc.transpose(1, 2)) * (dec ** e_intra[:c, :c]) * causal[:c, :c]
            intra = w @ Vc
            inter = (Cc @ S) * (dec ** ar[:c]).view(1, c, 1)
            out[:, s:e] = eta * intra + inter
            wr = (dec ** (c - 1 - ar[:c])).view(1, c, 1)
            S = (dec ** c) * S + eta * torch.einsum("bci,bcv->biv", Cc * wr, Vc)
        return out

    def read(self, h, prev_id):
        return self._scan(self.code[prev_id], self.wv(h.float()), h.shape[1])

    def forward(self, h, prev_id):
        return self.wo(self.read(h, prev_id).to(h.dtype))

    def states(self, h, prev_id):
        """DAM 用：逐 token 的 "写前状态" 路径 S_{t-1} ∈ [B,T,dc,dv]。
        写规则与 read/_scan 完全同源（同一 code/wv/dec/eta），分块 scan_affine 向量化；
        仅多一次 O(T) 扫描（≈+0.3% 训练 FLOPs），不复制/改动原写逻辑。"""
        B, T, _ = h.shape
        hf = h.float()
        Cpre = self.code[prev_id].to(torch.float32)
        Vv = self.wv(hf)
        dec = torch.sigmoid(self.log_dec)
        eta = torch.sigmoid(self.log_eta)
        C = min(self.chunk, T)
        pad = (-T) % C
        if pad:
            Cpre = F.pad(Cpre, (0, 0, 0, pad))
            Vv = F.pad(Vv, (0, 0, 0, pad))
        Tp = T + pad
        out = torch.zeros(B, Tp, self.dc, self.dv, device=h.device, dtype=torch.float32)
        S = torch.zeros(B, self.dc, self.dv, device=h.device, dtype=torch.float32)
        ar = torch.arange(C, device=h.device).float()
        for s in range(0, Tp, C):
            Cc = Cpre[:, s:s + C]
            Vc = Vv[:, s:s + C]
            Bm = eta * Cc.unsqueeze(-1) * Vc.unsqueeze(2)
            a = dec * torch.ones(B, C, 1, 1, device=h.device, dtype=torch.float32)
            P = scan_affine(a, Bm)
            Q = P + (dec ** (ar + 1.0)).view(1, C, 1, 1) * S.unsqueeze(1)
            out[:, s:s + C] = torch.cat([S.unsqueeze(1), Q[:, :-1]], 1)
            S = Q[:, -1]
        return out[:, :T]


class HoloDelta(HoloScan):
    """修正写（delta 规则近似）：v' = v - rho*read(v)，让状态少存可预测分量 → 降干涉。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rho = nn.Parameter(torch.tensor(0.0))

    def forward(self, h, prev_id):
        hf = h.float()
        Cpre = self.code[prev_id]
        Vv = self.wv(hf)
        rraw = self._scan(Cpre, Vv, h.shape[1])
        # cp·cp = dc，反馈必须除以 dc 才稳定（否则增益 ~rho*dc 发散；_opt/delta_probe.py 实测）
        Vp = Vv - torch.sigmoid(self.rho) * rraw / self.dc
        return self.wo(self._scan(Cpre, Vp, h.shape[1]).to(h.dtype))


class HoloMulti(nn.Module):
    """多时间尺度全息记忆：多个不同 dec 的状态拼接读出（O(1) 状态，代价 ×n）。"""

    def __init__(self, d, dc=DC, dv=32, decs=(0.999, 0.99999), chunk=256):
        super().__init__()
        self.scans = nn.ModuleList([HoloScan(d, dc=dc, dv=dv, dec=x, chunk=chunk) for x in decs])
        self.wo = nn.Linear(dv * len(decs), d, bias=False)

    def forward(self, h, prev_id):
        hf = h.float()
        Cpre = self.scans[0].code[prev_id]
        outs = [s._scan(Cpre, s.wv(hf), h.shape[1]) for s in self.scans]
        return self.wo(torch.cat(outs, -1).to(h.dtype))


class EngramMem(nn.Module):
    """Engram 风格稀疏 n-gram 查找记忆（learned 表，O(1) 读，参数在表里）。
    每 token 按 n-gram 阶 × heads 做多表哈希取向量，上下文门控加权后注入。"""

    def __init__(self, d, orders=ENG_ORDERS, heads=ENG_HEADS, table=ENG_TABLE, dim=ENG_DIM):
        super().__init__()
        self.orders, self.heads, self.dim, self.table = orders, heads, dim, table
        self.emb = nn.Parameter(torch.randn(len(orders), heads, table, dim) * 0.02)
        primes = [1000003, 1000033, 1000037, 1000039, 1000081, 1000099, 1000117, 1000121]
        self.register_buffer("primes", torch.tensor(primes[:heads], dtype=torch.long))
        self.gate = nn.Linear(d, len(orders) * heads)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.proj = nn.Linear(len(orders) * heads * dim, d, bias=False)
        self.ln = RMSNorm(d)
        self.beta = nn.Parameter(torch.zeros(1))

    def _keys(self, ids):
        B, T = ids.shape
        out = []
        for n in self.orders:
            key = torch.zeros(B, T, self.heads, dtype=torch.long, device=ids.device)
            for j in range(n):
                if j:
                    seg = torch.cat([torch.zeros(B, j, dtype=torch.long, device=ids.device),
                                     ids[:, :T - j]], 1)
                else:
                    seg = ids
                key = (key * self.primes.view(1, 1, -1) + seg.unsqueeze(-1)) % self.table
            out.append(key)
        return out

    def forward(self, ids, h):
        B, T, _ = h.shape
        keys = self._keys(ids)
        embs = []
        for oi, key in enumerate(keys):
            table = self.emb[oi]
            hh = torch.arange(self.heads, device=ids.device).view(self.heads, 1, 1)
            embs.append(table[hh, key.permute(2, 0, 1)].permute(1, 2, 0, 3))
        emb = torch.stack(embs, 1).permute(0, 2, 1, 3, 4)
        g = torch.sigmoid(self.gate(self.ln(h))).view(B, T, len(self.orders), self.heads, 1)
        return self.beta * self.proj((emb * g).reshape(B, T, -1))


class ExpertMLP(nn.Module):
    def __init__(self, d, hid):
        super().__init__()
        self.up = nn.Linear(d, hid, bias=False)
        self.gate = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class MoEBlock(nn.Module):
    """稀疏专家 MLP 块（Qwen4/DeepSeek 风格：softmax top-k 路由，激活算力≈稠密）。"""

    def __init__(self, d, n_exp=N_EXP, topk=TOPK_MOE, exp_hid=EXP_HID):
        super().__init__()
        self.n_exp, self.topk = n_exp, topk
        self.inj = nn.Parameter(torch.zeros(d))
        self.inj_h = nn.Parameter(torch.zeros(d))
        self.ln1 = RMSNorm(d)
        self.router = nn.Linear(d, n_exp, bias=False)
        nn.init.zeros_(self.router.weight)
        self.experts = nn.ModuleList([ExpertMLP(d, exp_hid) for _ in range(n_exp)])
        self.aux = None

    def forward(self, x):
        h = self.ln1(x)
        B, T, d = h.shape
        hf = h.reshape(-1, d)
        logits = self.router(hf)
        top = torch.topk(logits, self.topk, dim=-1)
        w = F.softmax(top.values, dim=-1)
        idx = top.indices
        out = torch.zeros_like(hf)
        for kk in range(self.topk):
            e = idx[:, kk]
            wk = w[:, kk]
            for eid in range(self.n_exp):
                m = e == eid
                if bool(m.any()):
                    out[m] += wk[m].unsqueeze(-1) * self.experts[eid](hf[m])
        probs = F.softmax(logits, dim=-1)
        fr = torch.stack([(idx == eid).float().mean() for eid in range(self.n_exp)])
        self.aux = MOE_AUX * self.n_exp * (fr * probs.mean(0)).sum()
        return x + out.view(B, T, d)


class AttnLocal(nn.Module):
    def __init__(self, d, heads=4, win=ATTN_WIN):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.win = win
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        hh = self.ln(x)
        pad = (-T) % self.win
        if pad:
            hh = F.pad(hh, (0, 0, 0, pad))
        Tp = hh.shape[1]
        C = Tp // self.win
        q, k, v = self.qkv(hh).chunk(3, -1)

        def sp(t):
            return t.view(B, C, self.win, self.h, self.dh).permute(0, 1, 3, 2, 4) \
                .reshape(B * C, self.h, self.win, self.dh)

        y = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), is_causal=True)
        y = y.view(B, C, self.h, self.win, self.dh).permute(0, 1, 3, 2, 4).reshape(B, Tp, -1)
        return self.o(y[:, :T])


class SSFAChunked(nn.Module):
    """显著性 top-k + 固定长度内容注意力（按 query 块打分，不物化 [B,T,T]）。
    键侧使用 prev-token 偏移（归纳头式），显著性只用于选择与可学偏置。"""

    def __init__(self, d, heads=4, k=TOPK, dk=DK, chunk=256, rec=True):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.d = d
        self.k = k
        self.chunk = chunk
        self.use_rec = rec
        self.ln = RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kp = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.qs = nn.Linear(d, dk, bias=False)
        self.ks = nn.Linear(d, dk, bias=False)
        self.slope = nn.Parameter(torch.tensor(-2.0))
        self.sal_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, pos, prev_x, labels=None, want_aux=False):
        if getattr(self, "soft", False) and self.training:
            return self._soft_forward(x, pos, prev_x, labels, want_aux)
        B, T, _ = x.shape
        d = self.d
        hq = self.ln(x)
        ksrc = self.ln(prev_x + pos)
        q = self.q(hq).view(B, T, self.h, self.dh)
        k = self.kp(ksrc).view(B, T, self.h, self.dh)
        v = self.v(hq).view(B, T, self.h, self.dh)
        qs = self.qs(hq)
        ks = self.ks(ksrc)
        dk = qs.shape[-1]
        kk = min(self.k, T)
        slope = F.softplus(self.slope)
        out = torch.zeros(B, T, d, device=x.device, dtype=x.dtype)
        aux_sum, aux_n = x.new_zeros(()), 0
        for s in range(0, T, self.chunk):
            e = min(s + self.chunk, T)
            be = e - s
            sal = (qs[:, s:e] @ ks.transpose(1, 2)) / math.sqrt(dk)
            if self.use_rec:
                idx = torch.arange(T, device=x.device)
                dist = (idx[s:e].view(be, 1) - idx.view(1, T)).clamp(min=0).float()
                sal = sal - slope * dist
            t = torch.arange(s, s + be, device=x.device).view(be, 1)
            i = torch.arange(T, device=x.device).view(1, T)
            valid = i < t
            sal = sal.masked_fill(~valid.unsqueeze(0), -1e9)
            idxk = sal.topk(kk, dim=-1).indices
            bi = torch.arange(B, device=x.device).view(B, 1, 1).expand(B, be, kk)
            kg = k[bi, idxk]
            vg = v[bi, idxk]
            sl = sal.gather(-1, idxk)
            valid_k = sl > -1e8
            qv = q[:, s:e]
            qk = (qv.unsqueeze(2) * kg).sum(-1) / math.sqrt(self.dh)
            scores = qk + self.sal_bias * sl.masked_fill(~valid_k, 0.0).unsqueeze(-1)
            scores = scores.masked_fill(~valid_k.unsqueeze(-1), -1e9)
            w = torch.softmax(scores, dim=2)
            w = w * valid_k.any(-1, keepdim=True).unsqueeze(-1).to(w.dtype)
            out[:, s:e] = (w.unsqueeze(-1) * vg).sum(2).reshape(B, be, d)
            if want_aux and labels is not None:
                lab = labels[:, s:e]
                m = lab >= 0
                if int(m.sum()) > 0:
                    aux_sum = aux_sum + F.cross_entropy(sal[m], lab[m].clamp(min=0), reduction="sum")
                    aux_n += int(m.sum())
        aux = aux_sum / max(1, aux_n) if want_aux else None
        return self.o(out), aux

    def _soft_forward(self, x, pos, prev_x, labels=None, want_aux=False):
        """ASR：可微软 top-k（只在训练时走这里；eval 由 forward 的硬 top-k 路径服务）。
        候选集 = topk(sal.detach())（选择集合不传梯度），权重 = softmax(sal_c/τ + bias)，
        梯度经 softmax 进入 sal 投影。若 self.tp 非空（S1P 的 MID 稠密教师分布），
        同时对教师注意力做 KL 蒸馏（教师分布 detach，只训练学生选择头）。"""
        B, T, _ = x.shape
        d = self.d
        hq = self.ln(x)
        ksrc = self.ln(prev_x + pos)
        q = self.q(hq).view(B, T, self.h, self.dh)
        k = self.kp(ksrc).view(B, T, self.h, self.dh)
        v = self.v(hq).view(B, T, self.h, self.dh)
        qs = self.qs(hq)
        ks = self.ks(ksrc)
        dk = qs.shape[-1]
        self._tstep += 1
        tau = tau_at(self._tstep)
        self.tau_now = tau
        tp = getattr(self, "tp", None)
        lam = dsd_at(self._tstep)[1] if tp is not None else 0.0
        kc = min(SOFT_K, T)
        slope = F.softplus(self.slope)
        out = torch.zeros(B, T, d, device=x.device, dtype=x.dtype)
        aux_sum, aux_n = x.new_zeros(()), 0
        dsum, dn = x.new_zeros(()), 0
        cov_sum, cov_n = 0.0, 0
        idx = torch.arange(T, device=x.device)
        for s in range(0, T, self.chunk):
            e = min(s + self.chunk, T)
            be = e - s
            sal = (qs[:, s:e] @ ks.transpose(1, 2)) / math.sqrt(dk)
            if self.use_rec:
                dist = (idx[s:e].view(be, 1) - idx.view(1, T)).clamp(min=0).float()
                sal = sal - slope * dist
            t = torch.arange(s, s + be, device=x.device).view(be, 1)
            i = idx.view(1, T)
            valid = i < t
            sal = sal.masked_fill(~valid.unsqueeze(0), -1e9)
            idxk = sal.detach().topk(kc, dim=-1).indices
            qv = q[:, s:e]
            # 全 T 打分 + 候选 mask（避免 gather [B,be,kc,H,dh] 大张量；CPU 上 BLAS 更高效）
            qk = torch.einsum("bihd,bjhd->bhij", qv, k) / math.sqrt(self.dh)
            cmask = torch.zeros(B, 1, be, T, dtype=torch.bool, device=x.device)
            cmask.scatter_(3, idxk.view(B, 1, be, kc), True)
            vis = valid.view(1, 1, be, T)
            # ASR：软权重 = 硬路径同一评分 (qk + sal_bias*sl) 在候选集上的 softmax + τ 退火。
            # 注：若字面只取 softmax(sal_c/τ)，则 q/kp 在软路径不参与计算、服务形态 qk 无训练；
            # 故把 qk 并入软权重，保证"训练形态 ≈ 服务形态（候选 256、τ→0.2）"且
            # 梯度仍经 softmax 进入 sal 投影（不再只经 sal_bias）。
            scores = (qk + self.sal_bias * sal.unsqueeze(1)) / tau
            scores = scores.masked_fill(~vis, -1e9).masked_fill(~cmask, -1e9)
            w = torch.softmax(scores, dim=-1)
            has = valid.any(-1).view(1, 1, be, 1)
            w = w * has.to(w.dtype)
            out[:, s:e] = torch.einsum("bhij,bjhd->bihd", w, v).reshape(B, be, d)
            wm = w.mean(1).gather(2, idxk)
            if want_aux and labels is not None:
                lab = labels[:, s:e]
                m = lab >= 0
                if int(m.sum()) > 0:
                    aux_sum = aux_sum + F.cross_entropy(sal[m], lab[m].clamp(min=0), reduction="sum")
                    aux_n += int(m.sum())
            if tp is not None:
                tpc = tp[:, s:e, :].gather(2, idxk)
                ps = tpc.sum(-1)
                m2 = (ps > 1e-6) & valid.any(-1)
                if bool(m2.any()):
                    ps2 = ps.clamp_min(1e-9)
                    logq = torch.log(wm.clamp_min(1e-9))
                    sent = tpc * (torch.log(tpc.clamp_min(1e-12)) - logq)
                    kl = sent.sum(-1) / ps2 - torch.log(ps2)
                    term = kl + LAM_COV * (1.0 - ps)
                    dsum = dsum + term[m2].sum()
                    dn += int(m2.sum())
                    cov_sum += float(ps[m2].sum())
                    cov_n += int(m2.sum())
        aux = aux_sum / max(1, aux_n) if want_aux else None
        self.dloss = lam * (dsum / max(1, dn)) if tp is not None else None
        self.cover = (cov_sum / cov_n) if cov_n else 0.0
        return self.o(out), aux


class GatedLinearAttn(nn.Module):
    """A. GLA：门控线性注意力全局通道（分块向量化，长度 O(T)，状态 O(1)）。
    递归 S_t = sum_{j<=t} alpha^{t-j} k_j^T v_j（每头独立 alpha，多头多尺度），
    读出 r_t = q_t^T S_t / D_t，D_t = sum_{j<=t} alpha^{t-j}（内容无关归一化，
    恒正且 |r| <= max|v|，避免内容型分母过零的数值漂移）。
    分块：块内 alpha 加权因果注意力 + 块间 (q @ S_prev) * alpha^{i+1}；
    pad 到 chunk 整数倍（pad 的 k=0 → 归一化后为 0，不贡献状态）。"""

    def __init__(self, d, heads=4, dk=32, dv=32, chunk=256,
                 alphas=(0.99, 0.999, 0.9999, 0.99999)):
        super().__init__()
        self.h, self.dk, self.dv, self.chunk = heads, dk, dv, chunk
        assert heads == len(alphas)
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, heads * dk, bias=False)
        self.wk = nn.Linear(d, heads * dk, bias=False)
        self.wv = nn.Linear(d, heads * dv, bias=False)
        self.wo = nn.Linear(heads * dv, d, bias=False)
        logits = [math.log(a / (1.0 - a)) for a in alphas]
        self.logit = nn.Parameter(torch.tensor(logits))

    def forward(self, x):
        B, T, _ = x.shape
        hh = self.ln(x)
        q = F.normalize(self.wq(hh).view(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(self.wk(hh).view(B, T, self.h, self.dk), dim=-1)
        v = self.wv(hh).view(B, T, self.h, self.dv)
        alpha = torch.sigmoid(self.logit).clamp(0.5, 1.0 - 1e-6)
        la = torch.log(alpha)
        C = min(self.chunk, T)
        pad = (-T) % C
        if pad:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
        Tp = T + pad
        ar = torch.arange(C, device=x.device).float()
        expo = (ar.view(1, 1, C, 1) - ar.view(1, 1, 1, C)).clamp(min=0)
        keep = (ar.view(C, 1) >= ar.view(1, C)).float().view(1, 1, C, C)
        dec_intra = (alpha.view(1, self.h, 1, 1) ** expo) * keep
        inter_sc = (alpha.view(1, self.h, 1) ** (ar.view(1, 1, C) + 1.0)).permute(0, 2, 1).unsqueeze(-1)
        wk_up = (alpha.view(1, self.h, 1) ** (C - 1.0 - ar.view(1, 1, C))).permute(0, 2, 1).unsqueeze(-1)
        S = torch.zeros(B, self.h, self.dk, self.dv, device=x.device, dtype=torch.float32)
        out = torch.zeros(B, Tp, self.h, self.dv, device=x.device, dtype=torch.float32)
        tg = ar + 1.0
        for s in range(0, Tp, C):
            qc = q[:, s:s + C].float()
            kc = k[:, s:s + C].float()
            vc = v[:, s:s + C].float()
            w = torch.einsum("bihd,bjhd->bhij", qc, kc) * dec_intra
            intra = torch.einsum("bhij,bjhd->bihd", w, vc)
            inter = torch.einsum("bihd,bhde->bihe", qc, S) * inter_sc
            tloc = (tg + s).view(1, 1, C)
            den = (-torch.expm1(tloc * la.view(1, self.h, 1))) / (1.0 - alpha.view(1, self.h, 1))
            out[:, s:s + C] = (intra + inter) / den.permute(0, 2, 1).unsqueeze(-1)
            S = (alpha.view(1, self.h, 1, 1) ** C) * S + \
                torch.einsum("bihd,bihe->bhde", kc * wk_up, vc)
        return self.wo(out[:, :T].reshape(B, T, self.h * self.dv).to(x.dtype))


class GatedLinearAttn2(nn.Module):
    """G2：逐 token、逐头可学衰减的门控线性注意力（与生产 GDN 同族；G1 = 固定 alpha）。
    递归 S_t = sum_{j<=t} exp(H_t-H_j) k_j^T v_j，H_t = 累加 ga_s，ga_s = -softplus(wg(h_s)) <= 0；
    读出 r_t = q_t S_t / den_t，den_t = 1 + exp(ga_t) den_{t-1}（内容无关归一化，与 G1 同口径）。
    块内权重 exp(C_i - C_j)（C 为块内累加，j<=i）恒 <= 1；块间乘 exp(C_i) <= 1 ⇒ 全程无溢出。
    wg 权重置零、偏置设为 inv_softplus(-ln alpha) 时与 G1 数值等价（本地等价性检验用）。"""

    def __init__(self, d, heads=4, dk=64, dv=64, chunk=64,
                 alphas=(0.99, 0.99, 0.999, 0.999)):
        super().__init__()
        self.h, self.dk, self.dv, self.chunk = heads, dk, dv, chunk
        assert heads == len(alphas)
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, heads * dk, bias=False)
        self.wk = nn.Linear(d, heads * dk, bias=False)
        self.wv = nn.Linear(d, heads * dv, bias=False)
        self.wo = nn.Linear(heads * dv, d, bias=False)
        self.wg = nn.Linear(d, heads, bias=True)
        with torch.no_grad():
            inv = [math.log(math.expm1(-math.log(a))) for a in alphas]
            self.wg.bias.copy_(torch.tensor(inv))
            self.wg.weight.zero_()

    def forward(self, x):
        B, T, _ = x.shape
        hh = self.ln(x)
        q = F.normalize(self.wq(hh).view(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(self.wk(hh).view(B, T, self.h, self.dk), dim=-1)
        v = self.wv(hh).view(B, T, self.h, self.dv)
        ga = -F.softplus(self.wg(hh)).transpose(1, 2)              # [B,h,T] <= 0
        a = torch.exp(ga)
        aa = a.transpose(1, 2).unsqueeze(-1)                       # [B,T,h,1]
        den = scan_affine(aa, torch.ones_like(aa)).squeeze(-1)     # [B,T,h] = 1 + a_t den_{t-1}
        den = den.transpose(1, 2)                                  # [B,h,T]
        C = min(self.chunk, T)
        pad = (-T) % C
        if pad:
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            ga = F.pad(ga, (0, pad))
        Tp = T + pad
        ar = torch.arange(C, device=x.device).float()
        keep = (ar.view(C, 1) >= ar.view(1, C)).float().view(1, 1, C, C)
        S = torch.zeros(B, self.h, self.dk, self.dv, device=x.device, dtype=torch.float32)
        out = torch.zeros(B, Tp, self.h, self.dv, device=x.device, dtype=torch.float32)
        for s in range(0, Tp, C):
            qc = q[:, s:s + C].float()
            kc = k[:, s:s + C].float()
            vc = v[:, s:s + C].float()
            cum = torch.cumsum(ga[:, :, s:s + C], dim=2)           # [B,h,C] <= 0
            # 因果区 (i>=j) 逐位不变；未来位先 clamp(max=0) 再 exp，避免 exp(正数) 溢出后
            # 与 keep 的 0 相乘产生 inf*0=NaN（P114b：g9a3_g2 NaN 小模型第一现场）。
            wdec = torch.exp((cum.unsqueeze(-1) - cum.unsqueeze(-2)).clamp(max=0.0)) * keep
            w = torch.einsum("bihd,bjhd->bhij", qc, kc) * wdec
            intra = torch.einsum("bhij,bjhd->bihd", w, vc)
            inter = torch.einsum("bihd,bhde->bihe", qc, S) * \
                torch.exp(cum).permute(0, 2, 1).unsqueeze(-1)
            out[:, s:s + C] = intra + inter
            ww = torch.exp(cum[:, :, -1:] - cum).permute(0, 2, 1).unsqueeze(-1)
            S = torch.exp(cum[:, :, -1:]).unsqueeze(-1) * S + \
                torch.einsum("bihd,bihe->bhde", kc * ww, vc)
        out = out[:, :T] / den.permute(0, 2, 1).unsqueeze(-1)
        return self.wo(out.reshape(B, T, self.h * self.dv).to(x.dtype))


class SlotMem(nn.Module):
    """C. 内容寻址槽记忆：M 个槽值 S[M,D]，可学 key K[M,D]。
    读：a_t = softmax(q_t K^T / sqrt(D))，r_t = a_t @ S_{t-1}；
    写：S_t = dec*S_{t-1} + (g_t a_t)^T (x_t Wv)，dec 可学（sigmoid，init 0.99），
    写门 g_t = sigmoid(wm * mismatch_t + wx·x_t + b)，mismatch_t = 1 - cos(Wr x_t, r_t)。
    分块向量化（状态 [M,D]）：读严格用 "含当前 token 写入之前" 的状态（块内 j<i）；
    写门 mismatch 用块首状态 S_prev 的近似读（因果且块内可并行），注释即偏差来源。"""

    def __init__(self, d, m=64, chunk=256, dec=0.99):
        super().__init__()
        self.m, self.chunk = m, chunk
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wr = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.key = nn.Parameter(torch.randn(m, d) * 0.02)
        self.log_dec = nn.Parameter(torch.tensor(math.log(dec / (1.0 - dec))))
        self.wm = nn.Parameter(torch.tensor(1.0))
        self.wx = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.wx.weight)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        B, T, Dd = x.shape
        hh = self.ln(x)
        q = self.wq(hh) / math.sqrt(Dd)
        a = torch.softmax(q @ self.key.t(), dim=-1)
        u = self.wv(hh)
        dec = torch.sigmoid(self.log_dec).clamp(0.5, 0.9999)
        C = min(self.chunk, T)
        pad = (-T) % C
        if pad:
            a = F.pad(a, (0, 0, 0, pad))
            u = F.pad(u, (0, 0, 0, pad))
            hh = F.pad(hh, (0, 0, 0, pad))
        Tp = T + pad
        ar = torch.arange(C, device=x.device).float()
        dec_i = (dec ** ar).view(1, C, 1)
        expo = (ar.view(C, 1) - 1.0 - ar.view(1, C)).clamp(min=0)
        dec_in = (dec ** expo) * (ar.view(C, 1) > ar.view(1, C)).float()
        dec_in = dec_in.view(1, C, C)
        S = torch.zeros(B, self.m, Dd, device=x.device, dtype=torch.float32)
        out = torch.zeros(B, Tp, Dd, device=x.device, dtype=torch.float32)
        for s in range(0, Tp, C):
            ac = a[:, s:s + C].float()
            uc = u[:, s:s + C].float()
            hc = hh[:, s:s + C].float()
            r_g = torch.einsum("bim,bmd->bid", ac, S) * dec_i
            mm = 1.0 - F.cosine_similarity(self.wr(hc), r_g, dim=-1)
            g = torch.sigmoid(self.wm * mm + self.wx(hc).squeeze(-1) + self.bias)
            A = torch.einsum("bim,bjm->bij", ac, ac) * dec_in * g.unsqueeze(1)
            intra = torch.einsum("bij,bjd->bid", A, uc)
            inter = torch.einsum("bim,bmd->bid", ac, S) * dec_i
            out[:, s:s + C] = intra + inter
            wj = (dec ** (C - 1.0 - ar)) * g
            S = (dec ** C) * S + torch.einsum("bim,bid->bmd", ac * wj.unsqueeze(-1), uc)
        return self.wo(out[:, :T].to(x.dtype))


class SummaryAttn(nn.Module):
    """D. MSA：多尺度摘要全局注意力。对 h=ln(x) 做 C1=32 / C2=128 的均值池化摘要
    （严格因果：位置 i 只能看 "已完整结束" 的摘要块，块结束位置 <= i），
    q=Wq(h) 在两级摘要上做因果注意力（可学距离 bias -softplus(slope)*dist），
    两级输出按可学门控相加后 Wo。参数 ~0.39M。"""

    def __init__(self, d, heads=4, c1=32, c2=128):
        super().__init__()
        self.h, self.dh, self.c1, self.c2 = heads, d // heads, c1, c2
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk1 = nn.Linear(d, d, bias=False)
        self.wv1 = nn.Linear(d, d, bias=False)
        self.wk2 = nn.Linear(d, d, bias=False)
        self.wv2 = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.slope = nn.Parameter(torch.tensor(-2.0))
        self.g1 = nn.Parameter(torch.tensor(0.0))
        self.g2 = nn.Parameter(torch.tensor(0.0))

    def _pool(self, h, c):
        B, T, Dd = h.shape
        n = (T + c - 1) // c
        if n * c > T:
            h = F.pad(h, (0, 0, 0, n * c - T))
        return h.view(B, n, c, Dd).mean(2)

    def _attend(self, q, sm, wk, wv, c):
        B, T, H, dh = q.shape
        k = wk(sm).view(B, -1, H, dh)
        v = wv(sm).view(B, -1, H, dh)
        n = k.shape[1]
        end = torch.arange(n, device=q.device).view(1, n) * c + c - 1
        tv = torch.arange(T, device=q.device).view(T, 1)
        vis = end <= tv
        dist = (tv - end).clamp(min=0).float()
        bias = -F.softplus(self.slope) * dist
        sc = torch.einsum("bthd,bnhd->bhtn", q, k) / math.sqrt(dh) + bias.view(1, 1, T, n)
        sc = sc.masked_fill(~vis.view(1, 1, T, n), -1e9)
        w = torch.softmax(sc, dim=-1) * vis.view(1, 1, T, n).to(sc.dtype)
        return torch.einsum("bhtn,bnhd->bthd", w, v)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.ln(x)
        q = self.wq(h).view(B, T, self.h, self.dh)
        o1 = self._attend(q, self._pool(h, self.c1), self.wk1, self.wv1, self.c1)
        o2 = self._attend(q, self._pool(h, self.c2), self.wk2, self.wv2, self.c2)
        mix = torch.sigmoid(self.g1) * o1 + torch.sigmoid(self.g2) * o2
        return self.wo(mix.reshape(B, T, -1).to(x.dtype))


class ScaffoldAttn(nn.Module):
    """E. DSD 稠密教师脚手架：pre-norm 4 头因果全注意力（无 RoPE），每层一个，
    训练期 x = x + tw * scaffold(x)（tw 按课程 1→0），eval 服务形态完全不用。"""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln(x)).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class LedgerAttn(nn.Module):
    """Ledger 稀疏注意力层：pre-norm 4 头（无 RoPE，结构照 ScaffoldAttn）。
    mode='attn' → 全因果全注意力（2 层对照）；其它 → 用 bool 可见性掩码 vis[B,T,T]（True=可读）。"""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, vis=None, mode="led"):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln(x)).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        if mode == "attn" or vis is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=vis.unsqueeze(1))
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class MidDenseAttn(nn.Module):
    """E. DSD 的 MID 稠密教师：与 SSFA 同 key 源（prev_x 平移 + 可学位置 + recency bias），
    4 头全因果注意力。返回 (out, p)；p 已 detach，只用于蒸馏学生选择头，
    教师自身由 out 的残差注入（inj_teacher，零初始化）经 LM loss 训练。"""

    def __init__(self, d, heads=4, rec=True):
        super().__init__()
        self.h, self.dh, self.use_rec = heads, d // heads, rec
        self.ln = RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.kp = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.slope = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, pos, prev_x):
        B, T, _ = x.shape
        hq = self.ln(x)
        ks = self.ln(prev_x + pos)
        q = self.q(hq).view(B, T, self.h, self.dh).transpose(1, 2)
        k = self.kp(ks).view(B, T, self.h, self.dh).transpose(1, 2)
        v = self.v(hq).view(B, T, self.h, self.dh).transpose(1, 2)
        sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dh)
        if self.use_rec:
            idx = torch.arange(T, device=x.device)
            dist = (idx.view(1, T) - idx.view(T, 1)).clamp(min=0).float()
            sc = sc - F.softplus(self.slope) * dist.view(1, 1, T, T)
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        sc = sc.masked_fill(~causal.view(1, 1, T, T), -1e9)
        p = torch.softmax(sc, dim=-1)
        out = self.o(torch.matmul(p, v).transpose(1, 2).reshape(B, T, -1))
        # 蒸馏用头平均分布（valid: 各头和=1 → 均值仍是分布，且与学生 sal 的单头选择可比）
        return out, p.mean(1).detach()


class DAMRead(nn.Module):
    """S1R：DAM 深读记忆。状态写仍浅（StateMix A / holo 状态不动），但每层用自己的深层
    表示查同一份 holo 状态：q_l = Wq_l·ln(h_l)（d→dc）→ r_l = q_l^T S_{t-1}（dc×dv）
    → out_l = Wo_l·r_l（dv→d）→ 对角向量门 g_l = σ(wg_l ⊙ ln h_l) → x += g_l ⊙ out_l。
    replace 模式替换原 b.inj_h*R 标量注入（HK_DAM_MODE=add 可消融）。
    对 gate 用对角形式（P93 的 +2.2~2.8% 预算按 d·dc+dc·dv+dv·d≈35K MAC/层计，满秩 Wg 会多 +65K）。"""

    def __init__(self, d, dc, dv):
        super().__init__()
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, dc, bias=False)
        self.wo = nn.Linear(dv, d, bias=False)
        self.wg = nn.Parameter(torch.zeros(d))

    def forward(self, h, SP):
        hh = self.ln(h)
        q = self.wq(hh)
        r = torch.einsum("btd,btdv->btv", q, SP)
        return torch.sigmoid(self.wg * hh) * self.wo(r)


class FullStateMat(nn.Module):
    """S1Y：FSM 全秩状态矩阵 H∈R^{dk×dv}（dk=128,dv=64，容量 8192 ≈ holo 的 2.7x）。
    浅层一次算 q,k=x0Wq/x0Wk（L2 归一化）、v=x0Wv；H_t = αH_{t-1} + k_t v_t^T（α 可学，init 0.999），
    归一化读出 r_t = q_t^T H_t / D_t，D_t = Σ_{j<=t} α^{t-j}（内容无关、恒正；不用朴素 delta，
    S1D 已证 4.76 有害）。分块：块内 (qk^T ⊙ α^{i-j} ⊙ causal)@v + 块间 (q ⊙ α^{i+1})@H_prev。"""

    def __init__(self, d, dk=128, dv=64, chunk=256, alpha=0.999):
        super().__init__()
        self.dk, self.dv, self.chunk = dk, dv, chunk
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, dk, bias=False)
        self.wk = nn.Linear(d, dk, bias=False)
        self.wv = nn.Linear(d, dv, bias=False)
        self.wo = nn.Linear(dv, d, bias=False)
        self.log_a = nn.Parameter(torch.tensor(math.log(alpha / (1.0 - alpha))))

    def forward(self, x):
        B, T, _ = x.shape
        h = self.ln(x)
        q = F.normalize(self.wq(h), dim=-1)
        k = F.normalize(self.wk(h), dim=-1)
        v = self.wv(h)
        a = torch.sigmoid(self.log_a).clamp(0.5, 1.0 - 1e-6)
        la = torch.log(a)
        C = min(self.chunk, T)
        pad = (-T) % C
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
        Tp = T + pad
        ar = torch.arange(C, device=x.device).float()
        keep = (ar.view(C, 1) >= ar.view(1, C)).float()
        dec = (a ** (ar.view(C, 1) - ar.view(1, C)).clamp(min=0)) * keep
        inter_sc = (a ** (ar + 1.0)).view(1, C, 1)
        wk_up = (a ** (C - 1.0 - ar)).view(1, C, 1)
        H = torch.zeros(B, self.dk, self.dv, device=x.device, dtype=torch.float32)
        out = torch.zeros(B, Tp, self.dv, device=x.device, dtype=torch.float32)
        for s in range(0, Tp, C):
            qc = q[:, s:s + C].float()
            kc = k[:, s:s + C].float()
            vc = v[:, s:s + C].float()
            w = (qc @ kc.transpose(1, 2)) * dec
            inter = (qc * inter_sc) @ H
            tl = (s + ar + 1.0).view(1, C, 1)
            den = (-torch.expm1(tl * la)) / (1.0 - a)
            out[:, s:s + C] = (w @ vc + inter) / den
            H = (a ** C) * H + (kc * wk_up).transpose(1, 2) @ vc
        return self.wo(out[:, :T].to(x.dtype))


class FHP(nn.Module):
    """S1O：FHP 未来隐状态预测辅助目标（仅训练期生效，不改变服务形态）。
    L_fhp = 0.1 * mean_k MSE(Proj_k(h_t), stopgrad(RMS(h_{t+k})))，k∈{2,4}。"""

    def __init__(self, d, ks=(2, 4), w=0.1):
        super().__init__()
        self.ks, self.w = ks, w
        self.proj = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in ks])

    def forward(self, h):
        hn = h / torch.sqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
        tot = h.new_zeros(())
        for kk, p in zip(self.ks, self.proj):
            tgt = hn[:, kk:, :].detach()
            tot = tot + F.mse_loss(p(h[:, :-kk, :]), tgt)
        return self.w * tot / len(self.ks)


class PLEMem(nn.Module):
    """S1PLE：Gemma4/Qwen4 风格 per-layer embedding（v1 仅 token 表，无 n-gram 哈希）。
    table[V, L*32] 可学；proj_all: L*32→D；proj_l: 32→D；
    每层注入 (proj_all(row) + proj_l(v_l)) / √2（表+投影各半），经零初始化门 inj_ple 逐层加到 hidden。"""

    def __init__(self, d, vocab, layers, pd=32):
        super().__init__()
        self.layers, self.pd = layers, pd
        self.table = nn.Parameter(torch.randn(vocab, layers * pd) * 0.02)
        self.proj_all = nn.Linear(layers * pd, d, bias=False)
        self.proj_l = nn.ModuleList([nn.Linear(pd, d, bias=False) for _ in range(layers)])

    def forward(self, ids):
        row = self.table[ids]
        return self.proj_all(row), row.view(*row.shape[:-1], self.layers, self.pd)


class AttnRes(nn.Module):
    """S1AR：AttnRes 残差聚合（每 2 层为一块）。块首用可学 query 对已 banked 的层输出做
    softmax 注意力聚合，替代均匀残差累加；S1AR_C 为等容量对照（权重恒均匀，q 保留但不参与）。"""

    def __init__(self, d, n, uniform=False):
        super().__init__()
        self.uniform = uniform
        self.q = nn.Parameter(torch.randn(n, d) * 0.02)

    def forward(self, banks, bi):
        st = torch.stack(banks, 0)
        if self.uniform:
            return st.mean(0)
        sc = (st * self.q[bi].view(1, 1, -1)).sum(-1) / math.sqrt(st.shape[-1])
        w = torch.softmax(sc, dim=0)
        return (w.unsqueeze(-1) * st).sum(0)


class SWAMix(nn.Module):
    """层型混合 S 型：滑动窗口因果注意力（窗口 128）。查询块 [s,e) 只对 key [s-w+1, e) 做
    掩码注意力，成本 ≈ 2w/query，比全注意力省 ~4x。"""

    def __init__(self, d, heads=4, win=128):
        super().__init__()
        self.h, self.dh, self.win = heads, d // heads, win
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln(x)).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        out = torch.zeros(B, self.h, T, self.dh, device=x.device, dtype=x.dtype)
        w = self.win
        for s in range(0, T, w):
            e = min(s + w, T)
            k0 = max(0, s - w + 1)
            kp = torch.arange(k0, e, device=x.device)
            qp = torch.arange(s, e, device=x.device)
            mask = kp.view(1, -1) <= qp.view(-1, 1)
            out[:, :, s:e] = F.scaled_dot_product_attention(
                q[:, :, s:e], k[:, :, k0:e], v[:, :, k0:e], attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


class MixLayer(nn.Module):
    """层型混合（HK_LAYERMIX）：每层 = 序列混合器 + 门控 FFN。
    PAT 字母：G=GDN-v1（chunked 门控线性注意力近似，chunk=64/head_dim=64/q,k L2 norm/先衰减后写，
    尚未实现 delta-rule WY 纠错与 depthwise conv），S=SWA(win128)，A=全因果注意力，F=无混合器（仅 FFN）。"""

    def __init__(self, d, hid, kind):
        super().__init__()
        self.kind = kind
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.up = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        self.gate = nn.Linear(d, hid, bias=False)
        if kind == "G":
            gcls = GatedLinearAttn2 if GDN2 else GatedLinearAttn
            self.mix = gcls(d, heads=4, dk=64, dv=64, chunk=64,
                            alphas=(0.99, 0.99, 0.999, 0.999))
        elif kind == "S":
            self.mix = SWAMix(d)
        elif kind == "A":
            self.mix = ScaffoldAttn(d)
        else:
            self.mix = None

    def forward(self, x):
        if self.mix is not None:
            x = x + self.mix(self.ln1(x))
        h = self.ln2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


def rope_cache(T, dh, device=torch.device("cpu"), base=10000.0):
    half = dh // 2
    inv = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(T, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    c = cos[: x.shape[2]].view(1, 1, x.shape[2], -1)
    s = sin[: x.shape[2]].view(1, 1, x.shape[2], -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class TBlock(nn.Module):
    """标准 pre-norm Transformer 块（RoPE MHA + 门控 MLP）。"""

    def __init__(self, d, hid, heads=4):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.ln1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = RMSNorm(d)
        self.up = nn.Linear(d, hid, bias=False)
        self.gate = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(y.transpose(1, 2).reshape(B, T, -1))
        h = self.ln2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class Block(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.gate = nn.Linear(d, hidden, bias=False)
        self.inj = nn.Parameter(torch.zeros(d))
        self.inj_h = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        h = self.ln1(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.norm = RMSNorm(D)
        if LAYERMIX:
            self.pos = nn.Parameter(torch.zeros(SEQ, D))
            nn.init.normal_(self.pos, std=0.02)
            self.blocks = nn.ModuleList([MixLayer(D, HID, t) for t in PAT])
            return
        if TRANS:
            self.blocks = nn.ModuleList([TBlock(D, HID) for _ in range(LAYERS)])
            cos, sin = rope_cache(SEQ, D // 4)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)
            return
        self.pos = nn.Parameter(torch.zeros(SEQ, D))
        nn.init.normal_(self.pos, std=0.02)
        self.bos = nn.Parameter(torch.zeros(1, D))
        nn.init.normal_(self.bos, std=0.02)
        self.ln0 = RMSNorm(D)
        self.mix = StateMix(D)
        if HOLO:
            if ARM in ("S1", "F1"):
                self.holo = HoloMem(D)
            elif DELTA:
                self.holo = HoloDelta(D)
            elif MTS:
                self.holo = HoloMulti(D)
            else:
                self.holo = HoloScan(D)
        if ENGRAM:
            self.engr = EngramMem(D)
            self.inj_e = nn.Parameter(torch.zeros(LAYERS, D))
        if LOCAL_ON:
            self.attn = AttnLocal(D)
            self.inj_att = nn.Parameter(torch.zeros(D))
        if SSFA_ON:
            self.ssfa = SSFAChunked(D)
            self.inj_ssfa = nn.Parameter(torch.zeros(D))
        if MOE:
            self.blocks = nn.ModuleList([MoEBlock(D) for _ in range(LAYERS)])
        else:
            self.blocks = nn.ModuleList([Block(D, HID) for _ in range(LAYERS)])
        # ---- 新架构臂模块（旧臂：这些 if 全为 False，不建模块、不消耗 RNG）----
        self._step = 0
        if SSFA_ON:
            self.ssfa.soft = SOFT_TOPK
            self.ssfa._tstep = 0
            self.ssfa.tp = None
            self.ssfa.dloss = None
            self.ssfa.cover = 0.0
            self.ssfa.tau_now = TAU_HI
        if GLA_ON:
            self.gla = GatedLinearAttn(D)
            self.inj_g = nn.Parameter(torch.zeros(LAYERS, D))
        if SLOT_ON:
            self.slot = SlotMem(D)
            self.inj_s = nn.Parameter(torch.zeros(LAYERS, D))
        if MSA_ON:
            self.msa = SummaryAttn(D)
            self.inj_msa = nn.Parameter(torch.zeros(D))
        if SCAFFOLD_ON:
            self.scaffolds = nn.ModuleList([ScaffoldAttn(D) for _ in range(LAYERS)])
            self.mid_teacher = MidDenseAttn(D)
            self.inj_teacher = nn.Parameter(torch.zeros(D))
            self.dsd_tw = 0.0
            self.dsd_lam = 0.0
        if DAM_ON:
            self.dam = nn.ModuleList([DAMRead(D, DC, 32) for _ in range(LAYERS)])
        if FSM_ON:
            self.fsm = FullStateMat(D)
            self.inj_f = nn.Parameter(torch.zeros(LAYERS, D))
        if FHP_ON:
            self.fhp = FHP(D)
        if IG_ON:
            self.ig_gate = nn.Parameter(torch.ones(LAYERS, 4))
        if AC_ON:
            self.ac_w = nn.Linear(D, 1, bias=True)
            nn.init.zeros_(self.ac_w.weight)
            nn.init.zeros_(self.ac_w.bias)
            self.ac_logit = None
        if PLE_ON:
            self.ple = PLEMem(D, V, LAYERS)
            self.inj_ple = nn.Parameter(torch.zeros(LAYERS, D))
        if AR_ON:
            self.attnres = AttnRes(D, max(1, LAYERS // 2 - 1), uniform=AR_UNIFORM)
        if LEDGER_ON:
            # 只在 S1CL 时建：旧臂不消耗 RNG，参数/随机初始化完全不变
            self.ledger = nn.ModuleList([LedgerAttn(D) for _ in LED_AT])
            self.inj_led = nn.Parameter(torch.zeros(len(LED_AT), D))

    def forward(self, idx, ret_reps=False, labels=None):
        global HOLO_SCALE
        B, T = idx.shape
        x = self.emb(idx)
        if LAYERMIX:
            x = x + self.pos[:T]
            for b in self.blocks:
                x = b(x)
            h = self.norm(x)
            lg = h @ self.emb.weight.t()
            if ret_reps:
                return None, None, None, h, lg
            return (lg, None)
        if TRANS:
            cos = self.rope_cos[:T]
            sin = self.rope_sin[:T]
            for b in self.blocks:
                x = b(x, cos, sin)
            h = self.norm(x)
            lg = h @ self.emb.weight.t()
            if ret_reps:
                return None, None, None, h, lg
            return lg
        x0 = self.ln0(x)
        if self.training:
            self._step += 1
        if MFA:
            if HOLO_FORCE is not None:
                HOLO_SCALE = HOLO_FORCE
            elif HOLO_CONST is not None:
                HOLO_SCALE = HOLO_CONST
            elif self.training:
                HOLO_SCALE = holo_scale_at(self._step)
            else:
                HOLO_SCALE = 0.0
        TW_NOW, LAM_D_NOW = 0.0, 0.0
        if SCAFFOLD_ON and self.training:
            TW_NOW, LAM_D_NOW = dsd_at(self._step)
            self.dsd_tw, self.dsd_lam = TW_NOW, LAM_D_NOW
        GB = None
        if IG_ON:
            GB = torch.from_numpy(ig_buckets(idx.cpu().numpy())).to(idx.device)
        PALL, PL = None, None
        if PLE_ON:
            PALL, PL = self.ple(idx)
        if AC_ON:
            self.ac_logit = self.ac_w(x0).squeeze(-1)
        G = None
        if GLA_ON:
            G = self.gla(x0)
        S = None
        if SLOT_ON:
            S = self.slot(x0)
        A = self.mix(x0)
        R = None
        if HOLO:
            pid = torch.cat([torch.zeros_like(idx[:, :1]), idx[:, :-1]], 1)
            R = self.holo(x0, pid)
        SP = None
        if DAM_ON:
            SP = self.holo.states(x0, pid)
        F = None
        if FSM_ON:
            F = self.fsm(x0)
        E = None
        if ENGRAM:
            E = self.engr(idx, x0)
        HF = None
        if R is not None:
            if IG_ON:
                HF = [HOLO_SCALE * self.ig_gate[i][GB].unsqueeze(-1) for i in range(LAYERS)]
            elif AC_ON:
                HF = [HOLO_SCALE * self.ac_logit.unsqueeze(-1)] * LAYERS
            else:
                HF = [HOLO_SCALE * HOLO_INJ] * LAYERS
        banks = []
        aux_ssfa = None
        aux_moe = 0.0
        prev = None
        if SSFA_ON or LOCAL_ON:
            prev = torch.cat([self.bos.expand(B, 1, D), x[:, :-1]], 1)
        LV = ledger_vis(idx, LED_MODE, LED_W) if (LEDGER_ON and LED_MODE != "attn") else None
        for i, b in enumerate(self.blocks):
            if AR_ON and i % 2 == 0 and i > 0:
                x = self.attnres(banks, i // 2 - 1)
            if PLE_ON:
                x = x + self.inj_ple[i] * ((PALL + self.ple.proj_l[i](PL[:, :, i])) / math.sqrt(2.0))
            if SCAFFOLD_ON and TW_NOW > 0.0:
                x = x + TW_NOW * self.scaffolds[i](x)
            if i == MID:
                if SCAFFOLD_ON:
                    if TW_NOW > 0.0:
                        t_out, t_p = self.mid_teacher(x, self.pos[:T], prev)
                        x = x + TW_NOW * self.inj_teacher * t_out
                        self.ssfa.tp = t_p
                    else:
                        self.ssfa.tp = None
                if LOCAL_ON:
                    x = x + self.inj_att * self.attn(x)
                if SSFA_ON:
                    o_s, aux_ssfa = self.ssfa(x, self.pos[:T], prev, labels=labels,
                                              want_aux=(labels is not None))
                    x = x + self.inj_ssfa * o_s
                    if SCAFFOLD_ON:
                        self.ssfa.tp = None
                if MSA_ON:
                    x = x + self.inj_msa * self.msa(x)
            x = x + b.inj * A
            if GLA_ON:
                x = x + self.inj_g[i] * G
            if SLOT_ON:
                x = x + self.inj_s[i] * S
            if FSM_ON:
                x = x + self.inj_f[i] * F
            if DAM_ON:
                x = x + self.dam[i](x, SP)
            if R is not None:
                x = x + (b.inj_h * HF[i]) * R
            if E is not None:
                x = x + self.inj_e[i] * E
            x = b(x)
            if LEDGER_ON:
                # 必须在 x = b(x) 之后注入：同层不同层不依赖 b 内部插入顺序
                for kk, at in enumerate(LED_AT):
                    if i == at:
                        x = x + self.inj_led[kk] * self.ledger[kk](x, LV, LED_MODE)
            if AR_ON:
                banks.append(x)
            if MOE and b.aux is not None:
                aux_moe = aux_moe + b.aux
        h = self.norm(x)
        lg = h @ self.emb.weight.t()
        if ret_reps:
            return A, R, E, h, lg
        aux = None
        if aux_ssfa is not None:
            aux = LAM_AUX * aux_ssfa
        if SCAFFOLD_ON:
            d = getattr(self.ssfa, "dloss", None)
            if d is not None:
                aux = d if aux is None else aux + d
        if FHP_ON and labels is not None:
            fa = self.fhp(h)
            aux = fa if aux is None else aux + fa
        if MOE:
            aux = aux_moe if aux is None else aux + aux_moe
        return lg, aux


def lr_at(step):
    if step < WARM:
        return LR * (step + 1) / WARM
    if SCHED == "wsd":
        ws = int(0.9 * STEPS)
        if step < ws:
            return LR
        q = min(1.0, (step - ws) / max(1, STEPS - ws))
        return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * q))
    q = min(1.0, (step - WARM) / max(1, STEPS - WARM))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * q))


def get_batch(toks, idxs):
    xs = np.empty((len(idxs), SEQ + 1), dtype=np.int64)
    for j, i in enumerate(idxs):
        xs[j] = toks[i:i + SEQ + 1]
    t = torch.from_numpy(xs)
    return t[:, :-1].to(DEVICE), t[:, 1:].to(DEVICE)

# ---- checkpoint / resume（HK_CKPT + HK_RESUME=1）----
def _rng_state():
    import random
    st = {"np": np.random.get_state(), "py": random.getstate(),
          "torch": torch.get_rng_state()}
    if DEVICE.startswith("cuda"):
        st["cuda"] = torch.cuda.get_rng_state(DEVICE)
    return st


def _set_rng_state(st):
    import random
    np.random.set_state(st["np"])
    random.setstate(st["py"])
    tr = st["torch"]
    torch.set_rng_state(tr.cpu() if torch.is_tensor(tr) else torch.ByteTensor(list(tr)))
    if DEVICE.startswith("cuda") and "cuda" in st:
        cr = st["cuda"]
        torch.cuda.set_rng_state(cr.cpu() if torch.is_tensor(cr) else torch.ByteTensor(list(cr)))


def save_ckpt(path, model, opt, step, best, best_step, elapsed, best_extra=None,
              ema=None, ema_k=0):
    global _T_TRAIN
    sd = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
          "rng_state": _rng_state(), "best_val": best, "best_step": best_step,
          "elapsed": elapsed, "best_extra": best_extra,
          "train_elapsed": time.time() - _T_TRAIN}
    # EMA shadow：HK_EMA=1 时为 {name: tensor}；关闭时为 None（旧 ckpt 无该字段，读侧用 .get 回退）
    sd["ema"] = ema
    sd["ema_k"] = ema_k
    tmp = path + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, path)
    log("[ckpt] saved step=%d best=%.5f -> %s (%.1f MB)" % (
        step, best, path, os.path.getsize(path) / 1e6))


def load_ckpt(path, model, opt):
    sd = torch.load(path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(sd["model"])
    opt.load_state_dict(sd["opt"])
    _set_rng_state(sd["rng_state"])
    log("[ckpt] resume step=%d best=%.5f from %s ema=%s ema_k=%s" % (
        sd["step"], sd["best_val"], path,
        "present" if sd.get("ema") is not None else "absent", sd.get("ema_k", "-")))
    return sd


@torch.no_grad()
def ema_build(model, shadow=None, decay=0.999):
    """建/重建 EMA shadow：与 model 可训练参数一一对应（名字对齐，float32 存储）。
    shadow 为 None 或与当前参数形状不符的条目 → 用当前参数初始化（k 计数从 1 起，含初值）。"""
    out = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        src = None if shadow is None else shadow.get(n)
        if src is not None and torch.is_tensor(src) and tuple(src.shape) == tuple(p.shape):
            out[n] = src.detach().to(device=p.device, dtype=torch.float32).clone()
        else:
            out[n] = p.detach().to(torch.float32).clone()
    return out


@torch.no_grad()
def ema_update(model, shadow, k, decay=0.999):
    """一步 EMA：d = min(decay, (1+k)/(10+k))；shadow = d*shadow + (1-d)*p。返回新的 k。"""
    d = min(decay, (1.0 + k) / (10.0 + k))
    a = 1.0 - d
    seen = 0
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        s = shadow.get(n)
        if s is None or s.shape != p.shape:
            s = shadow[n] = p.detach().to(torch.float32).clone()
        s.mul_(d).add_(p.detach().to(torch.float32), alpha=a)
        seen += 1
    return k + 1


@torch.no_grad()
def ema_swap_in(model, shadow):
    """临时把 shadow 换进模型参数，返回原参数的备份（供 ema_swap_out 还原）。
    只 swap 参与 EMA 的可训练参数；无 shadow 的参数不动。"""
    backup = {}
    for n, p in model.named_parameters():
        s = shadow.get(n) if shadow is not None else None
        if s is None or s.shape != p.shape:
            continue
        backup[n] = p.detach().clone()
        p.data.copy_(s.to(dtype=p.dtype, device=p.device))
    return backup


@torch.no_grad()
def ema_swap_out(model, backup):
    if not backup:
        return
    for n, p in model.named_parameters():
        b = backup.get(n)
        if b is None or b.shape != p.shape:
            continue
        p.data.copy_(b.to(dtype=p.dtype, device=p.device))


@torch.no_grad()
def evaluate_ema(model, toks, hi, shadow):
    """用 EMA 权重评估：swap in -> evaluate -> swap out（同时还原 .train() 状态）。
    shadow 为空（EMA 未启用/尚未生效）时退化为按当前参数评估，返回 eval_with 标记。"""
    if not shadow:
        return evaluate(model, toks, hi) + ("raw",)
    was_training = model.training
    backup = ema_swap_in(model, shadow)
    try:
        out = evaluate(model, toks, hi)
    finally:
        ema_swap_out(model, backup)
        model.train(was_training)
    return out + ("ema",)


def suffix_labels_np(ids):
    """lab[b,t] = 最近的 i<t 使 ids[b,i-1]==ids[b,t-1]；无则 -1"""
    B, T = ids.shape
    lab = np.full((B, T), -1, dtype=np.int64)
    rows = ids.tolist()
    for b in range(B):
        last = {}
        row = rows[b]
        for t in range(1, T):
            key = row[t - 1]
            if key in last:
                lab[b, t] = last[key]
            last[key] = t
    return lab


@torch.no_grad()
def evaluate(model, toks, hi):
    model.eval()
    tot, n = 0.0, 0
    rng = np.random.default_rng(7)
    pos = np.zeros(3)
    posn = np.zeros(3)
    buc = {"le64": [0, 0], "65_256": [0, 0], "gt256": [0, 0]}
    for _ in range(8):
        idxs = rng.integers(0, hi, size=BS)
        x, y = get_batch(toks, idxs)
        out = model(x)
        lg = out[0] if isinstance(out, tuple) else out
        ls = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="none").view(BS, SEQ)
        tot += float(ls.sum())
        n += y.numel()
        for j, (lo, hh) in enumerate(((0, 64), (64, 192), (192, SEQ))):
            pos[j] += float(ls[:, lo:hh].mean())
            posn[j] += 1
        lab = suffix_labels_np(x.cpu().numpy())
        m = torch.from_numpy(lab[:, 1:] >= 0).to(DEVICE)
        pred = lg[:, :-1].argmax(-1)
        lab_t = torch.from_numpy(lab[:, 1:]).to(DEVICE)
        copy_tok = x.gather(1, lab_t.clamp(min=0))
        hit = (pred == copy_tok) & m
        tpos = torch.arange(1, SEQ, device=DEVICE).view(1, -1)
        dist = tpos - lab_t.clamp(min=0)
        for name, mask in (("le64", m & (dist <= 64)),
                           ("65_256", m & (dist > 64) & (dist <= 256)),
                           ("gt256", m & (dist > 256))):
            buc[name][0] += int((hit & mask).sum())
            buc[name][1] += int(mask.sum())
    model.train()
    cp = {k: (round(v[0] / v[1], 4) if v[1] else None) for k, v in buc.items()}
    cp_n = {k: v[1] for k, v in buc.items()}
    return tot / max(1, n), [float(v / posn[j]) for j, v in enumerate(pos)], cp, cp_n


def eval_diag(model, toks, hi):
    """MFA 诊断：强制 HOLO_SCALE=1 的评估（不参与 best，用来对比退火/移除效果）。"""
    global HOLO_FORCE
    HOLO_FORCE = 1.0
    try:
        out = evaluate(model, toks, hi)
    finally:
        HOLO_FORCE = None
    return out


@torch.no_grad()
def collect(model, toks, hi, n_seq=128):
    reps = {"A": [], "R": [], "E": [], "h": []}
    ids = []
    rng = np.random.default_rng(0)
    for s in range(0, n_seq, 16):
        bs = min(16, n_seq - s)
        idxs = rng.integers(0, hi, size=bs)
        x, _ = get_batch(toks, idxs)
        A, R, E, h, _ = model(x, ret_reps=True)
        if A is not None:
            reps["A"].append(A)
        reps["h"].append(h)
        if R is not None:
            reps["R"].append(R)
        if E is not None:
            reps["E"].append(E)
        ids.append(x)
    return ({k: torch.cat(v, 0) for k, v in reps.items() if v}, torch.cat(ids, 0))


def probe(reps, ids, d, epochs=4, lr=3e-3):
    B, T, Dd = reps.shape
    x = reps[:, d:, :].reshape(-1, Dd)
    y = ids[:, :-d].reshape(-1)
    idx = torch.randperm(x.shape[0])[:N_SAMPLES]
    x, y = x[idx], y[idx]
    lin = nn.Linear(Dd, V)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    bs = 4096
    for ep in range(epochs):
        perm = torch.randperm(len(x))
        for s in range(0, len(x), bs):
            j = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(lin(x[j]), y[j]).backward()
            opt.step()
    with torch.no_grad():
        acc = 0
        for s in range(0, len(x), bs):
            j = torch.arange(s, min(s + bs, len(x)))
            acc += int((lin(x[j]).argmax(-1) == y[j]).sum())
    return acc / len(x)


def smoke():
    torch.set_num_threads(4)
    torch.manual_seed(1)
    model = LM()
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    x = torch.randint(0, V, (2, 128))
    y = torch.randint(0, V, (2, 128))
    lab = torch.from_numpy(suffix_labels_np(x.numpy()))
    t0 = time.time()
    loss = None
    for st in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(x, labels=lab)
        lg, aux = out if isinstance(out, tuple) else (out, None)
        loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
        if aux is not None:
            loss = loss + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    A, R, E, h, lg = model(x, ret_reps=True)
    log("SMOKE arm=%s params=%.2fM loss=%.4f ms/step=%.0f A=%s R=%s E=%s h=%s" % (
        ARM, npar / 1e6, float(loss.detach()), (time.time() - t0) / 3 * 1000,
        None if A is None else tuple(A.shape), None if R is None else tuple(R.shape),
        None if E is None else tuple(E.shape), tuple(h.shape)))
    with torch.no_grad():
        bad = [n for n, p in model.named_parameters() if not torch.isfinite(p.cpu()).all()]
    log("SMOKE nonfinite=%s" % (bad[:3] if bad else "none"))


def main():
    global _T_TRAIN
    if os.environ.get("SMOKE"):
        smoke()
        return
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    if DEVICE.startswith("cuda"):
        torch.cuda.manual_seed_all(SEED)
    os.makedirs(WORK, exist_ok=True)
    log("[env] arm=%s trans=%s ssfa=%s local=%s holo=%s hid=%d seq=%d steps=%d seed=%d" % (
        ARM, TRANS, SSFA_ON, LOCAL_ON, HOLO, HID, SEQ, STEPS, SEED))
    log("[gpu] device=%s ckpt=%s ckpt_every=%d resume=%s max_min=%s smoke=%d" % (
        DEVICE, CKPT or "-", CKPT_EVERY, DO_RESUME, MAX_MIN or "inf", SMOKE_STEPS))
    log("[new] gla=%s soft_topk=%s slot=%s msa=%s scaffold=%s" % (
        GLA_ON, SOFT_TOPK, SLOT_ON, MSA_ON, SCAFFOLD_ON))
    if MFA:
        log("[mfa] arm=%s fade=%.2f-%.2f holo_const=%s eval_holo_scale=%s" % (
            ARM, FADE_A, FADE_B,
            "none" if HOLO_CONST is None else "%.3f" % HOLO_CONST,
            "0" if HOLO_CONST is None else "%.3f" % HOLO_CONST))
    if DAM_ON or FSM_ON or FHP_ON:
        log("[w2] arm=%s dam=%s dam_mode=%s fsm=%s fhp=%s" % (
            ARM, DAM_ON, DAM_MODE, FSM_ON, FHP_ON))
    if SCHED != "cos":
        log("[sch] arm=%s sched=%s warm=%d" % (ARM, SCHED, WARM))
    if LAYERMIX:
        log("[lmix] arm=%s pattern=%s" % (ARM, ",".join(PAT)))
    if IG_ON or AC_ON or PLE_ON or AR_ON or AUTO_FADE:
        log("[b3] ig=%s ac=%s ple=%s ar=%s ar_uniform=%s auto_fade=%s" % (
            IG_ON, AC_ON, PLE_ON, AR_ON, AR_UNIFORM, AUTO_FADE))
    if FAKE:
        toks = np.random.randint(0, V, size=2_000_000).astype(np.uint16)
    else:
        # 本地 artifacts/zh_wiki/train_ids.bin 是 uint32（不是 uint16！），用 HK_DT=u4 覆盖
        dt = os.environ.get("HK_DT", "u2")
        toks = np.memmap(find_data(), dtype=np.dtype(dt), mode="r")
    hi = len(toks) - SEQ - 2
    if LEDGER_ON:
        # 用与评测同抽样口径的 rng(7) 先算一批具体 token 的 |R(t)|，便于日志核对
        _kr = np.random.default_rng(7)
        _lid, _ = get_batch(toks, _kr.integers(0, hi, size=BS))
        _lvis = ledger_vis(_lid, LED_MODE, LED_W)
        _lkeys = "-" if _lvis is None else "%.2f" % float(_lvis.sum(-1).float().mean())
        log("[ledger] arm=%s mode=%s W=%d at=%s keys_avg(first batch)=%s" % (
            ARM, LED_MODE, LED_W, ",".join(str(a) for a in LED_AT), _lkeys))
        del _lid, _lvis
    rng = np.random.default_rng(SEED)
    model = LM().to(DEVICE)
    npar = sum(p.numel() for p in model.parameters())
    log("[model] params=%.2fM" % (npar / 1e6))
    opt = torch.optim.Adam(model.parameters(), betas=(0.9, 0.999), lr=LR)
    best = 1e9
    best_extra = None
    t_tr = time.time()
    seen = 0
    loss = None
    auxv = None
    aa_bad = 0
    start_step = 1
    elapsed0 = 0.0
    saved_extra = None
    # ---- EMA 状态（HK_EMA=1 才建；默认关闭时以下分支全部不执行，数值路径不变）----
    ema_shadow = None
    ema_k = 0
    if CKPT and os.path.exists(CKPT) and DO_RESUME:
        sd = load_ckpt(CKPT, model, opt)
        if HK_EMA:
            # 有 ema 字段 → 恢复 shadow（缺失/形状不符的条目自动从当前参数重建）；旧 ckpt 无字段 → 全重建
            # 注意：shadow 仅作恢复载体，是否已进入 EMA 区间由下方 st >= ema_start 判断（未到则不在 eval 用 EMA）
            ema_shadow = ema_build(model, sd.get("ema"), EMA_DECAY)
            ema_k = int(sd.get("ema_k", 1) or 1)
            if sd.get("ema") is None:
                ema_shadow, ema_k = None, 0
        start_step = sd["step"] + 1
        elapsed0 = float(sd["elapsed"])
        if sd.get("best_extra") is not None:
            saved_extra = sd["best_extra"]
        t_tr -= float(sd.get("train_elapsed", 0.0))
    elif CKPT and os.path.exists(CKPT) and not DO_RESUME:
        log("[ckpt] %s exists but HK_RESUME!=1 -> fresh start" % CKPT)
    truncated = False
    global _T_TRAIN
    _T_TRAIN = time.time()
    deadline = (t0 + MAX_MIN * 60.0) if MAX_MIN > 0 else None
    last_ckpt_t = time.time()
    end_step = SMOKE_STEPS if SMOKE_STEPS > 0 else STEPS
    # ---- EMA 状态（HK_EMA=1 才建；默认关闭时以下分支全部不执行，数值路径不变）----
    ema_start = int(math.floor(EMA_FRAC * end_step + 0.5)) if HK_EMA else None
    if HK_EMA and ema_shadow is not None and start_step - 1 < (ema_start or 0):
        # ckpt 里带了 shadow 但尚未进入 EMA 区间（异常/手工拼的 ckpt）：丢弃，按既定起点重新建
        ema_shadow, ema_k = None, 0
    if HK_EMA:
        log("[ema] on decay=%.5f frac=%.3f start_step=%d shadow=%s k=%d" % (
            EMA_DECAY, EMA_FRAC, ema_start, "loaded" if ema_shadow is not None else "-", ema_k))
    for st in range(start_step, end_step + 1):
        lr = lr_at(st)
        for g in opt.param_groups:
            g["lr"] = lr
        idxs = rng.integers(0, hi, size=BS)
        x, y = get_batch(toks, idxs)
        opt.zero_grad(set_to_none=True)
        if TRANS:
            loss = F.cross_entropy(model(x).reshape(-1, V), y.reshape(-1))
        else:
            lab = torch.from_numpy(suffix_labels_np(x.cpu().numpy())).to(DEVICE) if SSFA_ON else None
            lg, aux = model(x, labels=lab)
            loss = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1))
            if aux is not None:
                auxv = float(aux)
                loss = loss + aux
            if AC_ON:
                tl = F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="none").view(BS, SEQ)
                thr = torch.quantile(tl.detach().reshape(-1), 0.7)
                tgt = (tl.detach() > thr).to(torch.float32)
                ac_aux = 0.01 * F.binary_cross_entropy_with_logits(model.ac_logit, tgt)
                loss = loss + ac_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        # EMA：进度 st/end_step 达到 HK_EMA_FRAC 后每步更新 shadow（默认 HK_EMA=0 时整段跳过）
        if HK_EMA and st >= ema_start:
            if ema_shadow is None:
                ema_shadow = ema_build(model, None, EMA_DECAY)
                ema_k = 1
            ema_k = ema_update(model, ema_shadow, ema_k, EMA_DECAY)
        seen += BS * SEQ
        # 时间预算：到 HK_MAX_MIN 主动收尾（先跑完本步再判断，保证状态可落盘）
        if deadline is not None and time.time() >= deadline:
            truncated = True
            log("[time] HK_MAX_MIN=%.1f reached at step %d -> wrap up" % (MAX_MIN, st))
        # checkpoint：每 CKPT_EVERY 步或每 5 分钟（先到者）
        if CKPT and (st % CKPT_EVERY == 0 or (time.time() - last_ckpt_t) >= CKPT_SECS or truncated):
            save_ckpt(CKPT, model, opt, st, best, 0, time.time() - t0, best_extra,
                      ema=ema_shadow, ema_k=ema_k)
            last_ckpt_t = time.time()
        if truncated:
            break
        if st % 100 == 0:
            log("[log %5d/%5d] lr=%.2e loss=%.4f aux=%s | %.0f tok/s" % (
                st, STEPS, lr, float(loss.detach()),
                "-" if auxv is None else "%.4f" % auxv, seen / (time.time() - t_tr)))
        if SCAFFOLD_ON and (st % EVAL_EVERY == 0 or st == STEPS or st == end_step):
            log("[dsd] step %d tw=%.2f lam=%.2f tau=%.3f cover=%s" % (
                st, getattr(model, "dsd_tw", 0.0), getattr(model, "dsd_lam", 0.0),
                model.ssfa.tau_now,
                "-" if getattr(model, "dsd_tw", 0.0) <= 0 else "%.3f" % model.ssfa.cover))
        if st % EVAL_EVERY == 0 or st == STEPS or st == end_step:
            eval_with = "raw"
            if HK_EMA and ema_shadow is not None:
                vl, pce, cp, cp_n, eval_with = evaluate_ema(model, toks, hi, ema_shadow)
            else:
                vl, pce, cp, cp_n = evaluate(model, toks, hi)
            if vl < best:
                best, best_extra = vl, (pce, cp, cp_n)
            log("[eval] step %d val %.5f pos_ce %s copy %s n %s%s" % (
                st, vl, [round(v, 4) for v in pce], cp, cp_n,
                "" if eval_with == "raw" else " eval_with=%s" % eval_with))
            if MFA and HOLO_CONST is None:
                vd = eval_diag(model, toks, hi)
                log("[eval-holo-on] step %d val %.5f pos_ce %s copy %s" % (
                    st, vd[0], [round(v, 4) for v in vd[1]], vd[2]))
                if AUTO_FADE:
                    gain = vl - vd[0]
                    aa_bad = aa_bad + 1 if gain < 0.002 else 0
                    if AUTO_START is None and aa_bad >= 2:
                        set_auto_fade(st)
                        log("[aa] auto-fade start step %d gain=%.4f best=%.5f" % (st, gain, best))
        if AC_ON and st % EVAL_EVERY == 0:
            g = torch.sigmoid(model.ac_logit.detach())
            log("[ac] step %d g_mean=%.3f frac_hi=%.3f" % (
                st, float(g.mean()), float((g > 0.5).float().mean())))
    if best_extra is None and saved_extra is not None:
        best_extra = saved_extra
    if best_extra is None:
        # 未发生 eval（步数过少/时间截断）：至少跑一次评估保证字段齐全
        if HK_EMA and ema_shadow is not None:
            vl, pce, cp, cp_n, _ = evaluate_ema(model, toks, hi, ema_shadow)
        else:
            vl, pce, cp, cp_n = evaluate(model, toks, hi)
        best, best_extra = vl, (pce, cp, cp_n)
        log("[eval-final] step %d val %.5f" % (start_step - 1, vl))
    pce, cp, cp_n = best_extra
    out = dict(arm=ARM, trans=TRANS, ssfa=SSFA_ON, local=LOCAL_ON, holo=HOLO,
               dc=DC if HOLO else None, dec=DEC if HOLO else None, seed=SEED, steps=STEPS,
               params_m=round(npar / 1e6, 2), best_val=best,
               pos_ce=pce, copy=cp, copy_n=cp_n,
               tok_s=round(seen / (time.time() - t_tr)),
               hours=round((time.time() - t0) / 3600, 2))
    out["gla"] = GLA_ON
    out["soft_topk"] = SOFT_TOPK
    out["slot"] = SLOT_ON
    out["msa"] = MSA_ON
    out["scaffold"] = SCAFFOLD_ON
    out["soft_k"] = SOFT_K
    out["mfa"] = MFA
    out["fade"] = [FADE_A, FADE_B] if MFA else None
    out["holo_const"] = HOLO_CONST
    out["holo_scale_eval"] = (HOLO_CONST if HOLO_CONST is not None else (0.0 if MFA else 1.0))
    out["dam"] = DAM_ON
    out["dam_mode"] = DAM_MODE if DAM_ON else None
    out["fsm"] = FSM_ON
    out["fhp"] = FHP_ON
    out["sched"] = SCHED
    out["ig"] = IG_ON
    out["ac"] = AC_ON
    out["ple"] = PLE_ON
    out["ar"] = AR_ON
    out["ar_uniform"] = AR_UNIFORM if AR_ON else None
    out["layermix"] = LAYERMIX
    out["pattern"] = PAT if LAYERMIX else None
    out["auto_fade"] = AUTO_FADE
    out["auto_start"] = AUTO_START
    out["device"] = DEVICE
    if LEDGER_ON:
        # 评测 batch（与 evaluate() 同抽样口径：rng(7)）上的平均读取 key 数
        _kv, _kn = 0.0, 0
        _krng = np.random.default_rng(7)
        for _ in range(8):
            _kx, _ = get_batch(toks, _krng.integers(0, hi, size=BS))
            _kvis = ledger_vis(_kx, LED_MODE, LED_W)
            if _kvis is not None:
                _kv += float(_kvis.sum(-1).float().mean())
                _kn += 1
        _ledger_params = sum(p.numel() for p in model.ledger.parameters()) + \
            int(model.inj_led.numel())
        out["ledger"] = dict(w=LED_W, mode=LED_MODE, at=LED_AT, layers=len(LED_AT),
                             params=int(_ledger_params),
                             keys_avg=(_kv / max(1, _kn)) if _kn else None,
                             eval_batch=_kn * int(BS))
    out["truncated"] = truncated
    out["last_step"] = st
    # EMA 字段（字段恒定存在，HK_EMA=0 时 ema=False / eval_with="raw"，不影响旧口径）
    out["ema"] = HK_EMA
    out["ema_decay"] = EMA_DECAY if HK_EMA else None
    out["ema_frac"] = EMA_FRAC if HK_EMA else None
    out["ema_k"] = ema_k if HK_EMA else 0
    out["ema_start"] = ema_start if HK_EMA else None
    out["eval_with"] = "ema" if (HK_EMA and ema_shadow is not None) else "raw"
    if CKPT:
        out["ckpt"] = CKPT
    model.eval()
    if os.environ.get("HK_SKIP_PROBE") == "1":
        out["probe_skipped"] = True
        json.dump(out, open(os.path.join(WORK, "eval.json"), "w"), ensure_ascii=False, indent=1)
        log("[done] " + json.dumps(out, ensure_ascii=False)[:900])
        if CKPT and truncated:
            save_ckpt(CKPT, model, opt, st, best, 0, time.time() - t0, best_extra,
                      ema=ema_shadow, ema_k=ema_k)
        return
    reps, ids = collect(model, toks, hi)
    pr = {}
    for name, R in reps.items():
        pr[name] = {}
        for d in PROBE_DS:
            if d >= SEQ:
                continue
            pr[name][str(d)] = probe(R, ids, d)
            log("[probe] %s d=%d acc=%.4f" % (name, d, pr[name][str(d)]))
    try:
        sub = np.asarray(toks[:20_000_000])
        uq, ct = np.unique(sub, return_counts=True)
        out["unigram_top1"] = float(ct.max() / ct.sum())
    except Exception:
        out["unigram_top1"] = None
    pr["chance"] = 1.0 / V
    out["probe"] = pr
    json.dump(out, open(os.path.join(WORK, "eval.json"), "w"), ensure_ascii=False, indent=1)
    log("[done] " + json.dumps(out, ensure_ascii=False)[:900])
    if CKPT and truncated:
        save_ckpt(CKPT, model, opt, st, best, 0, time.time() - t0, best_extra,
                  ema=ema_shadow, ema_k=ema_k)


if __name__ == "__main__":
    main()
'''

ARMS = ["T0", "T0s", "S0", "S1", "F1"]


def build(arm, steps=1200, seed=1, tag="", push=False, env="", gpu=False):
    slug = "vmlm-cpu-combo-%s%s" % (arm.lower().replace("_", "-"), tag)
    if gpu:
        slug = slug.replace("vmlm-cpu-combo", "vmlm-gpu12m")
    dst = os.path.join(ROOT, "kaggle", slug.replace("-", "_"))
    os.makedirs(dst, exist_ok=True)
    body = (BODY.replace("__ARM__", arm).replace("__STEPS__", str(steps))
            .replace("__SEED__", str(seed)))
    if env:
        # Kaggle kernel 不能传环境变量：把配置烧进代码（如 HK_SEQ/HK_BS/HK_FADE_A）
        # 接受两种形式：'HK_A=1;HK_B=2'（推荐，便于 build(env=...)）或已格式化的 setdefault 行
        if "os.environ" not in env:
            env = "\n".join('os.environ.setdefault("%s", "%s")' % tuple(p.split("=", 1))
                            for p in env.split(";"))
        if not env.endswith("\n"):
            env += "\n"
        anchor = "import os\n"
        assert anchor in body
        body = body.replace(anchor, anchor + env, 1)
    p = os.path.join(dst, "train.py")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    py_compile.compile(p, doraise=True)
    meta = ('{"id":"shouzugzs/%s","title":"%s","code_file":"train.py","language":"python",'
            '"kernel_type":"script","is_private":true,"enable_gpu":%s,"enable_internet":true,'
            '"dataset_sources":[],"competition_sources":[],'
            '"kernel_sources":["shouzugzs/vmlm-scan-prep"],"model_sources":[]}') % (
        slug, slug, "true" if gpu else "false")
    with open(os.path.join(dst, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(meta)
    print("[gen] %s %.2f MB" % (p, os.path.getsize(p) / 1e6))
    if push:
        tk = open(os.path.expanduser("~/.kaggle/access_token"), encoding="utf-8").read().strip()
        env = dict(os.environ, KAGGLE_API_TOKEN=tk, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        for k in range(1, 7):
            r = subprocess.run(["kaggle", "kernels", "push", "-p", dst], env=env,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            o = ((r.stdout or "") + (r.stderr or "")).strip()
            print("[push %s try%d rc=%d] %s" % (slug, k, r.returncode, o[-200:]), flush=True)
            if r.returncode == 0 and "timed out" not in o.lower():
                return
            time.sleep(15 * k)


def argval(args, key, default):
    hit = [a for a in args if a.startswith(key + "=")]
    return hit[0].split("=", 1)[1] if hit else default


if __name__ == "__main__":
    args = sys.argv[1:]
    arms = args[0].split(",") if args and not args[0].startswith("--") else ARMS
    steps = int(argval(args, "steps", 1200))
    seed = int(argval(args, "seed", 1))
    tag = argval(args, "tag", "")
    env = argval(args, "env", "")
    if env:
        env = "\n".join('os.environ.setdefault("%s", "%s")' % tuple(p.split("=", 1))
                        for p in env.split(";")) + "\n"
    for a in arms:
        build(a, steps, seed, tag, push="--push" in args, env=env)
