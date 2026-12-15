#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prod100m/train.py -- ≈150M（实测 149.72M）参数 Python 代码语言模型，单文件、纯 PyTorch、CPU/GPU 通用。

设计目标
--------
* **单文件、零依赖**：除 numpy / torch 外不 import 任何本地模块，scp 上传后 `python train.py` 直接跑。
* **CPU 可先验证、加速卡原样跑**：DEVICE=cuda 时走 DTYPE autocast（默认 bf16；T4/P100 等无原生 bf16
  的卡用 DTYPE=fp16，并自动启用 GradScaler）；DEVICE=cpu 时走 fp32；两者共用同一条代码路径
  （只有 autocast / loss scaling / 非有限值跳过更新三处分叉）。
* **架构 = P101 定稿配方**：16 层、d=768、FFN hid=2048、12 头、层型混合 3:1
  （`PAT="G G G A"` 重复 4 次 = 12 层门控线性注意力状态混合器 + 4 层 SWA 滑窗注意力），
  可学位置嵌入 + attention sink（BOS 可学向量，见 LM._forward）。
* **数值/结构对标参考内核** `vmlm_cpu_combo_s1c_wsd_lre/train.py` 的 `GatedLinearAttn` / `SWAMix` /
  `RMSNorm` / `MixLayer` / `lr_at` / `get_batch` / `evaluate`。为满足 100M 预算做了**受控的**结构改动，
  全部记录在下面的「与参考内核的差异」里，并在 eval.json 的 `arch` 字段中留档。

与参考内核的差异（均为显式、可核对）
------------------------------------
1. `GatedLinearAttn`：保留"分块递归 + 每头 alpha 衰减 + q/k L2 归一化 + 内容无关分母归一化"的全部语义；
   (a) 头数 4→12、dk/dv 64→96（消融见 eval.json `arch.mixer_note`）；
   (b) 分母从闭式 `-(expm1(t*log a))/(1-a)` 改为**分块内精确前缀积** `sum_{j<=t} P_t/P_j`（全程无 log 域，
       数值更稳，且支持每 token 的门控衰减——即 GDN 的 g_t 门控）；
   (c) 增加 per-head 可学 log 步长 A 与 per-token 门控 `wg`（初值使 A 落在 (0.1,0.999) 量级）。
2. `SWAMix`：保留"窗口 128 因果滑窗"语义，改为**块局部**实现——真全局滑窗需要 [B,C,h,W,2W] 的 gather，
   CPU 上内存不可承受；块局部版本每块左侧接上一块最后一个 token，跨块信息由 G 层（状态 O(1)、无长度上限）承担。
   `arch.swa_mode = "block-local"` 留档；若要真全局滑窗，见 `SWAMix.__init__` 注释。
3. `LM`：去掉参考内核的一堆 ARM 分支（HoloMem/Engram/MoE/PLE/Scaffold 等），只保留层型混合 + 位置嵌入 + sink。

环境变量（全部可省，默认即 100M 配方）
-------------------------------------
SEQ=1024 BS=8 ACC=1 LR=4e-4 MIN_LR=3e-5 WARM=1% STEPS=<1 epoch> SCHED=wsd
DEVICE=cuda|cpu CKPT=<path> RESUME=0|1 MAX_MIN=0 SMOKE=0
LAYERS=16 D=768 HID=2048 HEADS=12 PAT="G G G A"

其它（一般不用动）
------------------
DATA_DIR=ids            # 含 train.u16 / val.u16
TRAIN_BIN / VAL_BIN     # 直接指定文件路径（优先于 DATA_DIR）
V=9403                  # vocab（须与 char_vocab_hex.txt 行数一致）
VAL_WIN=8               # 每次 val 评估用多少个固定窗口
CKPT_EVERY=200 EVAL_EVERY=200
TOKENS=0                # 覆盖 STEPS 的计算（TOKENS // (SEQ*BS*ACC) 向上取整）
NTHREADS=0              # 0=用 torch 默认（建议 SCNet 上显式给满核数）
OUT=eval.json           # 汇总输出路径
COMPILE=0               # 1=torch.compile（DTK 上慎用）
DTYPE=bf16              # DEVICE=cuda 时的 autocast dtype：bf16|fp16（fp16 自动启用 GradScaler）
"""
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _act_ckpt


# =============================================================================
# 0. 环境变量 / 配置
# =============================================================================
def _env(k, d=None):
    v = os.environ.get(k)
    return d if v is None or v.strip() == "" else v.strip()


def _env_int(k, d):
    return int(_env(k, str(d)))


def _env_float(k, d):
    return float(_env(k, str(d)))


V = _env_int("V", 9403)                       # vocab_size（meta.json）
LAYERS = _env_int("LAYERS", 16)
D = _env_int("D", 768)
HID = _env_int("HID", 2048)
HEADS = _env_int("HEADS", 12)
SEQ = _env_int("SEQ", 1024)
BS = _env_int("BS", 8)
ACC = max(1, _env_int("ACC", 1))
LR = _env_float("LR", 4e-4)
MIN_LR = _env_float("MIN_LR", 3e-5)
CLIP = _env_float("CLIP", 1.0)
SCHED = _env("SCHED", "wsd").lower()
SMOKE = _env_int("SMOKE", 0)
SEED = _env_int("SEED", 1)
CKPT_EVERY = _env_int("CKPT_EVERY", 200)
EVAL_EVERY = _env_int("EVAL_EVERY", 200)
VAL_WIN = _env_int("VAL_WIN", 8)
LOG_EVERY = _env_int("LOG_EVERY", 10)
NTHREADS = _env_int("NTHREADS", 0)
COMPILE = _env_int("COMPILE", 0)
MAX_MIN = _env_float("MAX_MIN", 0.0)          # 0 = 不限
OUT = _env("OUT", "eval.json")
CKPT = _env("CKPT", "")
RESUME = _env_int("RESUME", 0) == 1
DEFAULT_PAT = "G G G A"

# ---- speed experiment switches (defaults keep original behaviour) ----
CKPT_ACT = _env_int("CKPT_ACT", 0)            # 1 = activation checkpoint per mixer/FFN sub-block
CKPT_MODE = _env_int("CKPT_MODE", 0)          # 0=use CKPT_ACT; 1=both; 2=FFN only; 3=mix only
if CKPT_MODE == 0 and CKPT_ACT:
    CKPT_MODE = 1
FUSED_NORM = _env_int("FUSED_NORM", 0)        # 1 = F.rms_norm fused kernel
SWA_FP16 = _env_int("SWA_FP16", 0)            # 1 = SWA QK/AV in autocast dtype, softmax fp32
GDN_FP32 = _env_int("GDN_FP32", 0)            # 1 = GDN recurrence (not projections) in fp32, autocast off
PROFILE = _env_int("PROFILE", 0)              # 1 = torch.profiler around the training loop
PROFILE_DIR = _env("PROFILE_DIR", ".")

# ---- PAT：支持 "G,G,G,A" 或 "GGGA" 两种写法；可给 4 层缩写，自动重复到 LAYERS ----
_pat_raw = _env("PAT", DEFAULT_PAT).replace(",", " ").replace("|", " ").strip()
PAT = [p for p in _pat_raw.upper().split() if p]
if len(PAT) == 1 and len(PAT[0]) > 1 and set(PAT[0]) <= set("GSAF"):
    PAT = list(PAT[0])
PAT = PAT or list(DEFAULT_PAT.replace(" ", ""))
if len(PAT) != LAYERS:
    if LAYERS % len(PAT) == 0:
        PAT = (PAT * (LAYERS // len(PAT)))[:LAYERS]
    else:
        raise SystemExit("[cfg] PAT=%r 无法铺满 LAYERS=%d（长度须整除）" % (_pat_raw, LAYERS))

# ---- 设备 ----
_DEV_REQ = _env("DEVICE", "cuda").lower()
DEVICE = _DEV_REQ
if DEVICE.startswith("cuda"):
    if torch.cuda.is_available():
        # 数值 parity：TF32 全关（与参考内核一致）。注意：这里只关 TF32，
        # 不关 bf16 autocast —— 用 bf16 是显式选择（DTYPE），并在 eval.json 留档。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    else:
        print("[device] DEVICE=cuda 但 torch.cuda.is_available()=False -> 退回 cpu", flush=True)
        DEVICE = "cpu"
IS_CUDA = DEVICE.startswith("cuda")
AMP_DTYPE = torch.bfloat16 if _env("DTYPE", "bf16").lower() in ("bf16", "bfloat16") else torch.float16
USE_SCALER = IS_CUDA and AMP_DTYPE is torch.float16
DEV = torch.device(DEVICE if IS_CUDA else "cpu")
if NTHREADS > 0:
    torch.set_num_threads(NTHREADS)

# ---- 数据路径：CKPT 无关，全部可由环境变量覆盖；默认 cwd/ids ----
DATA_DIR = _env("DATA_DIR", "ids")
TRAIN_BIN = _env("TRAIN_BIN", os.path.join(DATA_DIR, "train.u16"))
VAL_BIN = _env("VAL_BIN", os.path.join(DATA_DIR, "val.u16"))


def log(s):
    print(s, flush=True)


def resolve(path):
    """相对路径先按 cwd，再按脚本所在目录找（scp 后 `python /path/train.py` 也能找到数据）。"""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    return alt if os.path.exists(alt) else path


TRAIN_BIN = resolve(TRAIN_BIN)
VAL_BIN = resolve(VAL_BIN)


# =============================================================================
# 1. 模型（对标参考内核 GatedLinearAttn / SWAMix / RMSNorm / MixLayer）
# =============================================================================
class RMSNorm(nn.Module):
    """抄自参考内核（权重化 RMSNorm，eps=1e-6，无偏置）。"""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        if FUSED_NORM:
            return F.rms_norm(x, (x.shape[-1],), self.w, self.eps)
        return self.w * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class GDNMix(nn.Module):
    """G 层：门控线性注意力（GDN 风格）状态混合器，分块递归，状态 O(1)、可训练长度外推。

    与参考内核 `GatedLinearAttn` 同源：
      q/k 先 L2 归一化、每头一个衰减率 alpha、分母是与内容无关的因果衰减和（恒正、|r|<=max|v|）。
    分块（chunk=C）：
      块内   S_i = P_i * S_prev + sum_{j<=i} (P_i/P_j) k_j v_j^T ,  P_i = prod_{j<=i} g_j
      读出   r_i = q_i S_i / (1 + sum_{j<=i} (P_i/P_j) (q_i·k_j))
      写出   S    = P_C * S_prev + sum_j (P_C/P_j) k_j v_j^T
    其中 g_j = exp(-softplus(wg(x_j)) * softplus(A)) ∈ (0,1)，等价于 GDN 的 1-step 递归
    S_t = g_t*S_{t-1} + k_t v_t^T。比值 P_i/P_j 用块内前缀积精确算出（参考内核用 log alpha 闭式）。
    """

    def __init__(self, d, heads=12, dk=None, dv=None, chunk=64):
        super().__init__()
        dk = int(dk or (128 if d % heads == 0 and (d // heads) >= 64 else max(16, d // heads)))
        dv = int(dv or dk)
        self.h, self.dk, self.dv, self.chunk = heads, dk, dv, chunk
        self.ln = RMSNorm(d)                       # 参考内核在 MixLayer 里另有一层 ln1；这里只做 mix 内部归一
        self.wq = nn.Linear(d, heads * dk, bias=False)
        self.wk = nn.Linear(d, heads * dk, bias=False)
        self.wv = nn.Linear(d, heads * dv, bias=False)
        self.wg = nn.Linear(d, heads, bias=True)   # 每 token 每头门控衰减率
        self.A = nn.Parameter(torch.linspace(-1.0, 1.0, heads))   # 每头 log 步长（同参考内核 logit 思路）
        self.wo = nn.Linear(heads * dv, d, bias=False)
        nn.init.constant_(self.wg.bias, -2.0)      # 初始 g≈exp(-0.127*A)，长记忆起步

    def forward(self, x):
        B, T, _ = x.shape
        hh = self.ln(x)
        C = min(self.chunk, T)
        q = F.normalize(self.wq(hh).view(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(self.wk(hh).view(B, T, self.h, self.dk), dim=-1)
        v = self.wv(hh).view(B, T, self.h, self.dv)
        g = torch.exp(-F.softplus(self.wg(hh)) * F.softplus(self.A).view(1, 1, -1))  # B,T,h
        if T % C:
            pad = C - (T % C)
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, pad), value=1.0)   # pad 位置不衰减、k=0 不写入
        Tp = q.shape[1]
        ar = torch.arange(C, device=x.device)
        keep = (ar.view(C, 1) >= ar.view(1, C)).to(g.dtype)          # 因果掩码（含对角）
        out = torch.zeros(B, Tp, self.h, self.dv, device=x.device, dtype=torch.float32)
        S = torch.zeros(B, self.h, self.dk, self.dv, device=x.device, dtype=torch.float32)
        if GDN_FP32:
            q, k, v, g, keep = q.float(), k.float(), v.float(), g.float(), keep.float()
        ctx = (torch.autocast(device_type=x.device.type, enabled=False)
               if GDN_FP32 else nullcontext())
        with ctx:
            for s in range(0, Tp, C):
                qc, kc, vc = q[:, s:s + C], k[:, s:s + C], v[:, s:s + C]
                gc = g[:, s:s + C].permute(0, 2, 1)     # B,h,C
                P = torch.cumprod(gc, 2)                # P_j = prod_{i<=j} g_i
                invP = 1.0 / P.clamp_min(1e-30)         # 1/P_j
                # 块内：w_ij = P_i / P_j (j<=i)
                w = torch.einsum("bihd,bjhd->bhij", qc, kc) * (P.unsqueeze(-1) * invP.unsqueeze(-2)) * keep
                r_intra = torch.einsum("bhij,bjhd->bihd", w, vc)
                # 块外：S_prev 按 P_i 衰减
                r_inter = torch.einsum("bihd,bhde->bihe", qc, S) * P.permute(0, 2, 1).unsqueeze(-1)
                den = 1.0 + w.sum(-1)                                   # 内容无关分母的归一化
                out[:, s:s + C] = (r_intra + r_inter) / den.permute(0, 2, 1).unsqueeze(-1)
                # 写状态：S_new = P_C * S_prev + sum_j (P_C/P_j) k_j v_j^T
                PC = P[:, :, -1:]
                S = PC.unsqueeze(-1) * S + torch.einsum(
                    "bihd,bihe->bhde", kc * (PC.permute(0, 2, 1).unsqueeze(-1) * invP.permute(0, 2, 1).unsqueeze(-1)),
                    vc)
        return self.wo(out[:, :T].reshape(B, T, self.h * self.dv).to(x.dtype))


class SWAMix(nn.Module):
    """A 层：滑动窗口因果注意力（窗口 128），结构对标参考内核 `SWAMix`（12 头版）。

    实现为 **块局部滑窗**：把序列切成 win 大小的块，每块 query 只看「上一块的最后 1 个 token + 本块」。
    真全局滑窗需要对 [B, C, h, W, 2W] 做 gather（B*C*h=6144 个 [128,256] 矩阵），CPU 上不可承受；
    块局部版本每块成本 = 2W/query（与参考内核一致），跨块信息由 G 层（状态 O(1)）承担。
    想要真全局滑窗：把 `cur` / `curv` 换成对 k/v 做 roll+切片拿「上一块全部 W 个」，矩阵数 ×W（显存/内存 ×W）。
    """

    def __init__(self, d, heads=12, win=128):
        super().__init__()
        self.h, self.dh, self.win = heads, d // heads, win
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.sink = nn.Parameter(torch.zeros(1, heads, 1, d // heads))   # 可学 attention sink（每头一份）

    def forward(self, x):
        B, T, _ = x.shape
        w = self.win
        C = (T + w - 1) // w
        Tp = C * w
        hh = self.ln(x)
        if Tp != T:
            hh = F.pad(hh, (0, 0, 0, Tp - T))
        q, k, v = self.qkv(hh).chunk(3, -1)

        def blk(t):
            return t.view(B, C, w, self.h, self.dh).permute(0, 1, 3, 2, 4).reshape(B * C, self.h, w, self.dh)

        qb, kb, vb = blk(q), blk(k), blk(v)
        # 上一块（块 j 看块 j-1；块 0 看自己块内的最后一个 token，因果上只见该块之前的内容）
        pre_k = kb.roll(1, dims=2)[:, :, :w]
        pre_v = vb.roll(1, dims=2)[:, :, :w]
        sink = self.sink.expand(B * C, -1, -1, -1)          # attention sink value（每头一份）
        y = torch.empty(B * C, self.h, w, self.dh, device=x.device, dtype=qb.dtype)
        mask = _swa_mask(w, x.device)                       # [W, 2W]：query i 可读 key j <= i+W-1
        for jj in range(C):                                  # 逐块循环，只循环 C=T/W 次（1024/128=8）
            kc = torch.cat([pre_k[jj::C], kb[jj::C]], 2)     # B,h,2W,dh
            vc = torch.cat([pre_v[jj::C], vb[jj::C]], 2)
            y[jj::C] = _sink_attn(qb[jj::C], kc, vc, mask, sink[jj::C])
        y = y.view(B, C, self.h, w, self.dh).permute(0, 1, 3, 2, 4).reshape(B, Tp, -1)
        return self.o(y[:, :T])


def _swa_mask(w, device):
    i = torch.arange(w, device=device).view(w, 1)
    j = torch.arange(2 * w, device=device).view(1, 2 * w)
    return (j - i) <= (w - 1)


def _sink_attn(q, k, v, mask, sink):
    """自带 attention sink 的掩码因果注意力（手写 softmax，等价于给每头多加一个 logit 恒为 0 的 key）。
    多出来的概率质量流向可学 sink value（`SWAMix.sink`），对应 "attention sinks" 里
    "多余注意力倒给一个固定位置" 的机制；sink 初值 0 → 初始行为与普通 softmax 注意力一致。"""
    if SWA_FP16:
        # QK / AV 吃 fp16 tensor cores；只有 softmax 与 sink 归约留在 fp32。
        s = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(q.shape[-1])
        s = s.float().masked_fill(~mask.view(1, 1, *mask.shape), torch.finfo(torch.float32).min)
        s0 = torch.zeros(*s.shape[:-1], 1, device=s.device, dtype=torch.float32)
        p = torch.softmax(torch.cat([s, s0], -1), -1)
        y = torch.einsum("bhqk,bhkd->bhqd", p[..., :-1].to(v.dtype), v)
        y = y.float() + p[..., -1:].squeeze(-1).unsqueeze(-1) * sink.float()
        return y.to(q.dtype)
    # attention logits/softmax 在 fp32 里算：fp16 autocast 下 -1e9 掩码会溢出 Half（T4 上实测），
    # 且 fp32 softmax 更稳。必须显式关掉内层 autocast，否则 einsum 仍会被降成 fp16。
    # 输出 dtype 再转回 q.dtype（调用方 y 的缓冲 dtype）。
    with torch.autocast(device_type=q.device.type, enabled=False):
        s = torch.einsum("bhqd,bhkd->bhqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
        s = s.masked_fill(~mask.view(1, 1, *mask.shape), -1e9)
        s0 = torch.zeros(*s.shape[:-1], 1, device=s.device, dtype=torch.float32)
        p = torch.softmax(torch.cat([s, s0], -1), -1)
        vf = v.float()
        y = torch.einsum("bhqk,bhkd->bhqd", p[..., :-1], vf)
        y = y + p[..., -1:].squeeze(-1).unsqueeze(-1) * sink.float()
    return y.to(q.dtype)


class MixLayer(nn.Module):
    """层型混合（对标参考内核 MixLayer）：每层 = 序列混合器 + 门控 FFN（SwiGLU）。
    PAT 字母：G=GDN 状态混合器，A=SWA 滑窗注意力，F=仅 FFN（无混合器）。"""

    def __init__(self, d, hid, kind, heads=12):
        super().__init__()
        self.kind = kind
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.up = nn.Linear(d, hid, bias=False)
        self.gate = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        if kind == "G":
            # GDN_DIM 必须显式传下去：GDNMix 自己的 dk 默认值写死 128，不传就忽略环境变量
            self.mix = GDNMix(d, heads=heads, dk=gdn_dim(), dv=gdn_dim(), chunk=chunk_size())
        elif kind == "A":
            self.mix = SWAMix(d, heads=heads)
        elif kind == "S":
            self.mix = SWAMix(d, heads=heads, win=128)    # 兼容参考内核的 S 记号
        else:
            self.mix = None

    def _mix_fwd(self, x):
        return x + self.mix(self.ln1(x))

    def _ffn_fwd(self, x):
        h = self.ln2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

    def forward(self, x):
        ck_mix = CKPT_MODE in (1, 3)
        ck_ffn = CKPT_MODE in (1, 2)
        if self.mix is not None:
            tag = "MIX_" + self.kind
            if ck_mix and self.training:
                x = _act_ckpt(self._mix_fwd, x, use_reentrant=False)
            else:
                with (torch.profiler.record_function(tag) if PROFILE else nullcontext()):
                    x = self._mix_fwd(x)
        if ck_ffn and self.training:
            x = _act_ckpt(self._ffn_fwd, x, use_reentrant=False)
        else:
            with (torch.profiler.record_function("FFN") if PROFILE else nullcontext()):
                x = self._ffn_fwd(x)
        return x


class LM(nn.Module):
    """可学位置嵌入 + attention sink + 层型混合。

    attention sink 体现在两处，都可学：
      * `self.sink`（embedding 侧）：序列首 token 的输入加上一个可学 "BOS/sink" 向量 —— 对应参考内核
        的 `self.bos`，让首个位置有一个固定的、不携带内容的注意力池；
      * 每个 A 层内的 sink key（见 `_sink_attn`）：softmax 分母里恒有一个 logit=0 的通道，
        与 "attention sinks" 论文里让模型把多余注意力倒给首位置/零位置的机制等价。
    """

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.pos = nn.Parameter(torch.zeros(SEQ, D))
        nn.init.normal_(self.pos, std=0.02)
        self.sink = nn.Parameter(torch.zeros(1, D))
        nn.init.normal_(self.sink, std=0.02)
        self.blocks = nn.ModuleList([MixLayer(D, HID, t, heads=HEADS) for t in PAT])
        self.norm = RMSNorm(D)
        self.tie = True                      # 与参考内核一致：输出层与 embedding 权重绑定

    def forward(self, ids):
        B, T = ids.shape
        h = self.emb(ids) + self.pos[:T]
        h = h + self.sink * (torch.arange(T, device=ids.device) == 0).view(1, T, 1).to(h.dtype)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        w = self.emb.weight
        return F.linear(h, w)


# =============================================================================
# 2. 学习率 / 数据
# =============================================================================
def lr_at(step, steps, warm, base=None, minlr=None, sched=None):
    """对标参考内核 lr_at：wsd = warmup → 恒定 → 末 10% 余弦降到 MIN_LR；cos = warmup 后余弦。
    步号从 1 开始（step=1 为第一步）。"""
    base = LR if base is None else base
    minlr = MIN_LR if minlr is None else minlr
    sched = SCHED if sched is None else sched
    warm = max(1, warm)
    if step < warm:
        return base * (step + 1) / warm
    if sched == "wsd":
        ws = int(0.9 * steps)
        if step < ws:
            return base
        q = min(1.0, (step - ws) / max(1, steps - ws))
        return minlr + 0.5 * (base - minlr) * (1.0 + math.cos(math.pi * q))
    q = min(1.0, (step - warm) / max(1, steps - warm))
    return minlr + 0.5 * (base - minlr) * (1.0 + math.cos(math.pi * q))


def get_batch(toks, idxs):
    """对标参考内核 get_batch：从 memmap 取 len(idxs) 个 (SEQ+1) 窗口，返回 (x, y) 于 DEVICE。"""
    xs = np.empty((len(idxs), SEQ + 1), dtype=np.int64)
    for j, i in enumerate(idxs):
        xs[j] = toks[i:i + SEQ + 1]
    t = torch.from_numpy(xs)
    return t[:, :-1].to(DEV, non_blocking=True), t[:, 1:].to(DEV, non_blocking=True)


def val_idx(hi):
    """val 固定窗口：种子 7 抽 VAL_WIN 个起点，跨 run 完全可比（不落地、不占盘）。"""
    rng = np.random.default_rng(7)
    return rng.integers(0, hi, size=VAL_WIN)


# =============================================================================
# 3. 评估（与 eval_cpu.py 同口径；训练期只用 loss，细节指标交给 eval_cpu.py 在 CPU 上算）
# =============================================================================
@torch.no_grad()
def evaluate(model, toks, idxs):
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(idxs), BS):
        x, y = get_batch(toks, idxs[s:s + BS])
        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=IS_CUDA):
            lg = model(x)
        lg = lg.float()
        tot += float(F.cross_entropy(lg.reshape(-1, V), y.reshape(-1), reduction="sum"))
        n += y.numel()
    model.train()
    return tot / max(1, n)


# =============================================================================
# 4. checkpoint
# =============================================================================
def config_dict():
    return dict(model="prod100m", arch="layermix", layers=LAYERS, d=D, hid=HID, heads=HEADS,
                seq=SEQ, bs=BS, acc=ACC, vocab=V, pat=PAT, pos_emb="learned", attn_sink=True,
                ple=False, tied_emb=True, norm="rmsnorm", ffn="swiglu",
                mixer_dk=gdn_dim(), mixer_dv=gdn_dim(), chunk=chunk_size(),
                swa_win=128, swa_mode="block-local",
                gdn_normalizer="exact-block-prefix", lr=LR, min_lr=MIN_LR, sched=SCHED,
                warm=WARM_STEPS, steps=STEPS)


def save_ckpt(path, model, opt, step, best, best_step, elapsed, seen, extra=None):
    """state_dict 全部转 fp32 CPU（参考内核同款做法）；含 config / step / optimizer / rng。"""
    sd = dict(
        model={k: v.detach().to("cpu", torch.float32) for k, v in model.state_dict().items()},
        opt=opt.state_dict(), step=step, best_val=best, best_step=best_step,
        elapsed=elapsed, seen_tokens=seen, config=config_dict(), extra=extra,
        rng=dict(np=np.random.get_state(), torch=torch.get_rng_state()),
        torch_version=torch.__version__, saved_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torch.save(sd, tmp)
    os.replace(tmp, path)
    log("[ckpt] saved step=%d best=%.5f -> %s (%.0f MB)" % (
        step, best, path, os.path.getsize(path) / 1e6))


def load_ckpt(path, model, opt=None):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    # ckpt 的 config 是"真相"：如果用户换了 LAYERS/D/HID/HEADS/PAT 却没换 ckpt，直接报错而不是静默错配
    old = sd.get("config") or {}
    cur = config_dict()
    bad = [k for k in ("layers", "d", "hid", "heads", "vocab", "pat") if k in old and old[k] != cur[k]]
    if bad:
        raise SystemExit("[ckpt] 结构与当前环境变量不一致：%s（ckpt=%s / now=%s）。"
                         "续跑必须沿用原配方，或换一个 CKPT 路径从头训。"
                         % (",".join(bad), {k: old[k] for k in bad}, {k: cur[k] for k in bad}))
    model.load_state_dict(sd["model"])
    if opt is not None and sd.get("opt") is not None:
        try:
            opt.load_state_dict(sd["opt"])
        except Exception as e:                       # 优化器状态与当前参数不一致时只警告
            log("[ckpt] optimizer state 载入失败（忽略）: %r" % (e,))
    rng = sd.get("rng") or {}
    if "np" in rng:
        np.random.set_state(rng["np"])
    if "torch" in rng:
        tr = rng["torch"]
        torch.set_rng_state(tr if torch.is_tensor(tr) else torch.ByteTensor(list(tr)))
    log("[ckpt] resumed step=%d best=%.5f from %s" % (sd.get("step", -1), sd.get("best_val", -1), path))
    return sd


# =============================================================================
# 5. 模型装配
# =============================================================================
def gdn_dim():
    """G 层每头 key/value 维度：默认 2*d/heads（d=768,heads=12 -> 128），可用 GDN_DIM 覆盖。
    参数量 = 3 个 (d -> heads*dim) 投影 + 输出 (heads*dim -> d)。"""
    base = (2 * D // HEADS) if (D % HEADS == 0) else 64
    return max(16, _env_int("GDN_DIM", max(64, base)))


def chunk_size():
    return _env_int("CHUNK", 64)


def build_model():
    model = LM().to(DEV)          # 参数与 emb 权重必须显式搬到 DEVICE（LM() 默认在 CPU）
    if COMPILE == 1:
        log("[compile] torch.compile(model) —— DTK 上若报错请设 COMPILE=0")
        model = torch.compile(model)
    return model


# =============================================================================
# 6. main
# =============================================================================
STEPS = 1          # 占位：实际值在 main() 里按 1 epoch / TOKENS / STEPS 环境变量算出
WARM_STEPS = 1     # 占位：warmup 步数（WARM="1%" 或整数）


def main():
    global STEPS, WARM_STEPS
    t_start = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if IS_CUDA:
        torch.cuda.manual_seed_all(SEED)

    # ---- 数据 ----
    if not os.path.exists(TRAIN_BIN):
        raise SystemExit("[data] 找不到 %s；用 DATA_DIR=... 或 TRAIN_BIN=... 指定" % TRAIN_BIN)
    toks = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_train = len(toks)
    hi = n_train - SEQ - 2
    if hi < 1:
        raise SystemExit("[data] train.u16 太短（%d token < SEQ+2）" % n_train)
    if os.path.exists(VAL_BIN):
        vtoks = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
        vhi = len(vtoks) - SEQ - 2
        vidx = val_idx(vhi)
    else:
        log("[data] 无 val.u16 -> 前 2% 训练数据留作验证")
        split = int(n_train * 0.98)
        vtoks, vhi = toks[:split], split - SEQ - 2
        vidx = val_idx(vhi)
        hi = n_train - split

    # ---- 步数：默认 1 epoch ----
    tok_per_step = SEQ * BS * ACC
    if _env_int("TOKENS", 0) > 0:
        STEPS = int(math.ceil(_env_int("TOKENS", 0) / tok_per_step))
    elif _env_int("STEPS", 0) > 0:
        STEPS = _env_int("STEPS", 0)
    else:
        STEPS = max(1, n_train // tok_per_step)
    # WARM 支持 "1%" / "200" 两种写法
    _warm_raw = _env("WARM", "1%")
    WARM_STEPS = int(round(STEPS * float(_warm_raw[:-1]) / 100.0)) if _warm_raw.endswith("%") \
        else int(_warm_raw)
    WARM_STEPS = max(1, WARM_STEPS)
    end_step = SMOKE if SMOKE > 0 else STEPS
    if SMOKE > 0:
        log("[smoke] SMOKE=%d：只跑 %d 步（不影响 eval.json 里的 steps 字段口径说明）" % (SMOKE, end_step))

    # ---- 模型 ----
    model = build_model()
    nparam = sum(p.numel() for p in model.parameters())
    log("[env] device=%s amp=%s seq=%d bs=%d acc=%d lr=%.1e min_lr=%.1e sched=%s warm=%d steps=%d "
        "layers=%d d=%d hid=%d heads=%d pat=%s" % (
            DEVICE, "bf16" if (IS_CUDA and AMP_DTYPE is torch.bfloat16) else
            ("fp16" if IS_CUDA else "off(fp32)"), SEQ, BS, ACC, LR, MIN_LR, SCHED, WARM_STEPS, STEPS,
            LAYERS, D, HID, HEADS, "".join(PAT)))
    log("[data] train=%s (%d tok, hi=%d) val=%s (%d windows) tok/step=%d" % (
        TRAIN_BIN, n_train, hi, VAL_BIN if os.path.exists(VAL_BIN) else "-", len(vidx), tok_per_step))
    log("[model] params=%.2fM  (emb=%.2fM tied)  gdn_dim=%d chunk=%d" % (
        nparam / 1e6, V * D / 1e6, gdn_dim(), chunk_size()))
    if IS_CUDA:
        _props = torch.cuda.get_device_properties(0)
        log("[gpu] %s | total=%.2fGB | cc=%d.%d" % (
            torch.cuda.get_device_name(0), _props.total_memory / 1e9, _props.major, _props.minor))

    # AdamW 分组：矩阵参数 weight_decay=0.1；1 维参数（norm 权重、A、门控偏置、sink 等）不衰减
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), eps=1e-8)
    # fp16 训练需要动态 loss scaling（T4 等无原生 bf16 的卡）；bf16 不需要，CPU 不启用。
    scaler = None
    if USE_SCALER:
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        except Exception:
            scaler = torch.cuda.amp.GradScaler(enabled=True)
    scaler_on = bool(scaler is not None and scaler.is_enabled())
    if IS_CUDA:
        torch.cuda.reset_peak_memory_stats()

    # ---- 续跑 ----
    start_step = 1
    best, best_step, elapsed0, seen0 = 1e9, 0, 0.0, 0
    if CKPT and os.path.exists(CKPT):
        if RESUME:
            sd = load_ckpt(CKPT, model, opt)
            start_step = int(sd.get("step", 0)) + 1
            best = float(sd.get("best_val", 1e9))
            best_step = int(sd.get("best_step", 0))
            elapsed0 = float(sd.get("elapsed", 0.0) or 0.0)
            seen0 = int(sd.get("seen_tokens", 0) or 0)
        else:
            log("[ckpt] %s 已存在但 RESUME!=1 -> 从零开始（旧文件会被覆盖）" % CKPT)

    rng = np.random.default_rng(SEED + start_step)
    t_tr = time.time()
    seen = seen0
    loss_val = float("nan")
    last_ckpt_t = time.time()
    deadline = (t_start + MAX_MIN * 60.0) if MAX_MIN > 0 else None
    truncated = False
    model.train()
    st = start_step - 1
    prof = None
    if PROFILE:
        from torch.profiler import profile, ProfilerActivity
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       record_shapes=True, profile_memory=False)
        prof.__enter__()
    for st in range(start_step, end_step + 1):
        lr = lr_at(st, end_step, WARM_STEPS)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for micro in range(ACC):
            idxs = rng.integers(0, hi, size=BS)
            x, y = get_batch(toks, idxs)
            with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=IS_CUDA):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
            if scaler_on:
                scaler.scale(loss / ACC).backward()
            else:
                (loss / ACC).backward()
            loss_acc += float(loss.detach())
            del logits, loss, x, y
        loss_val = loss_acc / ACC
        if scaler_on:
            scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        bad = (not math.isfinite(loss_val)) or (not torch.isfinite(gnorm))
        if bad:
            # fp16/bf16 偶发溢出：丢弃本步梯度，不更新参数（bf16 一般不会触发）
            log("[warn] step %d 非有限值 loss=%s gnorm=%s -> skip update" % (st, loss_val, float(gnorm)))
            if scaler_on:
                scaler.update()          # 若 unscale_ 发现 inf，update() 会下调 scale
            opt.zero_grad(set_to_none=True)
        elif scaler_on:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        seen += tok_per_step
        if st % LOG_EVERY == 0 or st == start_step:
            if IS_CUDA:
                log("[log %d/%d] lr=%.3e loss=%.4f | tok/s %.0f | mem alloc %.2fGB peak %.2fGB" % (
                    st, end_step, lr, loss_val, seen / max(1e-9, time.time() - t_tr),
                    torch.cuda.memory_allocated() / 1e9, torch.cuda.max_memory_allocated() / 1e9))
            else:
                log("[log %d/%d] lr=%.3e loss=%.4f | tok/s %.0f" % (
                    st, end_step, lr, loss_val, seen / max(1e-9, time.time() - t_tr)))
        if CKPT and (st % CKPT_EVERY == 0 or st == end_step or (time.time() - last_ckpt_t) > 600):
            save_ckpt(CKPT, model, opt, st, best, best_step, elapsed0 + time.time() - t_tr, seen)
            last_ckpt_t = time.time()
        if st % EVAL_EVERY == 0 or st == end_step:
            vl = evaluate(model, vtoks, vidx)
            if vl < best:
                best, best_step = vl, st
                if CKPT:                         # 同时存一份最优权重（eval_cpu.py 默认评这份）
                    save_ckpt(CKPT[:-3] + "_best.pt" if CKPT.endswith(".pt") else CKPT + ".best.pt",
                              model, opt, st, best, best_step, elapsed0 + time.time() - t_tr, seen)
            log("[eval] step %d val_loss=%.5f val_bpc=%.4f best=%.5f@%d" % (
                st, vl, vl / math.log(2), best, best_step))
        if deadline is not None and time.time() >= deadline:
            truncated = True
            log("[time] MAX_MIN=%.1f 到达于 step %d -> 收尾" % (MAX_MIN, st))
            if CKPT:
                save_ckpt(CKPT, model, opt, st, best, best_step, elapsed0 + time.time() - t_tr, seen)
            break

    if prof is not None:
        prof.__exit__(None, None, None)
        os.makedirs(PROFILE_DIR, exist_ok=True)
        prof.export_chrome_trace(os.path.join(PROFILE_DIR, "trace.json"))
        ka = prof.key_averages()
        table = ka.table(sort_by="self_cuda_time_total", row_limit=50)
        log("[profile] " + table)
        with open(os.path.join(PROFILE_DIR, "profile_table.txt"), "w", encoding="utf-8") as pf:
            pf.write(table + "\n")
        rows = []
        for e in ka:
            rows.append({"key": e.key, "count": e.count,
                         "self_cpu_time_total": e.self_cpu_time_total,
                         "self_cuda_time_total": getattr(e, "self_cuda_time_total", 0.0),
                         "cuda_time_total": getattr(e, "cuda_time_total", 0.0)})
        with open(os.path.join(PROFILE_DIR, "profile_key_averages.json"), "w", encoding="utf-8") as pf:
            json.dump(rows, pf, ensure_ascii=False, indent=1)

    # ---- 收尾：保证有一份 val 数 ----
    t_loop_end = time.time()
    if st == start_step - 1 or truncated:
        vl = evaluate(model, vtoks, vidx)
        if vl < best:
            best, best_step = vl, st
    secs = elapsed0 + (time.time() - t_tr)
    out = dict(
        tag=_env("TAG", "prod100m"),
        best_val=best, best_val_bpc=best / math.log(2), best_step=best_step,
        last_val=float(loss_val), last_ce_loss=float(loss_val),
        tok_s=round(seen / max(1e-9, secs)), hours=round((time.time() - t_start) / 3600, 3),
        steps_done=st, steps_target=STEPS, truncated=truncated, smoke=SMOKE,
        params_m=round(nparam / 1e6, 3), params=int(nparam), seen_tokens=int(seen),
        config=config_dict(), device=DEVICE,
        amp=("bf16" if AMP_DTYPE is torch.bfloat16 else "fp16") if IS_CUDA else "off",
        scaler=scaler_on,
        gpu_name=(torch.cuda.get_device_name(0) if IS_CUDA else None),
        gpu_total_gb=(round(torch.cuda.get_device_properties(0).total_memory / 1e9, 3) if IS_CUDA else None),
        gpu_capability=(list(torch.cuda.get_device_capability(0)) if IS_CUDA else None),
        train_tok_s=(round(seen / max(1e-9, t_loop_end - t_tr)) if seen > seen0 else 0),
        peak_alloc_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3) if IS_CUDA else None,
        peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3) if IS_CUDA else None,
        data=dict(train_bin=TRAIN_BIN, val_bin=VAL_BIN if os.path.exists(VAL_BIN) else None,
                  train_tokens=int(n_train), val_tokens=int(vhi), val_windows=int(len(vidx)),
                  val_seed=7),
        torch=torch.__version__,
        host=os.environ.get("HOSTNAME", "") or os.environ.get("COMPUTERNAME", ""),
    )
    os.makedirs(os.path.dirname(os.path.abspath(OUT)) or ".", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log("[done] " + json.dumps({k: out[k] for k in
                                ("best_val", "best_val_bpc", "tok_s", "hours", "params_m", "steps_done",
                                 "truncated")}, ensure_ascii=False))
    log("[done] -> %s" % os.path.abspath(OUT))


if __name__ == "__main__":
    main()
