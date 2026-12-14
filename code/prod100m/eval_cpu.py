#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prod100m/eval_cpu.py -- 100M 模型的 **CPU-only** 评测（硬性要求：分数必须回 CPU 算，同数据同口径）。

为什么必须 CPU
--------------
加速卡（海光 BW/DTK）上的 bf16 训练与 CPU fp32 训练/评测存在数值差异；为了让不同 run、不同硬件、
不同 dtype 的模型**可横向比较**，最终分数一律在本脚本里用 **fp32 + CPU** 重算：ckpt 里存的就是
fp32 CPU 的 state_dict（train.py 的 save_ckpt 已保证），本脚本只做 `map_location="cpu"` 载入。

指标
----
1. `val_bits_per_char`：在 val.u16 上按 token 计的交叉熵（nats/token）除以 ln(2)。
   本语料 vocab=9403、id 0=unk，做 char 级 byte-per-char 口径换算时**每个 token 就是 1 个原始字符槽位**
   （编码器是"字符→id"直映，见 char_vocab_hex.txt），故 bits/char = CE_nats / ln2。
   未训练/随机初始化时理论上界 ≈ log2(9403) ≈ 13.2（本机实测随机 logits 约 9.6，属正常：随机权重
   下的 logits 分布并非均匀，CE < log2(V)）。
2. 位置分桶 CE：把每条窗口的 1024 个位置切成前/中/后 1/3，各自算 CE → 看"离窗口起点越远是否越好"
   （对状态型混合器来说这等价于长上下文收益的粗检）。
3. **按距离分桶的 next-token exact-match**：对每个位置 t，找 token id `ids[t]` 在**同一条序列里**
   上一次出现的位置 p（规则与参考内核 evaluate() 的 copy-bucket 去重口径一致，只看 t 之前），
   距离 d = t - p 落入 le64 / 65_256 / gt256 三桶，统计模型在位置 t 的 top-1 预测是否正好是 ids[t]
   （即"复制上一次出现的 token"）。无历史的 token 不计入。桶内 = hit / count。
   附加：`acc_all`（全部位置 top-1 命中率）、`per_bucket_unigram`（语料 unigram 作为 1-gram 基线）。

用法
----
    python eval_cpu.py --ckpt ckpt.pt --val ids/val.u16 --tag smoke
    # 或全部走环境变量：CKPT=... VAL=... TAG=... python eval_cpu.py
参数（命令行优先，其次环境变量）：
    --ckpt / CKPT        train.py 存下的 checkpoint（必填）
    --val  / VAL         验证集 u16（默认 <ckpt 同目录>/../ids/val.u16，再退回 ./ids/val.u16）
    --tag  / TAG         输出文件后缀：eval_<tag>.json（默认用 ckpt 文件名去掉扩展）
    --windows / WINDOWS  用多少个固定验证窗口（默认 64；种子固定，跨 run 可比）
    --seq  / SEQ         窗口长度（默认取 ckpt config，再退回环境变量 SEQ，再退回 1024）
    --bs   / BS          batch（默认 4，CPU 上内存友好）
    --limit / LIMIT      最多评估多少个 token（0=不限，调试用）
输出：eval_<tag>.json + 一行汇总 stdout。
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- 与 train.py 保持同一份模型定义（内联复制，单文件可独立运行）----


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class GDNMix(nn.Module):
    """G 层：门控线性注意力状态混合器（与 train.py 逐字一致，保证 load_state_dict 通得过）。"""

    def __init__(self, d, heads=12, dk=None, dv=None, chunk=64):
        super().__init__()
        dk = int(dk or 128)
        dv = int(dv or dk)
        self.h, self.dk, self.dv, self.chunk = heads, dk, dv, chunk
        self.ln = RMSNorm(d)
        self.wq = nn.Linear(d, heads * dk, bias=False)
        self.wk = nn.Linear(d, heads * dk, bias=False)
        self.wv = nn.Linear(d, heads * dv, bias=False)
        self.wg = nn.Linear(d, heads, bias=True)
        self.A = nn.Parameter(torch.linspace(-1.0, 1.0, heads))
        self.wo = nn.Linear(heads * dv, d, bias=False)
        nn.init.constant_(self.wg.bias, -2.0)

    def forward(self, x):
        B, T, _ = x.shape
        hh = self.ln(x)
        C = min(self.chunk, T)
        q = F.normalize(self.wq(hh).view(B, T, self.h, self.dk), dim=-1)
        k = F.normalize(self.wk(hh).view(B, T, self.h, self.dk), dim=-1)
        v = self.wv(hh).view(B, T, self.h, self.dv)
        g = torch.exp(-F.softplus(self.wg(hh)) * F.softplus(self.A).view(1, 1, -1))
        if T % C:
            pad = C - (T % C)
            q = F.pad(q, (0, 0, 0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, 0, 0, pad))
            g = F.pad(g, (0, 0, 0, pad), value=1.0)
        Tp = q.shape[1]
        ar = torch.arange(C, device=x.device)
        keep = (ar.view(C, 1) >= ar.view(1, C)).to(g.dtype)
        out = torch.zeros(B, Tp, self.h, self.dv, device=x.device, dtype=torch.float32)
        S = torch.zeros(B, self.h, self.dk, self.dv, device=x.device, dtype=torch.float32)
        for s in range(0, Tp, C):
            qc, kc, vc = q[:, s:s + C], k[:, s:s + C], v[:, s:s + C]
            gc = g[:, s:s + C].permute(0, 2, 1)
            P = torch.cumprod(gc, 2)
            invP = 1.0 / P.clamp_min(1e-30)
            w = torch.einsum("bihd,bjhd->bhij", qc, kc) * (P.unsqueeze(-1) * invP.unsqueeze(-2)) * keep
            r_intra = torch.einsum("bhij,bjhd->bihd", w, vc)
            r_inter = torch.einsum("bihd,bhde->bihe", qc, S) * P.permute(0, 2, 1).unsqueeze(-1)
            den = 1.0 + w.sum(-1)
            out[:, s:s + C] = (r_intra + r_inter) / den.permute(0, 2, 1).unsqueeze(-1)
            PC = P[:, :, -1:]
            S = PC.permute(0, 2, 1).unsqueeze(-1) * S + torch.einsum(
                "bihd,bihe->bhde",
                kc * (PC.permute(0, 2, 1).unsqueeze(-1) * invP.permute(0, 2, 1).unsqueeze(-1)), vc)
        return self.wo(out[:, :T].reshape(B, T, self.h * self.dv).to(x.dtype))


def _swa_mask(w, device):
    i = torch.arange(w, device=device).view(w, 1)
    j = torch.arange(2 * w, device=device).view(1, 2 * w)
    return (j - i) <= (w - 1)


def _sink_attn(q, k, v, mask, sink):
    s = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~mask.view(1, 1, *mask.shape), -1e9)
    s0 = torch.zeros(*s.shape[:-1], 1, device=s.device, dtype=s.dtype)
    p = torch.softmax(torch.cat([s, s0], -1), -1)
    y = torch.einsum("bhqk,bhkd->bhqd", p[..., :-1], v)
    return y + p[..., -1:].squeeze(-1).unsqueeze(-1) * sink


class SWAMix(nn.Module):
    """A 层：块局部滑动窗口注意力（与 train.py 逐字一致）。"""

    def __init__(self, d, heads=12, win=128):
        super().__init__()
        self.h, self.dh, self.win = heads, d // heads, win
        self.ln = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.sink = nn.Parameter(torch.zeros(1, 1, heads, 1, d // heads))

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
        pre_k = kb.roll(1, dims=2)[:, :, :w]
        pre_v = vb.roll(1, dims=2)[:, :, :w]
        sink = self.sink.expand(B * C, -1, -1, -1)
        y = torch.empty(B * C, self.h, w, self.dh, device=x.device, dtype=qb.dtype)
        mask = _swa_mask(w, x.device)
        for jj in range(C):
            kc = torch.cat([pre_k[jj::C], kb[jj::C]], 2)
            vc = torch.cat([pre_v[jj::C], vb[jj::C]], 2)
            y[jj::C] = _sink_attn(qb[jj::C], kc, vc, mask, sink[jj::C])
        y = y.view(B, C, self.h, w, self.dh).permute(0, 1, 3, 2, 4).reshape(B, Tp, -1)
        return self.o(y[:, :T])


class MixLayer(nn.Module):
    def __init__(self, d, hid, kind, heads=12):
        super().__init__()
        self.kind = kind
        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.up = nn.Linear(d, hid, bias=False)
        self.gate = nn.Linear(d, hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        if kind == "G":
            self.mix = GDNMix(d, heads=heads)
        elif kind in ("A", "S"):
            self.mix = SWAMix(d, heads=heads)
        else:
            self.mix = None

    def forward(self, x):
        if self.mix is not None:
            x = x + self.mix(self.ln1(x))
        h = self.ln2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class LM(nn.Module):
    def __init__(self, vocab, d, hid, heads, seq, pat):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(seq, d))
        self.sink = nn.Parameter(torch.zeros(1, d))
        self.blocks = nn.ModuleList([MixLayer(d, hid, t, heads=heads) for t in pat])
        self.norm = RMSNorm(d)
        self.vocab = vocab

    def forward(self, ids):
        B, T = ids.shape
        h = self.emb(ids) + self.pos[:T]
        h = h + self.sink * (torch.arange(T, device=ids.device) == 0).view(1, T, 1).to(h.dtype)
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        return F.linear(h, self.emb.weight)


# ---- 模型装配：完全由 ckpt 的 config 决定 ----
def model_from_config(cfg):
    pat = list(cfg.get("pat") or ["G", "G", "G", "A"])
    layers = int(cfg.get("layers", len(pat)))
    if len(pat) != layers:
        pat = (pat * (layers // max(1, len(pat)) + 1))[:layers]
    return LM(int(cfg["vocab"]), int(cfg["d"]), int(cfg["hid"]), int(cfg["heads"]),
              int(cfg.get("seq", 1024)), pat)


def log(s=""):
    print(s, flush=True)


# ---- 距离分桶用的"上一次出现"表：O(B*T) 纯 numpy，与参考内核 suffix_labels_np 同口径 ----
def last_occurrence(ids_np):
    """lab[b, t] = 最大的 p < t 使 ids[b, p] == ids[b, t]；无则 -1。
    返回 int64 [B,T]。纯 Python dict 逐行扫描（1024×64 = 6.5 万次 dict 操作/批，CPU 可忽略）。"""
    B, T = ids_np.shape
    lab = np.full((B, T), -1, dtype=np.int64)
    for b in range(B):
        last = {}
        row = ids_np[b].tolist()
        for t in range(T):
            v = row[t]
            p = last.get(v)
            if p is not None:
                lab[b, t] = p
            last[v] = t
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("CKPT", ""))
    ap.add_argument("--val", default=os.environ.get("VAL", ""))
    ap.add_argument("--tag", default=os.environ.get("TAG", ""))
    ap.add_argument("--windows", type=int, default=int(os.environ.get("WINDOWS", "64")))
    ap.add_argument("--seq", type=int, default=int(os.environ.get("SEQ", "0")))
    ap.add_argument("--bs", type=int, default=int(os.environ.get("BS", "4")))
    ap.add_argument("--limit", type=int, default=int(os.environ.get("LIMIT", "0")))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NTHREADS", "0")))
    ap.add_argument("--out", default=os.environ.get("OUT", ""))
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)

    if not a.ckpt or not os.path.exists(a.ckpt):
        raise SystemExit("[eval] 需要 --ckpt（或 CKPT=）：接 train.py 存下的 .pt")
    t0 = time.time()

    # ---- 载入 ckpt（fp32 CPU）----
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = sd.get("config") or {}
    if not cfg:
        raise SystemExit("[eval] ckpt 里没有 config 字段，无法重建模型（请用 train.py 新版存盘）")
    model = model_from_config(cfg).float()
    state = sd.get("model") or sd.get("state_dict")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit("[eval] state_dict 不匹配 missing=%s unexpected=%s" % (missing[:5], unexpected[:5]))
    model.eval()
    nparam = sum(p.numel() for p in model.parameters())
    seq = a.seq or int(cfg.get("seq", 1024))
    if seq > int(cfg.get("seq", seq)):
        raise SystemExit("[eval] --seq=%d 超过训练时的位置嵌入长度 %s" % (seq, cfg.get("seq")))
    V = int(cfg["vocab"])
    log("[eval] ckpt=%s step=%s params=%.2fM d=%d hid=%d heads=%d layers=%d pat=%s seq=%d device=cpu fp32" % (
        a.ckpt, sd.get("step", "-"), nparam / 1e6, cfg["d"], cfg["hid"], cfg["heads"],
        cfg["layers"], "".join(cfg.get("pat") or []), seq))

    # ---- 验证集 ----
    val = a.val
    if not val:
        for cand in (os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "ids", "val.u16"),
                     os.path.join("ids", "val.u16"),
                     os.path.join(os.path.dirname(os.path.abspath(__file__)), "ids", "val.u16")):
            if os.path.exists(cand):
                val = cand
                break
    if not val or not os.path.exists(val):
        raise SystemExit("[eval] 找不到 val.u16；用 --val 或 VAL= 指定")
    toks = np.memmap(val, dtype=np.uint16, mode="r")
    hi = len(toks) - seq - 2
    if hi < 1:
        raise SystemExit("[eval] val.u16 太短：%d token < seq+2" % len(toks))
    # 固定窗口（种子 7，与 train.py val_idx 同源）：跨 run / 跨硬件完全可比
    idxs = np.random.default_rng(7).integers(0, hi, size=a.windows)
    if a.limit > 0:
        idxs = idxs[:max(1, a.limit // (seq * a.bs))]
    nwin = len(idxs)

    buckets = {"le64": [0, 0], "65_256": [0, 0], "gt256": [0, 0]}
    pos_sum = [0.0, 0.0, 0.0]
    pos_n = [0.0, 0.0, 0.0]
    ce_sum, ce_tail_sum, n_tok = 0.0, 0.0, 0
    hit_all, hist_n = 0, 0
    t_eval = time.time()
    for s in range(0, nwin, a.bs):
        rows = idxs[s:s + a.bs]
        x_np = np.stack([toks[i:i + seq + 1] for i in rows]).astype(np.int64)
        x = torch.from_numpy(x_np[:, :-1])
        y = torch.from_numpy(x_np[:, 1:])
        logits = model(x).float()
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(y.shape)
        ce_sum += float(loss.sum())
        ce_tail_sum += float(loss[:, seq // 2:].sum())
        n_tok += y.numel()
        third = seq // 3
        for j, (lo, hh) in enumerate(((0, third), (third, 2 * third), (2 * third, seq))):
            pos_sum[j] += float(loss[:, lo:hh].sum())
            pos_n[j] += loss[:, lo:hh].numel()
        # ---- 按距离分桶的 next-token exact-match ----
        lab = last_occurrence(x_np[:, :-1])          # 位置 t 的"同 id 上次出现"，只在 t 之前找
        pred = logits[:, :-1].argmax(-1)             # 预测位置 t+1 的 token
        tgt = x_np[:, 1:]                            # 位置 t+1 的真实 token
        lab_t = lab[:, 1:]                           # 与 tgt 对齐：lab_t[b,t] = 上一个等于 tgt[b,t] 的位置
        has = torch.from_numpy(lab_t >= 0)
        tpos = torch.arange(1, seq, dtype=torch.long).view(1, -1)
        dist = tpos - torch.from_numpy(np.maximum(lab_t, 0))
        hit = (pred == torch.from_numpy(tgt)) & has
        hit_all += int(hit.sum())
        hist_n += int(has.sum())
        for name, m in (("le64", has & (dist <= 64)),
                        ("65_256", has & (dist > 64) & (dist <= 256)),
                        ("gt256", has & (dist > 256))):
            buckets[name][0] += int((hit & m).sum())
            buckets[name][1] += int(m.sum())
        del logits, loss, x, y
    secs = max(1e-9, time.time() - t_eval)

    ce = ce_sum / max(1, n_tok)
    bpc = ce / math.log(2)
    res = dict(
        tag=a.tag or os.path.splitext(os.path.basename(a.ckpt))[0],
        ckpt=os.path.abspath(a.ckpt),
        step=sd.get("step"), best_val_train=sd.get("best_val"),
        val_bits_per_char=round(bpc, 5),
        val_ce_nats=round(ce, 5),
        val_ce_tail_half=round(ce_tail_sum / max(1, n_tok - nwin * (seq // 2)), 5),
        pos_ce=[round(pos_sum[j] / max(1.0, pos_n[j]), 5) for j in range(3)],
        pos_ce_bits=[round(pos_sum[j] / max(1.0, pos_n[j]) / math.log(2), 5) for j in range(3)],
        copy_bucket_acc={k: (round(v[0] / v[1], 5) if v[1] else None) for k, v in buckets.items()},
        copy_bucket_n={k: v[1] for k, v in buckets.items()},
        copy_acc_all=round(hit_all / hist_n, 5) if hist_n else None,
        copy_acc_n=hist_n,
        acc_all=round(hit_all / max(1, n_tok - nwin), 5),
        tokens=int(n_tok), windows=int(nwin), seq=int(seq), val_file=os.path.abspath(val),
        val_seed=7, device="cpu", dtype="float32",
        params_m=round(nparam / 1e6, 3), config=cfg, torch=torch.__version__,
        tok_s=round(n_tok / secs), secs=round(time.time() - t0, 2),
        rand_ce_upper=round(math.log2(V), 4),
        notes="bits/char = CE_nats/ln2（编码为字符级 1 token=1 char 槽位）；"
              "copy bucket = 同序列内该 token 上次出现的距离分桶，统计 top-1 命中率",
    )
    out = a.out or ("eval_%s.json" % res["tag"])
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    log("[eval] %s step=%s val_bpc=%.4f (ce=%.4f nats) pos_ce=%s copy_acc=%s (n=%s) acc_all=%.4f "
        "tok=%d %.1fs -> %s" % (
            res["tag"], res["step"], res["val_bits_per_char"], res["val_ce_nats"],
            res["pos_ce"], res["copy_bucket_acc"], res["copy_bucket_n"], res["acc_all"],
            res["tokens"], res["secs"], out))


if __name__ == "__main__":
    main()
