# -*- coding: utf-8 -*-
"""P111 SSFA recency 距离修复的最小 CPU 自测（不训练、不联网、不写结果文件）。

用法（在 D:\\czsai\\vmlm 下）:
    python _opt\\_ssfa_recency_selftest.py

做法:
  1. 从 mk_cpu_combo.py 的 BODY 模板原样 exec 出修复后的 SSFAChunked（不复制实现）；
  2. 仅在内存中把两处 dist 行换回旧式 (key - query)，exec 出旧版 SSFAChunked；
  3. 同一权重、同一输入对比（hard forward 与 _soft_forward 两条路径）:
       - 旧版 use_rec=True 与 use_rec=False 逐位一致 -> recency 项对可见键恒为 0；
       - 新版 use_rec=True 与 use_rec=False 不同且输出有限 -> recency 项已生效；
       - slope 梯度: 旧版恒 0（死参数），新版非 0 有限；
  4. 打印 recency 距离/偏置表、零内容显著性时的 top-k 选择，以及 T=1024 初值量级。
"""
import math
import os
import sys

import torch
import torch.nn.functional as F

try:  # Windows PowerShell 管道下默认 cp936，显式切 UTF-8 以免中文输出乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "mk_cpu_combo.py")
NEW_DIST = "dist = (idx[s:e].view(be, 1) - idx.view(1, T)).clamp(min=0).float()"
OLD_DIST = "dist = (idx.view(1, T) - idx[s:e].view(be, 1)).clamp(min=0).float()"


def load_body():
    src = open(GEN, encoding="utf-8").read()
    body = src.split("BODY = r'''", 1)[1].split("'''\n\nARMS =", 1)[0]
    return body


def ns_from_body(body, arm="S1C", steps=2400, seed=1):
    """exec BODY 模板（只定义常量/类/函数，__name__ != "__main__" 不触发训练）。"""
    code = (body.replace("__ARM__", arm).replace("__STEPS__", str(steps))
            .replace("__SEED__", str(seed)))
    ns = {"__name__": "__ssfa_recency_selftest__"}
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("HK_")}
    try:
        exec(compile(code, "<mk_cpu_combo.BODY:%s>" % arm, "exec"), ns)
    finally:
        os.environ.update(saved)
    return ns


def mk(ns, state=None, seed=123, **kw):
    torch.manual_seed(seed)
    m = ns["SSFAChunked"](**kw)
    if state is not None:
        m.load_state_dict(state)
    return m


def prep_soft(m, rec=True):
    m.soft = True
    m.train()
    m._tstep = 0
    m.tp = None
    m.dloss = None
    m.cover = 0.0
    m.tau_now = 1.5
    m.use_rec = rec
    return m


def main():
    torch.set_num_threads(2)
    body = load_body()
    n_new = body.count(NEW_DIST)
    n_old = body.count(OLD_DIST)
    print("[extract] mk_cpu_combo.py BODY: new-dist lines=%d, old-dist lines=%d" % (n_new, n_old))
    assert n_new == 2 and n_old == 0, "期望恰好两处新版 dist（forward + _soft_forward）"
    old_body = body.replace(NEW_DIST, OLD_DIST)
    assert old_body.count(OLD_DIST) == 2 and old_body.count(NEW_DIST) == 0
    assert body.count("idx.view(T, 1)") == old_body.count("idx.view(T, 1)") == 1  # DSD 教师，未动
    ns_new = ns_from_body(body)
    ns_old = ns_from_body(old_body)
    print("[extract] ns_new / ns_old SSFAChunked loaded from BODY; "
          "DSD MidDenseAttn line left untouched (out of scope)")

    slope0 = float(F.softplus(torch.tensor(-2.0)))
    print("[scale] self.slope init=-2.0 -> softplus(slope)=%.6f (learnable)" % slope0)

    # ---------- 1) recency 距离/偏置表（逐字复现两处 if 分支的公式） ----------
    T, chunk = 8, 4
    idx = torch.arange(T)
    s, e = 0, T
    be = e - s
    qidx = idx[s:e].view(be, 1)
    kidx = idx.view(1, T)
    valid = kidx < qidx                               # 与 BODY 一致: i < t（严格因果，对角线被 mask）
    dist_old = (kidx - qidx).clamp(min=0).float()     # 旧式: clamp(key - query, 0)
    dist_new = (qidx - kidx).clamp(min=0).float()     # 新式: clamp(query - key, 0)
    bias_old = -slope0 * dist_old
    bias_new = -slope0 * dist_new
    fac_old = torch.exp(bias_old)
    fac_new = torch.exp(bias_new)
    vo = bias_old[valid]
    vn = bias_new[valid]
    dn = dist_new[valid]
    print("[formula] T=%d, chunk=%d, valid=%s (i < t; 对角线/未来键随后 masked_fill -1e9)" % (
        T, chunk, bool(valid.sum() > 0)))
    print("[old] valid 键 dist 唯一值=%s ; recency 偏置唯一值=%s ; 乘性因子 exp(bias) 唯一值=%s" % (
        sorted(set(round(float(x), 6) for x in dist_old[valid])),
        sorted(set(round(float(x), 6) for x in vo)),
        sorted(set(round(float(x), 6) for x in fac_old[valid]))))
    print("[new] valid 键 dist: min=%.0f max=%.0f 唯一值=%s" % (
        float(dn.min()), float(dn.max()), [int(x) for x in sorted(set(dn.tolist()))]))
    print("[new] valid 键 recency 偏置: min=%.6f max=%.6f ; exp(bias): min=%.6f max=%.6f ; all finite=%s" % (
        float(vn.min()), float(vn.max()), float(fac_new[valid].min()), float(fac_new[valid].max()),
        bool(torch.isfinite(vn).all() and torch.isfinite(fac_new).all())))
    q = 7
    row = [("key=%d" % i, "d=%d" % int(dist_new[q, i]), "bias=%.4f" % float(bias_new[q, i]),
            "exp=%.4f" % float(fac_new[q, i])) for i in range(q)]
    print("[new] 查询 q=7 的可见键（由近到远: key 6..0）: " + " | ".join(
        "%s %s %s %s" % x for x in row[::-1]))
    assert float(vo.abs().max()) == 0.0 and float(dist_old[valid].max()) == 0.0
    assert float(fac_old[valid].min()) == 1.0 and float(fac_old[valid].max()) == 1.0
    assert float((dn >= 1).all()) and float((vn < 0).all())
    # 距离越大偏置越小（单调），且非平凡
    chk = bias_new[7, :7]
    assert bool((chk[1:] > chk[:-1]).all()), "new bias 应随距离严格递减（key 0 最远最负 -> key 6 最近最不负）"
    assert float((dist_new[7, :7] - torch.arange(7, 0, -1).float()).abs().max()) == 0.0
    Tmax = 1024
    maxpen = slope0 * (Tmax - 1)
    print("[scale] T=%d 初值下最大惩罚 slope*%d=%.3f（有限，纯加法 bias）；d=1 时 exp(-bias)=%.4f" % (
        Tmax, Tmax - 1, maxpen, math.exp(-slope0)))
    assert math.isfinite(maxpen)

    # ---------- 2) 零内容显著性时 top-k 选择（只由 recency 决定） ----------
    T2, kk, ss, ee = 16, 4, 8, 16
    idx2 = torch.arange(T2)
    q2 = idx2[ss:ee].view(ee - ss, 1)
    k2 = idx2.view(1, T2)
    valid2 = k2 < q2
    sal_old = (-slope0 * (k2 - q2).clamp(min=0).float()).masked_fill(~valid2.unsqueeze(0), -1e9)
    sal_new = (-slope0 * (q2 - k2).clamp(min=0).float()).masked_fill(~valid2.unsqueeze(0), -1e9)
    sel_old = sal_old.topk(kk, dim=-1).indices
    sel_new = sal_new.topk(kk, dim=-1).indices
    print("[select] qs=ks=0（内容显著性全等）时 top-%d 选中键集合:" % kk)
    for t in (8, 12, 15):
        a = sorted(sel_old[0, t - ss].tolist())
        b = sorted(sel_new[0, t - ss].tolist())
        print("  query t=%2d: old=%s  new=%s" % (t, a, b))
        assert set(b) == set(range(t - kk, t)), "new 应选最近 kk 个可见键"
        assert a == list(range(kk)), "old 对同分键取最小下标（0..k-1），与距离无关"
    print("[select] old 选 0..3（与 query 距离无关，tie-break 取最小下标）; "
          "new 选 t-1..t-4（最近 kk 个）")

    # ---------- 3) 真实 SSFAChunked 前向对比（同一权重/输入） ----------
    B, T3, d = 2, 16, 32
    kw = dict(d=d, heads=4, k=8, dk=8, chunk=8)
    torch.manual_seed(7)
    x = torch.randn(B, T3, d)
    pos = torch.randn(T3, d)
    prev_x = torch.randn(B, T3, d)
    labels = torch.full((B, T3), -1, dtype=torch.long)
    for t in range(1, T3):
        labels[:, t] = (t - 1) // 2
    base = mk(ns_new, seed=123, **kw)
    state = {k: v.detach().clone() for k, v in base.state_dict().items()}
    m_new = mk(ns_new, state, **kw)
    m_old = mk(ns_old, state, **kw)
    m_norec = mk(ns_new, state, **kw)
    m_norec.use_rec = False
    m_old.soft = False
    m_new.soft = False
    m_norec.soft = False
    with torch.no_grad():
        o_old, _ = m_old(x, pos, prev_x)
        o_new, _ = m_new(x, pos, prev_x)
        o_nr, _ = m_norec(x, pos, prev_x)
    eq_old = torch.equal(o_old, o_nr)
    dmax = float((o_new - o_old).abs().max())
    print("[hard] old(rec=True) vs no-rec bitwise equal=%s ; new vs old max|diff|=%.6f ; "
          "new finite=%s" % (eq_old, dmax, bool(torch.isfinite(o_new).all())))
    assert eq_old, "旧版 rec 应与关闭 rec 完全相同"
    assert dmax > 1e-3 and bool(torch.isfinite(o_new).all())

    def hard_grad(m):
        m.soft = False
        m.train()
        m.zero_grad(set_to_none=True)
        out, aux = m(x, pos, prev_x, labels=labels, want_aux=True)
        loss = out.pow(2).mean() + aux
        loss.backward()
        return (None if m.slope.grad is None else float(m.slope.grad)), float(aux.detach()), float(loss.detach())

    g_old, aux_old, l_old = hard_grad(mk(ns_old, state, **kw))
    g_new, aux_new, l_new = hard_grad(mk(ns_new, state, **kw))
    print("[hard-grad] slope.grad: old=%s (aux=%.4f) ; new=%s (aux=%.4f)" % (
        g_old, aux_old, g_new, aux_new))
    assert g_old is not None and abs(g_old) == 0.0, "旧版 slope 梯度应恒 0"
    assert g_new is not None and math.isfinite(g_new) and abs(g_new) > 1e-8, "新版 slope 应有非零梯度"

    # ---------- 4) _soft_forward（S1Z/S1P/S1XZ 训练路径） ----------
    T4, d4 = 264, 32
    kw4 = dict(d=d4, heads=4, k=8, dk=8, chunk=64)
    torch.manual_seed(11)
    x4 = torch.randn(1, T4, d4)
    pos4 = torch.randn(T4, d4)
    prev4 = torch.randn(1, T4, d4)
    lab4 = torch.full((1, T4), -1, dtype=torch.long)
    for t in range(1, T4):
        lab4[:, t] = t - 1
    base4 = mk(ns_new, seed=321, **kw4)
    st4 = {k: v.detach().clone() for k, v in base4.state_dict().items()}
    s_old = prep_soft(mk(ns_old, st4, **kw4))
    s_new = prep_soft(mk(ns_new, st4, **kw4))
    s_nr = prep_soft(mk(ns_new, st4, **kw4), rec=False)
    with torch.no_grad():
        q_old, _ = s_old(x4, pos4, prev4)
        q_new, _ = s_new(x4, pos4, prev4)
        q_nr, _ = s_nr(x4, pos4, prev4)
    eq_old4 = torch.equal(q_old, q_nr)
    dmax4 = float((q_new - q_old).abs().max())
    print("[soft] T=%d>SOFT_K=256 候选选择生效: old vs no-rec bitwise equal=%s ; "
          "new vs old max|diff|=%.6f ; new finite=%s" % (T4, eq_old4, dmax4,
                                                       bool(torch.isfinite(q_new).all())))
    assert eq_old4 and dmax4 > 1e-3 and bool(torch.isfinite(q_new).all())

    def soft_grad(m):
        prep_soft(m)
        m.zero_grad(set_to_none=True)
        out, aux = m(x4, pos4, prev4, labels=lab4, want_aux=True)
        loss = out.pow(2).mean() + aux
        loss.backward()
        return (None if m.slope.grad is None else float(m.slope.grad)), float(aux.detach()), float(loss.detach())

    gs_old, auxs_old, ls_old = soft_grad(mk(ns_old, st4, **kw4))
    gs_new, auxs_new, ls_new = soft_grad(mk(ns_new, st4, **kw4))
    print("[soft-grad] slope.grad: old=%s (aux=%.4f) ; new=%s (aux=%.4f)" % (
        gs_old, auxs_old, gs_new, auxs_new))
    assert gs_old is not None and abs(gs_old) == 0.0, "旧版 soft slope 梯度应恒 0"
    assert gs_new is not None and math.isfinite(gs_new) and abs(gs_new) > 1e-8, "新版 soft slope 应有非零梯度"

    print("PASS: 旧版 recency 项对因果可见键恒 0（slope 死参数）; "
          "新版 dist=clamp(query-key,0) 随距离严格递增、偏置严格递减、非平凡且数值有限; "
          "hard/soft 两处均已生效。")


if __name__ == "__main__":
    main()
