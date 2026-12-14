"""Ledger 精确访问通道（最小实现，供阅读/复用）。

动机：全注意力每层让每个 query 读全部历史 O(T)；Ledger 只让 query t 读
  (a) 局部窗  j <= t < j + W
  (b) 前缀里每种 token 类型的最近一次出现位置（"台账"）
并规定位置 j 在 t > max(n(j), j+W) 之后永久不可读（n(j) = j 之后同类型下一次出现）。
所以可读集合大小 O(W + #类型)，可纯 numpy 预计算，均摊读量较全因果注意力少 20–56%
（实测见 project/PAPER.md §3.5）。

用法：
    vis = ledger_vis(ids, W=512, mode="led")   # bool [B,T,T]，True=query i 可读 key j
    assert vis[0, 10, 3] is True               # 近邻可读
    assert vis[0, 10, 0] == (0 >= 10 - 512)    # 台账规则见 ledger_expiry
"""
import numpy as np
import torch


def ledger_expiry(ids, W):
    """e[b, j] = 位置 j 最后一次可被读取的查询位置（含），clamp 到 T-1。
    n(j) = j 之后同类型下一次出现位置（无则 T）；e(j) = min(T-1, max(n(j), j+W))。"""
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
    e = np.maximum(e, np.arange(T, dtype=np.int64)[None, :] + np.int64(W))
    np.minimum(e, T - 1, out=e)
    return torch.from_numpy(e).to(ids.device)


def ledger_vis(ids, W, mode="led"):
    """bool [B,T,T]：vis[b,i,j] = query i 可读 key j。
    led:  j<=i 且 i<=e(j)（窗口 ∪ 台账）
    win:  j<=i 且 i-j<W（只窗口对照）
    attn: 返回 None（调用方用 is_causal=True 走全注意力对照）"""
    if mode == "attn":
        return None
    T = ids.shape[1]
    i = torch.arange(T, device=ids.device).view(1, T, 1)
    j = torch.arange(T, device=ids.device).view(1, 1, T)
    if mode == "win":
        return (j <= i) & ((i - j) < W)
    e = ledger_expiry(ids, W).view(ids.shape[0], 1, T)
    return (j <= i) & (i <= e)


if __name__ == "__main__":
    ids = torch.randint(0, 50, (1, 64))
    for mode in ("led", "win"):
        v = ledger_vis(ids, W=16, mode=mode)
        print(mode, "avg reads/query = %.1f" % float(v.sum(-1).float().mean()), "shape", tuple(v.shape))
