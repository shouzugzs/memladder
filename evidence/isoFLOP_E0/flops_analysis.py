# -*- coding: utf-8 -*-
"""纸面归因：把 12M 各臂的每 token 训练 FLOPs 算清，做「等 FLOPs 对照」并外推。

曲线数据来自 Kaggle kernel 日志（_opt/logs_kaggle/*.log，每 200 步一次 val）。
FLOPs 口径（训练，前向+反向约 3×前向）：
  dense  : 6*P                       （P=参数量；embedding 查找按 0 计，忽略）
  full attn : 3 * 4*T*D*L            （QK^T + AV，每 token 前向 4*T*D，乘 L 层）
  local attn: 3 * 4*w*D*L            （窗宽 w 的带宽注意力）
  SSFA      : 3 * (2*T*dk + 4*k*D)   （显著性 qk + 内容 qk/AV；dk=32,k=64）
  holo      : 3 * (2*D*dv*2 + 2*dc*dv) （wv/wo + 状态外积/读）
"""
import math

D, L = 256, 12
T_LIST = (1024, 2048)


def flops_tok(P_m, T, kind, w=512, k=64, dk=32):
    dense = 6 * P_m * 1e6
    if kind == "trans":
        attn = 3 * 4 * T * D * L
    elif kind == "ssfa":
        attn = 3 * (2 * T * dk + 4 * k * D)
    elif kind == "hybrid":          # local window（只在中层 1 处注入，不乘层数）+ SSFA
        attn = 3 * (4 * w * D) + 3 * (2 * T * dk + 4 * k * D)
    else:
        attn = 0
    holo = 3 * (2 * D * 16 * 2 + 2 * 96 * 32)   # dv~16 量级，小项
    return dense + attn + (holo if kind in ("ssfa", "hybrid") else 0)


# (臂, params(M), kind)
ARMS = [("T0s", 12.33, "trans"), ("S0", 12.28, "ssfa"), ("S1/S1C", 12.30, "ssfa"),
        ("F1/F1C", 12.56, "hybrid")]
print("== 每 token 训练 FLOPs（MFLOP）==")
print("%-9s %-7s %10s %10s" % ("arm", "kind", "T=1024", "T=2048"))
F = {}
for name, P, kind in ARMS:
    for T in T_LIST:
        F[(name, T)] = flops_tok(P, T, kind) / 1e6
    print("%-9s %-7s %10.1f %10.1f" % (name, kind, F[(name, 1024)], F[(name, 2048)]))

print("\n== 等 FLOPs 所需步数（以各基准臂为参照）==")
for T in T_LIST:
    base = F[("T0s", T)]
    print("T=%d: T0s 每 token %.1f MFLOP" % (T, base))
    for name, _, _ in ARMS:
        if name == "T0s":
            continue
        ratio = F[(name, T)] / base
        print("  %-9s FLOPs 比 = %.2f → 等 FLOPs 步数 = 基准步数 × %.2f"
              % (name, ratio, 1 / ratio))

# ---------------- 曲线尾部指数拟合 ----------------
CURVES = {
    # T=1024, 2400 步（同调度，可直接比较）
    "T0s-2k": ([(1200, 3.3669), (1400, 3.2545), (1600, 3.1841), (1800, 3.1319),
                (2000, 3.0898), (2200, 3.0653), (2400, 3.0484)], 1024, "trans"),
    "S1-2k": ([(1200, 3.3296), (1400, 3.2496), (1600, 3.1919), (1800, 3.1494),
               (2000, 3.1086), (2200, 3.0904), (2400, 3.0806)], 1024, "ssfa"),
    "F1-2k": ([(1200, 3.3210), (1400, 3.2391), (1600, 3.1792), (1800, 3.1301),
               (2000, 3.0896), (2200, 3.0693), (2400, 3.0580)], 1024, "hybrid"),
    "T0-2k": ([(1200, 3.3578), (1400, 3.2504), (1600, 3.1853), (1800, 3.1250),
               (2000, 3.0819), (2200, 3.0573), (2400, 3.0403)], 1024, "trans"),
    # T=2048, 1200 步
    "T0s-k2k": ([(600, 4.2520), (800, 3.9806), (1000, 3.8382), (1200, 3.7777)], 2048, "trans"),
    "S1C-k2k": ([(600, 3.7463), (800, 3.5966), (1000, 3.5117), (1200, 3.4730)], 2048, "ssfa"),
    "S0-k2k": ([(600, 3.8774), (800, 3.7283), (1000, 3.6435), (1200, 3.6049)], 2048, "ssfa"),
    "F1C-k2k": ([(600, 3.7509), (800, 3.5913), (1000, 3.5103), (1200, 3.4689)], 2048, "hybrid"),
}


def fit_exp(pts):
    """L(s) = c + A*exp(-s/tau)，网格搜 tau。"""
    best = None
    for tau in [50 * i for i in range(1, 200)]:
        xs = [math.exp(-s / tau) for s, _ in pts]
        ys = [y for _, y in pts]
        n = len(pts)
        sx, sy = sum(xs), sum(ys)
        sxx = sum(x * x for x in xs)
        sxy = sum(x * y for x, y in zip(xs, ys))
        den = n * sxx - sx * sx
        if abs(den) < 1e-12:
            continue
        A = (n * sxy - sx * sy) / den
        c = (sy - A * sx) / n
        err = sum((c + A * x - y) ** 2 for x, y in zip(xs, ys))
        if best is None or err < best[0]:
            best = (err, c, A, tau)
    err, c, A, tau = best
    return c, A, tau, math.sqrt(err / len(pts))


print("\n== 尾部指数拟合 L = c + A·exp(-s/tau)（仅用后段点，近邻外推更稳）==")
fits = {}
for name, (pts, T, kind) in CURVES.items():
    c, A, tau, rmse = fit_exp(pts)
    fits[name] = (c, A, tau, T, kind)
    print("%-9s c=%.3f A=%.3f tau=%.0f rmse=%.4f  L(2400)=%.4f L(3600)=%.4f"
          % (name, c, A, tau, rmse, c + A * math.exp(-2400 / tau), c + A * math.exp(-3600 / tau)))

# ---------------- 等 FLOPs 对照（估计） ----------------
print("\n== 等 FLOPs 对照（估计）==")
FIT2ARM = {"S1-2k": ("S1/S1C", 1024), "F1-2k": ("F1/F1C", 1024),
           "S1C-k2k": ("S1/S1C", 2048), "F1C-k2k": ("F1/F1C", 2048),
           "S0-k2k": ("S0", 2048)}
for T in T_LIST:
    base = F[("T0s", T)]
    print("T=%d 基准 T0s 每 token %.1f MFLOP；实测 T=1024 2400步 3.0484 / T=2048 1200步 3.7777"
          % (T, base))
    for name, (c, A, tau, Tn, kind) in fits.items():
        if Tn != T or name in ("T0s-2k", "T0-2k", "T0s-k2k"):
            continue
        arm = FIT2ARM.get(name)
        if arm is None:
            continue
        ratio = base / F[arm]
        ref_steps = 2400 if T == 1024 else 1200
        s_eq = ref_steps * ratio
        pred = c + A * math.exp(-s_eq / tau)
        print("  %-9s FLOPs 比 %.2f → 等 FLOPs 步数 %.0f → 预测 CE ≈ %.4f"
              % (name, 1 / ratio, s_eq, pred))
