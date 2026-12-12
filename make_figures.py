"""
Generate publication-grade vector figure (PDF + PNG) for Cycle #69:
  Panel (a): Global Three-Phase Diagram of c_p^* across p in (2, 6]
  Panel (b): Haagerup Kernel Bifurcation H_p(s)/s - c_edge(p) on s in (0, 1/2]
"""
import os
import numpy as np
import scipy.integrate as spi
import scipy.special as sps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
})

p_star = 3.5662191619374796
def mu_p(p):
    return (2.0 ** (p / 2.0)) * sps.gamma((p + 1.0) / 2.0) / np.sqrt(np.pi)

def c_S2(p):
    return 2.0 * (mu_p(p) - 2.0 ** (p / 2.0 - 1.0))

def c_edge(p):
    return (p * (p - 2.0) / 12.0) * mu_p(p)

def c_S1(p):
    return mu_p(p) - 1.0

def A_p(p):
    return (2.0 ** (1.0 - p / 2.0) * sps.gamma(2.0 - p / 2.0)) / (p * (p - 2.0) * mu_p(p))

def H_over_s_minus_cedge(p, s):
    if s < 1e-10:
        return 0.0
    k = 1.0 / s
    t1 = np.pi / (2.0 * np.sqrt(s))
    t_sw = min(t1 * 0.5, 0.5 / np.sqrt(s), 4.0)
    def f_taylor(t):
        if t < 1e-12:
            return 0.0
        t2 = t * t; t4 = t2 * t2; t6 = t4 * t2; t8 = t4 * t4; t10 = t8 * t2
        u2 = s * t2
        # Exact y = -log(cos(sqrt(s)*t))/s - t^2/2 = s*t^4/12 + s^2*t^6/45 + ..., z = y/s!
        if u2 > 1e-3:
            y = -np.log(np.cos(np.sqrt(s) * t)) / s - 0.5 * t2
            z = y / s
            lin = z - t4 / 12.0
        else:
            lin = s * t6 / 45.0 + 17.0 * s * s * t8 / 2520.0 + 31.0 * (s ** 3) * t10 / 14175.0
            z = t4 / 12.0 + lin
            y = s * z
        phi2 = 0.5 - y / 6.0 + y * y / 24.0 if y < 1e-4 else (np.exp(-y) - 1.0 + y) / (y * y)
        return np.exp(-0.5 * t2) * (lin - s * z * z * phi2) * (t ** (-p - 1.0))

    def f_direct(t):
        u = np.sqrt(s) * t
        return ((np.exp(-0.5 * t * t) - (abs(np.cos(u)) ** k)) / s - (t ** 4 / 12.0) * np.exp(-0.5 * t * t)) * (t ** (-p - 1.0))

    v0a, _ = spi.quad(f_taylor, 0.0, t_sw, limit=200)
    if t1 <= 12.0:
        v0b, _ = spi.quad(f_direct, t_sw, t1, limit=200)
        vg, _ = spi.quad(lambda t: (1.0 / s - t ** 4 / 12.0) * np.exp(-0.5 * t * t) * (t ** (-p - 1.0)), t1, 14.0, limit=150)
        val = v0a + v0b + vg
    else:
        v0b, _ = spi.quad(f_direct, t_sw, 12.0, limit=200)
        val = v0a + v0b

    # Subtract ALL cosine peaks on [t1, inf) via exact u = sqrt(s)*t change of variable:
    #   -(1/s) * int_{t1}^inf |cos(sqrt(s)*t)|^k t^{-p-1} dt = -s^{(p-2)/2} * int_{pi/2}^inf |cos u|^k u^{-p-1} du
    peak_u = 0.0
    for m in range(1, 35):
        um = m * np.pi
        hw = min(0.5 * np.pi, 7.0 / np.sqrt(k))
        vp, _ = spi.quad(lambda u: (abs(np.cos(u)) ** k) * (u ** (-p - 1.0)), um - hw, um + hw, limit=120)
        peak_u += vp
    # Analytic tail for m >= 35
    peak_u += np.sqrt(2.0 * np.pi / k) * ((34.5 * np.pi) ** (-p)) / (p * np.pi)
    val -= (s ** ((p - 2.0) / 2.0)) * peak_u
    return val / A_p(p)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.15))

# --- Panel (a): Global Three-Phase Diagram ---
ps_all = np.linspace(2.005, 5.5, 400)
ps_1 = np.linspace(2.005, p_star, 200)
ps_2 = np.linspace(p_star, 4.0, 120)
ps_3 = np.linspace(4.0, 5.5, 150)

ax1.axvspan(2.0, p_star, color="#e8f1fa", alpha=0.55, zorder=0)
ax1.axvspan(p_star, 4.0, color="#fdecea", alpha=0.60, zorder=0)
ax1.axvspan(4.0, 5.5, color="#e8f7ee", alpha=0.55, zorder=0)

ax1.plot(ps_all, c_S2(ps_all), "--", color="#1f5aa6", lw=1.1, alpha=0.45)
ax1.plot(ps_all, c_edge(ps_all), "--", color="#c62828", lw=1.1, alpha=0.45)
ax1.plot(ps_all, c_S1(ps_all), "--", color="#1b7f4b", lw=1.1, alpha=0.45)

ax1.plot(ps_1, c_S2(ps_1), color="#1f5aa6", lw=2.5, label=r"Phase I: $c_{S_2}(p)=2(\mu_p-2^{p/2-1})$")
ax1.plot(ps_2, c_edge(ps_2), color="#c62828", lw=2.5, label=r"Phase II: $c_{\mathrm{edge}}(p)=\frac{p(p-2)}{12}\mu_p$")
ax1.plot(ps_3, c_S1(ps_3), color="#1b7f4b", lw=2.5, label="Phase III: $c_{S_1}(p)=\\mu_p-1$ (Gao\u2013Qian)")

c_st = c_S2(p_star)
ax1.scatter([p_star, 4.0], [c_st, 2.0], color=["#8e24aa", "#222222"], s=48, zorder=6, edgecolor="white", linewidth=0.9)
ax1.axvline(p_star, color="#8e24aa", ls=":", lw=1.0, alpha=0.8)
ax1.axvline(4.0, color="#444444", ls=":", lw=1.0, alpha=0.8)

ax1.annotate(
    r"$p_\star \approx 3.5662$" + "\n" + r"$c_\star \approx 1.0439$",
    xy=(p_star, c_st), xytext=(2.42, 2.30),
    arrowprops=dict(arrowstyle="->", color="#8e24aa", lw=1.0),
    fontsize=8.3, color="#5e1478", fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8e24aa", lw=0.7, alpha=0.94),
)
ax1.annotate(
    r"$p=4,\ c_4^*=2$" + "\n(exact identity)",
    xy=(4.0, 2.0), xytext=(4.25, 0.95),
    arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
    fontsize=8.3, color="#222222",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#666666", lw=0.7, alpha=0.94),
)

ax1.text(2.78, 3.65, "Phase I\n($S_2$ unique)", ha="center", fontsize=8.2, color="#1f5aa6", fontweight="bold")
ax1.text(3.78, 3.65, "II\n(Edge.)", ha="center", fontsize=7.8, color="#c62828", fontweight="bold")
ax1.text(5.05, 2.55, "Phase III\n($S_1$ unique)", ha="center", fontsize=8.2, color="#1b7f4b", fontweight="bold")

ax1.set_xlim(2.0, 5.5)
ax1.set_ylim(0.0, 6.0)
ax1.set_xlabel(r"Moment exponent $p$")
ax1.set_ylabel(r"Sharp stability constant $c_p^*$")
ax1.set_title(r"(a) Global Three-Phase Diagram ($p > 2$)")
ax1.legend(loc="upper left", framealpha=0.94, edgecolor="#cccccc", fontsize=7.6)
ax1.grid(True, ls=":", lw=0.5, alpha=0.5)

# --- Panel (b): Haagerup Kernel Bifurcation ---
ss = np.concatenate([[0.0], np.geomspace(0.0015, 0.05, 22), np.linspace(0.055, 0.50, 75)])
configs = [
    (2.60, "#455a64", "-",  1.6, r"$p = 2.60 < 3$ ($-C_2 s^{(p-1)/2}$ cusp)"),
    (3.00, "#d84315", "--", 1.8, r"$p = 3.00$ (slope $-\frac{\sqrt{2}}{16\sqrt{\pi}}$)"),
    (3.35, "#1f5aa6", "-",  1.8, r"$p = 3.35 \in (3, p_\star)$ ($+C_1 s$, $S_2$ min)"),
    (p_star, "#8e24aa", "-", 2.6, r"$p = p_\star \approx 3.5662$ (double min at $0^+$ and $\frac{1}{2}$)"),
    (3.80, "#c62828", "-",  1.8, r"$p = 3.80 \in (p_\star, 4)$ (strictly $> 0$)"),
]

ax2.axhline(0.0, color="#222222", lw=0.9, ls="-", alpha=0.65)
for p_val, col, ls, lw, lab in configs:
    ys = [H_over_s_minus_cedge(p_val, s) for s in ss]
    ax2.plot(ss, ys, color=col, ls=ls, lw=lw, label=lab)

ax2.scatter([0.0, 0.5], [0.0, 0.0], color="#8e24aa", s=46, zorder=6, edgecolor="white", linewidth=0.9)
ax2.set_xlim(0.0, 0.515)
ax2.set_ylim(-0.046, 0.0135)
ax2.set_xlabel(r"Effective coordinate variance $s = 1/k \in (0, 1/2]$")
ax2.set_ylabel(r"$H_p(s)/s - c_{\mathrm{edge}}(p)$")
ax2.set_title(r"(b) Kernel Bifurcation at $p=3$ and Coexistence at $p_\star$")
ax2.legend(loc="lower left", framealpha=0.94, edgecolor="#cccccc", fontsize=7.5)
ax2.grid(True, ls=":", lw=0.5, alpha=0.5)

plt.tight_layout(w_pad=2.0)
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/phase_diagram.pdf", bbox_inches="tight")
plt.savefig("figures/phase_diagram.png", bbox_inches="tight", dpi=220)
print("[FIGURES PASS] Saved clean figures/phase_diagram.pdf and figures/phase_diagram.png")
