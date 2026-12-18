"""Generate publication-grade vector figures for the paper using mpmath
for all plotted quantities (avoiding float64 catastrophic cancellation).
"""

import os
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mp.mp.dps = 65

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(REPO_ROOT, "paper")
os.makedirs(PAPER_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)

    # Panel A: RFZ region R_n and inner wedge for n = 514 (where WH is certified on all of R_n)
    n_demo = 514
    nm = mp.mpf(n_demo)
    n2 = nm * nm
    s1_max = 2 * mp.log(nm)
    s1_grid = [s1_max * mp.mpf(i) / 250 for i in range(1, 251)]

    s2_Rn = []
    s2_wedge = []
    alpha_n = mp.log((n2 * (n2 + 2)) / (n2 * (n2 + 1) + 1)) / (2 * mp.log(nm))
    for s1 in s1_grid:
        x1 = mp.exp(-s1)
        eta_star = (1 - x1) / (n2 + 1 + n2 * x1)
        # S2_max = -log(1 - eta_star) = -log1p(-eta_star) evaluated in 65-dps mpmath
        s2_r = -mp.log(1 - eta_star)
        s2_Rn.append(float(s2_r * mp.mpf("1e6")))
        s2_wedge.append(float((alpha_n * s1) * mp.mpf("1e6")))

    # Exact certified ceiling for Phi_WH^(514): eta <= 2*u*(1-u) => S2 <= -log(1 - 2*u*(1-u))
    g_wh = (nm - 2) / (nm - 1)
    u_wh = (g_wh * g_wh) / (1024 * nm)
    eta_wh_cert = 2 * u_wh * (1 - u_wh)
    s2_wh_cert = float((-mp.log(1 - eta_wh_cert)) * mp.mpf("1e6"))

    x_vals = [float(s) for s in s1_grid]
    ax1.fill_between(x_vals, 0, s2_Rn, color="#d6e6f4", alpha=0.85, label=r"RFZ region $R_{514}$ (Sec. 4)")
    ax1.plot(x_vals, s2_Rn, color="#1f5a99", lw=1.8, label=r"Boundary $\eta_2 = \eta_*(514, e^{-S_1})$")
    ax1.plot(x_vals, s2_wedge, color="#2e8b57", lw=1.6, ls="--", label=r"RFZ wedge $S_2 \leq \alpha_{514} S_1$")
    ax1.axhline(s2_wh_cert, color="#c0392b", lw=1.7, ls="-.",
                label=r"Theorem 3 ceiling for $\Phi_{\mathrm{WH}}^{(514)}$")
    ax1.set_xlabel(r"$S_2^{\mathrm{map}}(\Phi_1)$")
    ax1.set_ylabel(r"$S_2^{\mathrm{map}}(\Phi_2)\; (\times 10^{-6})$")
    ax1.set_title(r"(a) Exact $R_{514}$ containment inside certified strip")
    ax1.set_xlim(0, float(s1_max))
    ax1.set_ylim(0, s2_wh_cert * 1.18)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel B: Required gap gamma_req(n) = 16 B_diamond(n) vs canonical gaps across n
    n_list = sorted(set(
        [3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80, 100, 150, 200, 300, 400, 500, 512, 514, 600, 800,
         1000, 1500, 2000, 2048, 3000, 4000, 5000]
    ))
    gamma_req = []
    gamma_wh = []
    for n in n_list:
        nm = mp.mpf(n)
        n2 = nm * nm
        eta_max = (n2 - 1) / (n2 * (n2 + 2))
        lam_def = (1 - mp.sqrt(1 - 2 * eta_max)) / 2
        b_diam = 2 * mp.sqrt(nm * lam_def)
        gamma_req.append(float(16 * b_diam))
        gamma_wh.append(float((nm - 2) / (nm - 1)))

    ax2.loglog(n_list, gamma_req, color="#c0392b", lw=2.0, label=r"Required gap $\gamma_{\mathrm{req}}(n) = 16 B_\diamond(n)$")
    ax2.loglog(n_list, [1.0] * len(n_list), color="#2c3e50", lw=1.4, ls=":", label=r"Maximal gap $\gamma = 1$ ($n \geq 512$)")
    ax2.loglog(n_list, gamma_wh, color="#1f5a99", lw=1.6, ls="--", label=r"Werner-Holevo $\frac{n-2}{n-1}$ ($n \geq 514$)")
    ax2.loglog(n_list, [0.5] * len(n_list), color="#2e8b57", lw=1.5, ls="-.", label=r"Dephasing $\Delta_n$: $\gamma = 1/2$ ($n \geq 2048$)")

    # Mark exact thresholds
    for n_mark, g_mark, txt, offset in [
        (512, 1.0, "512", (-32, 14)),
        (514, 512.0 / 513.0, "514", (10, -18)),
        (2048, 0.5, "2048", (-40, -18)),
    ]:
        ax2.scatter([n_mark], [g_mark], color="#c0392b", s=30, zorder=5)
        ax2.annotate(f"$n={txt}$", xy=(n_mark, g_mark), xytext=offset,
                     textcoords="offset points", fontsize=8.2,
                     arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))

    ax2.set_xlabel(r"Dimension $n$")
    ax2.set_ylabel(r"Off-diagonal contraction gap $\gamma$")
    ax2.set_title(r"(b) Exact dimension thresholds certifying all of $R_n$")
    ax2.set_xlim(3, 5500)
    ax2.set_ylim(0.25, 16)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    out_path = os.path.join(PAPER_DIR, "fig1_rfz_region_and_radius.pdf")
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print("WROTE", out_path)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), constrained_layout=True)

    # Panel A: Renyi-q additivity violation Delta_q for Phi_WH^(3) vs q
    qs = [mp.mpf(3) + mp.mpf(i) * mp.mpf(7) / 280 for i in range(281)]
    gaps = []
    for q in qs:
        tr_mq = mp.power(mp.mpf(1) / 3, q) + 8 * mp.power(mp.mpf(1) / 12, q)
        nu_sq = mp.power(4, 1 - q)
        dq = mp.log(tr_mq / nu_sq) / (q - 1)
        gaps.append(float(dq))

    f = lambda q: mp.power(mp.mpf(1) / 3, q) + 8 * mp.power(mp.mpf(1) / 12, q) - mp.power(4, 1 - q)
    q_star = float(mp.findroot(f, (mp.mpf("4.7"), mp.mpf("4.85")), solver="anderson"))
    d_inf = float(mp.log(mp.mpf(4) / 3))
    d5 = float(mp.log(mp.mpf(86) / 81) / 4)

    q_floats = [float(q) for q in qs]
    ax1.axhline(0.0, color="#444444", lw=0.9)
    ax1.axhline(d_inf, color="#2e8b57", lw=1.3, ls="--", label=r"$\Delta_\infty = \log(4/3) \approx 0.287682$")
    ax1.axvline(q_star, color="#8e44ad", lw=1.2, ls=":", label=r"$q_* \approx 4.782311$")
    ax1.plot(q_floats, gaps, color="#1f5a99", lw=2.0, label=r"$\Delta_q(\Phi_{\mathrm{WH}}^{(3)})$ on $|\Phi^+_3\rangle$")
    ax1.fill_between(q_floats, 0, [max(0.0, g) for g in gaps], color="#f5b7b1", alpha=0.45,
                     label=r"Non-additive regime ($q > q_*$)")
    ax1.scatter([5.0], [d5], color="#c0392b", s=34, zorder=5)
    ax1.annotate(r"$q=5:\;\Delta_5 \approx 0.014975$" + "\n" + r"(exact ratio $86/81$)",
                 xy=(5.0, d5), xytext=(5.55, 0.045), fontsize=8.0,
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax1.set_xlabel(r"Renyi order $q$")
    ax1.set_ylabel(r"Additivity deficit $\Delta_q$")
    ax1.set_title(r"(a) Exact Werner-Holevo $d=3$ violation curve")
    ax1.set_xlim(3.0, 10.0)
    ax1.set_ylim(-0.18, 0.33)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel B: Padded lifted family map-entropy ratio S_q^map(Phi_2^(n)) / S_q^map(Phi_1^(n))
    # across all dimensions n >= 6 (both multiples 3k and padded non-multiples 3k+1, 3k+2)
    ns_mult = [6, 9, 12, 18, 30, 60, 120, 300, 600, 1200, 3000]
    ns_pad = [7, 8, 10, 11, 13, 19, 31, 61, 100, 301, 1000, 2999]
    ns_all = sorted(set(ns_mult + ns_pad))

    def ratio_q5(n):
        k, r = divmod(n, 3)
        kd = 3 * k
        nm, km, kdm, rm = mp.mpf(n), mp.mpf(k), mp.mpf(kd), mp.mpf(r)
        tr1 = (3 * km * km) * mp.power(1 / (km * nm), 5) + (rm * kdm) * mp.power(1 / (nm * kdm), 5)
        tr2 = 3 * mp.power(kdm / (3 * nm), 5) + (rm * kdm) * mp.power(1 / (nm * kdm), 5)
        return float((-mp.log(tr2) / 4) / (-mp.log(tr1) / 4))

    def ratio_qinf(n):
        k, _ = divmod(n, 3)
        nm, km = mp.mpf(n), mp.mpf(k)
        return float(mp.log(nm / km) / mp.log(km * nm))

    r5_all = [ratio_q5(n) for n in ns_all]
    rinf_all = [ratio_qinf(n) for n in ns_all]
    r5_pad = [ratio_q5(n) for n in ns_pad]

    ax2.semilogx(ns_all, r5_all, color="#1f5a99", lw=1.9, label=r"$q = 5$ ratio $S_5^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_5^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")
    ax2.scatter(ns_pad, r5_pad, color="#c0392b", s=22, zorder=5, label=r"Padded non-multiples ($3 \nmid n$)")
    ax2.semilogx(ns_all, rinf_all, color="#2e8b57", lw=1.6, ls="--", label=r"$q = \infty$ ratio $S_\infty^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_\infty^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")

    # Asymptotic reference curve log(3) / (2 log(n/3) + log 3)
    asym = [float(mp.log(3) / (2 * mp.log(mp.mpf(n) / 3) + mp.log(3))) for n in ns_all]
    ax2.semilogx(ns_all, asym, color="#7f8c8d", lw=1.1, ls=":", label=r"Asymptotic $\frac{\log 3}{2\log(n/3)+\log 3}$")

    ax2.set_xlabel(r"Dimension $n$ (every $n \geq 6$)")
    ax2.set_ylabel(r"Map-entropy ratio $S_q^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_q^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")
    ax2.set_title(r"(b) Vanishing ratio with constant deficit $\Delta_q > 0$")
    ax2.set_xlim(5.5, 3500)
    ax2.set_ylim(0.0, 0.62)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    out_path = os.path.join(PAPER_DIR, "fig2_lifting_refutation.pdf")
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print("WROTE", out_path)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("FIGURES_ALL_PASS")
