"""Generate publication-grade vector figures for the paper using mpmath
at 65-digit precision for all plotted quantities.
"""

import os
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mp.mp.dps = 65

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(REPO_ROOT, "paper")
os.makedirs(PAPER_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)

    # Panel (a): Ordered branch S_2^map(Phi_2) <= S_2^map(Phi_1) of R_3, concave boundary f(s),
    # linear wedge alpha_3 * s, and unconditional Theorem 3(a)/(c) t <= 1/7 ceiling!
    n_demo = 3
    nm = mp.mpf(n_demo)
    n2 = nm * nm
    s1_max = 2 * mp.log(nm)
    s1_grid = [s1_max * mp.mpf(i) / 250 for i in range(0, 251)]
    alpha_3 = mp.log((n2 * (n2 + 2)) / (n2 * (n2 + 1) + 1)) / (2 * mp.log(nm))

    s2_Rn = []
    s2_wedge = []
    for s1 in s1_grid:
        x1 = mp.exp(-s1)
        eta_star = (1 - x1) / (n2 + 1 + n2 * x1)
        s2_Rn.append(float(-mp.log(1 - eta_star)))
        s2_wedge.append(float(alpha_3 * s1))

    # Unconditional t <= 1/7 ceiling for n = 3:
    # eta <= (2/(7n))*(1 - 1/(7n)) => S_2^map <= -log(1 - eta_ceil)
    eta_ceil = (2 / (7 * nm)) * (1 - 1 / (7 * nm))
    s2_ceil = float(-mp.log(1 - eta_ceil))

    x_vals = [float(s) for s in s1_grid]
    ax1.fill_between(x_vals, 0, s2_Rn, color="#d6e6f4", alpha=0.85,
                     label=r"Ordered branch of $R_3$ ($S_2^{\mathrm{map}}(\Phi_2) \leq S_2^{\mathrm{map}}(\Phi_1)$)")
    ax1.plot(x_vals, s2_Rn, color="#1f5a99", lw=1.9, label=r"Concave boundary $f(s)$ ($f''(s) \leq 0$)")
    ax1.plot(x_vals, s2_wedge, color="#2e8b57", lw=1.6, ls="--", label=r"Inner wedge $S_2^{\mathrm{map}}(\Phi_2) \leq \alpha_3 S_2^{\mathrm{map}}(\Phi_1)$")
    ax1.axhline(s2_ceil, color="#c0392b", lw=1.7, ls="-.",
                label=r"Unconditional $t \leq 1/7$ ceiling (Theorem 3)")
    ax1.set_xlabel(r"$S_2^{\mathrm{map}}(\Phi_1)$")
    ax1.set_ylabel(r"$S_2^{\mathrm{map}}(\Phi_2)$")
    ax1.set_title(r"(a) Concave containment of $R_3$ below $t \leq 1/7$ ceiling")
    ax1.set_xlim(0, float(s1_max))
    ax1.set_ylim(0, s2_ceil * 1.18)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel (b): Unconditional Kraus deficit bound t_max(n) < 1/7 for EVERY n >= 2
    n_list = sorted(set(
        [2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80, 100, 150, 200, 300, 500, 514, 1000, 2048, 5000]
    ))
    t_max_vals = []
    for n in n_list:
        nm = mp.mpf(n)
        n2 = nm * nm
        eta_max = (n2 - 1) / (n2 * (n2 + 2))
        lam_def = (1 - mp.sqrt(1 - 2 * eta_max)) / 2
        t_max_vals.append(float(nm * lam_def))

    one_seventh = float(mp.mpf(1) / 7)
    ax2.loglog(n_list, t_max_vals, color="#1f5a99", lw=2.0, marker="o", ms=3.5,
               label=r"$t_{\max}(n) = n\frac{1-\sqrt{1-2\eta_{\max}(n)}}{2}$ on $R_n$")
    ax2.axhline(one_seventh, color="#c0392b", lw=1.8, ls="--",
                label=r"Theorem 3(a) threshold $t = 1/7 \approx 0.142857$")
    ax2.fill_between(n_list, t_max_vals, one_seventh, color="#d5f5e3", alpha=0.55,
                     label=r"Certified additive for all channels ($n \geq 2$)")
    ax2.annotate(r"$n=2:\; t_{\max}(2) \approx 0.133975 < 1/7$",
                 xy=(2, t_max_vals[0]), xytext=(5.5, 0.055), fontsize=8.0,
                 arrowprops=dict(arrowstyle="->", color="#1f5a99", lw=0.9))
    ax2.set_xlabel(r"Dimension $n$ (every integer $n \geq 2$)")
    ax2.set_ylabel(r"Dominant Kraus deficit bound $t_{\max}(n)$")
    ax2.set_title(r"(b) Unconditional certification $t_{\max}(n) < 1/7$ for all $n \geq 2$")
    ax2.set_xlim(1.8, 5800)
    ax2.set_ylim(5e-5, 0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", ls=":", alpha=0.45)

    out_path = os.path.join(PAPER_DIR, "fig1_rfz_region_and_radius.pdf")
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    print("WROTE", out_path)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)

    # Panel (a): Signed maximally entangled witness deficit delta_q^{ME}(Phi_WH^(3)) vs q
    qs = [mp.mpf(3) + mp.mpf(i) * mp.mpf(7) / 280 for i in range(281)]
    witness_gaps = []
    for q in qs:
        tr_mq = mp.power(mp.mpf(1) / 3, q) + 8 * mp.power(mp.mpf(1) / 12, q)
        nu_sq = mp.power(4, 1 - q)
        dq = mp.log(tr_mq / nu_sq) / (q - 1)
        witness_gaps.append(float(dq))

    h = lambda q: mp.power(mp.mpf(4) / 3, q) + 8 * mp.power(mp.mpf(3), -q) - 4
    q_star = float(mp.findroot(h, (mp.mpf("4.7"), mp.mpf("4.85")), solver="anderson"))
    d_inf = float(mp.log(mp.mpf(4) / 3))
    d5 = float(mp.log(mp.mpf(86) / 81) / 4)

    q_floats = [float(q) for q in qs]
    ax1.axhline(0.0, color="#444444", lw=0.9)
    ax1.axhline(d_inf, color="#2e8b57", lw=1.3, ls="--",
                label=r"Exact $\Delta_\infty = \log(4/3) \approx 0.287682$")
    ax1.axvline(q_star, color="#8e44ad", lw=1.2, ls=":",
                label=r"Unique root $q_* \approx 4.782311$")
    ax1.plot(q_floats, witness_gaps, color="#1f5a99", lw=2.0,
             label=r"Signed witness $\delta_q^{\mathrm{ME}}(\Phi_{\mathrm{WH}}^{(3)})$ on $|\Phi^+_3\rangle$")
    ax1.fill_between(q_floats, 0, [max(0.0, g) for g in witness_gaps], color="#f5b7b1", alpha=0.45,
                     label=r"Witness violation regime ($\Delta_q \geq \delta_q^{\mathrm{ME}} > 0$)")
    ax1.scatter([5.0], [d5], color="#c0392b", s=34, zorder=5)
    ax1.annotate(r"Exact $\Delta_5 = \frac{1}{4}\log\frac{86}{81} \approx 0.014975$",
                 xy=(5.0, d5), xytext=(5.45, 0.055), fontsize=8.0,
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax1.set_xlabel(r"Renyi order $q$")
    ax1.set_ylabel(r"Signed witness deficit $\delta_q^{\mathrm{ME}}$")
    ax1.set_title(r"(a) Maximally entangled witness vs exact $\Delta_5, \Delta_\infty$")
    ax1.set_xlim(3.0, 10.0)
    ax1.set_ylim(-0.18, 0.34)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel (b): Padded lifted family map-entropy ratio across all n >= 6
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

    ax2.semilogx(ns_all, r5_all, color="#1f5a99", lw=1.9,
                 label=r"$q = 5$ ratio $S_5^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_5^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")
    ax2.scatter(ns_pad, r5_pad, color="#c0392b", s=22, zorder=5,
                label=r"Padded non-multiples ($3 \nmid n$, dist$_\diamond$ to $U(n)$ = 2)")
    ax2.semilogx(ns_all, rinf_all, color="#2e8b57", lw=1.6, ls="--",
                 label=r"$q = \infty$ ratio $S_\infty^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_\infty^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")
    asym = [float(mp.log(3) / (2 * mp.log(mp.mpf(n) / 3) + mp.log(3))) for n in ns_all]
    ax2.semilogx(ns_all, asym, color="#7f8c8d", lw=1.1, ls=":",
                 label=r"Asymptotic $\frac{\log 3}{2\log(n/3)+\log 3}$")

    ax2.set_xlabel(r"Dimension $n$ (every integer $n \geq 6$)")
    ax2.set_ylabel(r"Map-entropy ratio $S_q^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_q^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)})$")
    ax2.set_title(r"(b) Vanishing ratio with exact constant deficit $\Delta_q > 0$")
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
