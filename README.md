# Resolution of the Roga-Fannes-Zyczkowski Additivity Conjectures via Off-Diagonal Purity Contraction

**Author:** Lluis Eriksson  
**License:** MIT

This repository contains the manuscript (`paper/main.tex`, `paper/main.pdf`) and full multi-layer verification suite resolving the additivity conjectures of Roga, Fannes, and Zyczkowski (*Int. J. Quantum Inf.* **9**, 1031 to 1047, 2011; `arXiv:1101.4105`).

## Summary of Results

1. **Theorem 1 (Off-Diagonal Purity Contraction Gap and Rigidity):** Introduces $\gamma(\Phi_1) \in [0, 1]$, characterizes $\gamma(\Phi_1) = 0$ via isometric tensor factorization on a two-dimensional subspace ($d_1' \ge 2\operatorname{rank}(\sigma_E)$), proves $\|(\Phi_1 \otimes \mathrm{id}_m)(Z)\|_2 \le \sqrt{\nu_2(\Phi_1)}\|Z\|_1$, establishes universal monotonicity $S_q^{\min}(\Phi_1 \otimes \Phi_2) \ge \max\{S_q^{\min}(\Phi_1), S_q^{\min}(\Phi_2)\}$ (global additivity at $\nu_2(\Phi_1) = 1$), and computes closed-form gaps for depolarizing, Werner-Holevo, complete/noisy dephasing, and unital qubit Pauli channels.
2. **Theorem 2 (Dimension-Free Near-Unitary Renyi-2 Additivity):** Whenever $\gamma(\Phi_1) > 0$, exact additivity $S_2^{\min}(\Phi_1 \otimes \Phi_2) = S_2^{\min}(\Phi_1) + S_2^{\min}(\Phi_2)$ holds for every finite-dimensional channel $\Phi_2$ satisfying $\inf_{U\text{ isom}} \|\Phi_2 - \mathcal{U}\|_\diamond \le \gamma(\Phi_1)/16$. Unconditionally resolves all square qubit and qutrit channels ($n \in \{2, 3\}$) and factorized channels $\mathrm{id}_k \otimes \Psi_1$.
3. **Theorem 3 (Choi-Purity Bridge and Certification of $R_n$):** Proves $\inf_{U \in U(n)} \|\Phi_2 - \mathcal{U}\|_\diamond \le 2\sqrt{n(1 - \sqrt{1 - 2\eta})/2}$ for $\eta = 1 - e^{-S_2^{\mathrm{map}}(\Phi_2)} \le 1/2$, certifying the entire RFZ region $R_n$ and inner wedge whenever $\gamma(\Phi_1) \ge \sqrt{512/n}$, with sharp thresholds $n \ge 512$ ($\gamma = 1$), $n \ge 514$ ($\Phi_{\mathrm{WH}}^{(n)}$), and $n \ge 2048$ ($\gamma = 1/2$).
4. **Theorem 4 (All-Dimension Refutation of Map-Entropy-Ratio Additivity):** Unconditionally refutes $S_q^{\mathrm{map}}(\Phi_1) \gg S_q^{\mathrm{map}}(\Phi_2) \implies$ additivity for every $q \in [1, \infty]$ across every dimension $n \ge d$ via padded tensor lifting, with explicit rational counterexamples from $\Phi_{\mathrm{WH}}^{(3)}$ for all $q > q_* \approx 4.782311$ (including $q = 5$, ratio $86/81$, and $q = \infty$, ratio $4/3$).

## Reproducibility

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_tex_parity.py
pytest -v -W error tests/test_all.py
cd lean && lake build && lake env lean -DwarningAsError=true AuditAxioms.lean
```
