# Resolution of the Roga-Fannes-Zyczkowski Renyi-2 Additivity Conjectures and Refutation of Map-Entropy-Ratio Additivity

**Author:** Lluis Eriksson  
**License:** MIT

This repository contains the self-contained manuscript (`paper/main.tex`, `paper/main.pdf`) and auxiliary multi-layer verification suite resolving the Renyi-2 near-unitary and region-$R_n$ additivity conjectures of Roga, Zyczkowski, and Fannes (*Int. J. Quantum Inf.* **9**, 1031 to 1045, 2011; `arXiv:1101.4105`) across all dimensions $n \ge 2$, and refuting dimension-independent and asymptotic map-entropy-ratio additivity for every $q \in [1, \infty]$.

## Main Results

1. **Theorem 1 (Off-Diagonal Purity Contraction Gap and Rigidity):** Introduces $\gamma(\Phi_1) \in [0, 1]$, characterizes $\gamma(\Phi_1) = 0$ via isometric tensor factorization on a two-dimensional subspace ($d_1' \ge 2\operatorname{rank}(\sigma_E)$) and $\gamma(\Phi_1) = 1$ via constant-output channels, establishes entanglement purity contraction, complete $1 \to 2$ norm bound, universal monotonicity $S_q^{\min}(\Phi_1 \otimes \Phi_2) \ge \max\{S_q^{\min}(\Phi_1), S_q^{\min}(\Phi_2)\}$, and closed-form gaps for depolarizing, Werner-Holevo, complete/noisy dephasing, and unital qubit Pauli channels.
2. **Theorem 2 (Dimension-Free Near-Isometry Renyi-2 Additivity):** Whenever $\gamma(\Phi_1) > 0$, exact additivity holds for every channel $\Phi_2$ ($d_2' \ge d_2$) with $\inf_{U\text{ isom}} \|\Phi_2 - \mathcal{U}\|_\diamond \le \gamma(\Phi_1)/16$.
3. **Theorem 3 (Unconditional Complementary-Channel Additivity and Full Resolution of $R_n$ for All $n \ge 2$):** Proves via complementary channels that dominant Kraus deficit $t = \operatorname{Tr}(I - K_0^\dagger K_0) \le 1/7$ implies $S_2^{\min}(\Phi \otimes \Psi) = S_2^{\min}(\Phi) + S_2^{\min}(\Psi)$ with zero gap hypothesis on $\Phi$. Yields (i) unconditional near-isometry additivity radius $2/(7 d_1)$ for every channel $\Phi_1$, and (ii) unconditional additivity across the entire symmetric RFZ region $R_n$ and its concave-contained linear wedge for every integer $n \ge 2$, plus a companion Choi-to-diamond bridge for Theorem 2.
4. **Theorem 4 (All-Dimension Refutation of Map-Entropy-Ratio Additivity for All $q \in [1, \infty]$):** Reduces any rectangular non-additive pair to a common square dimension $d$ and constructs padded lifted channels $(\widetilde{\Phi}_1^{(n)}, \widetilde{\Phi}_2^{(n)})$ on $\mathcal{M}_n(\mathbb{C})$ preserving the exact deficit $\Delta_q > 0$ for every $n \ge d$ while $S_q^{\mathrm{map}}(\widetilde{\Phi}_2^{(n)}) / S_q^{\mathrm{map}}(\widetilde{\Phi}_1^{(n)}) = \Theta(1/\log n) \to 0$. Includes a self-contained global optimization proof establishing $\Delta_5(\Phi_{\mathrm{WH}}^{(3)}) = \frac{1}{4}\log(86/81)$ and $\Delta_\infty(\Phi_{\mathrm{WH}}^{(3)}) = \log(4/3)$.

## Reproducibility

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_tex_parity.py
pytest -v -W error tests/test_all.py
cd lean && lake build && lake env lean -DwarningAsError=true AuditAxioms.lean
```
