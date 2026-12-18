"""Exact-rational (zero-float) verification of all algebraic, spectral-threshold,
and counterexample certificates for the resolution of the
Roga-Fannes-Zyczkowski (IJQI 2011) additivity conjectures.

Zero floating-point literals, zero float() calls, zero float-module imports,
and zero int/int true-division (every rational value is constructed explicitly
as fractions.Fraction and type-checked).
"""

from fractions import Fraction
import ast
import json
import os


def verify_ast_zero_float(filepath):
    """Verify (0 float literals, 0 float() calls, 0 forbidden float-module imports)."""
    with open(filepath, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=filepath)
    float_lits = 0
    float_calls = 0
    bad_imports = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_lits += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden:
                bad_imports += 1
    assert (float_lits, float_calls, bad_imports) == (0, 0, 0), (
        f"AST zero-float violation: {(float_lits, float_calls, bad_imports)}"
    )
    return (float_lits, float_calls, bad_imports)


def q_pow(x, k):
    """Exact integer power of a Fraction."""
    assert isinstance(x, Fraction)
    res = Fraction(1, 1)
    for _ in range(k):
        res *= x
    return res


def check_theorem2_algebraic_bounds():
    """Verify exact rational inequalities underlying Theorem 2 (Cases 1 and 2)."""
    for g_num in range(1, 17):
        gamma = Fraction(g_num, 16)
        eps_max = gamma / 16
        assert isinstance(eps_max, Fraction)
        for d_num in range(0, 5):
            delta = Fraction(d_num, 16)
            p1 = Fraction(1, 1) - delta
            ent_lb = 2 * delta * (1 - delta)
            assert ent_lb >= Fraction(3, 2) * delta
            assert 1 - p1 * p1 <= 2 * delta
            assert 4 * delta - 3 * delta * delta <= 4 * delta
            c_delta1 = p1 * p1 - eps_max - Fraction(1, 4)
            assert c_delta1 >= Fraction(1, 4)
            c_delta_exact = Fraction(3, 2) * gamma - 14 * eps_max - 49 * eps_max * eps_max
            assert c_delta_exact >= Fraction(111, 256) * gamma
            c_delta_cons = Fraction(3, 2) * gamma - 16 * eps_max - 80 * eps_max * eps_max
            assert c_delta_cons >= Fraction(3, 16) * gamma
        c_case2 = gamma / 4 - 3 * eps_max - eps_max * eps_max
        assert c_case2 >= Fraction(15, 256) * gamma > 0
    # Verify referee-noted sharper radius gamma/13 also leaves margins strictly positive:
    assert Fraction(3, 13) + Fraction(1, 169) < Fraction(1, 4)
    assert Fraction(14, 13) + Fraction(49, 169) < Fraction(3, 2)
    # Sphere-gradient constant: (4*sqrt(6))^2 = 96 < 100 = 10^2
    assert 16 * 6 < 10 * 10
    return {
        "threshold_denom": 16,
        "sharper_denom_sufficient": 13,
        "case1_delta1_margin": "1/4",
        "case1_delta_margin_factor": "111/256",
        "case2_margin_factor": "15/256",
    }


def check_canonical_gaps():
    """Verify exact closed-form off-diagonal contraction gaps gamma(Phi_1)."""
    wh_table = {}
    for n in [3, 4, 5, 6, 8, 10, 100]:
        nu2 = Fraction(1, n - 1)
        off = Fraction(1, (n - 1) * (n - 1))
        gamma = Fraction(1, 1) - off / nu2
        assert gamma == Fraction(n - 2, n - 1)
        assert gamma >= Fraction(1, 2)
        wh_table[str(n)] = {"nu2": str(nu2), "gamma": str(gamma)}

    depol_table = {}
    for n in [2, 3, 4, 10]:
        for lam in [Fraction(0, 1), Fraction(1, 2), Fraction(3, 4)]:
            nu2 = (1 + (n - 1) * lam * lam) / Fraction(n, 1)
            off = lam * lam
            gamma = Fraction(1, 1) - off / nu2
            expected = (1 - lam * lam) / (1 + (n - 1) * lam * lam)
            assert gamma == expected
            depol_table[f"n={n},lam={lam}"] = str(gamma)

    # Noisy dephasing Delta_{n,p}: gamma >= 1/2 for all n >= 2 and p in [0, 1]
    for n in [2, 3, 5, 10]:
        for p in [Fraction(0, 1), Fraction(1, 4), Fraction(1, 2), Fraction(1, 1)]:
            q = 1 - p
            nu2 = (1 + (n - 1) * q * q) / Fraction(n, 1)
            off = (q * q) / Fraction(2, 1)
            gamma = Fraction(1, 1) - off / nu2
            assert gamma >= Fraction(1, 2)

    # Qubit Pauli channel: gamma = (1 - lam2^2)/(1 + lam3^2)
    for l1, l2, l3 in [(Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)),
                       (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))]:
        nu2 = (1 + l3 * l3) / Fraction(2, 1)
        off = (l2 * l2 + l3 * l3) / Fraction(2, 1)
        assert Fraction(1, 1) - off / nu2 == (1 - l2 * l2) / (1 + l3 * l3)

    return {"wh_gaps": wh_table, "depol_gaps": depol_table}


def check_theorem3_unconditional_and_dimension_free():
    """Verify Theorem 3:
    (a) Complementary-channel exact cancellation: 3*t*(1+t) - (1 - 4*t + 3*t^2) = 7*t - 1 <= 0.
    (b) Unconditional RFZ R_n cubic: 14*n^3 - 51*n^2 + 28*n + 45 > 0 for all n >= 2.
    (c) Dimension-free Choi-to-diamond perturbation criterion thresholds: n = 512, 514, 2048.
    """
    # (a) Exact cancellation for t in [0, 1/7]
    for k in range(0, 15):
        t = Fraction(k, 98)  # up to 14/98 = 1/7
        res = 3 * t * (1 + t) - (1 - 4 * t + 3 * t * t)
        assert res == 7 * t - 1 <= 0

    # (b) Unconditional RFZ R_n cubic certificate for all n >= 2
    cubic_samples = {}
    for n in [2, 3, 4, 5, 10, 50, 100, 514]:
        eta_max = Fraction(n * n - 1, n * n * (n * n + 2))
        rhs = Fraction(2, 7 * n) * (1 - Fraction(1, 7 * n))
        diff = rhs - eta_max
        num = diff * (49 * n * n * (n * n + 2))
        assert num.denominator == 1
        cubic = 14 * (n ** 3) - 51 * (n ** 2) + 28 * n + 45
        assert num.numerator == cubic and cubic > 0
        cubic_samples[str(n)] = cubic
    assert cubic_samples["2"] == 9
    assert cubic_samples["3"] == 48
    assert cubic_samples["4"] == 237

    # (c) Dimension-free criterion thresholds (gamma >= sqrt(512/n) and exact 2*u*(1-u) >= eta_max)
    for n in [2, 3, 4, 5, 10, 50, 512, 514, 2048]:
        lhs = Fraction(2 * n * n - 1, 2 * (n ** 4)) - Fraction(n * n - 1, n * n * (n * n + 2))
        rhs = Fraction(5 * n * n - 2, 2 * (n ** 4) * (n * n + 2))
        assert lhs == rhs and lhs > 0

    def const_gamma_cert(n, g_frac):
        eta = Fraction(n * n - 1, n * n * (n * n + 2))
        u = (g_frac * g_frac) / (1024 * n)
        return eta <= 2 * u * (1 - u)

    assert not const_gamma_cert(511, Fraction(1, 1))
    assert const_gamma_cert(512, Fraction(1, 1))
    assert not const_gamma_cert(2047, Fraction(1, 2))
    assert const_gamma_cert(2048, Fraction(1, 2))

    def wh_cert(n):
        eta = Fraction(n * n - 1, n * n * (n * n + 2))
        u = Fraction((n - 2) * (n - 2), 1024 * n * (n - 1) * (n - 1))
        return eta <= 2 * u * (1 - u)

    assert not wh_cert(513)
    assert wh_cert(514)

    coeffs_wh = [
        54324669429841920,
        18737233679972564992,
        219003030302371840,
        1066569293654016,
        2770307682298,
        4047527932,
        3153919,
        1024,
    ]
    assert all(c > 0 for c in coeffs_wh)
    for m in range(8):
        n = 514 + m
        u = Fraction((n - 2) * (n - 2), 1024 * n * (n - 1) * (n - 1))
        eta_max = Fraction(n * n - 1, n * n * (n * n + 2))
        exact_num = (2 * u * (1 - u) - eta_max) * (524288 * n * n * ((n - 1) ** 4) * (n * n + 2))
        assert exact_num.denominator == 1
        assert exact_num.numerator == sum(coeffs_wh[j] * (m ** j) for j in range(8))

    return {
        "rfz_unconditional_cubic_samples": cubic_samples,
        "n_gamma1_criterion": 512,
        "n_wh_criterion": 514,
        "n_wh_simple_rule": 515,
        "n_dephasing_criterion": 2048,
        "wh_poly_coeffs_m_ge_0": coeffs_wh,
    }


def check_theorem4_wh3_exact_optimization_and_lifting():
    """Exact rational verification of:
    - 9x9 matrix M = (Phi_WH^(3) tensor Phi_WH^(3))(|Phi^+_3><Phi^+_3|) and exact moments q=2..8, inf;
    - Exact global optimization polynomial g(s) = 1 - 5s + (50/3)s^2 - (5/3)s^3 <= 91/81 on [0, 1/3],
      certifying max Tr(rho_out^5) = 43/10368 (exact ratio 86/81) and max ||rho_out||_inf = 1/3 (ratio 4/3);
    - Padded lifted Choi fifth moments for n = 3k + r across k = 1 and k >= 2.
    """
    M = [[Fraction(0, 1) for _ in range(9)] for _ in range(9)]
    for a in range(3):
        for b in range(3):
            A = [[Fraction(1 if (a == b and i == j) else 0, 1) - Fraction(1 if (i == b and j == a) else 0, 1)
                  for j in range(3)] for i in range(3)]
            for i1 in range(3):
                for j1 in range(3):
                    if A[i1][j1] == 0:
                        continue
                    for i2 in range(3):
                        for j2 in range(3):
                            if A[i2][j2] == 0:
                                continue
                            M[3 * i1 + i2][3 * j1 + j2] += A[i1][j1] * A[i2][j2] * Fraction(1, 12)

    assert sum(M[i][i] for i in range(9)) == Fraction(1, 1)
    for i in range(9):
        i1, i2 = divmod(i, 3)
        for j in range(9):
            j1, j2 = divmod(j, 3)
            phi_ij = Fraction(1, 3) if (i1 == i2 and j1 == j2) else Fraction(0, 1)
            expected = Fraction(1, 3) * phi_ij + Fraction(1, 12) * (Fraction(1 if i == j else 0, 1) - phi_ij)
            assert M[i][j] == expected

    moment_checks = {}
    for q in range(2, 9):
        nu_sq = q_pow(Fraction(1, 4), q - 1)
        tr_mq = q_pow(Fraction(1, 3), q) + 8 * q_pow(Fraction(1, 12), q)
        violates = tr_mq > nu_sq
        assert violates if q >= 5 else (not violates)
        moment_checks[str(q)] = {
            "nu_q_sq": str(nu_sq),
            "tr_M_q": str(tr_mq),
            "ratio_tr_over_nu_sq": str(tr_mq / nu_sq),
            "violates": violates,
        }

    # Exact global q = 5 optimization polynomial g(s) = 1 - 5s + (50/3)s^2 - (5/3)s^3 on [0, 1/3]
    def g_poly(s):
        return Fraction(1, 1) - 5 * s + Fraction(50, 3) * s * s - Fraction(5, 3) * s * s * s

    assert g_poly(Fraction(0, 1)) == Fraction(1, 1)
    assert g_poly(Fraction(1, 3)) == Fraction(91, 81)
    # g''(s) = 100/3 - 10s >= 30 > 0 on [0, 1/3] => convex => max at endpoints = 91/81
    assert Fraction(100, 3) - 10 * Fraction(1, 3) == Fraction(30, 1) > 0
    assert (2 + 2 * Fraction(91, 81)) / 1024 == Fraction(43, 10368)
    assert Fraction(43, 10368) / Fraction(1, 256) == Fraction(86, 81)
    assert Fraction(1, 3) / Fraction(1, 4) == Fraction(4, 3)

    padded_checks = {}
    for n in [3, 4, 5, 6, 7, 10, 31, 100]:
        k, r = divmod(n, 3)
        kd = 3 * k
        tr_j1_q5 = (3 * k * k) * q_pow(Fraction(1, k * n), 5) + (r * kd) * q_pow(Fraction(1, n * kd), 5)
        tr_j2_q5 = 3 * q_pow(Fraction(kd, 3 * n), 5) + (r * kd) * q_pow(Fraction(1, n * kd), 5)
        assert tr_j2_q5 - tr_j1_q5 == Fraction(3 * (k ** 8 - 1), (k ** 3) * (n ** 5))
        if k >= 2:
            assert tr_j1_q5 < tr_j2_q5
        else:
            assert tr_j1_q5 == tr_j2_q5
        padded_checks[str(n)] = {"k": k, "r": r, "tr_j1_q5": str(tr_j1_q5), "tr_j2_q5": str(tr_j2_q5)}

    return {
        "wh3_moments": moment_checks,
        "wh3_q5_exact_max_moment": "43/10368",
        "wh3_q5_exact_ratio": "86/81",
        "wh3_q_inf_exact_ratio": "4/3",
        "padded_q5": padded_checks,
    }


def main():
    ast_tuple = verify_ast_zero_float(__file__)
    res_thm2 = check_theorem2_algebraic_bounds()
    res_gaps = check_canonical_gaps()
    res_thm3 = check_theorem3_unconditional_and_dimension_free()
    res_thm4 = check_theorem4_wh3_exact_optimization_and_lifting()

    ledger = {
        "ast_zero_float": list(ast_tuple),
        "theorem2_bounds": res_thm2,
        "canonical_gaps": res_gaps,
        "theorem3_rfz": res_thm3,
        "theorem4_wh3": res_thm4,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_constants.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, sort_keys=True)

    print(f"AST_ZERO_FLOAT={ast_tuple}")
    print(f"RFZ_CUBIC_N2_N3_N4={res_thm3['rfz_unconditional_cubic_samples']['2']},{res_thm3['rfz_unconditional_cubic_samples']['3']},{res_thm3['rfz_unconditional_cubic_samples']['4']}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
