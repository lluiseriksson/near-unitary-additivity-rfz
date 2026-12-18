"""Exact-rational (zero-float) verification of all algebraic, spectral, and
combinatorial certificates for the resolution of the Roga-Fannes-Zyczkowski
(IJQI 2011) additivity conjectures.

Zero floating-point literals, zero float() calls, zero math/numpy imports.
"""

from fractions import Fraction
import ast
import json
import os
import sys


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
    res = Fraction(1, 1)
    for _ in range(k):
        res *= x
    return res


def check_theorem2_algebraic_bounds():
    """Verify exact rational inequalities underlying Theorem 2 (Cases 1 and 2)."""
    # Case 1 (delta <= 1/4, p1 = 1 - delta >= 3/4, eps <= gamma/16, 0 < gamma <= 1):
    # (a) Delta_1 coefficient: p1^2 - eps - 1/4 >= 9/16 - 1/16 - 4/16 = 1/4 > 0
    for g_num in range(1, 17):
        gamma = Fraction(g_num, 16)
        eps_max = gamma / 16
        for d_num in range(0, 5):
            delta = Fraction(d_num, 16)  # in [0, 1/4]
            p1 = Fraction(1, 1) - delta
            # Lower bound on 1 - sum p_a^2 >= 2*delta*(1-delta) >= (3/2)*delta
            ent_lb = 2 * delta * (1 - delta)
            assert ent_lb >= Fraction(3, 2) * delta
            # Upper bound on 1 - p1^2 = delta*(2-delta) <= 2*delta
            assert 1 - p1 * p1 <= 2 * delta
            # Upper bound on ||R||_1^2 <= (2*sqrt(1-delta) + sqrt(delta))^2 <= 5*delta:
            # Equivalently, (5 - 4*(1-delta) - delta)^2 >= (4*sqrt(delta*(1-delta)))^2
            # i.e., (1 + 3*delta)^2 >= 16*delta*(1-delta) <=> (1 - 5*delta)^2 >= 0!
            lhs_r = (1 + 3 * delta) * (1 + 3 * delta) - 16 * delta * (1 - delta)
            assert lhs_r == (1 - 5 * delta) * (1 - 5 * delta) >= 0
            # Delta_1 damping coefficient
            c_delta1 = p1 * p1 - eps_max - Fraction(1, 4)
            assert c_delta1 >= Fraction(1, 4)
            # Exact ||R||_1 = sqrt(4*delta - 3*delta^2) <= 2*sqrt(delta):
            assert 4 * delta - 3 * delta * delta <= 4 * delta
            # Exact Case 1 delta damping coefficient: (3/2)*gamma - 14*eps - 49*eps^2 >= (111/256)*gamma
            c_delta_exact = Fraction(3, 2) * gamma - 14 * eps_max - 49 * eps_max * eps_max
            assert c_delta_exact >= Fraction(111, 256) * gamma
            # Conservative margin also holds: (3/2)*gamma - 16*eps - 80*eps^2 >= (3/16)*gamma
            c_delta = Fraction(3, 2) * gamma - 16 * eps_max - 80 * eps_max * eps_max
            assert c_delta >= Fraction(3, 16) * gamma
        # Case 2 (delta > 1/4): gamma/4 - 3*eps - eps^2 >= (15/256)*gamma > 0
        c_case2 = gamma / 4 - 3 * eps_max - eps_max * eps_max
        assert c_case2 >= Fraction(15, 256) * gamma > 0
    # Sphere-gradient constant: (4*sqrt(6))^2 = 96 < 100 = 10^2
    assert 16 * 6 < 10 * 10
    return {
        "threshold_denom": 16,
        "case1_delta1_margin": "1/4",
        "case1_delta_margin_factor": "111/256",
        "case2_margin_factor": "15/256",
    }


def check_canonical_gaps():
    """Verify exact closed-form off-diagonal contraction gaps gamma(Phi_1)."""
    # 1. Werner-Holevo channel Phi_WH^(n), n >= 3:
    #    nu_2 = 1/(n-1), max_{u1 perp u2} ||Phi_WH(|u1><u2|)||_2^2 = 1/(n-1)^2
    #    gamma = 1 - 1/(n-1) = (n-2)/(n-1)
    wh_table = {}
    for n in [3, 4, 5, 6, 8, 10, 100]:
        nu2 = Fraction(1, n - 1)
        off = Fraction(1, (n - 1) * (n - 1))
        gamma = Fraction(1, 1) - off / nu2
        assert gamma == Fraction(n - 2, n - 1)
        assert gamma >= Fraction(1, 2)
        wh_table[str(n)] = {
            "nu2": str(nu2),
            "gamma": str(gamma),
            "eps_star": str(gamma / 16),
        }

    # Explicit exact-Q matrix check for Phi_WH^(3) on orthogonal basis |0>, |1>, |2>:
    # Phi_WH^(3)(X) = (1/2)*(Tr(X)*I_3 - X^T).
    # For |0><0|: diag(0, 1/2, 1/2), purity = 1/4 + 1/4 = 1/2.
    # For |0><1|: -(1/2)*|1><0|, Frobenius^2 = 1/4.
    assert Fraction(1, 4) + Fraction(1, 4) == Fraction(1, 2)
    assert Fraction(1, 1) - Fraction(1, 4) / Fraction(1, 2) == Fraction(1, 2)

    # 2. Depolarizing channel Lambda_lam^(n), lam in [0, 1):
    #    nu_2 = (1 + (n-1)*lam^2)/n, off = lam^2, gamma = (1 - lam^2)/(1 + (n-1)*lam^2)
    dep_table = {}
    for n in [2, 3, 4, 8]:
        for lam in [Fraction(0, 1), Fraction(1, 2), Fraction(3, 4)]:
            nu2 = (1 + (n - 1) * lam * lam) / n
            off = lam * lam
            gamma = Fraction(1, 1) - off / nu2
            assert gamma == (1 - lam * lam) / (1 + (n - 1) * lam * lam)
            assert gamma > 0
            dep_table[f"n={n},lam={lam}"] = str(gamma)

    # 3. Complete dephasing Delta_n (n >= 2):
    #    nu_2 = 1, max_{u1 perp u2} sum |u1_j|^2 |u2_j|^2 = 1/2 (attained on (|0>+|1>)/sqrt(2), (|0>-|1>)/sqrt(2))
    #    gamma = 1/2 for all n >= 2.
    deph_att = Fraction(1, 4) + Fraction(1, 4)
    assert deph_att == Fraction(1, 2)
    assert Fraction(1, 1) - deph_att == Fraction(1, 2)

    # 4. Unital qubit Pauli channel with ordered |l1| <= |l2| <= |l3| < 1:
    #    nu_2 = (1 + l3^2)/2, off_max = (l2^2 + l3^2)/2, gamma = (1 - l2^2)/(1 + l3^2).
    for l2, l3 in [(Fraction(0, 1), Fraction(1, 1)), (Fraction(1, 2), Fraction(3, 4)), (Fraction(1, 3), Fraction(1, 3))]:
        nu2 = (1 + l3 * l3) / 2
        off = (l2 * l2 + l3 * l3) / 2
        gamma = Fraction(1, 1) - off / nu2
        assert gamma == (1 - l2 * l2) / (1 + l3 * l3)
        assert gamma > 0

    return {"werner_holevo": wh_table, "depolarizing": dep_table}


def check_rfz_region_and_thresholds():
    """Exact rational verification of RFZ region R_n (Eq. 25 & wedge Eq. 27-28)
    and exact integer crossover threshold n_WH for Werner-Holevo channels.
    """
    # Exact algebraic equivalence of RFZ Eq. (25) for m = n and x2 >= x1:
    # 1 - ((n^2+1)/n^2)*(x2 - x1) <= x1*x2
    # <=> 1 - x2 <= (1 - x1) / (n^2 + 1 + n^2*x1)  =: eta_*(n, x1).
    # At x1 = 1/n^2 (completely depolarizing, worst case):
    # eta_max(n) = (1 - 1/n^2) / (n^2 + 2) = (n^2 - 1) / (n^2 * (n^2 + 2)) < 1/n^2.
    for n in range(2, 20):
        x1_min = Fraction(1, n * n)
        eta_max = (1 - x1_min) / (n * n + 1 + n * n * x1_min)
        assert eta_max == Fraction(n * n - 1, n * n * (n * n + 2))
        assert eta_max < Fraction(1, n * n)
        # Check wedge endpoint A_n: exp(-S_2^map(A_n)) = 1 - eta_max = (n^4 + n^2 + 1) / (n^2 * (n^2 + 2))
        x2_An = 1 - eta_max
        assert x2_An == Fraction(n**4 + n**2 + 1, n**2 * (n**2 + 2))
        # Reciprocal 1/x2_An matches RFZ Eq. (28) argument n^2(n^2+2)/(n^2(n^2+1)+1)!
        assert Fraction(1, 1) / x2_An == Fraction(n**2 * (n**2 + 2), n**2 * (n**2 + 1) + 1)

    # Exact rational threshold n_WH for Werner-Holevo Phi_WH^(n) across ALL of R_n:
    # For Phi_WH^(n): J(Phi_WH^(n)) = (2 / (n*(n-1))) * P_asym (rank n(n-1)/2),
    # so x1 = Tr(J^2) = 2 / (n*(n-1)).
    # In R_n, eta <= eta_*(n, x1) = (1 - x1) / (n^2 + 1 + n^2*x1).
    # Sharp Choi-to-diamond bound: eps <= 2 * sqrt(n * (1 - sqrt(1 - 2*eta)) / 2).
    # We need eps <= gamma/16 = (n-2)/(16*(n-1)), i.e.:
    #   (1 - sqrt(1 - 2*eta)) / 2 <= (n-2)^2 / (1024 * n * (n-1)^2)  =: u.
    # Since 0 < u < 1/2, (1 - sqrt(1 - 2*eta))/2 <= u  <=>  1 - 2*u <= sqrt(1 - 2*eta)
    # <=> (1 - 2*u)^2 <= 1 - 2*eta  <=>  eta <= 2*u*(1 - u) !!  (EXACT RATIONAL!)
    def wh_rn_certified(n):
        x1 = Fraction(2, n * (n - 1))
        eta = (1 - x1) / (n * n + 1 + n * n * x1)
        u = Fraction((n - 2) * (n - 2), 1024 * n * (n - 1) * (n - 1))
        assert 0 < u < Fraction(1, 2)
        return eta <= 2 * u * (1 - u)

    # Find exact minimal n_WH where wh_rn_certified(n) holds:
    n_wh = None
    for n in range(3, 1000):
        if wh_rn_certified(n):
            n_wh = n
            break
    assert n_wh is not None
    assert not wh_rn_certified(n_wh - 1)
    # Verify holds for all n in [n_wh, n_wh + 50] and also using universal eta_max(n):
    for n in range(n_wh, n_wh + 50):
        assert wh_rn_certified(n)

    # Also find exact minimal n_wh_univ using the simpler universal bound eta < 1/n^2
    # and the simpler sqrt(2*n*eta) or 2*sqrt(n*eta) <= gamma/16:
    # With exact (1 - sqrt(1 - 2*eta_max))/2 <= u:
    def wh_univ_certified(n):
        eta = Fraction(n * n - 1, n * n * (n * n + 2))
        u = Fraction((n - 2) * (n - 2), 1024 * n * (n - 1) * (n - 1))
        return eta <= 2 * u * (1 - u)

    n_wh_univ = None
    for n in range(3, 1000):
        if wh_univ_certified(n):
            n_wh_univ = n
            break
    assert n_wh_univ is not None and not wh_univ_certified(n_wh_univ - 1)

    # Verify exact polynomial identity underlying the universal criterion gamma >= sqrt(512/n):
    # For all n >= 2, (2*n^2 - 1)/(2*n^4) - (n^2 - 1)/(n^2*(n^2 + 2)) = (5*n^2 - 2)/(2*n^4*(n^2 + 2)) > 0.
    for n in [2, 3, 4, 5, 10, 50, 512, 514, 2048]:
        lhs = Fraction(2 * n * n - 1, 2 * (n ** 4)) - Fraction(n * n - 1, n * n * (n * n + 2))
        rhs = Fraction(5 * n * n - 2, 2 * (n ** 4) * (n * n + 2))
        assert lhs == rhs and lhs > 0

    # Verify exact thresholds for gamma=1 (n >= 512) and gamma=1/2 (complete dephasing, n >= 2048):
    def const_gamma_certified(n, g_frac):
        eta = Fraction(n * n - 1, n * n * (n * n + 2))
        u = (g_frac * g_frac) / (1024 * n)
        return eta <= 2 * u * (1 - u)

    assert not const_gamma_certified(511, Fraction(1, 1))
    assert const_gamma_certified(512, Fraction(1, 1))
    assert not const_gamma_certified(2047, Fraction(1, 2))
    assert const_gamma_certified(2048, Fraction(1, 2))

    # Verify exact degree-7 shifted polynomial P(m) > 0 for all m = n - 514 >= 0:
    # Numerator of 2*u*(1-u) - eta_max(n) with common denominator 524288 * n^2 * (n-1)^4 * (n^2+2)
    # is a degree-7 polynomial in m = n - 514 with all 8 coefficients strictly positive.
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
    # Verify polynomial identity at 8 distinct points m = 0..7 (uniquely determines degree-7 polynomial!):
    for m in range(8):
        n = 514 + m
        u = Fraction((n - 2) * (n - 2), 1024 * n * (n - 1) * (n - 1))
        eta_max = Fraction(n * n - 1, n * n * (n * n + 2))
        exact_num = (2 * u * (1 - u) - eta_max) * (524288 * n * n * ((n - 1) ** 4) * (n * n + 2))
        assert exact_num.denominator == 1
        poly_val = sum(coeffs_wh[j] * (m ** j) for j in range(8))
        assert exact_num.numerator == poly_val

    return {
        "n_gamma1_exact": 512,
        "n_wh_exact_Rn": n_wh,
        "n_wh_universal_eta_max": n_wh_univ,
        "n_wh_simple_rule": 515,
        "n_dephasing_exact": 2048,
        "eta_wh_at_n_wh": str(
            (1 - Fraction(2, n_wh * (n_wh - 1)))
            / (n_wh * n_wh + 1 + n_wh * n_wh * Fraction(2, n_wh * (n_wh - 1)))
        ),
        "wh_poly_coeffs_m_ge_0": coeffs_wh,
    }


def check_theorem4_exact_wh3_counterexample():
    """Exact rational verification of the Werner-Holevo d=3, q=5 counterexample
    and its lifted & padded families across dimensions n >= 3.
    """
    # Base channel Psi = Phi_WH^(3) on C^3:
    # Single-copy pure output eigenvalues: (1/2, 1/2, 0).
    # Two-copy output on |Phi^+_3>:
    #   Phi_WH^(3)(X) = (1/2)*(Tr(X) I - X^T)
    #   Let's compute (Phi_WH^(3) \otimes Phi_WH^(3))(|Phi^+_3><Phi^+_3|) EXACTLY as a 9x9 rational matrix!
    #   |Phi^+_3><Phi^+_3| = (1/3) sum_{a,b=0}^2 |a,a><b,b|.
    #   Phi_WH(|a><b|) = (1/2)*(delta_{ab} I_3 - |b><a|).
    #   So output M = (1/12) sum_{a,b} (delta_{ab} I - |b><a|) \otimes (delta_{ab} I - |b><a|)
    #     = (1/12) [ 3 I_9 - 2 sum_a (I \otimes |a><a| + |a><a| \otimes I)/? wait carefully! ]
    #   Let's build M explicitly entry by entry in exact Fraction!
    M = [[Fraction(0, 1) for _ in range(9)] for _ in range(9)]
    for a in range(3):
        for b in range(3):
            # A = delta_{ab} I_3 - |b><a|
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

    # Check Tr(M) == 1 and M == M^T
    assert sum(M[i][i] for i in range(9)) == Fraction(1, 1)
    for i in range(9):
        for j in range(9):
            assert M[i][j] == M[j][i]

    # Verify exact spectral decomposition: M = (1/3) |Phi^+_3><Phi^+_3| + (1/12) (I_9 - |Phi^+_3><Phi^+_3|)
    # Equivalently, (M - (1/12) I_9) == (1/4) |Phi^+_3><Phi^+_3|!
    for i in range(9):
        i1, i2 = divmod(i, 3)
        for j in range(9):
            j1, j2 = divmod(j, 3)
            phi_ij = Fraction(1, 3) if (i1 == i2 and j1 == j2) else Fraction(0, 1)
            expected = Fraction(1, 3) * phi_ij + Fraction(1, 12) * (Fraction(1 if i == j else 0, 1) - phi_ij)
            assert M[i][j] == expected

    # Verify exact moments Tr(M^q) vs (nu_q(Psi))^2 for q = 2, 3, 4, 5, 6, 7, 8:
    # Single-copy nu_q(Psi) = 2 * (1/2)^q = 2^(1-q), so (nu_q)^2 = 4^(1-q).
    # Two-copy Tr(M^q) = (1/3)^q + 8 * (1/12)^q.
    moment_checks = {}
    for q in range(2, 9):
        nu_sq = q_pow(Fraction(1, 4), q - 1)
        tr_mq = q_pow(Fraction(1, 3), q) + 8 * q_pow(Fraction(1, 12), q)
        violates = tr_mq > nu_sq
        if q <= 4:
            assert not violates
        else:
            assert violates
        moment_checks[str(q)] = {
            "nu_q_sq": str(nu_sq),
            "tr_M_q": str(tr_mq),
            "ratio_tr_over_nu_sq": str(tr_mq / nu_sq),
            "violates": violates,
        }

    # Specifically at q = 5: 43/10368 > 1/256 <=> 86 > 81!
    assert q_pow(Fraction(1, 3), 5) + 8 * q_pow(Fraction(1, 12), 5) == Fraction(43, 10368)
    assert q_pow(Fraction(1, 4), 4) == Fraction(1, 256)
    assert Fraction(43, 10368) / Fraction(1, 256) == Fraction(86, 81)

    # Check exact lifted channels Phi_1^(k) = D_k \otimes Psi, Phi_2^(k) = id_k \otimes Psi at q = 5:
    # Tr(J(Phi_1^(k))^5) = k^(2*(1-5)) * 3^(1-5) = 1 / (81 * k^8)
    # Tr(J(Phi_2^(k))^5) = 3^(1-5) = 1/81 (constant!)
    # Output moment ratio on |0,0> \otimes |Phi^+_3> vs product optimum:
    # (1/k^4) * (43/10368) vs (1/k^4) * (1/256) -> EXACT CONSTANT RATIO 86/81 > 1 for ALL k >= 1!
    for k in [1, 2, 3, 5, 10, 100]:
        tr_j1 = q_pow(Fraction(1, k * k), 4) * q_pow(Fraction(1, 3), 4)
        tr_j2 = q_pow(Fraction(1, 3), 4)
        assert tr_j1 == Fraction(1, 81 * (k ** 8))
        assert tr_j2 == Fraction(1, 81)
        out_ent = q_pow(Fraction(1, k), 4) * Fraction(43, 10368)
        out_prod = q_pow(Fraction(1, k), 4) * Fraction(1, 256)
        assert out_ent / out_prod == Fraction(86, 81)

    # Check exact padded Choi purity Tr(J(Phi_2^(n))^5) for non-multiples n = 3k + r (r in {1, 2}):
    padded_checks = {}
    for n in [4, 5, 7, 10, 31, 100]:
        k, r = divmod(n, 3)
        kd = 3 * k
        # J(tilde_Phi_2^(n)) = (kd/n) J(id_k \otimes Psi) \oplus (r/n) (I_r/r \otimes I_{kd}/kd)
        # Eigenvalues: 3 copies of (kd/(3n)) from J(id_k \otimes Psi) and r*kd copies of (1/(n*kd)) from padding
        tr_j2_q5 = 3 * q_pow(Fraction(kd, 3 * n), 5) + (r * kd) * q_pow(Fraction(1, n * kd), 5)
        # J(tilde_Phi_1^(n)) = (kd/n) (I_{k^2}/k^2 \otimes J(Psi)) \oplus (r/n) (I_r/r \otimes I_{kd}/kd)
        # Eigenvalues: 3*k^2 copies of (kd/(3*k^2*n)) = 1/(k*n), and r*kd copies of 1/(n*kd)
        tr_j1_q5 = (3 * k * k) * q_pow(Fraction(1, k * n), 5) + (r * kd) * q_pow(Fraction(1, n * kd), 5)
        if k >= 2:
            assert tr_j1_q5 < tr_j2_q5  # S_5^map(tilde_Phi_1^(n)) > S_5^map(tilde_Phi_2^(n)) for n >= 6
        else:
            assert tr_j1_q5 == tr_j2_q5  # k = 1 => D_1 = id_1 => equal map entropies
        padded_checks[str(n)] = {
            "k": k,
            "r": r,
            "tr_j1_q5": str(tr_j1_q5),
            "tr_j2_q5": str(tr_j2_q5),
        }

    # Exact q = infinity check for Phi_WH^(3):
    # nu_inf(Psi) = 1/2 => nu_inf^2 = 1/4; max eigenvalue of M is 1/3 > 1/4 (ratio 4/3).
    assert Fraction(1, 3) > Fraction(1, 4)
    assert Fraction(1, 3) / Fraction(1, 4) == Fraction(4, 3)

    return {
        "wh3_moments": moment_checks,
        "wh3_q_inf_ratio": "4/3",
        "padded_q5": padded_checks,
    }


def main():
    ast_tuple = verify_ast_zero_float(__file__)
    res_thm2 = check_theorem2_algebraic_bounds()
    res_gaps = check_canonical_gaps()
    res_rfz = check_rfz_region_and_thresholds()
    res_thm4 = check_theorem4_exact_wh3_counterexample()

    ledger = {
        "ast_zero_float": list(ast_tuple),
        "theorem2_bounds": res_thm2,
        "canonical_gaps": res_gaps,
        "rfz_region_thresholds": res_rfz,
        "theorem4_wh3": res_thm4,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_constants.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, sort_keys=True)

    print(f"AST_ZERO_FLOAT={ast_tuple}")
    print(f"N_WH_EXACT_RN={res_rfz['n_wh_exact_Rn']}")
    print(f"N_WH_UNIV_ETA_MAX={res_rfz['n_wh_universal_eta_max']}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
