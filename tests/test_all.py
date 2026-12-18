"""Comprehensive pytest suite (with adversarial negative controls) for the
resolution of the Roga-Fannes-Zyczkowski (IJQI 2011) additivity conjectures.
"""

from fractions import Fraction
import json
import os
import sys
import numpy as np
import mpmath as mp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFY_DIR = os.path.join(REPO_ROOT, "verify")
if VERIFY_DIR not in sys.path:
    sys.path.insert(0, VERIFY_DIR)

import verify_zero_float as vzf
import hp_check


def _random_kraus_channel(rng, d_in, d_out, rank):
    """Draw a random CPTP map via random Stinespring isometry."""
    M = rng.normal(size=(d_out * rank, d_in)) + 1j * rng.normal(size=(d_out * rank, d_in))
    Q, _ = np.linalg.qr(M)
    V = Q[:, :d_in]
    return [V[k * d_out:(k + 1) * d_out, :] for k in range(rank)]


def _apply_channel(kraus, X):
    out = np.zeros((kraus[0].shape[0], kraus[0].shape[0]), dtype=complex)
    for K in kraus:
        out += K @ X @ K.conj().T
    return out


def _choi_state(kraus):
    d_in = kraus[0].shape[1]
    d_out = kraus[0].shape[0]
    J = np.zeros((d_out * d_in, d_out * d_in), dtype=complex)
    for K in kraus:
        vec = K.reshape(-1, 1)  # (d_out * d_in, 1), row-major => |out, in>
        J += (vec @ vec.conj().T) / d_in
    return J


def test_ast_zero_float_and_ledger_consistency():
    ast_tuple = vzf.verify_ast_zero_float(os.path.join(VERIFY_DIR, "verify_zero_float.py"))
    assert ast_tuple == (0, 0, 0)
    with open(os.path.join(VERIFY_DIR, "verified_constants.json"), encoding="utf-8") as fh:
        vc = json.load(fh)
    with open(os.path.join(VERIFY_DIR, "hp_results.json"), encoding="utf-8") as fh:
        hp = json.load(fh)
    assert vc["ast_zero_float"] == [0, 0, 0]
    assert vc["theorem3_rfz"]["n_gamma1_criterion"] == 512
    assert vc["theorem3_rfz"]["n_wh_criterion"] == 514
    assert vc["theorem3_rfz"]["n_dephasing_criterion"] == 2048
    assert hp["rfz_region"]["513"]["wh_criterion"] is False
    assert hp["rfz_region"]["514"]["wh_criterion"] is True


def test_negative_control_gamma_zero_rigidity_witness():
    """Adversarial negative control: Phi_1(rho) = rho tensor (I_2/2) (d_in=2, d_out=4)
    has nu_2 = 1/2 < 1 yet gamma(Phi_1) = 0, matching Theorem 1's rigidity criterion
    d_out >= 2 * rank(sigma_E) = 4.
    """
    # Kraus operators K_0 = (1/sqrt(2)) I_2 tensor |0>, K_1 = (1/sqrt(2)) I_2 tensor |1>
    e0 = np.array([[1.0], [0.0]], dtype=complex)
    e1 = np.array([[0.0], [1.0]], dtype=complex)
    K0 = np.kron(np.eye(2), e0) / np.sqrt(2.0)
    K1 = np.kron(np.eye(2), e1) / np.sqrt(2.0)
    kraus = [K0, K1]
    u1 = np.array([1.0, 0.0], dtype=complex)
    u2 = np.array([0.0, 1.0], dtype=complex)
    rho1 = _apply_channel(kraus, np.outer(u1, u1.conj()))
    off = _apply_channel(kraus, np.outer(u1, u2.conj()))
    nu2 = float(np.real(np.trace(rho1 @ rho1)))
    off_norm_sq = float(np.real(np.trace(off.conj().T @ off)))
    assert abs(nu2 - 0.5) < 1e-12
    assert abs(off_norm_sq - 0.5) < 1e-12
    gamma_witness = 1.0 - off_norm_sq / nu2
    assert abs(gamma_witness) < 1e-12


def test_negative_control_rfz_thresholds_sharp():
    """Adversarial negative control: n = 511 (gamma=1), n = 513 (WH), n = 2047 (Delta_n)
    all strictly violate 2*u*(1-u) >= eta_max(n), while n = 512, 514, 2048 strictly satisfy it.
    """
    cases = [
        (511, Fraction(1, 1), False),
        (512, Fraction(1, 1), True),
        (513, Fraction(511, 512), False),
        (514, Fraction(512, 513), True),
        (2047, Fraction(1, 2), False),
        (2048, Fraction(1, 2), True),
    ]
    for n, g, expected in cases:
        eta_max = Fraction(n * n - 1, n * n * (n * n + 2))
        u = (g * g) / (1024 * n)
        assert (eta_max <= 2 * u * (1 - u)) is expected


def test_negative_control_wh3_below_and_above_q_star():
    """Adversarial negative control: q = 4 < q_* gives NO violation on |Phi^+_3>,
    whereas q = 5 > q_* gives exact rational violation ratio 86/81 > 1.
    """
    tr4 = Fraction(1, 3) ** 4 + 8 * (Fraction(1, 12) ** 4)
    nu4_sq = Fraction(1, 4) ** 3
    assert tr4 < nu4_sq  # Negative control: no violation at q = 4

    tr5 = Fraction(1, 3) ** 5 + 8 * (Fraction(1, 12) ** 5)
    nu5_sq = Fraction(1, 4) ** 4
    assert tr5 / nu5_sq == Fraction(86, 81) > 1


def test_negative_control_padded_k1_vs_k2():
    """Adversarial negative control: for n = 4, 5 (k = 1), lifted channels coincide
    (equal map entropy); for n >= 6 (k >= 2), S_5^map(tilde_Phi_1^(n)) > S_5^map(tilde_Phi_2^(n)).
    """
    for n in [3, 4, 5, 6, 7, 8, 9, 10]:
        k, r = divmod(n, 3)
        kd = 3 * k
        tr1 = (3 * k * k) * (Fraction(1, k * n) ** 5) + (r * kd) * (Fraction(1, n * kd) ** 5)
        tr2 = 3 * (Fraction(kd, 3 * n) ** 5) + (r * kd) * (Fraction(1, n * kd) ** 5)
        if k == 1:
            assert tr1 == tr2
        else:
            assert tr1 < tr2


def test_theorem1_block_psd_and_sphere_gradient_randomized():
    rng = np.random.default_rng(20261218)
    for _ in range(40):
        kraus = _random_kraus_channel(rng, d_in=3, d_out=3, rank=3)
        # Estimate nu_2 via 200 random pure states (plus exact basis/pair checks)
        vecs = rng.normal(size=(200, 3)) + 1j * rng.normal(size=(200, 3))
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        nu2_est = 0.0
        for v in vecs:
            sig = _apply_channel(kraus, np.outer(v, v.conj()))
            nu2_est = max(nu2_est, float(np.real(np.trace(sig @ sig))))
        # Check random orthonormal pair (u1, w):
        G = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
        Q, _ = np.linalg.qr(G)
        u1, w = Q[:, 0], Q[:, 1]
        A = _apply_channel(kraus, np.outer(u1, u1.conj()))
        C = _apply_channel(kraus, np.outer(w, w.conj()))
        B = _apply_channel(kraus, np.outer(u1, w.conj()))
        normA = np.linalg.norm(A, "fro")
        normC = np.linalg.norm(C, "fro")
        normB_sq = float(np.real(np.trace(B.conj().T @ B)))
        assert normB_sq <= normA * normC + 1e-12

        # Sphere-gradient bound: use max(nu2_est, ||A||_2^2, ||C||_2^2, sample along circle)
        thetas = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        nu2_sup = max(nu2_est, normA ** 2, normC ** 2)
        for th in thetas:
            ut = np.cos(th) * u1 + np.sin(th) * w
            st = _apply_channel(kraus, np.outer(ut, ut.conj()))
            nu2_sup = max(nu2_sup, float(np.real(np.trace(st @ st))))
        delta1 = max(0.0, nu2_sup - normA ** 2)
        lhs = abs(np.trace(A @ B))
        rhs = (np.sqrt(5.0) / 2.0) * np.sqrt(nu2_sup * delta1)
        assert lhs <= rhs + 1e-10


def test_theorem2_near_unitary_additivity_concrete_channels():
    """Verify Theorem 2 on canonical channels Phi_1 (Werner-Holevo d=3, complete
    dephasing Delta_3, depolarizing Lambda_{1/2}^{(3)}) paired with random CPTP
    channels Phi_2 within diamond distance gamma(Phi_1)/16.
    """
    rng = np.random.default_rng(1352026)

    def apply_wh3(X):
        return 0.5 * (np.trace(X) * np.eye(3, dtype=complex) - X.T)

    def apply_deph3(X):
        return np.diag(np.diag(X))

    def apply_depol3(X):
        return 0.5 * X + 0.5 * np.trace(X) * np.eye(3, dtype=complex) / 3.0

    channels_1 = [
        ("WH3", apply_wh3, 0.5, 0.5),
        ("Deph3", apply_deph3, 1.0, 0.5),
        ("Depol3_half", apply_depol3, 0.5, 0.5),
    ]
    # Note: for Depol3(lam=1/2): nu_2 = (1 + 2*(1/4))/3 = 1/2, gamma = (1 - 1/4)/(1 + 2/4) = (3/4)/(3/2) = 1/2.
    for name, phi1, nu2_1, gamma_1 in channels_1:
        eps_target = gamma_1 / 16.0
        # Build Phi_2 = (1 - p) U(.)U^dagger + p N(.) with p = eps_target / 2 so ||Phi_2 - U||_diamond <= 2*p = eps_target
        p = eps_target / 2.0
        Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        U, _ = np.linalg.qr(Z)
        noise_kraus = _random_kraus_channel(rng, 3, 3, 3)

        def phi2(X):
            return (1.0 - p) * (U @ X @ U.conj().T) + p * _apply_channel(noise_kraus, X)

        # Lower-bound nu_2(Phi_2) over random pure states
        nu2_2 = 0.0
        for _ in range(100):
            v = rng.normal(size=3) + 1j * rng.normal(size=3)
            v /= np.linalg.norm(v)
            s2 = phi2(np.outer(v, v.conj()))
            nu2_2 = max(nu2_2, float(np.real(np.trace(s2 @ s2))))
        # Check 40 random entangled bipartite pure states on C^3 tensor C^3
        for _ in range(40):
            chi = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
            chi /= np.linalg.norm(chi, "fro")
            # Compute (Phi_1 tensor Phi_2)(|chi><chi|) explicitly as 9x9 matrix
            out = np.zeros((9, 9), dtype=complex)
            for a in range(3):
                for b in range(3):
                    # Partial block X_{ab} = sum_{c,d} chi_{ac} conj(chi_{bd}) |c><d|
                    # Wait: |chi><chi| = sum_{a,b,c,d} chi_{ac} conj(chi_{bd}) |a><b| tensor |c><d|
                    Eab = np.zeros((3, 3), dtype=complex)
                    Eab[a, b] = 1.0
                    p1_ab = phi1(Eab)
                    B_ab = np.outer(chi[a, :], chi[b, :].conj())
                    out += np.kron(p1_ab, phi2(B_ab))
            pur = float(np.real(np.trace(out @ out)))
            assert pur <= nu2_1 * nu2_2 + 1e-10, f"{name}: pur={pur} > {nu2_1 * nu2_2}"


def test_theorem3_choi_to_diamond_bridge_randomized():
    """Verify Theorem 3's Choi-purity-to-diamond-norm bound on near-unitary random channels."""
    rng = np.random.default_rng(314159)
    for n in [2, 3, 4]:
        for p in [0.005, 0.02, 0.05]:
            Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            U, _ = np.linalg.qr(Z)
            noise = _random_kraus_channel(rng, n, n, 2)
            kraus = [np.sqrt(1.0 - p) * U] + [np.sqrt(p) * K for K in noise]
            J = _choi_state(kraus)
            evals, evecs = np.linalg.eigh(J)
            lam1 = float(evals[-1])
            eta = 1.0 - float(np.sum(evals ** 2))
            assert eta < 0.5
            # Check quadratic upper bound on 1 - lam1:
            lam_def_bound = (1.0 - np.sqrt(1.0 - 2.0 * eta)) / 2.0
            assert 1.0 - lam1 <= lam_def_bound + 1e-12
            # Extract dominant Kraus operator A0 and polar unitary U_dom
            v0 = evecs[:, -1]
            A0 = np.sqrt(n * lam1) * v0.reshape(n, n)
            W1, _, W2h = np.linalg.svd(A0)
            U_dom = W1 @ W2h
            bound = 2.0 * np.sqrt(n * lam_def_bound)
            # Test on 25 random bipartite pure states |chi> in C^n tensor C^n
            for _ in range(25):
                psi = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
                psi /= np.linalg.norm(psi, "fro")
                rho_out = np.zeros((n * n, n * n), dtype=complex)
                for K in kraus:
                    v_k = (K @ psi).reshape(-1, 1)
                    rho_out += v_k @ v_k.conj().T
                v_u = (U_dom @ psi).reshape(-1, 1)
                u_out = v_u @ v_u.conj().T
                svals = np.linalg.svd(rho_out - u_out, compute_uv=False)
                td = float(np.sum(svals))
                assert td <= bound + 1e-10


def test_theorem4_explicit_matrix_choi_spectra_n6_n7():
    """Explicitly construct the lifted+padded channels tilde_Phi_1^(n), tilde_Phi_2^(n)
    for n = 6 (r=0) and n = 7 (r=1) from Psi = Phi_WH^(3), verify CPTP, exact Choi
    purity at q=5, and strict Renyi-5 non-additivity violation.
    """
    # Kraus operators for Phi_WH^(3): K_0, K_1, K_2 (antisymmetric 3x3 basis / sqrt(2))
    K_wh = []
    pairs = [(0, 1), (0, 2), (1, 2)]
    for i, j in pairs:
        K = np.zeros((3, 3), dtype=complex)
        K[i, j] = 1.0 / np.sqrt(2.0)
        K[j, i] = -1.0 / np.sqrt(2.0)
        K_wh.append(K)
    # Verify sum K^dag K = I_3
    assert np.allclose(sum(K.conj().T @ K for K in K_wh), np.eye(3))

    for n in [6, 7]:
        k, r = divmod(n, 3)
        kd = 3 * k
        # Build Kraus ops for tilde_Phi_2^(n):
        # On H_P (size kd): id_k tensor K_wh (embedded into n x n)
        kraus2 = []
        for Kw in K_wh:
            Kbig = np.zeros((n, n), dtype=complex)
            Kbig[:kd, :kd] = np.kron(np.eye(k), Kw)
            kraus2.append(Kbig)
        # On H_perp (size r): map |a> (a in kd..n-1) to I_{kd}/kd
        for a in range(kd, n):
            for b in range(kd):
                Kp = np.zeros((n, n), dtype=complex)
                Kp[b, a] = 1.0 / np.sqrt(kd)
                kraus2.append(Kp)

        # Build Kraus ops for tilde_Phi_1^(n): D_k tensor Phi_WH^(3) on H_P + padding
        kraus1 = []
        for s in range(k):
            for t in range(k):
                Est = np.zeros((k, k), dtype=complex)
                Est[s, t] = 1.0 / np.sqrt(k)
                for Kw in K_wh:
                    Kbig = np.zeros((n, n), dtype=complex)
                    Kbig[:kd, :kd] = np.kron(Est, Kw)
                    kraus1.append(Kbig)
        for a in range(kd, n):
            for b in range(kd):
                Kp = np.zeros((n, n), dtype=complex)
                Kp[b, a] = 1.0 / np.sqrt(kd)
                kraus1.append(Kp)

        # Check CPTP: sum K^dag K == I_n
        assert np.allclose(sum(K.conj().T @ K for K in kraus1), np.eye(n))
        assert np.allclose(sum(K.conj().T @ K for K in kraus2), np.eye(n))

        # Check exact Choi 5-th moment against exact Fraction formula!
        J1 = _choi_state(kraus1)
        J2 = _choi_state(kraus2)
        ev1 = np.linalg.eigvalsh(J1)
        ev2 = np.linalg.eigvalsh(J2)
        tr_j1_num = float(np.sum(np.maximum(ev1, 0.0) ** 5))
        tr_j2_num = float(np.sum(np.maximum(ev2, 0.0) ** 5))
        tr_j1_exact = float(
            (3 * k * k) * (Fraction(1, k * n) ** 5) + (r * kd) * (Fraction(1, n * kd) ** 5)
        )
        tr_j2_exact = float(
            3 * (Fraction(kd, 3 * n) ** 5) + (r * kd) * (Fraction(1, n * kd) ** 5)
        )
        assert abs(tr_j1_num - tr_j1_exact) < 1e-14
        assert abs(tr_j2_num - tr_j2_exact) < 1e-14
        assert tr_j1_num < tr_j2_num


def test_theorem3_unconditional_zero_gap_n5_complementary_t_le_1_7():
    """Verify Theorem 3(a) complementary-channel t <= 1/7 bound on the prime-dimension
    n = 5 zero-gap channel Phi(X) = V(PXP tensor I_2/2)V^dag + Tr((I-P)X) I_5/5
    (nu_2 = 1/2 < 1, gamma = 0) paired with near-unitary Psi having t <= 1/7.
    """
    rng = np.random.default_rng(20261218)
    K_phi = []
    for e in range(2):
        K = np.zeros((5, 5), dtype=complex)
        K[0 + e, 0] = 1.0 / np.sqrt(2.0)
        K[2 + e, 1] = 1.0 / np.sqrt(2.0)
        K_phi.append(K)
    for inp in [2, 3, 4]:
        for outp in range(5):
            K = np.zeros((5, 5), dtype=complex)
            K[outp, inp] = 1.0 / np.sqrt(5.0)
            K_phi.append(K)
    assert np.allclose(sum(K.conj().T @ K for K in K_phi), np.eye(5))

    def comp_out(K_list, Y):
        r = len(K_list)
        M = np.zeros((r, r), dtype=complex)
        for j in range(r):
            for k in range(r):
                M[j, k] = np.trace(K_list[j] @ Y @ K_list[k].conj().T)
        return M

    nu_phi = 0.5
    for _ in range(15):
        Z = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        U, _ = np.linalg.qr(Z)
        noise = _random_kraus_channel(rng, 5, 5, 2)
        p = 0.025  # t = 5 * 0.025 = 0.125 < 1/7
        K_psi = [np.sqrt(1.0 - p) * U] + [np.sqrt(p) * Kn for Kn in noise]
        t = float(np.real(np.trace(np.eye(5) - K_psi[0].conj().T @ K_psi[0])))
        assert t <= 1.0 / 7.0
        psi = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
        psi /= np.linalg.norm(psi, "fro")
        rho = psi @ psi.conj().T
        sig = psi.T @ psi.conj()
        a = comp_out(K_phi, rho)
        b = comp_out(K_psi, sig)
        alpha = max(0.0, nu_phi - float(np.real(np.trace(a @ a))))
        out = np.zeros((25, 25), dtype=complex)
        for Ka in K_phi:
            for Kb in K_psi:
                v = (Ka @ psi @ Kb.T).reshape(-1, 1)
                out += v @ v.conj().T
        pur_ab = float(np.real(np.trace(out @ out)))
        pur_b = float(np.real(np.trace(b @ b)))
        assert pur_ab <= nu_phi * pur_b + (7.0 * t - 1.0) * alpha + 1e-10


def test_theorem4_wh3_global_optimization_q5_and_qinf():
    """Verify that across 200 random entangled pure states on C^3 tensor C^3,
    (Phi_WH^(3) tensor Phi_WH^(3))(|chi><chi|) never exceeds 43/10368 (q=5) or 1/3 (q=inf).
    """
    rng = np.random.default_rng(7772026)

    def apply_wh3(X):
        return 0.5 * (np.trace(X) * np.eye(3, dtype=complex) - X.T)

    max_m5 = 0.0
    max_inf = 0.0
    for _ in range(200):
        psi = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        psi /= np.linalg.norm(psi, "fro")
        out = np.zeros((9, 9), dtype=complex)
        for a in range(3):
            for b in range(3):
                Eab = np.zeros((3, 3), dtype=complex)
                Eab[a, b] = 1.0
                Bab = np.outer(psi[a, :], psi[b, :].conj())
                out += np.kron(apply_wh3(Eab), apply_wh3(Bab))
        ev = np.linalg.eigvalsh(out)
        max_m5 = max(max_m5, float(np.sum(np.maximum(ev, 0.0) ** 5)))
        max_inf = max(max_inf, float(ev[-1]))
    assert max_m5 <= float(Fraction(43, 10368)) + 1e-12
    assert max_inf <= float(Fraction(1, 3)) + 1e-12


def test_theorem4_rectangular_to_square_embedding():
    """Verify the rectangular-to-square channel embedding preserves CPTP and S_2^min."""
    rng = np.random.default_rng(9991)
    # Rectangular channel Lambda: M_2 -> M_3
    K_rect = _random_kraus_channel(rng, d_in=2, d_out=3, rank=2)
    # Embed into d = 3 square channel hat_Lambda(X) = Lambda(V^dag X V) + Tr((I-VV^dag)X) I_3/3
    V = np.zeros((3, 2), dtype=complex)
    V[0, 0] = 1.0
    V[1, 1] = 1.0
    K_sq = [K @ V.conj().T for K in K_rect]
    for outp in range(3):
        Kp = np.zeros((3, 3), dtype=complex)
        Kp[outp, 2] = 1.0 / np.sqrt(3.0)
        K_sq.append(Kp)
    assert np.allclose(sum(K.conj().T @ K for K in K_sq), np.eye(3))
    # Verify any pure input on C^3 has purity <= nu_2(Lambda)
    nu2_rect = 0.0
    for _ in range(300):
        u = rng.normal(size=2) + 1j * rng.normal(size=2)
        u /= np.linalg.norm(u)
        s = _apply_channel(K_rect, np.outer(u, u.conj()))
        nu2_rect = max(nu2_rect, float(np.real(np.trace(s @ s))))
    for _ in range(100):
        w = rng.normal(size=3) + 1j * rng.normal(size=3)
        w /= np.linalg.norm(w)
        s = _apply_channel(K_sq, np.outer(w, w.conj()))
        assert float(np.real(np.trace(s @ s))) <= nu2_rect + 1e-3
