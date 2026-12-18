"""High-precision (65-digit mpmath) numerical verification of all transcendental
constants, RFZ region parameters (including unconditional t_max(n) <= 1/7 and
dimension-free criterion bounds), critical Werner-Holevo exponent q_*, and
lifted map-entropy ratios.
"""

import json
import os
import mpmath as mp


def fmt_fixed(val, decimals=6):
    scale = mp.mpf(10) ** decimals
    q = int(mp.nint(val * scale))
    sign = "-" if q < 0 else ""
    q = abs(q)
    whole, frac = divmod(q, 10 ** decimals)
    return f"{sign}{whole}.{frac:0{decimals}d}"


def check_sphere_gradient_constants():
    four_sqrt6 = 4 * mp.sqrt(6)
    assert four_sqrt6 < mp.mpf(10)
    half_sqrt5 = mp.sqrt(5) / 2
    return {
        "four_sqrt6_50d": mp.nstr(four_sqrt6, 50),
        "four_sqrt6_6d": fmt_fixed(four_sqrt6, 6),
        "half_sqrt5_50d": mp.nstr(half_sqrt5, 50),
        "half_sqrt5_6d": fmt_fixed(half_sqrt5, 6),
    }


def check_rfz_region_table():
    dims = [2, 3, 4, 5, 10, 50, 100, 512, 513, 514, 1000, 2048]
    rows = {}
    one_seventh = mp.mpf(1) / 7
    for n in dims:
        nm = mp.mpf(n)
        n2 = nm * nm
        alpha_n = mp.log((n2 * (n2 + 2)) / (n2 * (n2 + 1) + 1)) / (2 * mp.log(nm))
        eta_max = (n2 - 1) / (n2 * (n2 + 2))
        lam_def = (1 - mp.sqrt(1 - 2 * eta_max)) / 2
        t_max = nm * lam_def
        assert t_max < one_seventh, f"t_max({n})={t_max} >= 1/7"
        b_diamond = 2 * mp.sqrt(t_max)
        gamma_req = 16 * b_diamond
        if n >= 3:
            gamma_wh = (nm - 2) / (nm - 1)
            wh_criterion = bool(gamma_wh >= gamma_req)
            assert wh_criterion == (n >= 514)
        else:
            gamma_wh = None
            wh_criterion = False

        assert b_diamond < mp.sqrt(2 / nm)
        assert (gamma_req <= 1) == (n >= 512)
        assert (gamma_req <= mp.mpf("0.5")) == (n >= 2048)

        rows[str(n)] = {
            "alpha_n_50d": mp.nstr(alpha_n, 50),
            "alpha_n_sci": mp.nstr(alpha_n, 6),
            "eta_max_50d": mp.nstr(eta_max, 50),
            "eta_max_sci": mp.nstr(eta_max, 6),
            "t_max_50d": mp.nstr(t_max, 50),
            "t_max_6d": fmt_fixed(t_max, 6),
            "b_diamond_50d": mp.nstr(b_diamond, 50),
            "b_diamond_6d": fmt_fixed(b_diamond, 6),
            "gamma_req_50d": mp.nstr(gamma_req, 50),
            "gamma_req_6d": fmt_fixed(gamma_req, 6),
            "gamma_req_9d": fmt_fixed(gamma_req, 9),
            "gamma_wh_6d": fmt_fixed(gamma_wh, 6) if gamma_wh is not None else None,
            "wh_criterion": wh_criterion,
        }
    return rows


def check_wh3_critical_q_and_lifted():
    def h(q):
        return mp.power(mp.mpf(4) / 3, q) + 8 * mp.power(mp.mpf(3), -q) - 4

    assert abs(h(mp.mpf(1))) < mp.mpf("1e-60")
    assert h(mp.mpf(4)) < 0
    assert h(mp.mpf(5)) > 0
    q_star = mp.findroot(h, (mp.mpf("4.7"), mp.mpf("4.85")), solver="anderson")
    assert abs(h(q_star)) < mp.mpf("1e-55")
    assert mp.mpf("4.782311") < q_star < mp.mpf("4.782312")

    deltas = {}
    for q in [5, 6, 10]:
        tr_mq = mp.power(mp.mpf(1) / 3, q) + 8 * mp.power(mp.mpf(1) / 12, q)
        nu_sq = mp.power(4, 1 - q)
        dq = mp.log(tr_mq / nu_sq) / (q - 1)
        assert dq > 0
        deltas[str(q)] = {
            "delta_q_50d": mp.nstr(dq, 50),
            "delta_q_6d": fmt_fixed(dq, 6),
        }
    d_inf = mp.log(mp.mpf(4) / 3)
    deltas["inf"] = {
        "delta_q_50d": mp.nstr(d_inf, 50),
        "delta_q_6d": fmt_fixed(d_inf, 6),
    }

    dims = [3, 6, 7, 10, 30, 100, 300, 1000, 3000]
    lifted_q5 = {}
    lifted_qinf = {}
    for n in dims:
        k, r = divmod(n, 3)
        kd = 3 * k
        nm, km, kdm, rm = mp.mpf(n), mp.mpf(k), mp.mpf(kd), mp.mpf(r)
        tr_j1 = (3 * km * km) * mp.power(1 / (km * nm), 5) + (rm * kdm) * mp.power(1 / (nm * kdm), 5)
        tr_j2 = 3 * mp.power(kdm / (3 * nm), 5) + (rm * kdm) * mp.power(1 / (nm * kdm), 5)
        s1_q5 = -mp.log(tr_j1) / 4
        s2_q5 = -mp.log(tr_j2) / 4
        ratio_q5 = s2_q5 / s1_q5
        if k >= 2:
            assert s1_q5 > s2_q5 and ratio_q5 < 1
        else:
            assert abs(s1_q5 - s2_q5) < mp.mpf("1e-55")
        lifted_q5[str(n)] = {
            "k": k,
            "r": r,
            "S1_map_50d": mp.nstr(s1_q5, 50),
            "S1_map_6d": fmt_fixed(s1_q5, 6),
            "S2_map_50d": mp.nstr(s2_q5, 50),
            "S2_map_6d": fmt_fixed(s2_q5, 6),
            "ratio_50d": mp.nstr(ratio_q5, 50),
            "ratio_6d": fmt_fixed(ratio_q5, 6),
        }

        s1_inf = mp.log(km * nm)
        s2_inf = mp.log(nm / km)
        ratio_inf = s2_inf / s1_inf
        lifted_qinf[str(n)] = {
            "k": k,
            "r": r,
            "S1_map_6d": fmt_fixed(s1_inf, 6),
            "S2_map_6d": fmt_fixed(s2_inf, 6),
            "ratio_6d": fmt_fixed(ratio_inf, 6),
        }

    return {
        "q_star_50d": mp.nstr(q_star, 50),
        "q_star_6d": fmt_fixed(q_star, 6),
        "log3_6d": fmt_fixed(mp.log(3), 6),
        "deltas": deltas,
        "lifted_q5": lifted_q5,
        "lifted_qinf": lifted_qinf,
    }


def main():
    mp.mp.dps = 65
    res = {
        "working_dps": 65,
        "one_seventh_6d": fmt_fixed(mp.mpf(1) / 7, 6),
        "sphere_gradient": check_sphere_gradient_constants(),
        "rfz_region": check_rfz_region_table(),
        "wh3_counterexample": check_wh3_critical_q_and_lifted(),
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hp_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, sort_keys=True)

    print("t_max(2) =", res["rfz_region"]["2"]["t_max_6d"], "< 1/7 =", res["one_seventh_6d"])
    print("gamma_req_9d(512)  =", res["rfz_region"]["512"]["gamma_req_9d"])
    print("gamma_req_9d(2048) =", res["rfz_region"]["2048"]["gamma_req_9d"])
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
