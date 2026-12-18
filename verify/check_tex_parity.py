"""Parse actual table cells and numerical constants from paper/main.tex and
verify digit-for-digit parity against verified_constants.json and hp_results.json,
plus branding, dash, and axiom-wording gates.
"""

import json
import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(REPO_ROOT, "paper", "main.tex")
VC_PATH = os.path.join(REPO_ROOT, "verify", "verified_constants.json")
HP_PATH = os.path.join(REPO_ROOT, "verify", "hp_results.json")


def clean_num(cell):
    s = cell.strip()
    s = re.sub(r"\\times\s*10\^\{(-?\d+)\}", r"e\1", s)
    s = s.replace("$", "").replace(r"\textbf{", "").replace("}", "").strip()
    return s


def extract_table_rows(tex, label):
    pat = re.compile(
        r"\\begin\{table\}.*?\\label\{" + re.escape(label) + r"\}.*?\\midrule(.*?)\\bottomrule",
        re.DOTALL,
    )
    m = pat.search(tex)
    assert m is not None, f"Table {label} not found"
    body = m.group(1).strip()
    rows = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        assert line.endswith(r"\\"), f"Unexpected table row: {line}"
        line = line[:-2].strip()
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def main():
    with open(TEX_PATH, "r", encoding="utf-8") as fh:
        tex = fh.read()
    with open(VC_PATH, "r", encoding="utf-8") as fh:
        vc = json.load(fh)
    with open(HP_PATH, "r", encoding="utf-8") as fh:
        hp = json.load(fh)

    assert tex.count(r"\documentclass") == 1, "Multiple \\documentclass found"
    assert "Lluis Eriksson" in tex, "Missing canonical author Lluis Eriksson"
    assert "Llu\u00eds" not in tex and r"Llu\'i" not in tex, "Forbidden accented Lluis"
    assert "--" not in tex, "Forbidden double hyphen -- in main.tex"
    assert "\u2014" not in tex and "\u2013" not in tex, "Forbidden unicode dash in main.tex"
    assert "axiom-free" not in tex.lower() and "no axioms" not in tex.lower(), "Forbidden axiom-free wording"

    # Table 1 (tab:rfz-region): n, alpha_n, eta_max, t_max, B_diamond, gamma_req (9d), gamma_wh
    t1_rows = extract_table_rows(tex, "tab:rfz-region")
    assert len(t1_rows) == 9, f"Expected 9 rows in Table 1, got {len(t1_rows)}"
    for cells in t1_rows:
        assert len(cells) == 7
        n_str = clean_num(cells[0])
        alpha_str = clean_num(cells[1])
        eta_str = clean_num(cells[2])
        tmax_str = clean_num(cells[3])
        b_diam_str = clean_num(cells[4])
        g_req_str = clean_num(cells[5])
        g_wh_cell = cells[6]

        ref = hp["rfz_region"][n_str]
        assert alpha_str == ref["alpha_n_sci"], f"Table 1 n={n_str} alpha mismatch: {alpha_str} vs {ref['alpha_n_sci']}"
        assert eta_str == ref["eta_max_sci"], f"Table 1 n={n_str} eta mismatch: {eta_str} vs {ref['eta_max_sci']}"
        assert tmax_str == ref["t_max_6d"], f"Table 1 n={n_str} t_max mismatch: {tmax_str} vs {ref['t_max_6d']}"
        assert b_diam_str == ref["b_diamond_6d"], f"Table 1 n={n_str} B_diam mismatch"
        assert g_req_str == ref["gamma_req_9d"], f"Table 1 n={n_str} g_req mismatch: {g_req_str} vs {ref['gamma_req_9d']}"
        if ref["gamma_wh_6d"] is None:
            assert "n/a" in g_wh_cell
        else:
            assert clean_num(g_wh_cell) == ref["gamma_wh_6d"], f"Table 1 n={n_str} g_wh mismatch"

    # Table 2 (tab:lifted-wh3)
    t2_rows = extract_table_rows(tex, "tab:lifted-wh3")
    assert len(t2_rows) == 9, f"Expected 9 rows in Table 2, got {len(t2_rows)}"
    for cells in t2_rows:
        assert len(cells) == 9
        n_str = clean_num(cells[0])
        k_val = int(clean_num(cells[1]))
        r_val = int(clean_num(cells[2]))
        ref5 = hp["wh3_counterexample"]["lifted_q5"][n_str]
        refi = hp["wh3_counterexample"]["lifted_qinf"][n_str]
        assert k_val == ref5["k"] and r_val == ref5["r"]
        assert clean_num(cells[3]) == ref5["S1_map_6d"]
        assert clean_num(cells[4]) == ref5["S2_map_6d"]
        assert clean_num(cells[5]) == ref5["ratio_6d"]
        assert clean_num(cells[6]) == refi["S1_map_6d"]
        assert clean_num(cells[7]) == refi["S2_map_6d"]
        assert clean_num(cells[8]) == refi["ratio_6d"]

    # Inline constants
    assert hp["wh3_counterexample"]["q_star_6d"] in tex
    assert hp["wh3_counterexample"]["deltas"]["5"]["delta_q_6d"] in tex
    assert hp["wh3_counterexample"]["deltas"]["inf"]["delta_q_6d"] in tex
    assert str(vc["theorem3_rfz"]["n_gamma1_criterion"]) in tex
    assert str(vc["theorem3_rfz"]["n_wh_criterion"]) in tex
    assert str(vc["theorem3_rfz"]["n_dephasing_criterion"]) in tex
    assert "86/81" in tex and "4/3" in tex

    print(f"TABLE1_CELLS_VERIFIED={len(t1_rows) * 7}")
    print(f"TABLE2_CELLS_VERIFIED={len(t2_rows) * 9}")
    print("TEX_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
