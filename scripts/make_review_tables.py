"""
LaTeX tables for the supplement's camera-ready section (S7): the ansatz floor (results/ansatz_floor/) and the
training-density sweep (results/density_analysis.json, from scripts/density_analysis.py).

Writes figures/tables/tab_floor.tex and figures/tables/tab_density.tex.
"""

import json
import os

import numpy as np

from qmaml_hep.paths import RESULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "tables")

NAMES = {
    "B_z2": r"$\mathbb{Z}_2$ LGT, penalty (HEA)",
    "C_scalar": r"$\phi^4$ scalar field",
    "G_d8": r"$\mathbb{D}_8$ LGT",
    "H_nuclear": "Light nuclei",
    "F_susyqm": "SUSY QM (control)",
    "A_schwinger": "Schwinger, $L{=}2$",
    "D_su2": "SU(2) LGT, $N{=}2$",
    "E_neutrino": "Neutrinos, $N{=}4$",
    "I_yukawa": "Scalar Yukawa",
}


def sci(x):
    if x < 1e-16:
        return "$<10^{-16}$"
    m, e = f"{x:.1e}".split("e")
    e = int(e)
    if -1 <= e <= 0:
        return f"${x:.2f}$"
    return rf"${m}\!\times\!10^{{{e}}}$"


def fmt_steps(first):
    if not first:
        return "--"
    return str(first[0]) if min(first) == max(first) else f"{min(first)}--{max(first)}"


def floor_table():
    rows = []
    for tr in ("B_z2", "C_scalar", "G_d8", "H_nuclear", "F_susyqm"):
        d = json.load(open(os.path.join(RESULTS, "ansatz_floor", f"{tr}_s0.json")))
        best = sorted(t["best_err"] for t in d["tasks"])
        runs = sum(len(t["errs"]) for t in d["tasks"])
        hit_runs = sum(x is not None for t in d["tasks"] for x in t["iters_to_tau"])
        hit_tasks = sum(any(x is not None for x in t["iters_to_tau"]) for t in d["tasks"])
        first = [x for t in d["tasks"] for x in t["iters_to_tau"] if x is not None]
        # decades between the best and worst restart on a task (median over tasks); 0: every start ends at one minimum
        spread = float(np.median([np.log10(max(t["errs"]) / max(min(t["errs"]), 1e-16)) for t in d["tasks"]]))
        rows.append(
            f"{tr[0]} & {NAMES[tr]} & {d['budget']} & {len(d['tasks'])} & {hit_tasks} & {hit_runs}/{runs} & "
            f"{sci(best[0])} & {sci(best[len(best) // 2])} & {sci(best[-1])} & "
            f"{fmt_steps(first)} & {spread:.1f} \\\\"
        )
    body = "\n".join(rows)
    return (r"\begin{tabular}{@{}llrrrrlllrr@{}}" "\n" r"\toprule" "\n"
            r"Tr. & System & $B$ & tasks & reached & runs & best (min) & best (median) & best (max) & steps to $10^{-3}$ & restart gap \\"
            "\n" r"\midrule" "\n" + body + "\n" r"\botrule" "\n" r"\end{tabular}" "\n")


def density_table():
    d = json.load(open(os.path.join(RESULTS, "density_analysis.json")))
    lines = []
    for tr in ("A_schwinger", "D_su2", "E_neutrino", "I_yukawa"):
        for i, r in enumerate(d[tr]):
            x = r["delta_vs_ws_nearest"]
            lines.append(
                f"{tr[0] if i == 0 else ''} & {NAMES[tr] if i == 0 else ''} & {r['n_train']} & "
                f"${x['mean']:+.2f}$ [${x['ci'][0]:+.2f},{x['ci'][1]:+.2f}$] & "
                f"{r['reach_qmaml']:.2f} & {r['reach_ws_nearest']:.2f} & "
                f"{sci(r['init_geo_qmaml'])} & {sci(r['init_geo_ws_nearest'])} \\\\" + ("[2pt]" if i == len(d[tr]) - 1 else ""))
    for i, r in enumerate(d["_pooled"]):
        x = r["delta_vs_ws_nearest"]
        lines.append(
            f"{'' if i else r'\midrule'} & {'pooled' if i == 0 else ''} & {r['n_train']} & "
            f"${x['mean']:+.2f}$ [${x['ci'][0]:+.2f},{x['ci'][1]:+.2f}$] & "
            f"{r['reach_qmaml']:.2f} & {r['reach_ws_nearest']:.2f} & "
            rf"\multicolumn{{2}}{{c}}{{nearest closer on {100 * r['nearest_starts_closer']:.0f}\%}} \\")
    return (r"\begin{tabular}{@{}llrlrrll@{}}" "\n" r"\toprule" "\n"
            r"Tr. & System & $n_\mathrm{train}$ & $\Delta$ vs nearest & reach Q & reach near. & $\bar\varepsilon_0$ Q & $\bar\varepsilon_0$ near. \\"
            "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\botrule" "\n" r"\end{tabular}" "\n")


def main():
    for name, tex in (("tab_floor.tex", floor_table()), ("tab_density.tex", density_table())):
        open(os.path.join(OUT, name), "w").write(tex)
        print("wrote", name)


if __name__ == "__main__":
    main()
