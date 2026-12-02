"""
Training-density sweep for the QC+AI 2027 camera-ready (reviewer question: does nearest-task transfer stay
competitive when solved tasks are scarce, as they would be for large systems?).

Reads results/density/*.json (benchmark.py --n_train N --epochs 640/N --out results/density; Q-MAML always gets
640 Learner updates) and reports, per track and training-set size, Q-MAML minus nearest
(Delta = log10(T_Q+1) - log10(T_nearest+1), hierarchical bootstrap over seeds and tasks), the fraction of
held-out tasks each start brings to 1e-3 within the budget, the geometric-mean starting errors, and the held-out
tasks' distance to their nearest training task in units of the default (n=16) training spacing.

Writes results/density_analysis.json.
"""

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from qmaml_hep.analysis import TAU, hboot
from qmaml_hep.paths import RESULTS

rng = np.random.default_rng(0)
ARMS = ("qmaml", "ws_nearest", "ws_kernel", "uniform")


def rows_of(run):
    B = run["cfg"]["adapt_iters"]
    out = []
    for row in run["test"]:
        sc = max(row["scale"], 1e-12)
        r = {}
        for s in ARMS:
            err = np.abs(np.array(row["runs"][s]["E"]) - row["E0"]) / sc
            hit = np.nonzero(err <= TAU)[0]
            r[s] = dict(T=int(hit[0]) if len(hit) else B + 1, init=float(max(err[0], 1e-16)),
                        final=float(max(err[-1], 1e-16)))
        r["B"] = B
        out.append(r)
    return out


def main():
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RESULTS, "density", "*.json"))):
        m = re.match(r"(.+)_interp_h2_e(\d+)_n(\d+)_s(\d+)\.json", os.path.basename(p))
        runs[(m.group(1), int(m.group(3)))].append(json.load(open(p)))
    out, pooled, pooled_rows = {}, {}, {}
    for (track, n), rs in sorted(runs.items()):
        per_seed = [rows_of(r) for r in rs]
        rows = [x for s in per_seed for x in s]
        res = dict(n_train=n, seeds=len(rs), tasks=len(rows))
        for opp in ("ws_nearest", "ws_kernel", "uniform"):
            D = [np.array([np.log10(x["qmaml"]["T"] + 1) - np.log10(x[opp]["T"] + 1) for x in s]) for s in per_seed]
            mean, lo, hi, p = hboot(D, rng)
            res[f"delta_vs_{opp}"] = dict(mean=mean, ci=[lo, hi], p=p)
        for s in ARMS:
            res[f"reach_{s}"] = float(np.mean([x[s]["T"] <= x["B"] for x in rows]))
            res[f"medT_{s}"] = float(np.median([x[s]["T"] for x in rows]))
            res[f"init_geo_{s}"] = float(10 ** np.mean([np.log10(x[s]["init"]) for x in rows]))
        out.setdefault(track, []).append(res)
        pooled.setdefault(n, []).extend(
            np.array([np.log10(x["qmaml"]["T"] + 1) - np.log10(x["ws_nearest"]["T"] + 1) for x in s]) for s in per_seed)
        pooled_rows.setdefault(n, []).extend(rows)
    out["_pooled"] = []
    for n in sorted(pooled):
        mean, lo, hi, p = hboot(pooled[n], rng)
        R = pooled_rows[n]
        out["_pooled"].append(dict(n_train=n, tasks=len(R), delta_vs_ws_nearest=dict(mean=mean, ci=[lo, hi], p=p),
                                   reach_qmaml=float(np.mean([x["qmaml"]["T"] <= x["B"] for x in R])),
                                   reach_ws_nearest=float(np.mean([x["ws_nearest"]["T"] <= x["B"] for x in R])),
                                   nearest_starts_closer=float(np.mean([x["ws_nearest"]["init"] < x["qmaml"]["init"] for x in R]))))
    json.dump(out, open(os.path.join(RESULTS, "density_analysis.json"), "w"), indent=1)
    for track, v in out.items():
        if track.startswith("_"):
            continue
        print(track)
        for r in v:
            d = r["delta_vs_ws_nearest"]
            print(f"  n={r['n_train']:2d} ({r['tasks']} tasks) D(Q-near)={d['mean']:+.2f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]"
                  f"  D(Q-kern)={r['delta_vs_ws_kernel']['mean']:+.2f}  D(Q-unif)={r['delta_vs_uniform']['mean']:+.2f}"
                  f"  reach Q/near/kern/unif={r['reach_qmaml']:.2f}/{r['reach_ws_nearest']:.2f}/{r['reach_ws_kernel']:.2f}/{r['reach_uniform']:.2f}"
                  f"  medT Q/near={r['medT_qmaml']:.0f}/{r['medT_ws_nearest']:.0f}"
                  f"  eps0 Q/near={r['init_geo_qmaml']:.1e}/{r['init_geo_ws_nearest']:.1e}")
    print("pooled over the four systems (seed x system groups)")
    for r in out["_pooled"]:
        d = r["delta_vs_ws_nearest"]
        print(f"  n={r['n_train']:2d} ({r['tasks']} tasks) D={d['mean']:+.2f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}] p={d['p']:.3f}"
              f"  reach Q/near={r['reach_qmaml']:.2f}/{r['reach_ws_nearest']:.2f}  nearest starts closer {r['nearest_starts_closer']:.2f}")


if __name__ == "__main__":
    main()
