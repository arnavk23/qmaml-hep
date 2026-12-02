"""
Analyses added for the QC+AI 2027 camera-ready, answering three reviewer questions with the existing
results/unified runs (no new simulations):

  1. Distance: how does Q-MAML's gap to the nearest-task warm start depend on how far the held-out task is
     from its nearest training task (z-scored descriptor distance, as used by ws_nearest)?
  2. Initialisation vs expressibility: when Q-MAML misses the 1e-3 threshold, does any other initializer
     reach it on the same task with the same ansatz and budget? If so, the miss is an initialisation
     failure, not an expressibility limit of the circuit.
  3. Size: Q-MAML minus nearest, by qubit count, for the tracks run at several sizes.

Writes results/review_analysis.json and prints a summary.
"""

import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

from qmaml_hep.analysis import TAU, hboot, load
from qmaml_hep.paths import RESULTS
from qmaml_hep.tracks import TRACKS

rng = np.random.default_rng(0)


_TRACKS = {}


def _track(name):
    if name not in _TRACKS:
        _TRACKS[name] = TRACKS[name]()
    return _TRACKS[name]


def _desc(tr, t):
    return np.asarray(tr["desc"](t), float).ravel()


def per_task(run):
    """Rows of per-task quantities for one seed of one group. Distances use the descriptor and the z-scoring
    of WarmStarts (benchmark.py), within the task's group, so the nearest task is the one ws_nearest used."""
    B = run["cfg"]["adapt_iters"]
    tr = _track(run["track"])
    rows = []
    for row in run["test"]:
        g = tr["group"](row["task"])
        tasks = [t for t in run["train_tasks"] if tr["group"](t) == g]
        rows.append(_row(tr, run, row, tasks, B))
    return rows


def _row(tr, run, row, tasks, B):
    X = np.stack([_desc(tr, t) for t in tasks])
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Xz = (X - mu) / sd
    # typical spacing of the training set: median nearest-neighbour distance among training tasks
    Dtr = np.linalg.norm(Xz[:, None] - Xz[None], axis=-1)
    np.fill_diagonal(Dtr, np.inf)
    spacing = float(np.median(Dtr.min(1)))
    if True:
        x = (_desc(tr, row["task"]) - mu) / sd
        dist = float(np.linalg.norm(Xz - x, axis=1).min())
        sc = max(row["scale"], 1e-12)
        T, fin, ini = {}, {}, {}
        for s, r in row["runs"].items():
            err = np.abs(np.array(r["E"]) - row["E0"]) / sc
            hit = np.nonzero(err <= TAU)[0]
            T[s] = int(hit[0]) if len(hit) else B + 1
            fin[s] = float(max(err[-1], 1e-16))
            ini[s] = float(max(err[0], 1e-16))
        return dict(dist=dist, rel_dist=dist / spacing, B=B, T=T, final=fin, init=ini)


def main():
    groups = load("*.json")
    # base groups only: full arm set, no compute-matched-only files
    groups = {k: v for k, v in groups.items() if "ws_nearest" in v[0]["test"][0]["runs"] and "qmaml" in v[0]["test"][0]["runs"]}
    out = {"distance": {}, "expressibility": {}, "size": {}}

    # ---- 1. distance ---------------------------------------------------------------------------------
    pooled = []
    for key, runs in sorted(groups.items()):
        if "_q6" in key or "_q8" in key or "_h1" in key or "_B1000" in key or key.startswith("V_"):
            continue
        rows = [r for run in runs for r in per_task(run)]
        # protocol rule: iterations to tau if either arm reaches it on some task, else the final-error ratio
        use_T = any(r["T"]["qmaml"] <= r["B"] or r["T"]["ws_nearest"] <= r["B"] for r in rows)
        for r in rows:
            r["key"] = key
            r["d"] = (np.log10(r["T"]["qmaml"] + 1) - np.log10(r["T"]["ws_nearest"] + 1) if use_T
                      else np.log10(r["final"]["qmaml"]) - np.log10(r["final"]["ws_nearest"]))
            r["init_gap"] = np.log10(r["init"]["qmaml"]) - np.log10(r["init"]["ws_nearest"])
        pooled += rows
        rd = np.array([r["rel_dist"] for r in rows])
        d = np.array([r["d"] for r in rows])
        ig = np.array([r["init_gap"] for r in rows])
        rho, p = spearmanr(rd, d) if np.ptp(d) > 0 else (np.nan, np.nan)
        rho0, p0 = spearmanr(rd, [np.log10(r["init"]["ws_nearest"]) for r in rows])
        out["distance"][key] = dict(
            n=len(rows), metric="T" if use_T else "final",
            median_rel_dist=float(np.median(rd)),
            spearman_reldist_d=[float(rho), float(p)],
            spearman_reldist_nearest_init_err=[float(rho0), float(p0)],
            median_init_gap=float(np.median(ig)),
        )
    def terciles(rows, field):
        rd = np.array([r["rel_dist"] for r in rows])
        v = np.array([r[field] for r in rows])
        edges = np.quantile(rd, [0, 1 / 3, 2 / 3, 1])
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (rd >= lo) & (rd <= hi)
            mean, clo, chi, _ = hboot([v[m]], rng)
            bins.append(dict(rel_dist=[float(lo), float(hi)], n=int(m.sum()), mean=mean, ci=[clo, chi],
                             frac_positive=float((v[m] > 0).mean())))
        rho, p = spearmanr(rd, v)
        return dict(n=len(rows), spearman=[float(rho), float(p)], terciles=bins)

    # d on tracks scored by iterations (some arm reaches 1e-3); start-error gap on every track
    pooled_T = [r for r in pooled if out["distance"][r["key"]]["metric"] == "T"]
    out["distance"]["_pooled_d_T_tracks"] = terciles(pooled_T, "d")
    out["distance"]["_pooled_init_gap"] = terciles(pooled, "init_gap")

    # ---- 2. expressibility --------------------------------------------------------------------------
    tot = dict(miss=0, other_reaches=0, none_reaches=0)
    for key, runs in sorted(groups.items()):
        rows = [r for run in runs for r in per_task(run)]
        miss = [r for r in rows if r["T"]["qmaml"] > r["B"]]
        other = [r for r in miss if any(t <= r["B"] for s, t in r["T"].items() if s != "qmaml")]
        best_floor = [min(r["final"].values()) for r in miss if r not in other]
        out["expressibility"][key] = dict(
            tasks=len(rows), qmaml_miss=len(miss), other_arm_reaches=len(other),
            no_arm_reaches=len(miss) - len(other),
            no_arm_median_best_final_err=float(np.median(best_floor)) if best_floor else None,
        )
        tot["miss"] += len(miss)
        tot["other_reaches"] += len(other)
        tot["none_reaches"] += len(miss) - len(other)
    out["expressibility"]["_total"] = tot

    # ---- 3. size ------------------------------------------------------------------------------------
    for key, runs in sorted(groups.items()):
        m = re.match(r"([A-Z])_([a-z0-9]+?)(?:_q(\d+))?(?:_d\d+)?_interp_h2$", key)
        if not m or m.group(1) == "V":
            continue
        fam = f"{m.group(1)}_{m.group(2)}"
        q = runs[0]["qubits"]
        D = []
        for run in runs:
            rr = per_task(run)
            D.append(np.array([np.log10(r["T"]["qmaml"] + 1) - np.log10(r["T"]["ws_nearest"] + 1) for r in rr]))
        mean, lo, hi, _ = hboot(D, rng)
        rows = [r for run in runs for r in per_task(run)]
        out["size"].setdefault(fam, []).append(dict(
            key=key, qubits=q, params=sum(runs[0]["n_params"].values()), n_train=len(runs[0]["train_tasks"]),
            mean_d_vs_nearest=mean, ci=[lo, hi],
            median_rel_dist=float(np.median([r["rel_dist"] for r in rows])),
            nearest_init_err_geo=float(10 ** np.mean([np.log10(r["init"]["ws_nearest"]) for r in rows])),
            qmaml_init_err_geo=float(10 ** np.mean([np.log10(r["init"]["qmaml"]) for r in rows])),
        ))
    out["size"] = {k: sorted(v, key=lambda e: (e["qubits"], e["params"])) for k, v in out["size"].items() if len(v) > 1}

    path = os.path.join(RESULTS, "review_analysis.json")
    json.dump(out, open(path, "w"), indent=1)

    print("== 1. distance (d = log10(T_Q+1) - log10(T_nearest+1); rel_dist = NN distance / training spacing)")
    for k, v in out["distance"].items():
        if not k.startswith("_"):
            print(f"  {k:28s} {v['metric']:5s} n={v['n']:3d} med rel_dist={v['median_rel_dist']:.2f} "
                  f"rho(d)={v['spearman_reldist_d'][0]:+.2f} rho(eps0_nearest)={v['spearman_reldist_nearest_init_err'][0]:+.2f}")
    for name, lab in (("_pooled_d_T_tracks", "d (iteration tracks)"),
                      ("_pooled_init_gap", "start gap log10 eps0_Q - log10 eps0_nearest (all tracks)")):
        P = out["distance"][name]
        print(f"  pooled {lab}: n={P['n']} rho={P['spearman'][0]:+.3f} p={P['spearman'][1]:.2g}")
        for b in P["terciles"]:
            print(f"    rel_dist {b['rel_dist'][0]:.2f}-{b['rel_dist'][1]:.2f}: n={b['n']} mean={b['mean']:+.3f} "
                  f"[{b['ci'][0]:+.3f},{b['ci'][1]:+.3f}] >0 in {100*b['frac_positive']:.0f}%")
    print("== 2. expressibility")
    for k, v in out["expressibility"].items():
        print(f"  {k:28s} {v}")
    print("== 3. size")
    for k, v in out["size"].items():
        for e in v:
            print(f"  {e['key']:30s} q={e['qubits']} P={e['params']:3d} d={e['mean_d_vs_nearest']:+.3f} "
                  f"[{e['ci'][0]:+.3f},{e['ci'][1]:+.3f}] rel_dist={e['median_rel_dist']:.2f} "
                  f"eps0 nearest={e['nearest_init_err_geo']:.2e} qmaml={e['qmaml_init_err_geo']:.2e}")
    print("wrote", path)


if __name__ == "__main__":
    main()
