"""
Ansatz floor check for the QC+AI 2027 camera-ready (reviewer question: is a failure to converge an
initialisation problem or an expressibility problem?).

For a track, take the held-out tasks of one seed (interpolation split, as in the benchmark) and optimise
each from K broad random starts, theta ~ U[-pi, pi], with the benchmark's Adam learning rate for ITERS steps
(10-20x the benchmark budget). The best final relative error over the restarts is an upper bound on the
circuit's floor for that task. If it stays above 1e-3, no start reaches the threshold with this circuit and
optimiser in reasonable time, and the benchmark's "no initializer converges" is a property of the ansatz.

Usage: python scripts/ansatz_floor.py TRACK [--seed 0] [--restarts 8] [--iters 3000]
Writes results/ansatz_floor/<TRACK>_s<seed>.json.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from qmaml_hep.benchmark import adapt, split_tasks
from qmaml_hep.paths import RESULTS
from qmaml_hep.tracks import TRACKS, make_fast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track", choices=list(TRACKS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args()

    tr = TRACKS[a.track]()
    make_fast(tr)
    cfg = tr["cfg"]
    _, test = split_tasks(tr, "interp", a.seed)
    out = dict(track=a.track, seed=a.seed, restarts=a.restarts, iters=a.iters, lr=cfg["adapt_lr"],
               budget=cfg["adapt_iters"], tasks=[])
    for t in test:
        H = tr["ham"](t)
        E0 = tr["e0"](t, H)
        scale = float(tr["err_scale"](t, E0)) if "err_scale" in tr else abs(E0)
        g = tr["group"](t)
        shape = tr["shape"](g)
        kw = {}
        errs, reach = [], []
        t0 = time.time()
        for r in range(a.restarts):
            gen = torch.Generator().manual_seed(1_000_003 * (a.seed + 1) + r)
            th0 = (torch.rand(shape, generator=gen, dtype=torch.float64) * 2 - 1) * np.pi
            _, en, _ = adapt(tr["pqc"](g), th0, H, a.iters, cfg["adapt_lr"], kw)
            err = np.abs(np.array(en) - E0) / max(scale, 1e-12)
            errs.append(float(err.min()))
            hit = np.nonzero(err <= 1e-3)[0]
            reach.append(int(hit[0]) if len(hit) else None)
        row = dict(task=[str(v) if isinstance(v, str) else float(v) for v in t], E0=E0,
                   best_err=min(errs), errs=errs, iters_to_tau=reach, sec=time.time() - t0)
        out["tasks"].append(row)
        print(f"[{a.track}] task {len(out['tasks'])}/{len(test)} best err {row['best_err']:.2e} "
              f"reached {sum(x is not None for x in reach)}/{a.restarts} ({row['sec']:.0f}s)", flush=True)
    d = os.path.join(RESULTS, "ansatz_floor")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, f"{a.track}_s{a.seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
