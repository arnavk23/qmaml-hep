# QC+AI 2027 camera-ready (paper 10) — reviewer points and changes

Accepted 2026-12-02. Camera-ready due **2026-12-14 AoE** via EasyChair; LNCS, 16 pp max (submitted: 13 pp).
Instructions: https://qcai.uma.es/2027/submission/

Scores: R1 0 (borderline), R2 +2 (accept), R3 −1 (weak reject).

| # | Point | Response | Evidence | Status |
|---|---|---|---|---|
| R1.1 / R3.1 | Limited novelty; benchmark only | State the contribution as the protocol + the quantitative findings below; no new-method claim. Add the two new analyses as insights. | — | text |
| R1.2 | Initialization vs expressibility not separated | (a) Attribute every Q-MAML miss: another start reaches 1e-3 with the same circuit and budget (initialization) or none does. (b) Ansatz floor: 6 broad random restarts × 2000 steps on configurations where nothing converges. | `scripts/review_analysis.py` (§2), `scripts/ansatz_floor.py`, `results/ansatz_floor/` | done |
| R1.3 | Hard to read for Q-MAML newcomers | Add a plain "Q-MAML in brief" paragraph in Sec. 2 (what is trained, on what loss, what is fed in, what comes out, how it is used). | — | text |
| R1 Q / R3.2 | Does nearest transfer stay competitive at scale / is 2–8 qubits favouring lookup? | Training-density sweep: n_train ∈ {4, 8, 16, 32} on Schwinger, SU(2), neutrinos, Yukawa; Q-MAML held at 640 Learner updates. Sparse training sets are what an expensive (large) system forces. Plus existing Fig. 4 (size). | `results/density/run.sh`, `scripts/density_analysis.py` | done |
| R3.3 | "Nearly interchangeable optima" is qualitative | Q-MAML − nearest as a function of the held-out task's distance to its nearest training task (in units of the training set's own spacing). | `scripts/review_analysis.py` (§1) | done |
| R3.4 | Settings (descriptor dim, ansatz, #tasks) only in supplement | Move `figures/tables/tab_design_compact.tex` into Sec. 2. | existing table | text |

## Numbers so far (`results/review_analysis.json`, base configurations, interp + extrap)

**Distance (R3.3).** Distance = z-scored descriptor distance to the nearest training task / median
nearest-neighbour spacing of the training set. Pooled terciles, 95% bootstrap interval:

- Δ (Q-MAML − nearest, log10 iterations; tracks where some arm reaches 1e-3), n = 432:
  0.18–0.83: +0.44 [+0.31, +0.59]; 0.83–2.11: +0.28 [+0.18, +0.38]; 2.11–5.52: +0.27 [+0.17, +0.37].
  Spearman ρ = −0.04 (p = 0.45).
- Start-error gap log10 ε0(Q-MAML) − log10 ε0(nearest), all tracks, n = 576:
  +1.14 [+0.85, +1.46] / +0.57 [+0.40, +0.77] / +0.80 [+0.53, +1.09]; nearest starts closer on 79/71/71%.
- Per system, nearest's own start error rises with distance (ρ up to +0.92, SU(2) extrapolation; +0.74 Yukawa).

Reading: nearest's start degrades with distance, but Q-MAML's does too; the gap narrows from ~0.44 to ~0.27
decades and stays positive up to 5.5 training spacings (extrapolation included).

**Attribution (R1.2a).** See `expressibility` in the JSON; recompute the totals for base configurations only
before quoting (the printed `_total` includes size/Heisenberg variants).

**Ansatz floor (R1.2b)** (`results/ansatz_floor/`, seed 0 interp, 6 restarts U[-π,π] × 2000 Adam steps):
penalty Z2 and scalar field 0/72 runs reach 1e-3 (best per task 1.8e-2 … 0.80); nuclei: all 6 restarts end at the
same error per task (2.3e-3 … 8.1e-2 on 8/9; 4.8e-5 on the 9th, which every benchmark start also reaches) = the
circuit's minimum; D8: 1/36 reaches 1e-3 after 1785 steps, the rest ≥1.8e-2. Control: SUSY QM reaches 1e-3 on 8/9 tasks.

**Density (R1 Q / R3.2)** (`results/density_analysis.json`; 4 systems × 3 seeds × 6 tasks = 72 per size).
Pooled Δ(Q-MAML − nearest): n=4 +0.33 [+0.02,+0.69]; n=8 +0.30 [−0.02,+0.65]; n=16 +0.50 [+0.16,+0.86];
n=32 +0.18 [−0.27,+0.60]. Nearest starts closer on 57/74/79/79% of tasks. Warm starts at n=16 reproduce
results/unified bit for bit; Q-MAML does not (pretraining is not bit-reproducible across thread counts, as the
paper's Reproducibility paragraph says).

## Paper
LaTeX reconstructed from the submitted PDF in ~/qmaml-paper (local git, no remote): cab9dae = submitted,
5cc40c3 + f6b0dbe = camera-ready edits (15 pp). All review points are addressed in the text.

## Still open
- Supplement (cited as Supp. S1–S6) has no source on disk; recover the PDF from the 2026-11-19 submission mail or
  regenerate it before upload.
- Junyong to read the camera-ready; EasyChair upload + copyright form by 2026-12-14 AoE.
