#!/bin/bash
# Ansatz floor check (scripts/ansatz_floor.py) for the configurations where no initializer reaches 1e-3.
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/ansatz_floor
printf '%s\n' G_d8 B_z2 H_nuclear F_susyqm C_scalar | xargs -P 3 -I{} bash -c \
  'python scripts/ansatz_floor.py {} --restarts 6 --iters 2000 > results/ansatz_floor/log_{}.txt 2>&1 || echo "FAILED {}"'
echo DONE
