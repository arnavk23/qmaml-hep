#!/bin/bash
# Training-density sweep for the QC+AI 2027 camera-ready (reviewer question: does nearest-task transfer stay
# ahead when the training tasks are sparse?). Q-MAML pretraining is held at 640 Learner updates.
cd "$(dirname "$0")/../.."
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
jobs=()
for n in 4 8 16 32; do
  e=$((640 / n))
  for t in A_schwinger D_su2 E_neutrino I_yukawa; do
    for s in 0 1 2; do
      jobs+=("$t $n $e $s")
    done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c \
  'python -m qmaml_hep.benchmark --track $0 --n_train $1 --epochs $2 --seeds $3 --out results/density \
     > results/density/log_$0_n$1_s$3.txt 2>&1 || echo "FAILED $0 n=$1 s=$3"'
echo DONE
