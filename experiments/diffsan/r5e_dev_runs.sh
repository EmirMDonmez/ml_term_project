#!/bin/zsh
# Round 5 task E: dev-set selection runs (heldout_clean, heldout_fresh only) for the Task A checkpoints x Task B decoders.
# CPU, r5_dev.py (prefix-cached, deterministic). 4 queues in parallel (one per checkpoint), 3 threads each.
# Plus the constrained-AR comparator (r2_ar8, copy_range) re-run on both dev sets, CPU 1 thread.
cd "$(dirname "$0")"
PY=../../.venv-torch/bin/python
CFG=S1,S2,S2_open-copy-mmt,S2_rr2-align-l2-smix-fa,S2_rr4-align-l2-smix-fa,S2_open-copy-mmt_rr2-align-l2-smix-fa,S2_open-copy-mmt_rr4-align-l2-smix-fa
q() { local ck=$1 nm=$2
  for sp in heldout_fresh heldout_clean; do
    $PY r5_dev.py --ckpt ckpt/$ck.pt --split $sp --configs $CFG --threads 3 --tag r5e_${nm}_$sp --log-tag E-dev > r5e_dev_${nm}_$sp.out 2>&1 || echo "FAIL $nm $sp"
  done; }
q r5_diff8_s2000 s2000 &
q r5_diff8_s4000 s4000 &
q r5_diff8_s4617 s4617 &
q r5_diff8_p2aug_s4000 p2aug &
( for sp in heldout_clean heldout_fresh; do
    $PY r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split $sp --cfg copy_range --threads 1 --tag r5e_car_$sp --log-tag r5:E-car > r5e_car_$sp.out 2>&1 || echo "FAIL car $sp"
  done ) &
wait
echo ALLDONE
