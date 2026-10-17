#!/bin/sh
# Round 3 secondary grid (after the primary was recorded in r3_primary.json).  MPS, strictly sequential.
D="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan"
cd "$D" || exit 1
PY=../../.venv-torch/bin/python
CK=ckpt/r3_diff8_s12000.pt; FS=12000
E="$PY r3_eval.py --ckpt $CK --log-tag eval"
run() { echo "+ $*"; "$@" || echo "FAILED: $*"; }
# main grid: S 1..4, both decoders, head q.9; oracle (upper bound); fixed 56
for SPLIT in heldout_clean gold gold_droidcall; do
  for DEC in skel gram; do
    run $E --split $SPLIT --decoder $DEC --steps 1,2,3,4 --len-mode head --len-q 0.9 --tag s${FS}_${SPLIT}_${DEC}_head90
  done
  run $E --split $SPLIT --decoder skel --steps 1,2,4 --len-mode oracle --tag s${FS}_${SPLIT}_skel_oracle
  run $E --split $SPLIT --decoder skel --steps 1,2,4 --len-mode fixed --L-fixed 56 --tag s${FS}_${SPLIT}_skel_L56
done
# length quantiles (task asks 0.5,0.7,0.9,0.95; plan listed 0.8,0.99 too)
for Q in 0.5 0.7 0.8 0.95 0.99; do
  for SPLIT in heldout_clean gold gold_droidcall; do
    run $E --split $SPLIT --decoder skel --steps 1,2 --len-mode head --len-q $Q --tag s${FS}_${SPLIT}_skel_head${Q}
  done
done
# learning curve, primary setting
for S_ in 2000 4000 6000 8000 10000 12000; do
  for SPLIT in heldout_clean gold; do
    run $PY r3_eval.py --ckpt ckpt/r3_diff8_s${S_}.pt --log-tag eval --split $SPLIT --decoder skel --steps 1,2 --len-mode head --len-q 0.9 --tag curve_s${S_}_${SPLIT}
  done
done
# decoder-vs-training ablation: round-2 r2_diff8 (no length head) with the r3 decoder
for SPLIT in heldout_clean gold; do
  run $PY r3_eval.py --ckpt ckpt/r2_diff8.pt --log-tag eval --split $SPLIT --decoder skel --steps 1,2,4 --len-mode oracle --tag r2diff8_${SPLIT}_skel_oracle
  run $PY r3_eval.py --ckpt ckpt/r2_diff8.pt --log-tag eval --split $SPLIT --decoder skel --steps 1,2,4 --len-mode fixed --L-fixed 56 --tag r2diff8_${SPLIT}_skel_L56
done
echo SECONDARY_DONE
