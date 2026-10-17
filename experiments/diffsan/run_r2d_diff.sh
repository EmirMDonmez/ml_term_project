#!/bin/sh
# round 2 task D: unconstrained diffusion accuracy sweep (MPS, batched, uncached = same tokens as cached up to fp32 noise)
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
C="--mode diffusion --engram-mode zero_masked --depth 8 --L 56 --batch 16 --device mps --steps 1,2,4,8,16 --log-tag r2:taskD"
$PY evaluate.py $C --ckpt ckpt/r2_diff8.pt --split gold --tag r2d_diff8_gold_none
$PY evaluate.py $C --ckpt ckpt/r2_diff8.pt --split gold_droidcall --tag r2d_diff8_dc_none
$PY evaluate.py $C --ckpt ckpt/r2_diff8_s1000.pt --split gold --tag r2d_diff8s1000_gold_none
$PY evaluate.py $C --ckpt ckpt/r2_diff8_s1000.pt --split gold_droidcall --tag r2d_diff8s1000_dc_none
$PY evaluate.py $C --ckpt ckpt/diff8_zero_masked.pt --split gold_droidcall --tag r2d_diff8r1_dc_none
echo R2D_DIFF_DONE
