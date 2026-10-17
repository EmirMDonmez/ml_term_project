#!/bin/sh
# round 2 task D: all diffusion accuracy runs, ONE MPS process at a time (concurrent MPS jobs swap-thrashed at 21:12).
# skeleton S = fill steps after the 1 plan forward ({0,1,3,7,15} = forward budgets {1,2,4,8,16}); grammar S = forward budget.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
PY=../../.venv-torch/bin/python
B="--mode diffusion --engram-mode zero_masked --depth 8 --L 56 --batch 8 --device mps --log-tag r2:taskD"
K="--plan-cache"
$PY evaluate.py $B --ckpt ckpt/r2_diff8.pt --split gold --steps 8,16 --tag r2d_diff8_gold_none
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8.pt --split gold --constrained skeleton --steps 0,1,3,7,15 --tag r2d_r2_diff8_gold_skel
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8.pt --split gold --constrained grammar --steps 1,2,4,8,16 --tag r2d_r2_diff8_gold_gram
$PY evaluate.py $B --ckpt ckpt/r2_diff8.pt --split gold_droidcall --steps 1,2,4,8,16 --tag r2d_diff8_dc_none
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8.pt --split gold_droidcall --max-calls 4 --constrained skeleton --steps 15 --tag r2d_r2_diff8_dc_skel
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8.pt --split gold_droidcall --max-calls 4 --constrained grammar --steps 1,2,4,8,16 --tag r2d_r2_diff8_dc_gram
$PY evaluate.py $B --ckpt ckpt/r2_diff8_s1000.pt --split gold --steps 1,2,4,8,16 --tag r2d_diff8s1000_gold_none
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8_s1000.pt --split gold --constrained skeleton --steps 0,1,3,7,15 --tag r2d_r2_diff8_s1000_gold_skel
$PY evaluate.py $B $K --ckpt ckpt/r2_diff8_s1000.pt --split gold --constrained grammar --steps 1,2,4,8,16 --tag r2d_r2_diff8_s1000_gold_gram
$PY evaluate.py $B --ckpt ckpt/r2_diff8_s1000.pt --split gold_droidcall --steps 1,2,4,8,16 --tag r2d_diff8s1000_dc_none
$PY evaluate.py $B --ckpt ckpt/diff8_zero_masked.pt --split gold_droidcall --steps 1,2,4,8,16 --tag r2d_diff8r1_dc_none
$PY evaluate.py $B $K --ckpt ckpt/diff8_zero_masked.pt --split gold --constrained skeleton --steps 0,1,3,7,15 --tag r2d_diff8r1_gold_skel
$PY evaluate.py $B $K --ckpt ckpt/diff8_zero_masked.pt --split gold --constrained grammar --steps 1,2,4,8,16 --tag r2d_diff8r1_gold_gram
echo R2D_QUEUE_DONE
