#!/bin/sh
# round 2 task D: AR control accuracy, greedy with KV cache (r2d_eval_ar.py), CPU batch 1. arg1 = ckpt name
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
N=$1
$PY r2d_eval_ar.py --ckpt ckpt/$N.pt --split gold --device cpu --threads 3 --tag r2d_${N}_gold
$PY r2d_eval_ar.py --ckpt ckpt/$N.pt --split gold_droidcall --device cpu --threads 3 --tag r2d_${N}_dc
if [ "$N" = "r2_ar8" ]; then
  $PY r2d_eval_ar.py --ckpt ckpt/$N.pt --split gold_droidcall --device cpu --threads 3 --max-new 192 --tag r2d_${N}_dc_new192
fi
echo R2D_AR_DONE $N
