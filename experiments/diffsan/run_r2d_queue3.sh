#!/bin/sh
# round 2 task D: grammar decoder without the EOS/PAD deferral (refusal ablation), after queue2. MPS, one process.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
until grep -q R2D_QUEUE2_DONE run_r2d_queue2.out; do sleep 30; done
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
PY=../../.venv-torch/bin/python
$PY evaluate.py --mode diffusion --engram-mode zero_masked --depth 8 --L 56 --batch 8 --device mps --log-tag r2:taskD --plan-cache --ckpt ckpt/r2_diff8.pt --split gold --constrained grammar --no-defer-tail --steps 1,2,4,8,16 --tag r2d_r2_diff8_gold_gramnodefer
echo R2D_QUEUE3_DONE
