#!/bin/sh
# round 2 task D: plan-rule ablation for the skeleton decoder on r2_diff8 (runs after run_r2d_queue.sh, MPS, one process)
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
until grep -q R2D_QUEUE_DONE run_r2d_queue.out; do sleep 30; done
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2
PY=../../.venv-torch/bin/python
B="--mode diffusion --engram-mode zero_masked --depth 8 --L 56 --batch 8 --device mps --log-tag r2:taskD --plan-cache --ckpt ckpt/r2_diff8.pt --split gold --constrained skeleton"
$PY evaluate.py $B --plan-rule local --steps 0,1,3,7,15 --tag r2d_r2_diff8_gold_skellocal
$PY evaluate.py $B --plan-rule joint --steps 0,1,3,7,15 --tag r2d_r2_diff8_gold_skeljoint
echo R2D_QUEUE2_DONE
