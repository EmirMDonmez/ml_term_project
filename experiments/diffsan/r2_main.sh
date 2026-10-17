#!/bin/sh
# Round-2 Task C main runs: diffusion then AR control, identical data order / steps / lr schedule.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
STEPS=${STEPS:-3000}
COMMON="--batch 8 --steps $STEPS --lr 3e-4 --warmup 100 --L 56 --depth 8 --engram-mode zero_masked --log-every 50 --save-every 1000 --seed 0"
$PY r2_train.py --objective diffusion $COMMON --mask-init norm --pad-weight 0.25 --anneal-steps ${ANNEAL:-300} \
    --tag diff8 --save ckpt/r2_diff8.pt > r2_train_diff8.log 2>&1
$PY r2_train.py --objective ar $COMMON --mask-init keep --tag ar8 --save ckpt/r2_ar8.pt > r2_train_ar8.log 2>&1
echo MAIN_DONE >> r2_train_ar8.log
