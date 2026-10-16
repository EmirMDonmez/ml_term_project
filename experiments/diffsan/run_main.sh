#!/bin/sh
# usage: run_main.sh <engram_mode> <steps>
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
MODE=$1; STEPS=$2
$PY train.py --objective diffusion --engram-mode $MODE --steps $STEPS --batch 8 --accum 2 --L 56 --lr 2e-4 --warmup 50 --log-every 50 --tag diff8_$MODE --save ckpt/diff8_$MODE.pt > train_diff8.log 2>&1
$PY train.py --objective ar --engram-mode $MODE --steps $STEPS --batch 8 --accum 2 --L 56 --lr 2e-4 --warmup 50 --log-every 50 --tag ar8 --save ckpt/ar8.pt > train_ar8.log 2>&1
$PY evaluate.py --mode diffusion --ckpt ckpt/diff8_$MODE.pt --engram-mode $MODE --depth 8 --L 56 --steps 1,2,4,8,16,32 --batch 16 --tag diff8 > eval_diff8.log 2>&1
$PY evaluate.py --mode ar --ckpt ckpt/ar8.pt --engram-mode $MODE --depth 8 --max-new 56 --batch 16 --tag ar8 > eval_ar8.log 2>&1
$PY evaluate.py --mode diffusion --ckpt ckpt/diff8_$MODE.pt --engram-mode $MODE --depth 8 --L 56 --steps 2,4,8 --remask low_conf --batch 16 --tag diff8_remask > eval_diff8_remask.log 2>&1
$PY speed.py --device mps --depth 8 --ckpt ckpt/diff8_$MODE.pt --L 20,56 --reps 3 --tag speed_mps_8L > speed_mps.log 2>&1
echo DONE >> train_ar8.log
