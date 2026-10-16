#!/bin/sh
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
$PY train.py --objective diffusion --engram-mode hash_mask   --steps 100 --batch 8 --accum 2 --L 56 --lr 2e-4 --warmup 20 --log-every 20 --tag pilot_hash --save ckpt/pilot_hash.pt > pilot_hash.log 2>&1
$PY train.py --objective diffusion --engram-mode zero_masked --steps 100 --batch 8 --accum 2 --L 56 --lr 2e-4 --warmup 20 --log-every 20 --tag pilot_zero --save ckpt/pilot_zero.pt > pilot_zero.log 2>&1
