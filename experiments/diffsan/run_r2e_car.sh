#!/bin/sh
# round 2 task E: constrained AR (forced-token skipping) vs free cached AR, CPU 1 thread, sequential.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold --mode grammar --diff-every 8 --tag r2e_car_r2_ar8_gold
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold --mode free --diff-every 8 --tag r2e_far_r2_ar8_gold
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold_droidcall --mode grammar --max-calls 4 --tag r2e_car_r2_ar8_dc
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8_s1000.pt --split gold --mode grammar --tag r2e_car_r2_ar8s1000_gold
echo R2E_CAR_DONE
