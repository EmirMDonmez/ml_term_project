#!/bin/sh
# round 2 task E: per-forward CPU timing (1 thread) of free vs grammar-constrained cached AR, 64 gold rows; after run_r2e_car.sh
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
until grep -q R2E_CAR_DONE run_r2e_car.out; do sleep 10; done
PY=../../.venv-torch/bin/python
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold --mode free --limit 64 --diff-every 4 --tag r2e_far_timing_gold64
$PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold --mode grammar --limit 64 --diff-every 4 --tag r2e_car_timing_gold64
echo R2E_TIMING_DONE
