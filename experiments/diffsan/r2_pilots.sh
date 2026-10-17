#!/bin/sh
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
$PY r2_train.py --objective diffusion --batch 8 --steps 100 --warmup 20 --log-every 25 --mask-init norm --tag pilot_norm > r2_pilot_norm.log 2>&1
$PY r2_train.py --objective diffusion --batch 8 --steps 100 --warmup 20 --log-every 25 --mask-init keep --tag pilot_keep > r2_pilot_keep.log 2>&1
echo PILOTS_DONE >> r2_pilot_keep.log
