#!/bin/sh
# round 2 task A: 32-row sanity runs (every 6th gold_env_suite row) with the round-1 diffusion ckpt, CPU.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
C="--mode diffusion --ckpt ckpt/diff8_zero_masked.pt --engram-mode zero_masked --depth 8 --L 56 --batch 8 --device cpu --threads 4 --every 6 --limit 32 --log-tag r2:taskA"
$PY evaluate.py $C --constrained none --steps 1,2,4,8 --tag r2a_none32
$PY evaluate.py $C --constrained skeleton --slot-len plan --steps 0,1,2,4,8 --plan-cache --tag r2a_skel_plan32
$PY evaluate.py $C --constrained skeleton --slot-len max --steps 0,1,2,4,8 --plan-cache --tag r2a_skel_max32
$PY evaluate.py $C --constrained grammar --steps 1,2,4,8 --plan-cache --tag r2a_gram32
$PY evaluate.py $C --constrained skeleton --slot-len plan --plan-rule joint --steps 0,2,8 --plan-cache --tag r2a_skel_joint32
$PY evaluate.py $C --constrained skeleton --slot-len plan --plan-rule local --steps 0,2,8 --plan-cache --tag r2a_skel_local32
echo R2A_DONE
