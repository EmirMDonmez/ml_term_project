#!/bin/sh
# round 2 task D: constrained diffusion accuracy (constrained.py via evaluate.py), MPS.
# arg1 = ckpt name, arg2 = split (gold|gold_droidcall), arg3 = short split tag, arg4 = extra args
# skeleton S = fill steps after the 1 plan forward -> S in {0,1,3,7,15} = forward budgets {1,2,4,8,16};
# grammar S = total forward budget {1,2,4,8,16}.
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
PY=../../.venv-torch/bin/python
N=$1; SP=$2; ST=$3; EX=$4
C="--mode diffusion --engram-mode zero_masked --depth 8 --L 56 --batch 16 --device mps --plan-cache --log-tag r2:taskD --ckpt ckpt/$N.pt --split $SP $EX"
$PY evaluate.py $C --constrained skeleton --slot-len plan --steps 0,1,3,7,15 --tag r2d_${N}_${ST}_skel
$PY evaluate.py $C --constrained grammar --steps 1,2,4,8,16 --tag r2d_${N}_${ST}_gram
echo R2D_CON_DONE $N $SP
