#!/bin/zsh
# Round 3 task A: r2_ar8 baselines on heldout_clean (CPU, 1 thread, one job at a time)
cd "$(dirname "$0")"
python3 r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode grammar --threads 1 --tag r3a_car_r2_ar8_heldout --log-tag r3:taskA
python3 r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode free --threads 1 --tag r3a_far_r2_ar8_heldout --log-tag r3:taskA
