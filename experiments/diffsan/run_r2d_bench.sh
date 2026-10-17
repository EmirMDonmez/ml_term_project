#!/bin/sh
# round 2 task D: speed, CPU batch 1, sequential. L = env-suite call-only target length median (18) / p95 (37) / trained block (56).
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject" || exit 1
PY=.venv-torch/bin/python
D=experiments/diffsan
C8="--depth 8 --ckpt-ar $D/ckpt/r2_ar8.pt --ckpt-diff $D/ckpt/r2_diff8.pt"
X="--device cpu --L 18,37,56 --steps 1,2,4,8,16 --reps 10 --warmup 2 --quantiles 0.5 --no-e2e"
$PY $D/bench_speed.py $X --threads 1 $C8 --check --tag r2d_cpu_t1_8L
$PY $D/bench_speed.py $X --threads 2 $C8 --check --uncached --tag r2d_cpu_t2_8L
$PY $D/bench_speed.py $X --threads 1 --depth 20 --tag r2d_cpu_t1_20L
$PY $D/bench_speed.py $X --threads 2 --depth 20 --tag r2d_cpu_t2_20L
echo R2D_BENCH_DONE
