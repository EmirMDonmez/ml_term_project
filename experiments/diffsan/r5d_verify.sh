#!/bin/zsh
# Round 5 task D: CPU verification + CPU timing of the r5_bench harness on 64 heldout_fresh rows (round-4 arms).
cd "$(dirname "$0")/../.."
PY=.venv-torch/bin/python
REFS=(--ref car_copy_range=eval_r4e_car_fresh_copy_range_SNone.json --ref diff_S1=eval_r4_r4e_primary_fresh_S1.json --ref diff_S2=eval_r4_r4e_primary_fresh_S2.json)
for T in 1 4; do
  $PY experiments/diffsan/r5_bench.py --device cpu --threads $T --tag r5d_verify_fresh64_cpu$T \
      --rows-file data_dl/diffsan/heldout_fresh.jsonl --steps 1,2 $REFS || exit 1
done
