#!/bin/bash
# Runbook step 15, remaining legs. r5_bench writes its JSON before a log line that cannot format M3's undefined
# forward-only ratio (0 forwards), so an m3 run counts as done iff its JSON exists.
set -uo pipefail
cd "$(dirname "$0")"; P=../../.venv-torch/bin/python
A6C=ckpt/r6_ar6_s2000.pt; M2H=ckpt/r6_m2_heads_s1000.pt; M3C=ckpt/r6_m3_s4000.pt; T=0
R="--rows-file ../../data_dl/diffsan/heldout_fresh3.jsonl --ar-ckpt $A6C --steps 1"
REF="--ref car_copy_range=eval_r6_r6p_ar6.json"
for d in "mps:mps" "cpu --threads 4:cpu4"; do
  dev=${d%%:*}; nm=${d##*:}
  $P r6_bench.py --device $dev --tag r6b_m2_$nm $R $REF --ref m2_S1=eval_r6_r6p_m2.json --diff-name m2 \
    --diff-ckpt ckpt/r5_diff8_s4000.pt --diff-decoder r6_bench:m2_factory --diff-cfg "{\"heads\": \"$M2H\", \"tail\": $T}" || exit 1
  $P r6_bench.py --device $dev --tag r6b_m3_$nm $R $REF --ref m3_S1=eval_r6_r6p_m3.json --diff-name m3 \
    --diff-ckpt $M3C --diff-decoder r6_bench:m3_factory --diff-cfg "{\"ckpt\": \"$M3C\"}"
  test -f r5_bench_r6b_m3_$nm.json || exit 1
done
echo ALLDONE
