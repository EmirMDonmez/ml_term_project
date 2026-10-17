#!/bin/bash
# Round 4 task E POST-HOC (not pre-registered) diagnostics on heldout_fresh, MPS, after r4e_secondary2.sh fresh.
cd "$(dirname "$0")"
while pgrep -f "r4e_secondary2.sh fresh" > /dev/null; do sleep 5; done
PY=../../.venv-torch/bin/python
E="$PY r4_eval.py --device mps --log-tag E-posthoc --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file ../../data_dl/diffsan/heldout_fresh.jsonl --split heldout_fresh"
set -x
$E --steps 1,2 --score norm --tag r4e_fresh_posthoc_norm
$E --steps 1,2 --len-mode oracle --tag r4e_fresh_posthoc_oracle
$E --steps 2 --fill iter --tag r4e_fresh_posthoc_iter
