#!/bin/bash
# Round 5 task A: post-training checkpoint comparison on the DEVELOPMENT sets (MPS, sequential, after training).
# Decoder = r4 contig layout, copy + range, head q=0.9 (task-B-independent reference decoder), S=1,2.
cd "$(dirname "$0")"
PY=../../.venv-torch/bin/python
for C in r3_diff8_s12000 r5_diff8_s2000 FINAL; do
  [ "$C" = FINAL ] && C=$(basename $(python3 -c "import json;print(json.load(open('ckpt/r5_train.DONE'))['final_ckpt'])") .pt)
  for SPL in heldout_fresh heldout_clean; do
    $PY r5_ckeval.py --ckpt ckpt/$C.pt --rows-file ../../data_dl/diffsan/$SPL.jsonl --split $SPL --layout contig --num-mode range \
        --steps 1,2 --device mps --tag r5A_${C}_${SPL}_contig_q90 --log-tag A-ckeval
  done
done
echo CKEVAL_DONE
