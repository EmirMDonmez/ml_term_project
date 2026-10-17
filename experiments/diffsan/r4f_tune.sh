#!/bin/bash
# task F: tune PAD-fill bias beta on heldout_clean (S=2, primary flags), MPS, one job at a time
cd "$(dirname "$0")"
for b in 0 0.5 1 1.5 2 3; do
  R4F_BETA=$b ../../.venv-torch/bin/python r4f_padbias.py --ckpt ckpt/r4_diff8_pad_s2739.pt --split heldout_clean \
    --steps 2 --device mps --tag r4f_tune_hc_b$b --log-tag F-tune
done
