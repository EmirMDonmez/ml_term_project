#!/bin/zsh
# Round 5 task F: accuracy secondaries on heldout_fresh2 (after r5_primary.json).  CPU only.
# group 'pre' = the pre-listed secondaries of r5_prereg.md (items 1-2); group 'extra' = additional arms asked for by
# task F (S=3, decoder ablations, constraint ablations, num appear, oracle length) -- NOT pre-registered.
cd "$(dirname "$0")"
PY=../../.venv-torch/bin/python
ROWS=../../data_dl/diffsan/heldout_fresh2.jsonl
AR=eval_r5p_car_fresh2_copy_range_SNone.json
case $1 in
  pre_s4000) $PY r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh2 \
               --configs S1,S2,S2_open-copy-mmt,S2_open-copy-mmt_rr4-align-l2-smix-fa --threads 4 \
               --tag r5f_sec_s4000 --ar-ref $AR --log-tag E-sec ;;
  pre_r3)    $PY r5e_primary.py --ckpt ckpt/r3_diff8_s12000.pt --split heldout_fresh2 \
               --configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r5f_sec_r3 --ar-ref $AR --log-tag E-sec ;;
  pre_pad)   $PY r5f_r4wrap.py --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file $ROWS --split heldout_fresh2 \
               --steps 1,2 --tag r5f_pad_fresh2 --log-tag E-sec ;;
  pre_arbase) $PY r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_fresh2 --cfg base --threads 1 \
               --tag r5f_car_fresh2 --log-tag r5:E-sec ;;
  x_s4000)   $PY r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh2 \
               --configs S2_rr4-align-l2-smix-fa,S3,S3_rr4-align-l2-smix-fa,S3_open-copy-mmt_rr4-align-l2-smix-fa,S2_rr2-align-l2-smix-fa,S2_rr4,S2_rr4-align-l2-smix,S2_rr8-align-l2-smix-fa \
               --threads 4 --tag r5f_x_s4000 --ar-ref $AR --log-tag E-extra ;;
  x_appear)  $PY r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh2 --num-mode appear \
               --configs S1,S2,S2_rr4-align-l2-smix-fa --threads 4 --tag r5f_x_appear --ar-ref $AR --log-tag E-extra ;;
  x_contig)  $PY r5f_r4wrap.py --ckpt ckpt/r5_diff8_s4000.pt --rows-file $ROWS --split heldout_fresh2 --layout contig \
               --steps 1,2 --tag r5f_contig_cr_fresh2 --log-tag E-extra &&
             $PY r5f_r4wrap.py --ckpt ckpt/r5_diff8_s4000.pt --rows-file $ROWS --split heldout_fresh2 --layout contig \
               --no-copy --num-mode free --steps 1,2 --tag r5f_contig_noval_fresh2 --log-tag E-extra ;;
  x_oracle)  $PY r5f_r4wrap.py --ckpt ckpt/r5_diff8_s4000.pt --rows-file $ROWS --split heldout_fresh2 --layout contig \
               --len-mode oracle --steps 1,2 --tag r5f_contig_oracle_fresh2 --log-tag E-extra &&
             $PY r5f_r4wrap.py --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file $ROWS --split heldout_fresh2 \
               --len-mode oracle --steps 1,2 --tag r5f_pad_oracle_fresh2 --log-tag E-extra ;;
  x_ar)      $PY r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_fresh2 --cfg copy_appear,copy_range+vr \
               --threads 1 --tag r5f_xcar_fresh2 --log-tag r5:E-extra ;;
esac
