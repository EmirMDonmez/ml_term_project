#!/bin/bash
# Round 4 task E secondary grid, part 2 (replaces the rest of `r4e_secondary.sh diff` after its first command):
# "fresh" = remaining heldout_fresh diffusion runs on MPS (sequential); "splits" = other splits on CPU 4 threads.
cd "$(dirname "$0")"
PY=../../.venv-torch/bin/python
F=../../data_dl/diffsan/heldout_fresh.jsonl
C4=ckpt/r4_diff8_pad_s2739.pt
C3=ckpt/r3_diff8_s12000.pt
if [ "$1" = fresh ]; then
while pgrep -f "tag r4e_fresh_head_mps" > /dev/null; do sleep 5; done
E="$PY r4_eval.py --device mps --log-tag E-sec"
FR="--rows-file $F --split heldout_fresh"
set -x
$E --ckpt $C4 $FR --steps 1,2,4 --len-mode exact --tag r4e_fresh_exact
$E --ckpt $C4 $FR --steps 1,2 --num-mode appear --tag r4e_fresh_appear
$E --ckpt $C4 $FR --steps 1,2 --num-mode appear --len-mode exact --tag r4e_fresh_appear_exact
$E --ckpt $C4 $FR --steps 1,2 --no-copy --num-mode free --tag r4e_fresh_pad_noval
$E --ckpt $C4 $FR --steps 1,2 --no-copy --num-mode free --len-mode exact --tag r4e_fresh_pad_noval_exact
$E --ckpt $C4 $FR --steps 1,2 --r3 --tag r4e_fresh_r3dec_r4ckpt
$E --ckpt $C3 $FR --steps 1,2 --r3 --tag r4e_fresh_r3ckpt_r3dec
$E --ckpt $C3 $FR --steps 1,2 --layout contig --tag r4e_fresh_r3ckpt_contig_copyrange
$E --ckpt $C3 $FR --steps 1,2 --layout contig --num-mode appear --tag r4e_fresh_r3ckpt_contig_copyappear
fi
if [ "$1" = splits ]; then
E="$PY r4_eval.py --device cpu --threads 4 --log-tag E-sec"
set -x
for sp in heldout_clean gold gold_droidcall; do
  $E --ckpt $C4 --split $sp --steps 1,2 --tag r4e_${sp}_head
  $E --ckpt $C4 --split $sp --steps 1,2 --len-mode exact --tag r4e_${sp}_exact
done
fi
