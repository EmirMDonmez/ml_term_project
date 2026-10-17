#!/bin/bash
# Round 4 task A: 64-row heldout_clean sanity grid with the MISMATCHED-layout r3 checkpoint (non-primary).
# CPU only (the GPU belongs to task D), sequential.
cd "$(dirname "$0")"
PY=../../.venv-torch/bin/python
C=ckpt/r3_diff8_s12000.pt
E="--ckpt $C --split heldout_clean --even 64 --threads 4 --log-tag A"
set -x
$PY r4_eval.py $E --r3 --steps 1,2 --tag sanity64_r3ref
$PY r4_eval.py $E --layout contig --no-copy --num-mode free --fill token --steps 1,2 --tag sanity64_r4asr3
$PY r4_eval.py $E --layout contig --num-mode range --fill token --steps 1,2 --tag sanity64_contig_copy_range
$PY r4_eval.py $E --layout contig --num-mode appear --fill token --steps 1,2 --tag sanity64_contig_copy_appear
$PY r4_eval.py $E --layout contig --no-copy --num-mode range --fill token --steps 1,2 --tag sanity64_contig_nocopy_range
$PY r4_eval.py $E --layout hybrid --num-mode range --fill slot --steps 2 --tag sanity64_hybrid_range_slot
$PY r4_eval.py $E --layout hybrid --num-mode range --fill token --steps 2 --tag sanity64_hybrid_range_token
$PY r4_eval.py $E --layout hybrid --num-mode range --fill slot --score norm --steps 2 --tag sanity64_hybrid_range_slot_norm
$PY r4_eval.py $E --layout pad --num-mode range --fill slot --len-mode oracle --steps 1,2 --tag sanity64_pad_range_oracle
$PY r4_eval.py $E --layout pad --num-mode range --fill iter --len-mode oracle --steps 2 --tag sanity64_pad_range_iter_oracle
$PY r4_eval.py $E --layout pad --num-mode range --fill slot --score norm --len-mode oracle --steps 1,2 --tag sanity64_pad_range_norm_oracle
$PY r4_eval.py $E --layout pad --num-mode appear --fill slot --len-mode oracle --steps 1,2 --tag sanity64_pad_appear_oracle
$PY r4_eval.py $E --layout contig --no-copy --num-mode free --fill token --len-mode oracle --steps 1,2 --tag sanity64_r4asr3_oracle
$PY r4_eval.py $E --layout contig --num-mode range --fill token --len-mode oracle --steps 1,2 --tag sanity64_contig_copy_range_oracle
echo SANITY_DONE
