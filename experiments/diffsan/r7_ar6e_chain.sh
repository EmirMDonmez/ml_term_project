#!/bin/bash
# AR6e (r7_ar6e_rule.md): dev evaluation of the five checkpoints, selection, then two post-hoc runs on the SEEN
# heldout_fresh3 (the selected AR6e, and r2_ar8 / AR6e with copy_range+vr).  CPU, 1 thread.  No model sees heldout_fresh4.
# Training: r6_train_ar6.py --L 88 --steps 4000 --save-steps 250,500,1000,1500,2000 --save ckpt/r6_ar6e, stopped after 2000.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
P=../../.venv-torch/bin/python
exec >> r7_ar6e_chain.out 2>&1
for s in 250 500 1000 1500 2000; do
  until [ -e ckpt/r6_ar6e_s$s.pt ]; do sleep 20; done
  if [ $s = 2000 ]; then while pgrep -f r6_train_ar6 > /dev/null; do sleep 10; done; fi   # the file is complete
  for x in heldout_clean heldout_fresh; do
    [ -e eval_r7_r7z_${x}_ar6e_s$s.json ] || $P r7_eval.py --split $x --arms ar --tag r7z_$x --ar-ckpt ckpt/r6_ar6e_s$s.pt --ar-name ar6e_s$s --threads 1
  done
done
[ -e r7_ar6e_selected.json ] || $P r7_supplement.py select
AEC=$($P -c 'import json; print(json.load(open("r7_ar6e_selected.json"))["ckpt"])')
echo "=== $(date '+%F %T') post hoc on heldout_fresh3 (SEEN): $AEC"
[ -e eval_r6_r6fix3_ar6e.json ] || $P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt $AEC --ar-name ar6e --threads 1 --tag r6fix3
for c in "ckpt/r2_ar8.pt r2_ar8" "$AEC ar6e"; do
  set -- $c
  [ -e "eval_r6p_$2_fresh3_copy_range+vr_SNone.json" ] || $P r6_guarded.py r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range+vr --threads 1 --ckpt $1 --tag r6p_$2_fresh3
done
echo "=== $(date '+%F %T') AR6e chain done"
