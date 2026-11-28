#!/bin/bash
# Round 6 runbook steps 1-7 (decision only), strictly one MPS job at a time. Heads (CPU) overlap the MPS jobs.
set -euo pipefail
cd "$(dirname "$0")"; P=../../.venv-torch/bin/python
step(){ echo; echo "=== $(date '+%F %T') $*"; }
step "1 feats: already built, skipped"
step "2 heads in background, CPU"
( $P r6_train_heads.py --arm m2 && $P r6_train_heads.py --arm m2ptr ) > r6_heads.out 2>&1 &
HP=$!
step 3 pilots
$P r6_train_m3.py --pilot 300
$P r6_train_ar6.py --pilot 300
lr(){ $P -c "import json,glob;print(json.load(open(glob.glob('r6_pilot_$1_lr*.json')[0]))['use_lr'])"; }
LM3=$(lr m3); LAR=$(lr ar6); echo "lr m3=$LM3 ar6=$LAR"
step 4 M3;  $P r6_train_m3.py --lr $LM3
step 5 AR6; $P r6_train_ar6.py --lr $LAR
step 2b wait heads; wait $HP; tail -5 r6_heads.out
$P test_r6.py --checks 12 --m2-heads ckpt/r6_m2_heads_s3000.pt
step 6 dev evals
for s in heldout_clean heldout_fresh; do
  for n in 1000 2000 3000; do
    for t in 0 8; do $P r6_eval.py --split $s --arms m2 --m2-heads ckpt/r6_m2_heads_s$n.pt --tail $t --tag r6d_m2_s${n}_t${t}_$s; done
    $P r6_eval.py --split $s --arms m2ptr --m2ptr-heads ckpt/r6_m2ptr_s$n.pt --tag r6d_m2ptr_s${n}_$s
  done
  for n in 2000 3000 4000; do
    $P r6_eval.py --split $s --arms m3 --m3-ckpt ckpt/r6_m3_s$n.pt --tag r6d_m3_4k_s${n}_$s
    $P r4_constrained_ar.py --split $s --cfg copy_range --threads 1 --ckpt ckpt/r6_ar6_s$n.pt --tag r6d_ar6_4k_s${n}_$s
  done
done
step 7 extension decisions
$P r6_train_m3.py --decide-extension \
  eval_r6_r6d_m3_4k_s3000_heldout_clean_m3.json,eval_r6_r6d_m3_4k_s3000_heldout_fresh_m3.json \
  eval_r6_r6d_m3_4k_s4000_heldout_clean_m3.json,eval_r6_r6d_m3_4k_s4000_heldout_fresh_m3.json
$P r6_train_ar6.py --decide-extension \
  eval_r6d_ar6_4k_s3000_heldout_clean_copy_range_SNone.json,eval_r6d_ar6_4k_s3000_heldout_fresh_copy_range_SNone.json \
  eval_r6d_ar6_4k_s4000_heldout_clean_copy_range_SNone.json,eval_r6d_ar6_4k_s4000_heldout_fresh_copy_range_SNone.json
step done
