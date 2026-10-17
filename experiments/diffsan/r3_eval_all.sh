#!/bin/sh
# Round 3 evaluation stage (see r3_eval_plan.md).  Run AFTER ckpt/r3_train.DONE exists with
# "status": "ok" (if "failed", set CK to its last_ckpt).  MPS jobs strictly one at a time; the CPU
# timing stage (STAGE=timing) must run with no MPS training/eval running.
# usage: STAGE=main|curve|sens|ablate|baselines|timing|cost|all sh r3_eval_all.sh
D="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan"
cd "$D" || exit 1
PY=../../.venv-torch/bin/python
STAGE=${STAGE:-all}
CK=${CK:-$("$PY" -c "import json;print(json.load(open('ckpt/r3_train.DONE')).get('final_ckpt') or json.load(open('ckpt/r3_train.DONE'))['last_ckpt'])")}
FS=$(basename "$CK" .pt | sed 's/.*_s//')
E="$PY r3_eval.py --ckpt $CK --log-tag eval"
echo "final checkpoint $CK (step $FS), stage $STAGE"

run() { echo "+ $*"; "$@" || echo "FAILED: $*"; }

if [ "$STAGE" = main ] || [ "$STAGE" = all ]; then
  # (1) PRIMARY, pre-registered: final ckpt, length head q=0.9, both decoders, S=1..4, three splits
  for SPLIT in heldout_clean gold gold_droidcall; do
    for DEC in skel gram; do
      run $E --split $SPLIT --decoder $DEC --steps 1,2,3,4 --len-mode head --len-q 0.9 --tag s${FS}_${SPLIT}_${DEC}_head90
    done
    # oracle block length (upper bound of the length head) and the round-2 fixed 56 block
    run $E --split $SPLIT --decoder skel --steps 1,2,4 --len-mode oracle --tag s${FS}_${SPLIT}_skel_oracle
    run $E --split $SPLIT --decoder skel --steps 1,2,4 --len-mode fixed --L-fixed 56 --tag s${FS}_${SPLIT}_skel_L56
  done
fi

if [ "$STAGE" = curve ] || [ "$STAGE" = all ]; then
  # (2) learning curve: every saved checkpoint, skel S=1,2, head q=0.9, heldout_clean + gold
  for C in $(ls ckpt/r3_diff8_s*.pt | sort -t s -k3 -n); do
    S_=$(basename "$C" .pt | sed 's/.*_s//')
    for SPLIT in heldout_clean gold; do
      run $PY r3_eval.py --ckpt "$C" --log-tag eval --split $SPLIT --decoder skel --steps 1,2 --len-mode head --len-q 0.9 \
          --tag curve_s${S_}_${SPLIT}
    done
  done
fi

if [ "$STAGE" = sens ] || [ "$STAGE" = all ]; then
  # (3) length-quantile sensitivity (speed/accuracy trade-off of L_b), final ckpt
  for Q in 0.5 0.8 0.95 0.99; do
    for SPLIT in heldout_clean gold; do
      run $E --split $SPLIT --decoder skel --steps 1,2 --len-mode head --len-q $Q --tag s${FS}_${SPLIT}_skel_head${Q}
    done
  done
fi

if [ "$STAGE" = ablate ] || [ "$STAGE" = all ]; then
  # (4) decoder-vs-training ablation: round-2 diffusion checkpoint (no length head) with the r3 decoder
  for SPLIT in heldout_clean gold; do
    run $PY r3_eval.py --ckpt ckpt/r2_diff8.pt --log-tag eval --split $SPLIT --decoder skel --steps 1,2,4 --len-mode oracle --tag r2diff8_${SPLIT}_skel_oracle
    run $PY r3_eval.py --ckpt ckpt/r2_diff8.pt --log-tag eval --split $SPLIT --decoder skel --steps 1,2,4 --len-mode fixed --L-fixed 56 --tag r2diff8_${SPLIT}_skel_L56
  done
fi

if [ "$STAGE" = baselines ] || [ "$STAGE" = all ]; then
  # (5) constrained-AR baselines (CPU, 1 thread; also give the CPU timing reference).  heldout_clean was
  #     already run by task A (r3a_car_r2_ar8_heldout 0.703 @ 6.72 fwd/row); re-run only if missing.
  grep -q "r3a_car_r2_ar8_heldout\] ar_cached/grammar" progress.log || \
    run $PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode grammar --threads 1 --tag r3e_car_r2_ar8_heldout
  # gold (0.766 @ 6.43) and droidcall (0.230 @ 9.62, max_calls 4) exist from round 2 task E (eval_r2e_car_*).
fi

if [ "$STAGE" = timing ] || [ "$STAGE" = all ]; then
  # (6) port speed, CPU 1 thread, batch 1, prompt prefix KV cache, process time; same rows for both arms.
  #     Nothing else may run on MPS/CPU-heavy during this stage (check load average, record it).
  uptime
  for S in 1 2; do
    run $E --split heldout_clean --decoder skel --steps $S --len-mode head --len-q 0.9 --timing --device cpu --threads 1 \
        --tag s${FS}_heldout_clean_skel_head90_cpu1
  done
  run $PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode grammar --threads 1 --tag r3e_car_timing_heldout
  run $PY r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode free --threads 1 --tag r3e_far_timing_heldout
  uptime
fi
if [ "$STAGE" = cost ] || [ "$STAGE" = all ]; then
  # (7) engine-calibrated cost (task B C(k), run t1b = 1 compute thread, process CPU time) + accuracy ratio vs
  #     constrained AR on the SAME rows (paired).  Also run with --run t2 --clock wall_p10 and --run t4native --clock wall.
  for RC in "t1b cpu" "t2 wall_p10" "t4native wall"; do
    set -- $RC
    echo "### engine $1/$2"
    python3 r3_cost.py --run $1 --clock $2 --ar eval_r3a_car_r2_ar8_heldout_SNone.json eval_r3_s${FS}_heldout_clean_*_S*.json
    python3 r3_cost.py --run $1 --clock $2 --ar eval_r2e_car_r2_ar8_gold_SNone.json eval_r3_s${FS}_gold_skel_*_S*.json eval_r3_s${FS}_gold_gram_*_S*.json
    python3 r3_cost.py --run $1 --clock $2 --ar eval_r2e_car_r2_ar8_dc_SNone.json eval_r3_s${FS}_gold_droidcall_*_S*.json
  done > r3_cost_s${FS}.md
fi
echo "r3_eval_all stage $STAGE finished"
