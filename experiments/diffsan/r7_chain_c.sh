#!/bin/bash
# Round 7 chain C (r7_RUNBOOK.md step 13): M4 replicate seeds 1 and 2, AFTER the primary heldout_fresh4 run.
# They use seed 0's gamma, learning rate, horizon, selected step and wsrc; no selection; they change no verdict.
#   train seed 1, then seed 2 [MPS, one at a time] -> dev evals -> r7_prereg_addendum.md with their hashes, read-only
#   -> heldout_fresh4 evals, tags r7p_seed1 / r7p_seed2 -> RESULTS_r7_seeds.md
# Launch:  nohup ./r7_chain_c.sh > /dev/null 2>&1 &   (log: r7_chain_c.out)      Dry run: ./r7_chain_c.sh --smoke
source "$(dirname "$0")/r7_chain_lib.sh"

SELJ=$D/r7_selected.json
need "$SELJ" "$D/r7_primary_verdicts.json" "$D/r7_primary.json" "$D/r7_verdicts.json"   # the primary run and its report come first
[ "$SMOKE" = 1 ] || prereg_check
W4=$(jget "$SELJ" 'd["m4"]["wsrc"]'); RUN4=$(jget "$SELJ" 'd["m4"]["run"]'); N4=$(jget "$SELJ" 'd["m4"]["step"]')
HOR=$(jget "$SELJ" 'd["m4"]["horizon"]'); ALLN=$(jget "$SELJ" '" ".join(map(str, d["m4"]["steps"]))')
echo "--- seed 0: run $RUN4, horizon $HOR, selected step $N4, wsrc $W4"

SEEDS=""
for k in 1 2; do
  step "13.$k train M4 seed $k on $DEV: one MPS job, nothing else heavy beside it"
  C=$CK/r7_${RUN4}_seed${k}_s$N4.pt
  quiet 6 20 go "$C"
  if [ "$SMOKE" = 1 ]; then
    run "$C" -- $P r7_train.py --arm m4 --seed $k $TRAIN --save-steps "$N4"
  else
    ckpts=""; for n in $ALLN; do ckpts="$ckpts $CK/r7_${RUN4}_seed${k}_s$n.pt"; done
    run $ckpts -- $P r7_train.py --arm m4 --seed $k --steps "$HOR" $TRAIN
  fi
  for s in $DEVSETS; do ev "r7d_${RUN4}_seed${k}_s${N4}_$s" "$s" m4 = --m4-ckpt "$C" --wsrc "$W4" --threads 4; done
  SEEDS="$SEEDS --seed seed$k=$D/eval_r7_r7p_seed${k}_m4.json"
done

step "13.3 addendum: the seed checkpoints are hashed before they see $TEST"
run "$D/r7_prereg_addendum.md" -- $P r7_make_prereg.py addendum --dir "$D" --ckpt-dir "$CK" $SM
chmod 444 "$D/r7_prereg_addendum.md"
if [ "$SMOKE" != 1 ]; then $P r7_make_prereg.py verify --file r7_prereg_addendum.md; fi

step "13.4 seeds 1 and 2 on $TEST"
for k in 1 2; do
  ev "r7p_seed$k" $TEST m4 = --m4-ckpt "$CK/r7_${RUN4}_seed${k}_s$N4.pt" --wsrc "$W4" --threads 4
done
run "$D/RESULTS_r7_seeds.md" "$D/r7_verdicts_seeds.json" -- report $REPARGS $SEEDS \
  --out "$D/RESULTS_r7_seeds.md" --json "$D/r7_verdicts_seeds.json"
grep -n -A 6 '^## M4 seeds' "$D/RESULTS_r7_seeds.md" || true
step "chain C done"
