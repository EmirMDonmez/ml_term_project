#!/bin/bash
# Round 7 chain A (r7_RUNBOOK.md steps 0-7): everything before the pre-registration.  No model sees heldout_fresh4.
#   0 data-only reach report   1 zero-training dev arms -> r7_dev_facts.md   2 M5F feature cache [MPS] + heads (CPU)
#   3 pilots [MPS] and the gamma / learning-rate decision per arm   4 M4 seed 0, then M5 [MPS]
#   5 dev evals of every candidate   6 extension decisions   7 selection -> r7_selected.json, post-training checks
# One job at a time.  Launch:  nohup ./r7_chain_a.sh > /dev/null 2>&1 &   (the log is r7_chain_a.out)
# Dry run: ./r7_chain_a.sh --smoke
# Exit 3 = an extension rerun is due: run the printed command, then relaunch this script.
source "$(dirname "$0")/r7_chain_lib.sh"

status(){ if [ -e "$D/r7_gamma_$1.json" ]; then jget "$D/r7_gamma_$1.json" 'd["status"]'; else echo undecided; fi; }
reach(){ $P r7_eval.py --reach --split heldout_fresh4 | grep '^{' > "$1.tmp"; mv "$1.tmp" "$1"; }
posttrain(){ $P test_r7.py --checks 15,17 "${@:2}"; date > "$1"; }

step "0 reach report on heldout_fresh4: data only, no model"
run "$D/r7_reach_fresh4.json" -- reach "$D/r7_reach_fresh4.json"
cat "$D/r7_reach_fresh4.json"

step "1 zero-training dev arms, CPU"
for s in $DEVSETS; do
  ev "r7z_$s" "$s" m2,m2_oco,m3,x_m3_pad,x_m3_pad_oco,os_m2,osw_m2,os_m5f,os_m2_canon,osw_m2_canon,os_m5f_canon,osws_m3,osws_m2p,osws_m2,osws_unif = $REFS --threads 4
  ev "r7z_$s" "$s" ar,os_ar,osw_ar ar6,os_ar6,osw_ar6 --ar-ckpt $A6C --ar-name ar6 --threads 1
  ev "r7z_$s" "$s" ar,os_ar,osw_ar r2_ar8,os_r2_ar8,osw_r2_ar8 --ar-ckpt $A2C --ar-name r2_ar8 --threads 1
done
run "$D/r7_dev_facts.md" -- $P r7_make_prereg.py dev-facts --dir "$D" $SM

step "2 M5F: feature cache on $DEV, then heads on CPU"
quiet 6 20 go "$FEATS"
if [ "$SMOKE" = 1 ]; then
  run "$FEATS" -- $P r7_train_heads.py --make-feats --device "$DEV" $SM --limit 40
  run "$CK/r7_m5f_heads_s30.pt" -- $P r7_train_heads.py $SM --steps 30 --eval-sets dev
else
  run "$FEATS" -- $P r7_train_heads.py --make-feats --device "$DEV"
  run "$CK/r7_m5f_heads_s1000.pt" "$CK/r7_m5f_heads_s2000.pt" "$CK/r7_m5f_heads_s3000.pt" -- $P r7_train_heads.py
fi

# r7_selection_rule.md 3: two pilots at 1e-4; r7_train --decide-gamma writes r7_gamma_<arm>.json when the rule is
# decided, and nothing when it asks for the 5e-5 pilots (both 1e-4 pilots diverged).
pilots(){
  local arm=$1 lr=$2 g
  for g in 1.0 0.1; do
    quiet 6 20 go "$D/r7_pilot_${arm}_g${g%.0}_lr$3.json"
    run "$D/r7_pilot_${arm}_g${g%.0}_lr$3.json" -- $P r7_train.py --arm "$arm" --pilot $PILOT --gamma "$g" --lr "$lr" \
      $SM $([ "$SMOKE" = 1 ] && echo "--eval-limit 16 --device $DEV" || echo "--device $DEV")
  done
}
for arm in m4 m5; do
  step "3 pilots and gamma rule, $arm"
  if [ "$(status $arm)" = undecided ]; then
    pilots $arm 1e-4 0.0001
    $P r7_train.py --arm $arm --decide-gamma $SM
  fi
  if [ "$(status $arm)" = undecided ]; then
    echo "--- both 1e-4 pilots of $arm diverged: the rule asks for the 5e-5 pilots"
    pilots $arm 5e-5 5e-05
    $P r7_train.py --arm $arm --decide-gamma $SM
  fi
  [ "$(status $arm)" != undecided ] || die "the gamma rule gave no decision for $arm"
  echo "--- $arm: $(jget "$D/r7_gamma_$arm.json" '{k: d.get(k) for k in ("status", "gamma", "lr")}')"
done

for arm in m4 m5; do
  step "4 train $arm, seed 0, on $DEV: one MPS job, nothing else heavy beside it"
  if [ "$(status $arm)" != chosen ]; then echo "!!! $arm is NOT TRAINED by rule 3 step 5. Tell the lead."; continue; fi
  quiet 6 20 go "$CK/r7_${arm}_s${STEPS%% *}.pt"
  ckpts=""; for n in $STEPS; do ckpts="$ckpts $CK/r7_${arm}_s$n.pt"; done
  run $ckpts -- $P r7_train.py --arm $arm $TRAIN $([ "$SMOKE" = 1 ] && echo "--save-steps ${STEPS// /,}" || true)
done

# devev ARM RUN STEPS: every candidate of one training run on hc + hf (M4P rides on M4's prefill)
devev(){
  local arm=$1 runname=$2 n s
  for n in $3; do
    for s in $DEVSETS; do
      if [ "$arm" = m4 ]; then
        ev "r7d_${runname}_s${n}_$s" "$s" m4_top,m4_marg,m4p = --m4-ckpt "$CK/r7_${runname}_s$n.pt" --threads 4
      else
        ev "r7d_${runname}_s${n}_$s" "$s" m5_sum,m5_norm = --m5-ckpt "$CK/r7_${runname}_s$n.pt" --threads 4
      fi
    done
  done
}
step "5 dev evals of every candidate, CPU"
for n in $HSTEPS; do
  for s in $DEVSETS; do ev "r7d_m5f_s${n}_$s" "$s" m5f = --m5f-heads "$CK/r7_m5f_heads_s$n.pt" --threads 4; done
done
for arm in m4 m5; do
  if [ "$(status $arm)" = chosen ]; then devev $arm $arm "$STEPS"; fi
done

step "6 extension rule, r7_selection_rule.md 4"
PENDING=""
for arm in m4 m5; do
  [ "$(status $arm)" = chosen ] || continue
  run "$D/r7_extension_$arm.json" -- $P r7_select.py ext --arm $arm --dir "$D" --steps "${STEPS// /,}" $([ "$SMOKE" = 1 ] && echo --smoke || true)
  echo "--- $arm: $(jget "$D/r7_extension_$arm.json" '{k: d[k] for k in ("rerun", "s3000", "s4000")}')"
  if [ "$(jget "$D/r7_extension_$arm.json" 'd["rerun"]')" = True ]; then
    if [ -e "$CK/r7_${arm}x_s8000.pt" ]; then
      devev $arm ${arm}x "2000 3000 4000 5000 6000 7000 8000"
    else
      PENDING="$PENDING $arm"
    fi
  fi
done
if [ -n "$PENDING" ]; then
  echo "!!! EXTENSION RERUN DUE for:$PENDING. The rerun is the lead's call. Run, one at a time, on an idle machine:"
  for arm in $PENDING; do echo "      $P r7_train.py --arm $arm --steps 8000      # 3-5 h on MPS -> ckpt/r7_${arm}x_sNNNN.pt"; done
  echo "    then relaunch $0: it evaluates the rerun and selects among its checkpoints only."
  exit 3
fi

step "7 selection, r7_selection_rule.md 2"
SEL="--dir $D --ckpt-dir $CK --steps ${STEPS// /,} --hsteps ${HSTEPS// /,} $([ "$SMOKE" = 1 ] && echo --smoke || true)"
run "$D/r7_selected_base.json" -- $P r7_select.py base $SEL
B=$D/r7_selected_base.json
POST=""
if [ "$(status m4)" = chosen ]; then
  M4C=$(jget $B 'd["m4"]["ckpt"]'); W4=$(jget $B 'd["m4"]["wsrc"]'); T4=r7d_$(jget $B 'd["m4"]["run"]')_s$(jget $B 'd["m4"]["step"]')
  for s in $DEVSETS; do ev "${T4}_$s" "$s" m4k2_sum,m4k2_mean,m4w,m4poe = --m4-ckpt "$M4C" --wsrc "$W4" --threads 4; done
  POST="$POST --m4-ckpt $M4C"
fi
if [ "$(status m5)" = chosen ]; then
  M5C=$(jget $B 'd["m5"]["ckpt"]'); S5=$(jget $B 'd["m5"]["score"]'); T5=r7d_$(jget $B 'd["m5"]["run"]')_s$(jget $B 'd["m5"]["step"]')
  for s in $DEVSETS; do ev "${T5}_$s" "$s" m5_2f = --m5-ckpt "$M5C" --score "$S5" --threads 4; done
  POST="$POST --m5-ckpt $M5C"
fi
run "$D/r7_selected.json" -- $P r7_select.py final $SEL
$P -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps({k: ({x: v[x] for x in ("ckpt", "heads", "label", "k2", "gamma", "lr") if x in v} if isinstance(v, dict) and k != "dev" else v) for k, v in d.items()}, indent=1))' "$D/r7_selected.json"

step "7b post-training checks 15 and 17 on the selected checkpoints, CPU"
if [ "$(status m4)" = chosen ] && [ "$(status m5)" = chosen ]; then
  run "$D/r7_posttrain_check.ok" -- posttrain "$D/r7_posttrain_check.ok" $POST --m5f-heads "$(jget $B 'd["m5f"]["heads"]')"
else
  echo "!!! an arm was not trained: checks 15 / 17 need both checkpoints and were skipped"
fi

step "chain A done. Next: $P r7_make_prereg.py prereg, read r7_prereg.md, chmod 444 r7_prereg.md, then r7_chain_b.sh"
