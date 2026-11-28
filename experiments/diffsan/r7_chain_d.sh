#!/bin/bash
# Round 7 chain D (r7_RUNBOOK.md step 14): speed, H7d.  Run it LAST and ALONE: nothing else may run on the machine.
# 6 decoders x {cpu1, cpu4, mps}, one leg at a time, against A* as chosen in r7_verdicts.json; M4 and M5 also against
# the other AR on cpu1.  A leg that is not done yet starts only when the 1-minute load average is below 2.0; it
# waits up to 4 hours for that, then the chain stops and can be relaunched.  A finished leg is skipped without a
# wait.  To repeat a leg, rename its bench file and move the two speed report files aside (r7_RUNBOOK.md).
# Each leg must reproduce the accuracy run's texts and forward counts.
# Launch:  nohup ./r7_chain_d.sh > /dev/null 2>&1 &   (log: r7_chain_d.out)      Dry run: ./r7_chain_d.sh --smoke
source "$(dirname "$0")/r7_chain_lib.sh"

SELJ=$D/r7_selected.json
need "$SELJ" "$D/r7_verdicts.json"
[ "$SMOKE" = 1 ] || prereg_check
ASTAR=$(jget "$D/r7_verdicts.json" 'd["primary"]["comparator"]')
case "$ASTAR" in
  ar6) ARC=$A6C; OTHER=r2_ar8; OTHERC=$A2C ;;
  r2_ar8) ARC=$A2C; OTHER=ar6; OTHERC=$A6C ;;
  *) die "no comparator in r7_verdicts.json: $ASTAR" ;;
esac
M4C=$(jget "$SELJ" 'd["m4"]["ckpt"]'); M5C=$(jget "$SELJ" 'd["m5"]["ckpt"]')
CFG4=$(jget "$SELJ" 'json.dumps({"ckpt": d["m4"]["ckpt"], "wsrc": d["m4"]["wsrc"], "k2": d["m4k2"]["k2"]})')
CFG5=$(jget "$SELJ" 'json.dumps({"ckpt": d["m5"]["ckpt"], "score": d["m5"]["score"]})')
E=$D/eval_r7_r7p
BSM=""
if [ "$SMOKE" = 1 ]; then
  jget "${E}_m4.json" 'json.dumps([r["id"] for r in d["rows"]])' > "$D/bench_ids.json"
  BSM="--ids-file $D/bench_ids.json --limit 3 --reps 1 --warmup-pass 0 --warmup-rows 0 --no-log --out-dir $D"
fi
echo "--- A* = $ASTAR ($ARC), other AR $OTHER; M4 $CFG4; M5 $CFG5"

BENCH=""
# leg NAME ARM AR_NAME AR_CKPT DEVICE-OPTIONS...
leg(){
  local nm=$1 arm=$2 arn=$3 arc=$4 c=$M4C cfg=$CFG4
  shift 4
  if [ "${arm#m5}" != "$arm" ]; then c=$M5C; cfg=$CFG5; fi
  if [ ! -e "$D/r5_bench_r7b_${arm}_$nm.json" ]; then       # the speed report must never be older than a leg
    [ ! -e "$D/RESULTS_r7_speed.md" ] && [ ! -e "$D/r7_verdicts_speed.json" ] || die "leg ${arm}_$nm is to be run but the speed report exists: move RESULTS_r7_speed.md and r7_verdicts_speed.json aside, then relaunch"
    quiet 2.0 240 stop
  fi
  run "$D/r5_bench_r7b_${arm}_$nm.json" -- $P r7_bench.py "$@" --tag "r7b_${arm}_$nm" --rows-file $TESTFILE --steps 1 \
    --ar-ckpt "$arc" --ref "car_copy_range=${E}_$arn.json" --diff-name "$arm" --diff-ckpt "$c" \
    --diff-decoder "r7_bench:${arm}_factory" --diff-cfg "$cfg" --ref "${arm}_S1=${E}_$arm.json" $BSM
  BENCH="$BENCH --bench $D/r5_bench_r7b_${arm}_$nm.json"
}
step "14.1 cpu, 1 thread: the device of the S1 / S2 / S3 claims"
for arm in m4 m4w m4p m4k2 m5 m5_2f; do leg cpu1 $arm "$ASTAR" "$ARC" --device cpu --threads 1; done
step "14.2 cpu, 1 thread, against the other AR"
for arm in m4 m5; do leg cpu1_other $arm "$OTHER" "$OTHERC" --device cpu --threads 1; done
step "14.3 cpu, 4 threads"
for arm in m4 m4w m4p m4k2 m5 m5_2f; do leg cpu4 $arm "$ASTAR" "$ARC" --device cpu --threads 4; done
step "14.4 mps"
for arm in m4 m4w m4p m4k2 m5 m5_2f; do leg mps $arm "$ASTAR" "$ARC" --device mps; done

step "14.5 report with the three-way speed table"
SEEDS=""
for k in 1 2; do
  if [ -e "$D/eval_r7_r7p_seed${k}_m4.json" ]; then SEEDS="$SEEDS --seed seed$k=$D/eval_r7_r7p_seed${k}_m4.json"; fi
done
run "$D/RESULTS_r7_speed.md" "$D/r7_verdicts_speed.json" -- report $REPARGS $SEEDS $BENCH \
  --out "$D/RESULTS_r7_speed.md" --json "$D/r7_verdicts_speed.json"
grep -n -A 30 '^## Speed' "$D/RESULTS_r7_speed.md" || true
step "chain D done"
