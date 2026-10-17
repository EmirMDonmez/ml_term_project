#!/bin/sh
# Round 3 task C: long diffusion run.  Waits for task B's CPU engine timing to finish
# (engine_timing.DONE) or 45 min, then trains r3_train.py (one MPS job), caffeinated.
# Always leaves ckpt/r3_train.DONE behind (JSON; "status" ok|failed) so the eval stage never hangs.
D="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan"
cd "$D" || exit 1
PY=../../.venv-torch/bin/python
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') [r3:train] $*" >> progress.log; }
T0=$(date +%s)
log "launcher pid $$: waiting for engine_timing.DONE or 45 min (task B CPU timing must not share the machine with training)"
while [ ! -f engine_timing.DONE ] && [ $(( $(date +%s) - T0 )) -lt 2700 ]; do sleep 30; done
if [ -f engine_timing.DONE ]; then log "engine_timing.DONE present after $(( $(date +%s) - T0 )) s; starting training"
else log "45 min passed without engine_timing.DONE; starting training anyway"; fi
log "python ML processes at start: $(ps -Ao pid,command | grep -E 'python|Python' | grep -E 'r2_|r3_|evaluate|bench|engine_timing' | grep -v grep | awk '{print $1, $3, $4, $5}' | tr '\n' ';')"
rm -f ckpt/r3_train.DONE
caffeinate -i -s "$PY" r3_train.py --tag train --init ckpt/r2_ar8.pt --mask-init norm --batch 8 --steps 12000 \
    --max-hours 6 --lr 2e-4 --warmup 300 --anneal-steps 500 --p-plan 0.4 --p-skel 0.4 --skel-t1 0.5 \
    --slack-max 24 --slack-short 4 --p-slack-short 0.5 --pad-weight 0.5 --len-weight 0.25 --len-lr-mult 10 --log-every 100 --dev-every 1000 \
    --save ckpt/r3_diff8 --save-every 2000 --done-file ckpt/r3_train.DONE --seed 0 > r3_train.log 2>&1
RC=$?
if [ $RC -ne 0 ] || [ ! -f ckpt/r3_train.DONE ]; then
  LAST=$(ls -t ckpt/r3_diff8_s*.pt 2>/dev/null | head -1)
  echo "{\"status\": \"failed\", \"exit\": $RC, \"last_ckpt\": \"$LAST\", \"time\": \"$(date '+%Y-%m-%d %H:%M:%S')\"}" > ckpt/r3_train.DONE
  log "TRAINING FAILED exit $RC; last checkpoint $LAST; see r3_train.log; wrote ckpt/r3_train.DONE with status failed"
else
  log "launcher: training finished OK; $(cat ckpt/r3_train.DONE)"
fi
