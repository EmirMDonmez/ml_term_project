#!/bin/bash
# Round 7: shared part of r7_chain_{a,b,c,d}.sh (sourced, not run).  See r7_RUNBOOK.md.
#   --smoke   30-step trainings, 8 heldout_clean / heldout_fresh rows, every output under $R7_SMOKE_DIR
#             (default /private/tmp/claude-501/r7b/chain); nothing is written to ckpt/, progress.log, results.jsonl
#             or this directory, and no model sees heldout_fresh4.
# Resumable: `run OUT... -- CMD` skips a step whose outputs all exist, so a chain can be relaunched after a fix.
# Option strings ($ROWS, $OUT, ...) are expanded unquoted on purpose: every path in them is relative or under
# /private/tmp and has no space (the project path has one, so nothing here uses an absolute project path).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
P=../../.venv-torch/bin/python
CHAIN=$(basename "$0" .sh)
SMOKE=0
for x in "$@"; do
  case "$x" in
    --smoke) SMOKE=1 ;;
    *) echo "usage: $0 [--smoke]"; exit 2 ;;
  esac
done
DEV=${R7_DEVICE:-mps}                       # training / feature-cache device
A6C=ckpt/r6_ar6_s2000.pt; A2C=ckpt/r2_ar8.pt; M1C=ckpt/r5_diff8_s4000.pt
M2H=ckpt/r6_m2_heads_s1000.pt; M2PH=ckpt/r6_m2ptr_s1000.pt; M3C=ckpt/r6_m3_s4000.pt
REFS="--m2-heads $M2H --m2ptr-heads $M2PH --m3-ckpt $M3C --tail 0"
DEVSETS="heldout_clean heldout_fresh"
if [ "$SMOKE" = 1 ]; then
  D=${R7_SMOKE_DIR:-/private/tmp/claude-501/r7b/chain}; CK=$D
  mkdir -p "$D"
  ROWS="--every 37 --limit 8"; OUT="--out-dir $D --no-log"; SM="--smoke --out-dir $D"
  TEST=heldout_clean; TESTFILE=../../data_dl/diffsan/heldout_clean.jsonl; SEEN=heldout_fresh
  STEPS="10 20 30"; HSTEPS="30"; PILOT=6
  TRAIN="$SM --steps 30 --eval-every 0 --eval-limit 16 --log-every 10 --device $DEV"
  FEATS=$D/feats.pt
else
  D=.; CK=ckpt
  ROWS=""; OUT=""; SM=""
  TEST=heldout_fresh4; TESTFILE=../../data_dl/diffsan/heldout_fresh4.jsonl; SEEN=heldout_fresh2
  STEPS="2000 3000 4000"; HSTEPS="1000 2000 3000"; PILOT=300
  TRAIN="--device $DEV"
  FEATS=cache/r6_feats_02d9b614.pt
fi
LOGF=$D/$CHAIN.out
exec > >(tee -a "$LOGF") 2>&1
LOCK=$D/r7_chain.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "!!! $LOCK exists: another round-7 chain is running, or one was killed. Remove the directory if none is running."
  exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

load1(){ sysctl -n vm.loadavg | awk '{print $2}'; }
step(){ echo; echo "=== $(date '+%F %T') [$CHAIN$([ "$SMOKE" = 1 ] && echo ' SMOKE' || true)] $* | load $(load1)"; }
die(){ echo "!!! $(date '+%F %T') $*"; exit 1; }
need(){ local f; for f in "$@"; do [ -e "$f" ] || die "missing prerequisite $f"; done; }
# jget FILE EXPR: print a python expression over d = the json in FILE
jget(){ $P -c 'import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }

# `kill <pid of a chain>` ends the bash, removes the lock (the trap above) and leaves the running python step alive.
# A relaunch would then start the same step beside it: two MPS trainings, both writing the same checkpoint names.
if [ "$SMOKE" != 1 ] && pgrep -fl '[Pp]ython[0-9.]* (r7_[a-z_]+|test_r7)\.py'; then
  die "a round-7 step is still running (a killed chain leaves its step alive): wait for it, or kill it by pid, then relaunch"
fi

# prereg_check: until the primary result exists every hash of r7_prereg.md must match the disk.  After that a changed
# hashed file (a fix to a late step) is a WARNING for the errata, so that the chain can still be relaunched; the
# fresh4 guards of r7_eval / r7_bench / r7_guarded stay in force and check the hash of every checkpoint they load.
prereg_check(){
  if [ ! -e "$D/r7_primary.json" ]; then $P r7_make_prereg.py verify; return; fi
  $P r7_make_prereg.py verify || echo "!!! WARNING: a hashed file changed after the primary result was fixed. Record the file and the reason in the errata."
}

# run OUT... -- CMD...: skip when every OUT exists, stop when only some exist, else run CMD and require every OUT.
run(){
  local outs=() have=0 o t0=$SECONDS
  while [ "$1" != "--" ]; do outs+=("$1"); shift; done
  shift
  for o in "${outs[@]}"; do if [ -e "$o" ]; then have=$((have + 1)); fi; done
  if [ "$have" = "${#outs[@]}" ]; then echo "--- skip, output exists: ${outs[*]}"; return 0; fi
  if [ "$have" != 0 ]; then
    die "an interrupted step left only some of its outputs. Move them aside, then relaunch: ${outs[*]}"
  fi
  echo "+++ $(date '+%F %T') $*"
  "$@"
  for o in "${outs[@]}"; do [ -e "$o" ] || die "the step ended without its output $o"; done
  echo "--- done in $((SECONDS - t0)) s: ${outs[*]}"
}

# ev TAG SPLIT ARMS NAMES [r7_eval options]: one r7_eval call -> $D/eval_r7_<TAG>_<name>.json per name.
# NAMES "=" means the arm names themselves (they differ for ar / os_ar / osw_ar and m1).
ev(){
  local tag=$1 split=$2 arms=$3 names=$4 outs=() n
  shift 4
  if [ "$names" = "=" ]; then names=$arms; fi
  for n in ${names//,/ }; do outs+=("$D/eval_r7_${tag}_$n.json"); done
  run "${outs[@]}" -- $P r7_eval.py --split "$split" --arms "$arms" --tag "$tag" $ROWS $OUT "$@"
}

# quiet MAX MINUTES ONFAIL [OUT]: wait until the 1-minute load average is below MAX (an MPS training next to a CPU
# job cost round 6 three hours).  After MINUTES: ONFAIL=go continues with a warning, ONFAIL=stop ends the chain.
# OUT = the first output of the step that follows: when it exists the step will be skipped, so there is no wait.
quiet(){
  local max=$1 mins=$2 onfail=$3 waited=0 l
  if [ -n "${4:-}" ] && [ -e "$4" ]; then return 0; fi
  if [ "$SMOKE" = 1 ]; then echo "--- smoke: no idle check, load $(load1)"; return 0; fi
  while :; do
    l=$(load1)
    if awk -v l="$l" -v m="$max" 'BEGIN{exit !(l < m)}'; then echo "--- machine quiet: load $l < $max"; return 0; fi
    if [ "$waited" -ge $((mins * 60)) ]; then
      if [ "$onfail" = stop ]; then die "load $l stayed above $max for $mins min: stop what else is running, then relaunch"; fi
      echo "!!! WARNING load $l still above $max after $mins min: continuing, expect a slow step"; return 0
    fi
    if [ $((waited % 300)) = 0 ]; then echo "... $(date '+%T') load $l >= $max, waiting"; fi
    sleep 30; waited=$((waited + 30))
  done
}

# The report of the heldout_fresh4 run (chains b, c, d add --seed / --bench and their own --out / --json).
REPARGS="--tag r7p --split $TEST --overlap r3a_overlap_$TEST.json --pool-tag r6p --pool-os-tag r6fix --file m4p_star=$D/eval_r7_r7p_star_m4p.json"
if [ "$SMOKE" != 1 ]; then
  REPARGS="$REPARGS --file ar6_vr=eval_r7p_ar6_fresh4_copy_range+vr_SNone.json --file r2_ar8_vr=eval_r7p_r2_ar8_fresh4_copy_range+vr_SNone.json"
fi
report(){ $P r7_report.py --dir "$D" "$@" > /dev/null; }
