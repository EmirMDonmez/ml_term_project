#!/bin/bash
# Round 6 errata (r6_ERRATA.md, 2026-11-26): re-evaluation of the arms a post-freeze code correction changes, CPU only,
# new tags (r6fix = heldout_fresh3, r6fix2 = heldout_fresh2 SEEN); nothing existing is overwritten (r6_eval and
# r6_report refuse to).  1. gold / M1 structures in their own call order (--os-order gold, now the default);
# 2. post-hoc like-for-like oracle arms osw_ar, osws_m2, osw_m2p;  3. diagnostic --oracle-call-order (tags *oo).
set -euo pipefail
cd "$(dirname "$0")"; P=../../.venv-torch/bin/python
step(){ echo; echo "=== $(date '+%F %T') $*"; }
A6C=ckpt/r6_ar6_s2000.pt
H="--m2-heads ckpt/r6_m2_heads_s1000.pt --m2ptr-heads ckpt/r6_m2ptr_s1000.pt --m3-ckpt ckpt/r6_m3_s4000.pt --tail 0"
for x in "heldout_fresh3:r6fix" "heldout_fresh2:r6fix2"; do
  sp=${x%%:*}; tg=${x##*:}
  step "$sp head / fill arms ($tg)"
  $P r6_eval.py --split $sp --tag $tg --threads 4 $H --arms os_m2,osw_m2,os_m1,osw_m1,fact_gold_fill,fact_m1_fill,osws_m2,osw_m2p
  step "$sp AR|OS, AR|OSW ($tg)"
  $P r6_eval.py --split $sp --tag $tg --threads 1 --arms os_ar,osw_ar --ar-ckpt $A6C --ar-name ar6
  step "$sp oracle call order, diagnostic (${tg}oo)"
  $P r6_eval.py --split $sp --tag ${tg}oo --threads 4 $H --arms m2,cross --oracle-call-order
done
step done
