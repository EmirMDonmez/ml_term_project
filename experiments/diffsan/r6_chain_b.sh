#!/bin/bash
# Round 6 runbook steps 11-15 on heldout_fresh3 (prereg frozen), one job at a time.
set -euo pipefail
cd "$(dirname "$0")"; P=../../.venv-torch/bin/python
step(){ echo; echo "=== $(date '+%F %T') $*"; }
A6C=ckpt/r6_ar6_s2000.pt; M2H=ckpt/r6_m2_heads_s1000.pt; M2PH=ckpt/r6_m2ptr_s1000.pt; M3C=ckpt/r6_m3_s4000.pt; T=0
step "11.1 ARs"
$P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt $A6C --ar-name ar6 --threads 1 --tag r6p
$P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8 --threads 1 --tag r6p
A6=eval_r6_r6p_ar6.json; A2=eval_r6_r6p_r2_ar8.json
AR=$($P -c "import json,sys;e=lambda f:json.load(open(f))['summary']['exact'];print(sys.argv[1] if e(sys.argv[1])>=e(sys.argv[2]) else sys.argv[2])" $A6 $A2)
OTHER=$([ "$AR" = "$A6" ] && echo $A2 || echo $A6); echo "AR=$AR OTHER=$OTHER"
step "11.3 M1"
$P r6_eval.py --split heldout_fresh3 --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r6p --ar-ref $AR
step "11.4 M2 M3"
$P r6_eval.py --split heldout_fresh3 --arms m2,m3 --m2-heads $M2H --m3-ckpt $M3C --tail $T --threads 4 --tag r6p --ar-ref $AR
step "11.5 stats"
$P r5e_primary_stats.py --ar $AR --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary.json
chmod 444 r6_primary.json
$P r5e_primary_stats.py --ar $OTHER --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary_vs_other.json
$P r5e_primary_stats.py --ar $AR --diff M1_S1=eval_r6_r6p_m1_S1.json --diff M1_S2=eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json --prereg r6_prereg.md --out r6_m1_ref.json
step "12 secondaries"
H="--m2-heads $M2H --m2ptr-heads $M2PH --m3-ckpt $M3C --tail $T"
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 4 $H --arms m2p,m2ptr,m2lang,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,fact
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms os_ar --ar-ckpt $A6C --ar-name ar6
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms os_ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms ar --ar-cfg copy_appear --ar-ckpt $A6C --ar-name ar6_copy_appear
$P r6_guarded.py r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range+vr --threads 1 --ckpt $A6C --tag r6p_ar6_fresh3
step "13 report"
$P r6_report.py --tag r6p --split heldout_fresh3 --overlap r3a_overlap_heldout_fresh3.json \
  --file ar6=eval_r6_r6p_ar6.json --file r2_ar8=eval_r6_r6p_r2_ar8.json \
  --file m1_S1=eval_r6_r6p_m1_S1.json --file m1_S2=eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json \
  --file ar6_copy_appear=eval_r6_r6p_ar6_copy_appear.json \
  --file "ar6_copy_range_vr=eval_r6p_ar6_fresh3_copy_range+vr_SNone.json" \
  --out RESULTS_r6_tables.md --json r6_verdicts.json > /dev/null
step "14 fresh2 SEEN"
$P r4_constrained_ar.py --split heldout_fresh2 --cfg copy_range,copy_appear,copy_range+vr --threads 1 --ckpt $A6C --tag r6s2_ar6_fresh2
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 4 $H --arms m2,m3,m2p,m2ptr,m2lang,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,fact
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 1 --arms os_ar --ar-ckpt $A6C --ar-name ar6
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 1 --arms os_ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8
$P r6_report.py --tag r6s2 --split heldout_fresh2 --overlap r3a_overlap_heldout_fresh2.json \
  --file ar6=eval_r6s2_ar6_fresh2_copy_range_SNone.json --file r2_ar8=eval_r5p_car_fresh2_copy_range_SNone.json \
  --file m1_S1=eval_r5_r5p_primary_fresh2_S1.json --file m1_S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json \
  --file ar6_copy_appear=eval_r6s2_ar6_fresh2_copy_appear_SNone.json \
  --file "ar6_copy_range_vr=eval_r6s2_ar6_fresh2_copy_range+vr_SNone.json" \
  --out RESULTS_r6_tables_fresh2_SEEN.md --json r6_verdicts_fresh2_SEEN.json > /dev/null
step "15 speed"
R="--rows-file ../../data_dl/diffsan/heldout_fresh3.jsonl --ar-ckpt $A6C --steps 1"
REF="--ref car_copy_range=eval_r6_r6p_ar6.json"
for d in "cpu --threads 1:cpu1" "mps:mps" "cpu --threads 4:cpu4"; do
  dev=${d%%:*}; nm=${d##*:}
  $P r6_bench.py --device $dev --tag r6b_m2_$nm $R $REF --ref m2_S1=eval_r6_r6p_m2.json --diff-name m2 \
    --diff-ckpt ckpt/r5_diff8_s4000.pt --diff-decoder r6_bench:m2_factory --diff-cfg "{\"heads\": \"$M2H\", \"tail\": $T}"
  $P r6_bench.py --device $dev --tag r6b_m3_$nm $R $REF --ref m3_S1=eval_r6_r6p_m3.json --diff-name m3 \
    --diff-ckpt $M3C --diff-decoder r6_bench:m3_factory --diff-cfg "{\"ckpt\": \"$M3C\"}"
done
step done
