#!/bin/bash
# Round 7 chain B (r7_RUNBOOK.md steps 9-12): the one-shot run on heldout_fresh4.  CPU only.
# Needs r7_selected.json (chain A) and a FROZEN r7_prereg.md (r7_make_prereg.py prereg, read it, chmod 444).
#   9 ARs -> A*, references, M4 + M5, then r7_primary_verdicts.json (the registered integer rule: the verdict of
#     record) and r7_primary.json (statistics); both are made read-only: the primary result is fixed
#   10 secondaries, gold-structure arms, controls, the copy_range+vr ARs   11 report with the pooled analysis
#   12 heldout_fresh2, labelled SEEN
# Launch:  nohup ./r7_chain_b.sh > /dev/null 2>&1 &   (log: r7_chain_b.out)      Dry run: ./r7_chain_b.sh --smoke
# The dry run uses 8 heldout_clean rows and the smoke checkpoints of chain A; it never opens heldout_fresh4.
source "$(dirname "$0")/r7_chain_lib.sh"

SELJ=$D/r7_selected.json; PRE=$D/r7_prereg.md
need "$SELJ"
step "8 pre-registration check"
if [ "$SMOKE" = 1 ]; then
  run "$PRE" -- $P r7_make_prereg.py prereg --dir "$D" --smoke
  $P r7_make_prereg.py verify --dir "$D" --smoke
else
  need "$PRE"
  prereg_check                         # frozen, named r7_prereg.md, fresh4 hash in its sha256 block, every hash still true
fi
[ "$(jget "$SELJ" 'bool(d["m4"] and d["m5"])')" = True ] || die "r7_selected.json has an arm that was not trained: run its steps by hand (r7_RUNBOOK.md)"
M4C=$(jget "$SELJ" 'd["m4"]["ckpt"]'); W4=$(jget "$SELJ" 'd["m4"]["wsrc"]'); K2=$(jget "$SELJ" 'd["m4k2"]["k2"]')
M5C=$(jget "$SELJ" 'd["m5"]["ckpt"]'); S5=$(jget "$SELJ" 'd["m5"]["score"]')
M5FH=$(jget "$SELJ" 'd["m5f"]["heads"]'); M4PS=$(jget "$SELJ" 'd["m4p_star"]["ckpt"]')
NEW="--m4-ckpt $M4C --wsrc $W4 --k2 $K2 --m5-ckpt $M5C --score $S5 --m5f-heads $M5FH"
echo "--- selected: M4 $M4C wsrc $W4 k2 $K2 | M5 $M5C score $S5 | M5F $M5FH | M4P* $M4PS"

right(){ jget "$1" 'sum(bool(r["exact"]) for r in d["rows"])'; }
stats(){ local out=$1 ar=$2; shift 2; $P r5e_primary_stats.py --ar "$ar" "$@" --prereg "$PRE" --out "$out"; chmod 444 "$out"; }

# evalset TAG SPLIT: both ARs, then A* by integer row counts (AR6 on a tie), set in AR / OTHER / ASTAR
ars(){
  local tag=$1 split=$2 a6 a2 n6 n2
  ev "$tag" "$split" ar ar6 --ar-ckpt $A6C --ar-name ar6 --threads 1
  ev "$tag" "$split" ar r2_ar8 --ar-ckpt $A2C --ar-name r2_ar8 --threads 1
  a6=$D/eval_r7_${tag}_ar6.json; a2=$D/eval_r7_${tag}_r2_ar8.json
  n6=$(right "$a6"); n2=$(right "$a2")       # plain assignments: an unreadable file stops the chain (not inside `if [`)
  if [ "$n6" -ge "$n2" ]; then AR=$a6; OTHER=$a2; ASTAR=ar6; else AR=$a2; OTHER=$a6; ASTAR=r2_ar8; fi
  echo "--- $split: AR6 right $n6, r2_ar8 right $n2 -> A* = $ASTAR"
}
# same_astar FILE: the report picks A* by itself from the same two files; it must be the chain's
same_astar(){ [ "$(jget "$1" 'd["primary"]["comparator"]')" = "$A4" ] || die "chain ($A4) and report ($1) disagree on A*"; }

T=r7p
E=$D/eval_r7_$T
step "9.1 both ARs on $TEST, 1 thread"
ars $T $TEST
A4=$ASTAR                                    # step 12 sets ASTAR again for the SEEN set
if [ "$SMOKE" != 1 ]; then                   # r7_ar6e_rule.md: the third AR comparator (A*+), hashed in the prereg
  AEC=$(jget r7_ar6e_selected.json 'd["ckpt"]')
  ev $T $TEST ar ar6e --ar-ckpt "$AEC" --ar-name ar6e --threads 1
fi
step "9.2 references M1, M2, M3"
ev $T $TEST m1 m1_S1,m1_S2_rr4-align-l2-smix-fa --m1-ckpt $M1C --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --ar-ref "$AR"
ev $T $TEST m2,m3 = $REFS --threads 4 --ar-ref "$AR"
step "9.3 PRIMARY: M4 and M5"
ev $T $TEST m4,m5 = $NEW --threads 4 --ar-ref "$AR"
step "9.4 primary verdicts (integer rule, call-row co-verdicts) and statistics; both become read-only"
run "$D/r7_primary_verdicts.json" -- report --tag $T --json "$D/r7_primary_verdicts.json"
chmod 444 "$D/r7_primary_verdicts.json"
same_astar "$D/r7_primary_verdicts.json"
run "$D/r7_primary.json" -- stats "$D/r7_primary.json" "$AR" --diff "M4=${E}_m4.json" --diff "M5=${E}_m5.json"
run "$D/r7_primary_vs_other.json" -- stats "$D/r7_primary_vs_other.json" "$OTHER" --diff "M4=${E}_m4.json" --diff "M5=${E}_m5.json"
run "$D/r7_refs.json" -- stats "$D/r7_refs.json" "$AR" --diff "M3=${E}_m3.json" --diff "M2=${E}_m2.json" \
  --diff "M1_S1=${E}_m1_S1.json" --diff "M1_S2=${E}_m1_S2_rr4-align-l2-smix-fa.json"
if [ "$SMOKE" != 1 ]; then
  run "$D/r7_primary_vs_ar6e.json" -- stats "$D/r7_primary_vs_ar6e.json" "${E}_ar6e.json" --diff "M4=${E}_m4.json" --diff "M5=${E}_m5.json"
fi
echo "--- THE PRIMARY RESULT IS FIXED: $D/r7_primary_verdicts.json (verdict of record: 10 x right >= 9 x right of A*) and $D/r7_primary.json (statistics; its verdict field is a float test)"

step "10.1 secondaries on all rows"
ev $T $TEST m4w,m4p,m4p_pruned,m4poe,m4k2,m5_2f,m5f,m5f_oco,x_m3_pad,x_m3_pad_oco,m2_oco,m2p,m2ptr,m3pruned = $NEW $REFS --threads 4 --ar-ref "$AR"
ev ${T}_star $TEST m4p = --m4-ckpt "$M4PS" --threads 4 --ar-ref "$AR"
step "10.2 gold-structure arms on the round-7 checkpoints"
ev $T $TEST os_m4,osh_m4,osw_m4,osws_m4,os_m4p,osws_m4p,os_m5,os_m5_2f,os_m5f,os_m5f_canon = $NEW --threads 4
step "10.3 gold-structure arms of round 6 and the equal-information controls"
ev $T $TEST os_m2,os_m2_canon,osw_m2,osw_m2_canon,osws_m2,os_m2p,osw_m2p,osws_m2p,os_m3,osws_m3,os_m1,osw_m1,osws_unif = $REFS --m1-ckpt $M1C --threads 4
step "10.4 gold-structure ARs, 1 thread"
ev $T $TEST os_ar,osw_ar os_ar6,osw_ar6 --ar-ckpt $A6C --ar-name ar6 --threads 1
ev $T $TEST os_ar,osw_ar os_r2_ar8,osw_r2_ar8 --ar-ckpt $A2C --ar-name r2_ar8 --threads 1
if [ "$SMOKE" = 1 ]; then
  echo "--- smoke: the copy_range+vr ARs are skipped, r4_constrained_ar.py has no scratch output mode"
else
  step "10.5 both ARs with copy_range+vr through the guard, 1 thread"
  run "eval_r7p_ar6_fresh4_copy_range+vr_SNone.json" -- $P r7_guarded.py r4_constrained_ar.py --split $TEST --cfg copy_range+vr --threads 1 --ckpt $A6C --tag r7p_ar6_fresh4
  run "eval_r7p_r2_ar8_fresh4_copy_range+vr_SNone.json" -- $P r7_guarded.py r4_constrained_ar.py --split $TEST --cfg copy_range+vr --threads 1 --ckpt $A2C --tag r7p_r2_ar8_fresh4
fi

step "11 report: verdicts, decision tables, lifts, pooled fresh3 + fresh4 from the existing round-6 files"
run "$D/RESULTS_r7_tables.md" "$D/r7_verdicts.json" -- report $REPARGS --out "$D/RESULTS_r7_tables.md" --json "$D/r7_verdicts.json"
same_astar "$D/r7_verdicts.json"
grep -n -A 12 '^## H7a / H7b' "$D/RESULTS_r7_tables.md" || true

if [ "$SMOKE" != 1 ]; then
  step "11b supplement: A*+ bars, H7c-5 (b) on call rows, empty-output sensitivity (r7_ar6e_rule.md)"
  run "$D/r7_supplement.json" -- $P r7_supplement.py verdict --dir "$D" --tag $T
fi

step "12 $SEEN, labelled SEEN: the new arms next to rerun references"
T2=r7s2
ars $T2 $SEEN
ev $T2 $SEEN m2,m3,m4,m5,m4w,m4p,m4poe,m4k2,m5_2f,m5f,x_m3_pad = $NEW $REFS --threads 4 --ar-ref "$AR"
ev $T2 $SEEN os_m4,osh_m4,osw_m4,osws_m4,os_m4p,osws_m4p,os_m5,os_m5_2f,os_m5f,os_m2,osw_m2,osws_m2,os_m3,osws_m3 = $NEW $REFS --threads 4
ev $T2 $SEEN os_ar,osw_ar os_ar6,osw_ar6 --ar-ckpt $A6C --ar-name ar6 --threads 1
ev $T2 $SEEN os_ar,osw_ar os_r2_ar8,osw_r2_ar8 --ar-ckpt $A2C --ar-name r2_ar8 --threads 1
run "$D/RESULTS_r7_tables_fresh2_SEEN.md" "$D/r7_verdicts_fresh2_SEEN.json" -- report --tag $T2 --split $SEEN \
  --overlap r3a_overlap_$SEEN.json --out "$D/RESULTS_r7_tables_fresh2_SEEN.md" --json "$D/r7_verdicts_fresh2_SEEN.json"

step "chain B done. Next: r7_chain_c.sh for M4 seeds 1-2, r7_chain_d.sh for speed on an idle machine"
