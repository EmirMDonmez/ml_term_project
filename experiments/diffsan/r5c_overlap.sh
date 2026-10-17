#!/bin/sh
# Round 5 task C: overlap audit of heldout_fresh2 (r3a_overlap.py vs train + gold_env_suite; r4c_overlap.py vs each reference).
cd "$(dirname "$0")"
python3 r3a_overlap.py heldout_fresh2.jsonl heldout_fresh2 > r3a_overlap_heldout_fresh2.out &
for r in gold_env_suite teacher_synth_env heldout_clean heldout_fresh; do
  python3 r4c_overlap.py heldout_fresh2.jsonl $r.jsonl heldout_fresh2_vs_$r > r4c_overlap_heldout_fresh2_vs_$r.out &
done
wait
