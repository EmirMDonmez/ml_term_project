# Round 6 pre-registration: TEMPLATE (not the prereg)

This is a fill-in skeleton for `r6_prereg.md` (r6_design.md §5.2 step 3). It is not frozen and has no authority.
The fresh3 guard (`r6_eval.py`, `r6_bench.py`, `r6_guarded.py`) accepts only a read-only file named `r6_prereg.md` that contains the `## 6. sha256` block (runbook step 10) with the fresh3 hash, never this file. Fill it in, save it as `r6_prereg.md`, then `chmod 444`.

## 1. Hashes
- heldout_fresh3 jsonl + src: copy them from `r6_selection_rule.md` §1.
- Checkpoints: `r2_ar8.pt` (6aa660d0…), `r5_diff8_s4000.pt` (c6d4441e…), and the selected `r6_ar6_sNNNN.pt`, `r6_m2_heads_sNNNN.pt`, `r6_m2ptr_sNNNN.pt`, `r6_m3_sNNNN.pt`.
- Code: `r6_*.py`, common.py, data.py, evaluate.py, constrained.py, r4_decode.py, r5_decode.py, r3_common.py, r4_constraints.py, r4_constrained_ar.py, r5e_primary.py, r5e_primary_stats.py, r4e_stats.py, r4e_report.py, r5_bench.py, kvcache.py, diffusion.py, engine_timing.json.

## 2. Selected configs
<!-- fill in: from the r6_selection_rule.md §2 criterion (hc+hf mean exact) -->

## 3. Comparator for H6a / H6b (user decision, r6_design.md Decisions D1)
<!-- r6_selection_rule.md says to repeat its §3 word for word. Paste it here; the summary below is only a reminder. -->
- Comparator = the **stronger of AR6 and r2_ar8 on heldout_fresh3** (higher exact; AR6 on a tie), both via `r4_constrained_ar.py --cfg copy_range`.
- H6a: PASS iff exact(M2) ≥ 0.9 × max(exact(AR6), exact(r2_ar8)). H6b: the same with exact(M3). Point estimate.
- `r5e_primary_stats.py --ar <stronger AR json>`. H6c, the OS arms and the secondaries keep AR6.

## 4. Bars, rules, ceilings, run order, secondaries, expected outcomes
<!-- fill in from r6_design.md §1 (H6c-d, the three-way rule, the decision table), §2.3 (no candidate pruning for M3),
     §5.3 (run order), §5.4-5.5 (secondaries with their bars), and the ceilings in r6_selection_rule.md -->
- Ceilings (data only, already measured): Grammar4 copy+range 292/300 = 0.9733 (OS subset 178/186 call rows); M3 words=True
  286/300 = 0.9533 (172/186), words=False 0.9400; OS ∩ M3-reachable 170 rows (`r6_eval.py --reach --split heldout_fresh3`).
- LR pilot (selection rule §2, "if dev loss diverges"): paste the user-confirmed reading and both pilot verdicts. The
  trainer's proposed reading: hc+hf mean loss at 0/100/200/300 steps; diverged iff non-finite, or final > curve minimum + 0.5.
- How `r6_report.py` applies the rules mechanically (check them against the text before freezing):
  - H6a / H6b: the D1 comparator above, point verdict, CIs and Holm-adjusted non-inferiority p printed next to it.
  - H6c-1 / H6c-2 / H6c-5: difference bars on paired per-row vectors (exact; struct_ok = `r4e_report.stage` is exact or
    "structure right, a value wrong", except that a row whose decoded structure equals gold but whose values could not
    be rendered (`render_failed`: empty M3 candidate list, no Viterbi path) counts as struct_ok and not exact),
    `r4e_stats.paired(...)["paired_diff_ci"]`. H6c-3 / H6c-3w / H6c-4 and the referenced secondaries: ratio bars,
    `["ratio_ci"]`, comparator AR6 (AR6|OS on the OS subset; H6c-4 on OS ∩ M3-reachable).
  - Every quantity is computed on one fixed row set (all 300 rows, or the OS subset); two arms on different row sets
    stop the report. H6a/H6b are "missing" unless both AR files are loaded and cover the same rows.
  - holds = point clears the bar and the CI lower bound clears bar − 0.05; fails = CI upper bound < bar; else inconclusive.
  - Decision table rows in order, first match; a row that cannot be decided because a cell it needs is inconclusive
    gives "inconclusive". M3 uses H6c-4 in the H6c-3 column and has no width column.

## 5. Run order on heldout_fresh3 (CPU; the guard needs this file frozen first)
<!-- replace NNNN and the AR json names.  Every model run below goes through a fresh3 guard: r6_eval.py and r6_bench.py
     check r6_prereg.md themselves; the one r4_constrained_ar.py run (copy_range+vr) is launched via r6_guarded.py.
     r4_constrained_ar.py and r5e_primary.py have no guard of their own and are never called directly on fresh3;
     their copy_range / copy_appear / M1 outputs come from r6_eval's ar and m1 arms (identical: test_r6 check 24).
     r5e_primary_stats.py and r6_report.py read eval files only and load no model. -->
1. `r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6 --threads 1 --tag r6p`,
   and the same with `--ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8` (copy_range). The stronger of the two (D1) is `<AR>`.
2. `r6_eval.py --split heldout_fresh3 --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r6p --ar-ref <AR>`.
3. `r6_eval.py --split heldout_fresh3 --arms m2,m3 --m2-heads ckpt/r6_m2_heads_sNNNN.pt --m3-ckpt ckpt/r6_m3_sNNNN.pt --tail T --threads 4 --tag r6p --ar-ref <AR>`.
4. `r5e_primary_stats.py --ar <AR> --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary.json`
   (then chmod 444); continuity: the same with the other AR, `--out r6_primary_vs_other.json`; M1 reference `--out r6_m1_ref.json`.
5. Secondaries: `r6_eval.py --split heldout_fresh3 --arms m2p,m2ptr,m2lang,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,fact ...`;
   AR|OS: `r6_eval.py --arms os_ar --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6` and `--ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8`.
   Language secondaries: `r6_eval.py --arms ar --ar-cfg copy_appear --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6_copy_appear`;
   `r6_guarded.py r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range+vr --threads 1 --ckpt ckpt/r6_ar6_sNNNN.pt --tag r6p_ar6_fresh3`.
6. `r6_report.py --tag r6p --file ar6=eval_r6_r6p_ar6.json --file r2_ar8=eval_r6_r6p_r2_ar8.json --file "ar6_copy_range_vr=eval_r6p_ar6_fresh3_copy_range+vr_SNone.json" --split heldout_fresh3 --overlap r3a_overlap_heldout_fresh3.json --out RESULTS_r6_tables.md --json r6_verdicts.json`.
7. Speed: `r6_bench.py` (cpu1 / mps / cpu4), M2 and M3 factories, `--ar-ckpt ckpt/r6_ar6_sNNNN.pt`, `--ref car_copy_range=eval_r6_r6p_ar6.json`.
