# Round 7 deviation: a third AR comparator, AR6e (written 2026-12-02, before its dev evaluation)

Written while `r6_train_ar6.py --L 88 --steps 4000 --save-steps 250,500,1000,1500,2000 --save ckpt/r6_ar6e`
was at step 100, before any AR6e checkpoint existed, before any round-7 model was trained and before any
model saw heldout_fresh4. This file is frozen (chmod 444) before the first AR6e dev evaluation.

## Why

`r6_ERRATA.md` §14 and §17: the AR6 comparator's checkpoint grid {2000, 3000, 4000} starts after its held-out
loss minimum, and its 56-token response block truncates 2.3% of training targets. `r7_selection_rule.md` §5
keeps AR6 s2000 and r2_ar8 (step 0) as the only comparator candidates and says "No AR is retrained", so round 7
as frozen would still not show that the best AR of this recipe was the baseline. This deviation closes that.
It can only make the bars harder for M4 and M5.

## What is trained

AR6e = the AR6 recipe (same code, data, sampler, seed 0, learning rate 1e-4, warmup 200, cosine over the
4000-step horizon, init r2_ar8) with two changes: response block 88 tokens (no truncated target) and
checkpoints at steps 250, 500, 1000, 1500, 2000. The run is stopped after the step-2000 checkpoint.

## Selection (dev only)

- Each of the five checkpoints is decoded with the constrained AR decoder, `copy_range`, 1 thread
  (`r7_eval.py --arms ar`), on heldout_clean and heldout_fresh.
- AR6e = the checkpoint with the most rows right on the 600 dev rows; on a tie the earlier step.
- Step 0 is r2_ar8 and AR6 s2000 is the registered checkpoint: both are already candidates of A\*.
  Their dev counts (415 and 398 of 600) are printed next to AR6e's. AR6e is evaluated on heldout_fresh4
  whatever its dev count is.

## Use on heldout_fresh4

- A\* stays as `r7_selection_rule.md` §5 defines it (the stronger of AR6 s2000 and r2_ar8); the verdicts of
  record of H7a, H7b and the call-row co-bars are against A\*.
- **A\*+** = the AR with the most rows right on all 300 heldout_fresh4 rows among A\* and AR6e (A\* on a tie).
- Every H7a / H7b / call-row verdict is computed a second time against A\*+ with the same integer rule
  (10 x rows right for the arm >= 9 x rows right for the comparator) and the same statistics
  (`r5e_primary_stats.py --ar <A*+ json>`).
- If A\*+ is AR6e and a verdict differs between A\* and A\*+, the report and the paper state the A\*+ verdict
  as the headline and the A\* verdict as "registered, against the weaker AR".
- The sha256 of the selected AR6e checkpoint and its dev counts are written into section 7 (run-time
  deviations) of `r7_prereg.md` before that file is frozen; the heldout_fresh4 guard is unchanged.
- AR6e is not used for the gold-structure (OS / OSW) arms or the secondaries: those keep A\*.

## Corrections (2026-12-02 14:38, before any AR6e dev evaluation; no eval_r7_*ar6e* file exists)

Found by the independent audit of 2026-12-02. The first version of this file (written 14:20 the same day, never committed) is the text above this heading, unchanged.

1. The opening paragraph is wrong where it says "before any round-7 model was trained". On 2026-11-27 chain A
   had already trained the M5F heads (`ckpt/r7_m5f_heads_s{1000,2000,3000}.pt`) and run 100 steps of the first
   M4 pilot before it was interrupted. True as written: no M4 or M5 checkpoint existed, and no model had seen
   heldout_fresh4.
2. "Use on heldout_fresh4", fifth bullet: the heldout_fresh4 guard (`r7_eval.prereg_binds`) accepts a checkpoint
   only if its sha256 is inside the `## 6. sha256` block of `r7_prereg.md`. The selected AR6e checkpoint's hash
   therefore goes into section 6 (written by `r7_make_prereg.py`), and section 7 records this deviation and the
   dev counts. The guard code is unchanged.
3. `r7_selection_rule.md` §5 says "No AR is retrained" and `r7_prereg_template.md` asks for the lead's sign-off
   on a deviation from the selection rule. This deviation was made by the assistant on the team's instruction of
   2026-12-02 to fix the audit's baseline-selection weakness; it is listed for the team in the prereg, section 7.
