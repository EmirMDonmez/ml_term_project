# Round 5 task E: selection rule (written 2026-10-17 17:55, BEFORE the selection runs)

Written before any of the new candidate runs (Task A checkpoints x Task B decoder configurations) and before
the MPS cost calibration. Only the development sets heldout_clean and heldout_fresh are used. heldout_fresh2 is
not read by any model or script in this task; the prereg only pins its hash.

## What was already known when this was written
- Task B's dev table for `ckpt/r3_diff8_s12000.pt`, i.e. every decoder candidate below on the round-3
  checkpoint (`eval_r5_r5b_final_*`).
- Task A's r4-decoder (S1/S2 plain contiguous) numbers for r3_s12000, r5_s2000 and r5_s4617.
- The round-4 PAD-layout numbers (RESULTS_r4.md).
These numbers were written before this rule. The new information is the other checkpoints combined with the
open/rerank decoders, and the MPS cost model.

## Candidate set
- Checkpoints (contiguous layout): `ckpt/r3_diff8_s12000.pt` (round-3 starting point), `ckpt/r5_diff8_s2000.pt`,
  `ckpt/r5_diff8_s4000.pt`, `ckpt/r5_diff8_s4617.pt` (Task A final), `ckpt/r5_diff8_p2aug_s4000.pt` (Task A's
  abandoned phase 2; included for completeness).
- Decoders at S=2: r5_decode `Dec5` with the r4 options `Opts(layout="contig", copy=True, num_mode="range")`,
  length head q=0.9, and every combination of truncation fix in {off, `open="copy", open_start="mask",
  open_prev="mask", open_where="tail"`} with rerank k in {1, 2, 4} (`rr_sig="align", rr_score="mix",
  rr_lam=2.0, rr_fwd_all=True` when k>1). That gives 6 decoders:
  `S2`, `S2_open-copy-mmt`, `S2_rr2-align-l2-smix-fa`, `S2_rr4-align-l2-smix-fa`,
  `S2_open-copy-mmt_rr2-align-l2-smix-fa`, `S2_open-copy-mmt_rr4-align-l2-smix-fa`.
- S=1 is reported for every checkpoint as `S1`. At S=1, open is a no-op and rerank needs S>=2, so the S=1 arm
  of any selected config is `S1` with the same checkpoint and options.
- Reference only, not selectable: the round-4 PAD-layout model `ckpt/r4_diff8_pad_s2739.pt` with its round-4
  primary decoder. The task lists it "as a reference", and its primary has already been tested once. It is shown
  in the table; if it would have won under the rule, that is reported as a note.
- Comparator for the ratios: constrained AR `ckpt/r2_ar8.pt` with cfg `copy_range`, re-run on both dev sets in
  this task (and checked against the existing round-4 files).

## Cost constraint (stated choice: the MPS forwards-equivalent advantage)
The CPU-engine constraint (engine-calibrated cost <= 1.0x constrained AR) is not usable at S=2. Even plain S2 on
the round-3 checkpoint costs 1/0.45 = 2.2x AR on t1b/cpu, so no S=2 candidate could meet it.

Eligibility condition: MPS forwards-equivalent advantage > 1.0, computed separately on each dev set and required
on both. It is computed as follows.
- `t_mps(B, L)` comes from a microbenchmark of our port on MPS, written in `r5e_mps_calib.py` and saved to
  `r5e_mps_calib.json`. It times one prefix-cached diffusion block forward of batch B over L positions, and one
  AR KV-cached chunk forward of k tokens (`t_ar(k)`), with the same kernels as `r5_bench`. Medians over
  repetitions, using real dev-set prompts as the prefix.
- Diffusion cost per row: the sum over its sequential rounds of `t_mps(batch, L_b)`. A plan round is
  (1, L_b); a rerank round is (n forwarded candidates, L_b).
- AR cost per row: the sum over its decode chunks of `t_ar(chunk)`. The chunks are the eval file's chunk list
  after the prefill, plus the forced lead.
- Advantage = mean AR cost / mean diffusion cost over the 300 rows, in units of one 1-token AR step.
The engine-calibrated CPU ratio (t1b/cpu) is reported for every candidate but does not gate selection.

## Objective and tie-breaks
1. Among eligible (checkpoint, S=2 decoder) pairs, choose the one with the highest **mean exact over the two dev
   sets at S=2**. That is the unweighted mean of heldout_clean exact and heldout_fresh exact (300 + 300 rows).
2. If the means are equal (same number of exact rows out of 600): choose the higher MPS advantage (mean of the two
   sets). If that ties, choose the higher engine t1b/cpu speedup. If that also ties, choose the configuration with
   fewer active flags, then the earlier checkpoint in the list above.
3. The selected configuration is reported at S=1 too: same checkpoint, decoder `S1`.
Selection uses dev point estimates only. The CIs are reported, and many candidates were compared, so the selected
dev numbers are optimistic.
