# Round 7 pre-registration: TEMPLATE (not the prereg)

This is a fill-in skeleton for `r7_prereg.md` (r7_design.md §5.2 step 3). It is not frozen and has no authority.
The fresh4 guard (`r7_eval.py`, `r7_bench.py`, `r7_guarded.py`) accepts only a read-only file named exactly `r7_prereg.md` whose sha256 block (section 6 below) contains the hash of `data_dl/diffsan/heldout_fresh4.jsonl`. It never accepts this file or `r7_selection_rule.md`.
To use: copy to `r7_prereg.md`, replace every `<…>` and every HTML comment, check that no `<` placeholder is left (`grep -n '<' r7_prereg.md`), then `chmod 444 r7_prereg.md`.
The fresh4 hashes are left out of this template on purpose, so that an unfilled copy cannot pass the guard.

Written <date and time>, after dev selection and before any model produced an output on heldout_fresh4.
Design: `r7_design.md` (sha256 <hash at freeze time>). Rule: `r7_selection_rule.md` (sha256 <hash>, chmod 444 since 2026-11-26).

## 1. Test set, comparator, call-row co-bar

<!-- Paste r7_selection_rule.md §1 (frozen test set, composition, ceilings, always-refuse floor, use of the test sets),
     §5 (comparator rule) and §6 (call-row co-bar and floor) here, word for word. -->

- `r7_eval.py --reach --split heldout_fresh4` (data only) on the frozen file: OS rows <178>/186; M3-reachable <172>/186; OS ∩ reachable <n>; rows with a format-string slot <n>; reordered two-call rows <7>/18; set (b) of H7c-5 has <n> rows.
- `common.py` sha256 now <db79c074…> (with the fresh4 branch) against cba12ccd… in `r6_prereg.md`.

## 2. Selected configurations and rule verdicts

<!-- From r7_selection_rule.md §2-§4. Paste the log line of each verdict. Nothing here may come from fresh4. -->

| Arm | Pilots (γ 1.0 / γ 0.1 at 1e-4; at 5e-5 if run) | γ | lr | Extension verdict (E_all, E_hc, E_hf at 3000 and 4000) | Selected checkpoint | Knob | hc + hf exact of every candidate |
|---|---|---|---|---|---|---|---|
| M4 seed 0 | <DIVERGED / ok, with LH, LT, FX, PX at 0/100/200/300> | <γ> | <lr> | <RERUN / no> | `ckpt/<file>` | `wsrc` = <top / marg> | <six or fourteen numbers> |
| M5 | <…> | <γ> | <lr> | <RERUN / no> | `ckpt/<file>` | `score` = <sum / norm> | <…> |
| M5F heads | — | — | — | — | `ckpt/r7_m5f_heads_s<NNNN>.pt` | `score` = sum | <three numbers> |

- M4W, M4P, M4-PoE: M4's checkpoint. M4-K2: `k2` = <sum / mean> (<two numbers>). M4P\*: `ckpt/<file>` (<numbers>). M5-2F: M5's checkpoint and `score`.
- Fixed references: as `r7_selection_rule.md` §7 (M1 configs S1 and S2_rr4-align-l2-smix-fa; M2 tail 0).
- For reference only, not a selection input: hc + hf exact of r2_ar8 <0.692>, AR6 <0.663>, M3 <0.605>, M2 <0.490>.
- The γ not chosen was not trained.
- **M4 seeds 1 and 2** use the row "M4 seed 0" unchanged (γ, lr, horizon, selected step, `wsrc`). They are trained and evaluated **after** the primary fresh4 run of §5 step 1–4. They have no selection, cannot replace seed 0 and cannot change any verdict. Their checkpoint hashes do not exist yet; they are written to `r7_prereg_addendum.md` before their fresh4 evaluation.

## 3. Hypotheses, bars and rules

<!-- Paste from r7_design.md, word for word: §1.1 (hypothesis table, always-refuse floor, statistics, H7c table with the
     two verdict-free continuity ratios, H7c-5 row sets, H7e lifts L1-L9, named quantities, secondaries), §1.2 (three-way
     rule, four-way labels with sentences, minimum detectable gap, lift rule), §1.3 (value-path condition V and both
     claim tables), §1.4 (both decision tables), §5.5 (pooled analysis), §5.6 (speed: three accountings and claims). -->

Summary of what must be in this section (the pasted text is the registration; this list is a reminder):
- **H7a / H7b:** exact ≥ 0.9 × exact(A\*) on all 300 rows; point verdict with the four-way label; Holm over {M4, M5}.
- **H7a-call / H7b-call:** the same on the 186 call rows with the same A\*; co-reported secondary verdict.
- **H7c:** H7c-1 (struct_acc diff ≥ −0.05 against A\*), H7c-2′ (M4|OSWs / A\*|OSW ≥ 0.9, same oracle), H7c-3, H7c-3w, H7c-4 (against A\*|OS), H7c-5 (M4 − M4P ≥ 0 on row sets (a) and (b)), H7c-6 (M3 against A\* on all rows and on call rows; pooled estimate). Three-way rule with slack 0.05.
- **H7e:** lifts L1–L9, lift rule (CI excludes 0).
- **H7d:** S1 decode-only, S2 prefill + decode, S3 engine model + measured head / host time (least favourable logits variant), each with the bar "CI lower bound of AR / arm > 1" on cpu1 for M4 and M5; all three printed side by side for every arm and device; the AR's forced lead token is in the prefill.
- **Claim tables** of §1.3 for M4 (with the value-path condition V) and M5; the always-refuse sentence.
- **Decision tables** of §1.4 for M4 and M5.
- **Secondaries with the A\* bar and its call-row co-verdict:** M4W, M4P, M4-PoE, M4-K2, M5F, M5-2F, x_m3_pad. Sensitivity rows without a bar: M4P\*, `m4p_pruned`, `m3pruned`, both ARs with `copy_range+vr`, the `_oco` and `_canon` diagnostics, M4 seeds 1–2.
- How `r7_report.py` applies the rules mechanically (check against the text before freezing): point verdicts on integer row counts; every quantity on one fixed row set; "missing" unless both AR files are loaded and cover the same rows; first matching decision-table row, "inconclusive" when the first undecided row rests on an inconclusive cell.

## 4. Conventions and statements

<!-- Paste r7_design.md §1.6 (a)-(d) word for word, then keep every statement below. -->

- **Call order.** M4 and M5 are trained and decoded in tool-list order. Gold-structure arms of the frozen fills run in gold order. M2, M5F and x_m3_pad decode reordered two-call rows (7 on fresh4) in an order their trunk never trained on; each is a lower bound and is printed with its oracle-call-order upper bound.
- **Oracles.** A ratio against an AR carries a verdict only when both sides have the same oracle (none; gold structure; gold structure + gold token widths of the copy-string slots).
- **Head.** M4, M4W, M4P, M4-PoE and M4-K2 use the round-7 head (enum scorer with a query path, width head with a count readout; 995,861 parameters). M3, M2, M2P and M2-ptr use the round-6 head and were not retrained. Comparisons across the two include the head change.
- **M4 against M5 is descriptive**, not a controlled comparison (init lineage, r5_aug exposure, head).
- **x_m3_pad** is the literal reading of option 2 and uses two trunks; it is a labelled secondary and cannot be a headline.
- **An H7a pass without the value-path condition** is reported as a head / pointer pass, not a diffusion pass. **An all-row pass with a call-row fail** is reported as a pass carried by refusal decisions.
- **Comparator.** r2_ar8 is step 0 of the AR6 recipe; no AR was retrained; whether an AR checkpoint between step 0 and step 2000 would be stronger is untested.
- **fresh3.** No model was or will be run on heldout_fresh3 in round 7. The pooled analysis re-reads the existing round-6 files (300-row arms: tag `r6p`; OS arms: tag `r6fix`).
- **Power.** <paste the minimum-detectable-gap sentence of §1.2>.

## 5. Run order on heldout_fresh4 (CPU for evals; the guard needs this file frozen first)

<!-- Replace the checkpoint names. Every model run on fresh4 goes through r7_eval.py, r7_bench.py or r7_guarded.py.
     r5e_primary_stats.py and r7_report.py read eval files only and load no model. Use the final CLI of r7_RUNBOOK.md. -->

1. `r7_eval.py --split heldout_fresh4 --arms ar --ar-ckpt ckpt/r6_ar6_s2000.pt --ar-name ar6 --threads 1 --tag r7p`, and the same with `--ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8`. A\* = the one with the higher exact, AR6 on a tie: `<A*>`.
2. `r7_eval.py --split heldout_fresh4 --arms m1,m2,m3 … --tag r7p` (references).
3. `r7_eval.py --split heldout_fresh4 --arms m4,m5 --m4-ckpt ckpt/<file> --wsrc <knob> --m5-ckpt ckpt/<file> --score <knob> --threads 4 --tag r7p`.
4. `r7_report.py --tag r7p --json r7_primary_verdicts.json`, then `chmod 444 r7_primary_verdicts.json`: the H7a / H7b point verdicts by the integer rule (10 × right ≥ 9 × right of A\*) and their call-row co-verdicts, from the files of steps 1–3. **This file is the verdict of record.** Then
   `r5e_primary_stats.py --ar <A* json> --diff M4=eval_r7_r7p_m4.json --diff M5=eval_r7_r7p_m5.json --prereg r7_prereg.md --out r7_primary.json`, then `chmod 444 r7_primary.json`; the same with the other AR (`--out r7_primary_vs_other.json`); references (`--out r7_refs.json`).
   `r7_primary.json` holds the statistics; its `verdict` / `pass_point` fields are a float comparison that can differ from the integer rule when 10 × right = 9 × right of A\* exactly.
   **The primary result is fixed at this point.**
5. Secondaries, OS arms and controls (r7_design.md §5.4), tag `r7p`; `r7_guarded.py r4_constrained_ar.py --split heldout_fresh4 --cfg copy_range+vr …` for both ARs.
6. `r7_report.py --tag r7p … --out RESULTS_r7_tables.md --json r7_verdicts.json` (all-row and call-row verdicts, floor, decision tables, lifts, pooled analysis).
7. **Only now:** train M4 seeds 1 and 2 [MPS, one at a time], evaluate them on heldout_clean + heldout_fresh at the selected step, write their hashes to `r7_prereg_addendum.md`, then `r7_eval.py --split heldout_fresh4 --arms m4 … --tag r7p_seed1` / `r7p_seed2` → `RESULTS_r7_seeds.md`. Steps 1–6 are not rerun.
8. heldout_fresh2, labelled SEEN, tag `r7s2`, new arms only → `RESULTS_r7_tables_fresh2_SEEN.md`.
9. Speed on an idle machine, one leg at a time: `r7_bench.py` (cpu1, cpu4, mps) for m4, m4w, m4p, m4k2, m5, m5_2f, `--ar-ckpt <A* checkpoint>`, `--ref` to the `r7p` eval files. A leg whose 1-minute load average at start is above 2.0 is repeated under a new tag.

## 6. sha256

<!-- One line per file: "<sha256>  <path>". The guard reads this block. It must contain, at least:
     data_dl/diffsan/heldout_fresh4.jsonl and experiments/diffsan/heldout_fresh4_src.py (from r7_selection_rule.md §1);
     every checkpoint named in §2 and in r7_selection_rule.md §7;
     r7_common.py, r7_train.py, r7_train_heads.py, r7_decode.py, r7_eval.py, r7_guarded.py, r7_report.py, r7_bench.py,
     test_r7.py, r7_selection_rule.md, r7_dev_facts.md, r7_design.md;
     the round-6 and earlier files of r7_selection_rule.md §7 (explain any hash that differs from that list);
     common.py, constrained.py, r4_decode.py, r5_decode.py, r3_common.py, r4_constraints.py, r5e_primary.py,
     r4e_report.py, kvcache.py, diffusion.py, r4_train.py, r5_train.py, r2_train.py. -->

<sha256 lines>

## 7. Recorded before the run (not bars)

- **Zero-training dev numbers** (`r7_dev_facts.md`, hc + hf): <x_m3_pad and x_m3_pad_oco; os_m2 / osw_m2 / os_m5f against their `_canon` variants; osw_ar6, osw_r2_ar8, osws_m3, osws_m2p, osws_m2, osws_unif>.
- **Dev numbers of the selected arms** (hc + hf, all rows and call rows): <M4, M4W, M4P, M4-PoE, M4-K2, M5, M5-2F, M5F against r2_ar8 and AR6>.
- **Priors:** <paste r7_design.md §1.5, revised only with dev numbers and with the date of the revision>.
- **Training facts:** <steps, wall-clock, final L_head and L_tok, L_tok on reordered rows at the selected step, gradient norms; whether any run was repeated and why>.
- **Deviations from `r7_design.md` or `r7_selection_rule.md`:** <none, or a dated list; a deviation from the selection rule needs the lead's sign-off written here>.
