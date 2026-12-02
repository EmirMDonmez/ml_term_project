# Numbers in `report.tex`, each with its source

Paths are relative to the repository root. `E/` = `experiments/diffsan/`. "ERRATA tables" =
`E/RESULTS_r6_tables_ERRATA.md`; "errata tables 2" = `E/r6_errata_tables.md`; "audit" = `E/r6_ERRATA.md`.
`main.tex:N` = line N of `paper/main.tex`. No model was run for this report; every value is read from a stored
file, except the rows of the last section. Where an audit corrected a reading, the audit's value is used. No heldout_fresh4 (round-7 test) number appears in the report; the AR6e values come from the round-7 deviation `E/r7_ar6e_rule.md`, on the development sets and the seen heldout_fresh3 only.

## Table I (heldout_fresh3, 300 rows)

| Cell | Value | Source |
|---|---|---|
| Row label "Original AR SAN" and its table note | released Needle 3 weights, 8-layer subnetwork, 2,000 AR fine-tuning steps on our data | `E/PAPER_NUMBERS.md` "Setting" (`ckpt/r2_ar8.pt`); `E/r6_design.md` §4. The released 20-layer engine was not run on heldout_fresh3 (no such file in `E/`) |
| Original AR SAN (`r2_ar8`): exact | 0.533 | `E/r6_primary.json` `results.M3.ar_exact` (0.5333); ERRATA tables, "Primary", row `r2_ar8` |
| Original AR SAN: call-row exact | 0.516 | ERRATA tables, "Call rows / refusal rows vs the D1 comparator", row `r2_ar8` |
| Original AR SAN: forwards/row | 5.24 | ERRATA tables, "Primary", row `r2_ar8`, `fwd/row` 5.240 |
| AR6: exact, ratio | 0.517, 0.969 | ERRATA tables, "Primary", row `ar6`, columns `exact` and `/ r2_ar8` |
| AR6: call-row exact, forwards/row | 0.505, 5.46 | ERRATA tables, call-row table row `ar6`; "Primary" `fwd/row` 5.457 |
| AR6: ms per request | 282 | errata tables 2, "Speed", row `m3 cpu1`, "prefill + decode (AR vs arm ms)" = 282 vs 205. Raw: `E/r5_bench_r6b_m3_cpu1.json` `summary.car_copy_range`: `prefill_ms_row` 201.1 + `decode_ms_row` 80.5 (`ar_ckpt` = `r6_ar6_s2000.pt`, hence the dagger note) |
| M1 S=1: exact, ratio [CI] | 0.327, 0.613 [0.520, 0.711] | `E/r6_m1_ref.json` `results.M1_S1`: `diff_exact` 0.3267, `ratio` 0.6125, `ratio_ci` [0.52, 0.7105] |
| M1 S=2: exact, ratio [CI] | 0.363, 0.681 [0.590, 0.776] | `E/r6_m1_ref.json` `results.M1_S2`: 0.3633, 0.68125, [0.5901, 0.7764] |
| M1: call-row exact | 0.156, 0.226 | ERRATA tables, call-row table, rows `m1_S1`, `m1_S2` |
| M1: forwards/row | 0.75, 1.51 | ERRATA tables, "Primary", `fwd/row` 0.753, 1.507 |
| M1: ms | n/a | not benchmarked on heldout_fresh3 (only `E/r5_bench_r6b_{m2,m3}_*.json` exist) |
| M2: exact, ratio [CI] | 0.353, 0.662 [0.573, 0.757] | `E/r6_primary.json` `results.M2`: `diff_exact` 0.3533, `ratio` 0.6625, `ratio_ci` [0.5731, 0.7568] |
| M2: call-row exact, forwards/row | 0.204, 0.61 | ERRATA tables, call-row table row `m2`; "Primary" `fwd/row` 0.613 |
| M2: ms per request | 226 | errata tables 2, "Speed", row `m2 cpu1`: 283 vs 226. Raw: `E/r5_bench_r6b_m2_cpu1.json` `summary.m2_S1`: 202.8 + 23.0 |
| M3: exact, ratio [CI] | 0.487, 0.913 [0.812, 1.021] | `E/r6_primary.json` `results.M3`: `diff_exact` 0.4867, `ratio` 0.9125, `ratio_ci` [0.8125, 1.0208] |
| M3: call-row exact, forwards/row | 0.398, 0 | ERRATA tables, call-row table row `m3`; "Primary" `fwd/row` 0.000 |
| M3: ms per request | 205 | errata tables 2, "Speed", row `m3 cpu1`: 282 vs 205. Raw: `E/r5_bench_r6b_m3_cpu1.json` `summary.m3_S1`: 200.5 + 4.4 |
| Always refuse: exact, ratio, call rows | 0.380, 0.713, 0.000 | ERRATA tables, call-row table, row "always refuse" ("all rows: 0.380, / r2_ar8 0.713"); audit §10 |
| Note: 186 call rows | 186 | ERRATA tables, call-row table header ("call rows (n 186)"); `E/r6_selection_rule.md:16` |
| Note: prompt pass about 201 ms | 201 | audit §13, "Prefill per row: 201 ms on cpu1" |
| Note: mean over 64 rows | 64 | `E/r5_bench_r6b_*_cpu1.json` `summary.rows` |

## Fig. 1 (`fig_ratio.pdf`, made by `make_figure.py`; values in `fig_ratio_numbers.json`)

| Point | Value | Source |
|---|---|---|
| Round 3, S=1 / S=2 | 0.626 [0.550, 0.705] / 0.649 [0.575, 0.726] | `E/r3_primary.json` `results["S=1"|"S=2"].ratio_vs_constrained_AR`, `ratio_ci95` |
| Round 4, S=1 / S=2 | 0.688 [0.616, 0.761] / 0.782 [0.713, 0.852] | `E/r4_primary.json` `results.S1|S2.ratio`, `ratio_ci` |
| Round 5, S=1 / S=2 | 0.538 [0.459, 0.619] / 0.620 [0.538, 0.702] | `E/r5_primary.json` `results.S1|S2.ratio`, `ratio_ci` |
| Round 6, M1 S=1 / S=2 | 0.613 / 0.681 with CIs | `E/r6_m1_ref.json` |
| Round 6, M2 / M3 | 0.662 / 0.913 with CIs | `E/r6_primary.json` |
| Always-refuse segments | 0.540, 0.564, 0.620, 0.713 | (rows with empty `gold_calls` / n) in `data_dl/diffsan/heldout_{clean,fresh,fresh2,fresh3}.jsonl` = 114/300 = 0.380 each, divided by the round's AR exact (0.703, 0.673, 0.613, 0.533). The round-6 value equals the audit's 0.713 (asserted in the script) |

## Abstract and Introduction

| Number | Source |
|---|---|
| 8-layer subnetwork, 52.2M parameters | `main.tex:119`; `E/r6_design.md` §4 (52,154,848) |
| Bar of 90% of AR exact match | `E/r6_primary.json` `bar` 0.9; `E/r6_prereg.md` §3 |
| Second-to-last test set (round 5): 0.330 and 0.380 against 0.613 | `E/r5_primary.json` `results.S1|S2.diff_exact`, `ar_exact`; `E/PAPER_NUMBERS.md`, row "5 (prereg, final)" |
| Final test set (round 6): M1 and M2 0.327 to 0.363 against 0.533 | `E/r6_m1_ref.json` (M1_S1 0.3267, M1_S2 0.3633, `ar_exact`); `E/r6_primary.json` `results.M2.diff_exact` 0.3533 |
| Always refusing scores 0.380 | ERRATA tables, row "always refuse"; audit §10 |
| M3 0.487, ratio 0.913, CI [0.812, 1.021] | `E/r6_primary.json` `results.M3` |
| "clears the bar by two rows" | audit §10 ("146 against 144.0"); errata tables 2, "as scored": H6b margin +2.0 |
| "not statistically established" | `E/r6_primary.json` `results.M3.noninf_p_one_sided` 0.4085; audit §16 |
| M3 at 0.77 of AR on call rows | ERRATA tables, call-row table, row `m3`: 0.771 [0.637, 0.922] |
| About 1.3x and 1.2x per request, one CPU thread | errata tables 2, "Speed", column "same, AR lead removed": `m3 cpu1` 1.32x, `m2 cpu1` 1.21x (as run 1.38x, 1.25x) |
| Decode-only 16x and 3x | same table, column "decode-only, AR lead removed (est.)", `cpu1`: M3 15.96x, M2 3.05x (as run 18.49x, 3.52x) |
| Needle 3 has 20 layers | `main.tex:72`, `main.tex:119` |
| "about five forwards per request" for constrained AR | ERRATA tables, "Primary": `r2_ar8` 5.240, `ar6` 5.457 (fresh3); `E/PAPER_NUMBERS.md` / `main.tex:174`: 4.72 (fresh2) |
| Six rounds | rounds 1-5 `E/PAPER_NUMBERS.md` "Accuracy, by round"; round 6 `E/r6_design.md` |

## Background

| Number | Source |
|---|---|
| Base paper: validation loss 0.47 nats higher at equal depth; 0.006 nats at equal parameters; QK normalisation; context-grounded vs recall | `main.tex:91` (summary of arXiv:2607.18363, written by the team); the wording in the report is a paraphrase, not a quotation |
| Needle 3: 20 layers, width 768, 8,192 pieces | `main.tex:119`; `paper/notes/method_notes.md` §1.1 |
| MLP 25,600 parameters per layer, attention 1.8M | `main.tex:91`; `paper/notes/method_notes.md` (25,600 vs 1,796,544) |
| Engram at five layers, last two or three token ids | `main.tex:91`; `paper/notes/method_notes.md` §1.1 (engram layers 3, 7, 11, 15, 19) |

## Methodology and Contribution

| Number | Source |
|---|---|
| Layers 0, 4, 6, 9, 11, 14, 16, 19; 52.2M parameters, 28.3M engram | `main.tex:119`; `E/PAPER_NUMBERS.md` "Setting" |
| Blocks: residual, pre-normalised attention, normalised queries and keys | `paper/notes/method_notes.md` §1.1 (Block: `x + ... Attn(norm0 x)`; Attention: QK-RMSNorm) |
| Baseline fine-tuned for 2,000 AR steps | `E/PAPER_NUMBERS.md` "Setting" (`ckpt/r2_ar8.pt`); `E/r6_design.md` §4 |
| Length head 0.23M parameters | `main.tex:141`; `E/r6_design.md` §0 (LenHead 0.231M) |
| M1: 16,000 diffusion steps after 2,000 AR steps | `main.tex:138`; `E/r6_design.md` §4 ("r2_ar8 -> +16,000 diffusion") |
| One or two calls; keys in schema order | `main.tex:150`; `E/r6_design.md` §2.3 |
| S=2: four candidate structures in one batched forward | `main.tex:165` (k = 4); config name `S2_rr4-...` in `E/r6_prereg.md` §2 |
| M2 heads 0.73M parameters; number of calls 0, 1 or 2 | `E/r6_design.md` §2.2 (733,715; `ncalls` Linear(256,3)) |
| M3 heads 0.86M parameters | `E/r6_design.md` §2.2 (856,579) |
| M3 trunk fine-tuned for 4,000 steps from the AR weights | `E/r6_design.md` §3.5; `E/r6_prereg.md` §2 (`r6_m3_s4000.pt`) |
| M3: no decode forward | ERRATA tables, "Primary", `m3` `fwd/row` 0.000; `E/r6_design.md` §3.1 |
| Four test sets with no template overlap with training | `main.tex:182` (first three); `E/r6_selection_rule.md` "Phrasing" bullet (fresh3: 0 masked-template matches) |

## Experimental Setup

| Number | Source |
|---|---|
| Training pool 8,984 rows; 8,728 from round 3 on, after 256 became a development split; six environments, five tools each | `main.tex:138`, `main.tex:182`; `E/r6_design.md` §4, row "Train data" (`r2_ar8` trained on 8,984) |
| Structure accuracy: refusal decision, tools and argument keys right | `E/r6_design.md` §1 (struct_ok: refusal decision, tool-name multiset, per-call key sets) |
| 8,447 value-substituted variants | `E/r6_design.md` §2.6 (`cache/r5_aug.pt` (8,447)) |
| 300 rows per test set: 168 single-call, 18 two-call, 114 refusal | `main.tex:182`; `E/r6_selection_rule.md:16` (fresh3: 6 x (28 + 3 + 19)) |
| Comparator = stronger AR on the test set = the 2,000-step AR model | `E/r6_prereg.md` §3; ERRATA tables, "H6a / H6b": "Comparator (D1): r2_ar8" |
| Bar: exact >= 0.9 x AR, point estimate | `E/r6_prereg.md` §3 |
| 95% paired percentile bootstrap, 10,000 resamples | `E/r6_primary.json` `bootstrap` (B 10000, "paired percentile") |
| Apple M3 Max, 16 cores, 48 GB, PyTorch 2.12.1, fp32 | `main.tex:196`; `E/r5_bench_r6b_*.json` `summary.dtype` float32; `sysctl` on the machine (M3 Max, 16 CPUs, 48 GB); `torch.__version__` in `.venv-torch` |
| Round-6 accuracy runs on CPU | `E/r6_eval.py:200,472` (`device=cpu`) |
| 64 evenly spaced rows, batch 1, median of 5 repetitions | `E/r6_design.md` §5.6; bench `summary.rows` 64, `reps` 5 |

## Results

| Number | Source |
|---|---|
| All six registered comparisons of rounds 3-5 failed | `E/PAPER_NUMBERS.md` "Accuracy, by round" (rounds 3, 4, 5: FAIL) |
| Copy/range constraints: +4.7 points [2.3, 7.3] for S=2 diffusion, AR unchanged | `main.tex:253` (pre-listed round-4 comparison on heldout_fresh, S=2) |
| Round 5: 0.330, 0.380, 0.613; ratios 0.538 [0.459, 0.619], 0.620 [0.538, 0.702] | `E/r5_primary.json`; `E/PAPER_NUMBERS.md` |
| Wrong tool 34 vs 16 rows; calls/keys wrong 24 vs 2 | `E/PAPER_NUMBERS.md` "Where rows are lost, S=2 vs AR" |
| Round-5 S=2 score equals the always-refuse score | 0.380 (`E/r5_primary.json`) = 114/300 (`data_dl/diffsan/heldout_fresh2.jsonl`; `fig_ratio_numbers.json`) |
| Reference block length: 0.68 of AR on call rows | `E/PAPER_NUMBERS.md`, "UB: oracle length, gold call rows only (186)": 0.409 vs 0.602 |
| Original AR 0.533 [0.477, 0.590] | `E/r6_primary.json` `results.M3.ar_exact`, `ar_exact_ci` |
| AR6 0.517 | ERRATA tables, "Primary" |
| M1 0.327 and 0.363 | `E/r6_m1_ref.json` |
| M2 0.353 against a bar of 0.480 | ERRATA tables, "H6a / H6b" row H6a |
| Structure accuracy 0.550 (M1 S=2), 0.577 (M2), 0.637 (AR6), 0.683 (M3), 0.633 (original AR) | ERRATA tables, "Primary", column `struct_acc` |
| Width head: 0.19 of text-value widths right (constant guess 0.18); 0.99 on the 256 dev rows, whose values all occur in training | `E/audit_width.out` (script `E/audit_width.py`): fresh3 copy slots 20/104, constant width 4 19/104; dev text slots 168/170, 170/170 values seen in training; all dev slots 368/383 = `E/progress.log` width_acc 0.9608 |
| Reference structure (178 call rows the grammar can express): M2 0.449 vs AR6 0.747; original AR 0.753 | ERRATA tables, "Oracle structure (OS subset)", rows `os_m2`, `os_ar6`, `os_r2_ar8`; subset defined in `E/r6_design.md` §5.4; AR6 is the registered comparator of the oracle arms (`E/r6_prereg.md` §3) |
| Plus reference text widths for both: M2 0.646, AR6 0.831, ratio 0.78 [0.704, 0.850]; every width given: M2 0.725 | `E/eval_r6_r6fix_osws_m2.json` (115/178), `E/eval_r6_r6fix_osw_ar6.json` (148/178), `E/eval_r6_r6fix_osw_m2.json` (129/178); `r4e_stats.paired`. The `osws` arm keeps M2's own widths for enumeration and number slots ("M2's value stage", not the fill alone) |
| Pointers on the same frozen states: 0.417; gain 6.3 points [2.0, 10.7] | ERRATA tables, "Primary" row `m2p`; H6c-5 row (+0.063 [0.020, 0.107]) |
| Reference structure and widths for both: +5.6 points [-1.7, 12.9] | ERRATA tables, "Post hoc", row "M2P|OSW - M2|OSW" (+0.056 [-0.017, 0.129]) |
| M3 0.487 = 146 rows; bar 144 | errata tables 2, "as scored" (M3 146); audit §10 (144.0) |
| Ratio CI [0.812, 1.021]; non-inferiority p = 0.41 | `E/r6_primary.json` `results.M3.ratio_ci`, `noninf_p_one_sided` 0.4085 |
| Refusal rows: M3 0.632 vs AR 0.561 | ERRATA tables, call-row table, rows `m3`, `r2_ar8` (refusal rows, n 114) |
| Call rows: 0.398 vs 0.516, ratio 0.77 [0.637, 0.922] | same table |
| Pooled 1,200 rows: 0.892 [0.852, 0.932]; which sets were dev / seen | errata tables 2, "H6b per hand-written set and pooled"; audit §16 |
| M3 values with reference structure: 0.567 vs 0.747 (AR6) | ERRATA tables, "Oracle structure", rows `os_m3`, `os_ar6` |
| Always refuse 0.380; 114 of 300 refusal rows | ERRATA tables, row "always refuse"; `E/r6_selection_rule.md:16` |
| M2 and both M1 below the floor | audit §10 (0.353, 0.363, 0.327 < 0.380) |
| 0.16 to 0.23 on call rows | ERRATA tables, call-row table: 0.156 (M1 S=1), 0.204 (M2), 0.226 (M1 S=2) |
| Forwards per row (Table I): M3 0, M2 0.61, AR 5.24 | ERRATA tables, "Primary" |
| Decode-only: M3 18.5x [15.6, 21.4]; M2 3.5x [3.0, 4.1] | errata tables 2, "Speed", `cpu1` rows: 18.49 [15.56, 21.35], 3.52 [3.04, 4.10] |
| Per request: M3 1.38x [1.31, 1.44]; M2 1.25x [1.21, 1.30] (the ms values are in Table I) | same table, column "prefill + decode" |
| (README only) Four threads: 1.45x and 1.29x, as run 1.51x and 1.35x | same table, `cpu4` rows; `E/r6_errata_numbers.json` `speed.m3_cpu4` / `speed.m2_cpu4` |
| AR's extra benchmark forward removed: 16.0x and 3.0x decode-only, 1.32x and 1.21x per request (estimates) | same table, columns "decode-only, AR lead removed (est.)" (15.96x, 3.05x; 3.05 is 3.047 rounded) and "same, AR lead removed", `cpu1`; audit §22 |
| Engine cost model: M2 1.01x without the AR's extra forward (as run 1.10x [0.96, 1.31]) | same table, columns "engine, lead removed" (1.01x [0.88, 1.19]) and "engine t1b/cpu"; audit §13, §22. README also: engine + head 0.74x [0.65, 0.85] |
| (README only) M1, round 5, one CPU thread, decode-only as run: 3.23x and 0.81x; GPU 4.94x / 1.92x decode-only, 2.8x / 1.6x per request | `E/PAPER_NUMBERS.md`, "CPU repeat on a quieter machine"; `E/r5_bench_r5e_bench_fresh2_mps.json` summary (prefill + decode ms: AR 114.55 + 528.74, S=1 120.30 + 107.01, S=2 117.80 + 275.70) |
| M1, round 5, engine cost model: 0.61x and 0.12x without the AR's extra forward (as run 0.67x, 0.13x) | `E/r5_bench_r5e_bench_fresh2_rep_cpu1.json`, engine t1b/cpu per row: as run 0.673 [0.565, 0.786] and 0.134 [0.113, 0.157]; minus one 1-position engine forward (1.976 ms, `E/engine_timing.json`) per AR row: 0.605 and 0.121; `E/AUDIT_20261202.md` defect 29 |

## Discussion

| Number | Source |
|---|---|
| "three retraining rounds did not close the gap" | rounds 3, 4, 5 in `E/PAPER_NUMBERS.md` "Accuracy, by round" |
| M3 gives AR-level structure | ERRATA tables, H6c-2 row for M3: +0.047 [0.003, 0.090], holds |
| Whole-request gains 1.2x to 1.4x, one CPU thread | errata tables 2, "Speed", `cpu1` rows: 1.21x (M2, lead removed) to 1.38x (M3, as run) |
| One seed; 300 rows per set | `main.tex:305`; `E/r6_design.md` (one run per arm) |
| 12 fresh3 rows with a second defensible answer (ten alternates + four time-phrase at/on rows; 0107 and 0130 are in both); margin +1.1 to +5.1 rows; no verdict changes | `E/r6_errata.py` `ALT`, `AT_ON`; audit §18, §19; errata tables 2, "Label sensitivity, heldout_fresh3". +1.1 = only 0149 accepted (M3 146, AR 161); +5.1 = 0107, 0109, 0113, 0254 accepted (M3 150, AR 161), the largest margin over all subsets of the 12 rows, recomputed from the stored rows on 2026-12-02 (the audit's "both accepted" scenario gives +4.2) |
| M3 number prior: margin -2.5 rows (refusal rule given to AR only) to +11 (M3 only) | audit §4: `r2_ar8` with `copy_range+vr` 165 rows (bar 148.5) against registered M3 146; pruned M3 155 against the registered bar 144. With the rule on both sides the margin is +6.5 (not quoted in the report). Provenance: the 155 is a stored arm (`m3pruned`, ERRATA tables "Primary"); the 165 is recorded only in audit §4, which says it comes from an audit scratch run whose per-row file is not in the repository. If the team wants only stored results in the report, delete the -2.5 clause or rerun that arm |
| M2 call order: tool-list order in the fill, mention order in training; +1 row (0.357) with the reference order, still fails | audit §1, row "primary M2, oracle call order (upper bound)": 106 -> 107, bar 144 |
| Comparator is the 8-layer AR subnetwork, not the 20-layer engine, which was not run on these test sets | `main.tex:222` (engine numbers exist only for gold_env_suite and DroidCall) |
| Audit readings are post hoc; no registered verdict changed | audit, opening paragraph and "What stands, what changed" |
| Engine figure is a cost model | `main.tex:200`; audit §13 |
| No non-SAN control | `main.tex:297`, `main.tex:305` |
| Round 7 "is not reported here" | `E/r7_design.md`; no heldout_fresh4 result is cited |

## References

`refs.bib` is a subset of `paper/refs.bib`. To fit four pages, the four entries with ten or more authors are printed with "et al." and the URLs that only repeat an arXiv number were dropped; the base paper [1] and the Needle repository [2] keep their links.

## Added or changed after the audit of 2026-12-02 (`E/AUDIT_20261202.md`)

Models were run for these: AR6e was trained and evaluated (`E/r7_ar6e_chain.sh`), and r2_ar8 / AR6e were run with
`copy_range+vr` on heldout_fresh3, a SEEN set (post hoc). Every other value is recomputed from stored files.

| Statement | Value | Source |
|---|---|---|
| AR6e: exact, ratio, call rows, forwards | 0.530 (159/300), 0.994 (159/160), 0.538 (100/186), 5.48 | `E/eval_r6_r6fix3_ar6e.json` rows (`exact`, `gold`, `forwards`) against `E/eval_r6_r6p_r2_ar8.json` |
| AR6e selected at step 250; 419 of 600 dev rows; original AR 415 | 215 + 204; 213 + 202 | `E/r7_ar6e_selected.json` (`dev_right_hc_hf`, `reference_dev_right_hc_hf`); rule `E/r7_ar6e_rule.md` |
| M3 against AR6e: 0.918 all rows, 0.74 call rows | 146/159; 74/100 | `E/eval_r6_r6p_m3.json` vs `E/eval_r6_r6fix3_ar6e.json`, `r4e_stats.paired`: 0.918 [0.819, 1.027]; 0.740 [0.615, 0.876] |
| M3, pruned structures | 0.517 (155/300), 0.969 [0.861, 1.091], call rows 0.398 (74/186) | `E/eval_r6_r6p_m3pruned.json` vs `E/eval_r6_r6p_r2_ar8.json`; registered secondary (`E/r6_prereg.md`) |
| M3 emits an empty output on 15 rows | 15 rows with text `<tool_call></tool_call>`, 12 on refusal rows | `E/eval_r6_r6p_m3.json` |
| Non-inferiority p 0.41, Holm 0.82 | 0.4085, 0.817 | `E/r6_primary.json` `results.M3.noninf_p_one_sided`, `noninf_p_holm` |
| M2 0.646 vs AR6 0.831 with reference text widths; ratio 0.78 [0.704, 0.850] | 115/178, 148/178, 0.777 | `E/eval_r6_r6fix_osws_m2.json` vs `E/eval_r6_r6fix_osw_ar6.json`, `r4e_stats.paired` |
| M2 with every width given: 0.725 | 129/178 | `E/eval_r6_r6fix_osw_m2.json` (the withdrawn ratio 0.87 divided this by `osw_ar6`) |
| Width head 0.19 = rate of one constant guess; 0.99 on in-template rows | 20/104; constant width 4: 19/104; 168/170 | `E/audit_width.out`, written by `E/audit_width.py` (head `ckpt/r6_m2_heads_s1000.pt` on `E/cache/r6_feats_c6d4441e.pt`, CPU) |
| Round-4 M1 on heldout_fresh2: 0.470, ratio 0.766 [0.684, 0.853] | 141/300 vs 184/300 | `E/eval_r4_r5f_pad_fresh2_S2.json` vs `E/eval_r5p_car_fresh2_copy_range_SNone.json` |
| M1 S=2: 3.75 block passes per row | mean `batch_rows` 3.747 | `E/eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json` |
| AR benchmark-only forward, about 12 ms | 12.5 ms per AR forward on cpu1; bench 6.33 vs accuracy run 5.33 forwards on the 64 rows | `E/r5_bench_r6b_m3_cpu1.json`, `E/eval_r6_r6p_ar6.json` |
| Speed without that forward: 16.0x / 3.0x decode-only, 1.32x / 1.21x per request | | `E/r6_errata_tables.md`, "Speed" (`r6_errata.speed()`) |
| M1 per request about 1.2x (S=1) and 0.9x (S=2) | 1.24x and 0.94x as run (0.95x with each arm's own prefill); 1.18-1.20x and 0.89-0.90x without the AR's extra forward | `E/r5_bench_r5e_bench_fresh2_rep_cpu1.json` (AR decode 133.3 ms, M1 41.3 / 164.9 ms, prefill 342.3 ms) |
| Margin -2.5 rows (rule for AR only) | r2_ar8 with `copy_range+vr` 165/300, bar 148.5, M3 146 | `E/eval_r6p_r2_ar8_fresh3_copy_range+vr_SNone.json` (stored 2026-12-02; before, the audit's 165 had no stored file) |
| 256 set-aside rows had trained the original AR | | `E/r2_train.py:130` (`build_examples("train")`, all 8,984 rows); dev ids carved out in `E/r3_common.py` |
| Variants: original AR none; M1 / M2 network 2,000 of 16,000 steps; AR6, M3 throughout | | checkpoint `args` of `ckpt/r5_diff8_s2000.pt` (p_aug 0.35), `ckpt/r5_diff8_s4000.pt` (p_aug 0.0), `r6_common.Sampler` |
| Test sets use the six training tool lists; one per-row plan | | audit of 2026-12-02, sections "data" and "history" (`E/build_heldout_fresh4.py`) |
| 5 of 300 rows are reordered two-call rows | | audit of 2026-12-02, section "order" |
| AR6: 2.3% of targets truncated; the original AR had the same 56-token block | | `E/r6_ERRATA.md` section 17; `E/r2_train.py:93` |

Withdrawn from the report: "ratio 0.87 [0.803, 0.941], undecided"; the abstract's "about 1.4x and 1.25x"; "For a fair
comparison" (AR6).
| Pruned M3 against the original AR with a like refusal rule: 0.939 [0.840, 1.049]; AR 0.550 | 155/165 | `E/eval_r6_r6p_m3pruned.json` vs `E/eval_r6p_r2_ar8_fresh3_copy_range+vr_SNone.json`, `r4e_stats.paired`; registered M3 vs the same: 146/165 = 0.885 [0.786, 0.993] (README) |
| M3's value language is stricter on numbers (must occur in the request) | | `E/r6_design.md:298-306`; `E/r6_common.py` (`num_mode`); registered secondary M3 vs AR6 `copy_appear`: 146/154 = 0.948 (`E/eval_r6_r6p_ar6_copy_appear.json`) |
| Registration: read-only with hashes from round 4 on; in round 3 the AR comparator was scored first (0.703 set the bar) | | `E/r3_eval_plan.md` (mode 644, written 2026-10-17 00:35, cites 0.703); `E/progress.log` `[r3a_car_r2_ar8_heldout]` (2026-10-16 23:54, before the plan) and `[primary_s12000_heldout_clean_skel_head90]` (04:51, after it); `E/r4_prereg.md`, `E/r5_prereg.md`, `E/r6_prereg.md` (mode 444, sha256 lines). The order rests on file times and logs, not on git history |
| Checkpoints: last of the run in rounds 3 and 4, chosen on the development sets in rounds 5 and 6 | | `E/r3_eval_plan.md` ("final checkpoint"), `E/r3_primary.json` `what`; `E/r4_prereg.md:21`; `E/r5e_selection_rule.md`, `E/r5e_select.json`; `E/r6_prereg.md` section 2; AR6e: `E/r7_ar6e_selected.json` |
| Fig. 1 caption: M1 retrained before rounds 4 and 5; round 6 reuses the round-5 checkpoint | | `E/r4_primary.json` `diffusion.ckpt`; `E/r5_prereg.md:49`; `E/r6_prereg.md:17` |
| S=2: up to four candidate paths | | `E/r5_decode.py` (rerank of up to 4 Viterbi paths, which may differ in structure or only in value lengths) |
| Per-row plan: same category on 300/300 rows; same tool on 170 and same tool and keys on 155 of the 186 call rows (heldout_fresh2 vs heldout_fresh3) | | recomputed 2026-12-02 from `data_dl/diffsan/heldout_fresh2.jsonl`, `heldout_fresh3.jsonl` (`gold_calls`, `meta.category`) by row index; `E/AUDIT_20261202.md` defect 35. Other pairs of sets are lower (down to 142 and 109) |
| DroidCall (200 rows, tools not in training): AR 0.23; diffusion at most 0.12 | 46/200; 23, 5, 2 of 200 (rounds 2, 3, 4) | `E/eval_r2e_car_r2_ar8_dc_SNone.json`; `E/eval_r2d_r2_diff8_dc_skel_S1.json`, `E/eval_r3_s12000_gold_droidcall_skel_head90_S1.json`, `E/eval_r4_r4e_gold_droidcall_head_S2.json` |
| M2 and M3 not run on DroidCall; M3's pointers cannot express its boolean arguments | | no `eval_r5*`/`eval_r6*` DroidCall file; `r6_eval.py --reach --split gold_droidcall` stops in `r6_common.row_cands` with "const/boolean slot ... no anchor in the prompt" (2026-12-02) |
| Prompt pass about 202 ms; grammar build not in the ms column | 201.1 / 200.5 / 202.9 ms; build 3.6 ms (AR6), 5.5 ms (M2) | `E/r5_bench_r6b_m3_cpu1.json`, `E/r5_bench_r6b_m2_cpu1.json` summary (`prefill_ms_row`, `build_ms_row`) |
| Timings on a laptop in shared use | 1-minute load average at start 3.3 to 4.1 (round 6), 14.6 (round 5 repeat) | `summary.loadavg_start` of `E/r5_bench_r6b_*.json`, `E/r5_bench_r5e_bench_fresh2_rep_cpu1.json` |
| AR6e: later checkpoints 392 to 402 of 600; original AR had 162 of 8,984 targets cut (README) | | `E/r7_ar6e_selected.json`; `E/progress.log` `[r2:ar8]` `truncated_targets=162` |
| M2 at equal text widths, text slots only: 77/104 vs 88/104 for AR6 (README) | | per-slot recount from `E/eval_r6_r6fix_osws_m2.json`, `E/eval_r6_r6fix_osw_ar6.json`; ERRATA tables, "Value accuracy per slot kind" |

Withdrawn on the second check of 2026-12-02: "14 rows ... +4.2" (double count; 12 rows, +5.1), "3.1x" (3.0x), "the fill itself is below
the bar" (M2's value stage), "the highest [structure accuracy] in Table I", "a read-only registration" for round 3, "Checkpoints were
chosen on the development sets only" (rounds 5 and 6 only), "nothing here measures new tools" (DroidCall, rounds 2 to 4).
