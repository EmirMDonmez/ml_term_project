# Round 6 errata (2026-11-26)

Post-freeze corrections to round 6 after an audit in which every finding below was reproduced by a second
agent. Bottom line: **no pre-registered verdict changes** (H6a FAIL, H6b PASS, every H6c three-way verdict,
the decision table and H6d C1/C2 are as registered). Two oracle numbers move by one row on fresh3, one
diagnostic column was wrong, and several readings of correct numbers were too strong, above all "M2|OSW reaches
0.96 of the AR".

## 0. What was done

| | |
|---|---|
| Frozen files | untouched: `heldout_fresh3.jsonl`, `heldout_fresh3_src.py`, `r6_selection_rule.md`, `r6_prereg.md`, `r6_primary.json` |
| Existing results | nothing overwritten; `r6_eval.py`, `r6_report.py`, `r6_bench.py` and `r6_errata.py` now refuse to overwrite an output |
| Code edited | `r6_eval.py`, `r6_decode.py`, `r6_report.py`, `r6_bench.py`, `test_r6.py`. `r6_common.py`, `r5_bench.py`, `r4e_report.py` are unchanged |
| Code as frozen | copies of the five edited files, hashes equal to `r6_prereg.md` §6, in `r6_frozen_20261126/` |
| New code | `r6_errata_chain.sh` (the re-evaluations), `r6_errata.py` (reports, sensitivity, speed tables) |
| New evaluations | tag `r6fix` (fresh3), `r6fix2` (fresh2, SEEN), `r6fixoo` / `r6fix2oo` (oracle call order, diagnostic); CPU only, log `r6_errata_chain.out` |
| New tables | `RESULTS_r6_tables_ERRATA.md`, `r6_verdicts_ERRATA.json`, `RESULTS_r6_tables_fresh2_SEEN_ERRATA.md`, `r6_verdicts_fresh2_SEEN_ERRATA.json`, `r6_errata_tables.md`, `r6_errata_numbers.json` |
| Tests | `test_r6.py`: new check 26, checks 13 / 22 / 23 / 25 extended. All checks pass except 12, which needs MPS and was not run (see §31) |
| Not done | no training, no MPS, no new benchmark on fresh3 (speed numbers are recomputed from the stored bench files) |

Regression of the edited code: `r6_eval.py --os-order canonical` reproduces the stored round-6 texts on every
row of `os_m2`, `osw_m2`, `os_m1`, `osw_m1`, `fact_m1_fill`, `os_m2p`, `m2`, `cross`, `os_ar6` on fresh3 and on
fresh2 (9 arms x 2 splits, 0 text differences). `r6_report.py` on the unchanged files reproduces
`RESULTS_r6_tables.md` except the relabelled H6c-5 row, the corrected decomposition column and the new sections.

The errata tables use the corrected OS arms (gold call order, §1). The registered values stay in
`RESULTS_r6_tables.md` / `r6_verdicts.json`; both are quoted below as old -> new.

Post-hoc arms added on fresh3 (allowed use: they correct the reading of round-6 numbers) are labelled
"post hoc, not pre-registered" wherever they appear. fresh3 is used, so none of them is evidence for round 7.

---

## 1. Fill skeleton and oracle paths used tool-list call order; the trunk was trained on mention order

**What was wrong.** `enum_structures`, `gold_struct` and `skeleton` laid two-call rows out in tool-list order.
The r5 trunk was trained on targets in gold order, which is query-mention order and equals tool-list order in
only 1102 of the 2221 two-call train rows. On a swapped row the one-forward fill writes the first-mentioned call's values into the first
skeleton call, so values are crossed (heldout_clean_0028: lights room = bedroom, blinds room = kitchen). The
code matched the design (`r6_design.md:157`); the design argument was wrong.

**Fix.** `r6_eval.py`: the gold structure and the parsed M1 structure now keep their own call order
(`--os-order gold`, the default; `--os-order canonical` is round 6 as run). The AR|OS arm is order-free and is
unchanged (0 of 178 texts differ). Regression test: check 26 decodes heldout_clean_0028 with the real trunk,
exact in gold order and crossed in tool-list order.

**Not fixable without retraining.** Arms whose structure comes from a head (`m2`, `cross`, `m2lang`,
`fact_{m2,m2ptr,m3}_fill`) have no call order to use: the head predicts an unordered structure. To correct
them, one of:
- canonicalise the diffusion targets (`C.canonical` before `add_seg`, for train_r3 and r5_aug), retrain the
  r5 trunk (4000 steps, about 1.6 h on MPS at 1.47 s/step), rebuild the feature cache (10 min), retrain the M2
  and M2-ptr heads (3000 steps each, about 2.7 h each on CPU), redo dev selection (about 35 min): about 5 to
  6 h, and a new test set, because fresh3 is used;
- or keep the trunk, add a call-order output to the structure head and retrain the heads only (about 3 h).

The size of what is lost is bounded by a diagnostic (`--oracle-call-order`: a head structure is put in gold
order when its tool set equals gold's).

**Numbers.**

| arm | fresh3 old -> new | fresh2 old -> new | heldout_clean (dev, scratch) |
|---|---|---|---|
| M2\|OSW (of 178 / 186) | 128 -> 129 (0.719 -> 0.725) | 130 -> 134 (0.730 -> 0.753) | 162 -> 166 |
| M2\|OS | 79 -> 80 (0.444 -> 0.449) | 79 -> 80 (0.444 -> 0.449) | 100 -> 102 |
| M1\|OSW | 98 -> 100 (0.551 -> 0.562) | 103 -> 104 (0.579 -> 0.584) | 122 -> 125 |
| M1\|OS | 43 -> 45 (0.242 -> 0.253) | 48 -> 48 | 81 -> 84 |
| factorial gold x fill | 79 -> 80 | 79 -> 80 | |
| factorial M1 x fill (of 300) | 107 -> 107 (22 texts change) | 115 -> 116 | |
| AR6\|OS | 133 -> 133 | 136 -> 136 | |
| H6c-3 ratio M2\|OSW / AR6\|OS | 0.962 [0.876, 1.056] -> 0.970 [0.884, 1.063] | 0.956 [0.865, 1.048] -> 0.985 [0.899, 1.078] | |
| H6c-3w ratio M2\|OS / AR6\|OS | 0.594 -> 0.602 | 0.581 -> 0.588 | |
| primary M2, oracle call order (upper bound) | 106 -> 107 (0.353 -> 0.357) | 119 -> 120 | |
| cross (M3 heads x fill), oracle call order | 126 -> 126 | 145 -> 146 | |

**Verdicts.** None changes: H6c-3 holds, H6c-3w fails, H6a fails even with an oracle call order (107 against a
bar of 144).

## 2. M3 and M2-ptr lose most of their value gap on enum slots

**What was wrong.** Nothing in the code. The enum scorer reads the query only through the single vector
h_last, while span and number pointers attend over the query tokens. This is the design (§2.2). The reading
"M3: the value fill is the remaining cause" hides that enums, the AR's easiest slots, are the pointer arms'
weak spot.

**Fix.** `r6_report.py` prints value accuracy per slot kind on the gold-structure arms (same slots for every
arm). fresh3, from `RESULTS_r6_tables_ERRATA.md`:

| arm | enum | number | string |
|---|---|---|---|
| AR6\|OS | 109/115 = 0.95 | 43/49 = 0.88 | 67/104 = 0.64 |
| M3\|OS | 91/115 = 0.79 | 45/49 = 0.92 | 47/104 = 0.45 |
| M2-ptr\|OS | 77/115 = 0.67 | 46/49 = 0.94 | 48/104 = 0.46 |
| M2\|OS (width head) | 95/115 = 0.83 | 32/49 = 0.65 | 15/104 = 0.14 |
| M2\|OSW (gold widths) | 107/115 = 0.93 | 38/49 = 0.78 | 77/104 = 0.74 |

From the audit (stored files, not recomputed here): with every wrong enum set to gold, M3 would be 161/300
and M3|OS 121/178 (ratio 0.91 to AR6|OS); 15 of M3's value-wrong rows are enum-only.

**Verdicts.** No number or verdict changes. The H6b margin and the M3|OS "fails" rest largely on this one
scorer; free-string spans (0.45 against 0.64) are the larger remaining gap.

## 3. M2|OSW gold widths decide enum values outright

**What was wrong.** `fill_goldw` gives the gold token width of every slot, including enums and numbers. An enum
whose token count is unique in its list is then forced with no forward. A span pointer would supply string
widths only.

**Fix.** New arm `osws_m2` (post hoc): gold widths for copy-string slots, width head for the rest.

| | fresh3 | fresh2 |
|---|---|---|
| M2\|OSW, all widths gold | 129/178 = 0.725, ratio 0.970 | 134/178 = 0.753, ratio 0.985 |
| M2, string widths gold only | 115/178 = 0.646, ratio 0.865 [0.776, 0.961], inconclusive | 122/178 = 0.685, ratio 0.897 [0.806, 0.992], inconclusive |
| rows needing no forward | 32 (18 have no argument slot, 14 are decided by enum widths) | 32 (19 without slots) |
| on the 146 rows that need the model | M2\|OSW 97, AR6\|OS 102, ratio 0.951 | 102 vs 104, ratio 0.981 |

(The audit's 114 and 119 were measured in tool-list order.)

**Verdicts.** H6c-3 holds as registered. The 0.72 "ceiling" overstates what exact string lengths alone give by
14 rows on fresh3; with string widths only the point estimate is below the 0.9 bar.

## 4. Pointer and M2-lang arms hard-fail rows: structure is pruned with the AR language

**What was wrong.** Nothing in the code: registered behaviour (design §2.3, review items 4 and 10). A head can
pick a tool whose number slot has no in-range candidate; the row is rendered as a failed call and scored
wrong, also when gold is a refusal. No silent conversion to a refusal exists.

**Fix.** None. Numbers for the write-up (fresh3; `m3pruned` is the stored secondary, the others are audit
scratch files in `/private/tmp/claude-501/r7/ptr_out/`, not project results):

| arm | registered | own-language pruning | failed renders |
|---|---|---|---|
| M3 | 146 | 155 (`m3pruned`) | 15 -> 0 |
| M2P | 125 | 128 | 22 -> 0 |
| M2-ptr | 125 | 130 | 21 -> 0 |
| M2-lang | 108 | 111 | 22 -> 0 |
| r2_ar8 with the matching prior (`copy_range+vr`) | 160 | 165 | |

**Verdicts.** None changes. H6b is sensitive to which side carries the numeric-refusal prior: pruned M3 is +11
rows over the registered bar and +6.5 over the prior-matched AR; unpruned M3 is 2.5 rows under the
prior-matched AR.

## 5. H6c-3 gives gold widths to the diffusion arm only

**What was wrong.** H6c-3 divides M2|OSW (gold structure and gold widths) by AR6|OS (gold structure only).
Gold widths cut a string slot's copy candidates from a median of 78 to 6, and width is the AR's main string
error. The code implements the registered quantity; the comparison is unequal.

**Fix.** New arm `osw_ar` (post hoc): the unchanged AR|OS decoder with every copy slot restricted to request
spans of the gold token width, the candidate set the fill sees. Numbers and enums are not restricted, so the
AR still gets less than M2. `r6_report.py` prints it as "H6c-3 at equal information" in a section marked
post hoc. Check 26 verifies the automaton (gold accepted, wrong width rejected).

| | fresh3 | fresh2 |
|---|---|---|
| AR6\|OS | 133/178 = 0.747 | 136/178 = 0.764 |
| AR6\|OSW | 148/178 = 0.831 | 151/178 = 0.848 |
| H6c-3 as registered (corrected order) | 0.970 [0.884, 1.063] holds | 0.985 [0.899, 1.078] holds |
| M2\|OSW / AR6\|OSW | 129/148 = 0.872 [0.803, 0.941] **inconclusive** | 134/151 = 0.887 [0.815, 0.959] **inconclusive** |
| string value accuracy at gold widths | fill 77/104 = 0.74, AR 88/104 = 0.85 | 84/104 = 0.81, 92/104 = 0.88 |

**Verdicts.** The registered H6c-3 stands. At equal information it is inconclusive with the point estimate
below the bar. The M2 decision-table answer was already "inconclusive" through H6c-2 and does not change.

## 6. The M2|OS collapse measures a width readout that cannot count

**What was wrong.** Nothing in the code or labels. The width head's readout is an attention-weighted average
of token states, which carries no count: string width accuracy with gold structure is 0.19 on fresh3 and 0.20
on heldout_clean, no better than a constant, against 0.99 on dev, where all 170 string values occur in train.

**Fix.** None in round 6 (a different head needs training). Reading corrected: of the 49 rows between
M2|OSW and M2|OS on fresh3, string widths account for 35 (now measured as an arm: 80 -> 115 with gold string
widths, §3).

**Verdicts.** H6c-3w fails as registered and would very likely still fail with pointer-quality widths
(bar 120 of 178; M2P|OS is 102). "The width decision is the remaining cause" should read "this pooled width
head does not generalise span length; about 40% of the OS to OSW gap is the head, the rest is span selection".

## 7. The M2|OSW ceiling is not the headroom of a pointer-chosen-span variant

**What was wrong.** A reading, not a number. A pointer supplies a span, not the gold width. With a right span
the value is already fixed; with a wrong one the fill is pinned to a wrong width.

**Fix.** None in code. Numbers from the audit (stored row files; the composite arm was not run on fresh3):
pointer string-width accuracy with gold structure is 0.46 (M2-ptr) and 0.44 (M3) against 0.67 for AR6;
"gold structure + pointer widths + fill" is 96/178 = 0.539 (M2-ptr widths) and 90/178 = 0.506 (M3 widths) on
fresh3, below the pointer arms themselves (0.573 / 0.567) and below the 0.672 bar; measured on heldout_clean
it is 124/186 = 0.667, which is 0.775 of AR6|OS.

**Verdicts.** None changes. `r7_design.md` already treats M2|OSW as an upper bound.

## 8. H6c-5 is labelled "fill worse than pointer"

**What was wrong.** The row compares M2P with M2, and M2's filler is width head + fill. The label copies the
design wording (`r6_design.md:60`), which has the same confound.

**Fix.** `r6_report.py`: the row is named "H6c-5 M2P - M2 >= 0.05 (width head + fill vs pointer)"; the note
of the decision table's "fill" branch no longer says "diffusion specifically". New arm `osw_m2p` (post hoc):
the M2-ptr pointer restricted to candidates of the gold token width, so both mechanisms get the same oracle.

| contrast | fresh3 | fresh2 |
|---|---|---|
| H6c-5 M2P - M2 (300 rows) | +0.063 [0.020, 0.107] holds | +0.047 [0.010, 0.083] inconclusive |
| M2P\|OS - M2\|OS | +0.124 [0.039, 0.208] holds (old order: +0.129) | +0.090 [0.017, 0.163] holds |
| M2P\|OSW - M2\|OSW (both at gold widths) | 139 vs 129: +0.056 [-0.017, 0.129] inconclusive | 139 vs 134: +0.028 [-0.051, 0.107] inconclusive |
| M2P\|OSW / AR6\|OSW | 0.939 [0.866, 1.020] | 0.921 [0.847, 1.000] |

**Verdicts.** H6c-5 is unchanged. It says the width head's length decision is worse than the pointer's own end
choice; with widths fixed the two mechanisms are tied. It must not be cited against the diffusion value write.

## 9. H6c-3 "holds" rests on a length oracle; width-matched the ratio is 0.86

Same defect as §5, found through a different analysis. The audit's subset conditioning (rows where AR6's own
widths are right: 114 vs 133, ratio 0.857) selects on the AR's outcome and is not used here; the equal-oracle
arm of §5 is the like-for-like number (0.872 on fresh3, 0.887 on fresh2, both inconclusive). No verdict
changes.

## 10. H6b PASS comes from refusal rows

**What was wrong.** Nothing computed wrongly. The tables printed call-row exact only against AR6 and without
intervals, and no always-refuse floor.

**Fix.** `r6_report.py` has a new table "Call rows / refusal rows vs the D1 comparator" with paired intervals,
the non-inferiority p, the number of `[]` outputs and the always-refuse row. fresh3, against r2_ar8:

| arm | call rows (186) | ratio [CI] | refusal rows (114) | ratio [CI] | outputs `[]` |
|---|---|---|---|---|---|
| always refuse | 0.000 | 0 | 1.000 | 1.78 | 300 (all rows 0.380, ratio 0.713) |
| r2_ar8 | 0.516 | 1 | 0.561 | 1 | 82 |
| AR6 | 0.505 | 0.979 [0.883, 1.084] | 0.535 | 0.953 | 77 |
| M3 | 0.398 | 0.771 [0.637, 0.922], noninf p 0.956 | 0.632 | 1.125 [1.000, 1.273] | 97 |
| M2 | 0.204 | 0.396 [0.295, 0.510] | 0.596 | 1.062 | 91 |
| M1-S2 | 0.226 | 0.438 [0.333, 0.553] | 0.588 | 1.047 | 90 |

fresh2: M3 0.795 [0.689, 0.907] on call rows, 1.097 on refusal rows.

**Verdicts.** H6b stays PASS on all rows (146 against 144.0). On call rows M3 is at 0.77 of the AR and misses
the same bar by 12 rows. M2 (0.353), M1-S2 (0.363) and M1-S1 (0.327) are below the always-refuse score 0.380.

## 11. Decomposition column counted failed renders as refusals

**What was wrong.** `r4e_report.decisions` treats a parse failure as "no call". For a head arm the failed text
`<tool_call></tool_call>` is emitted after the heads chose a call structure, so it is a call decision.

**Fix.** `r6_report.decisions6`: a `render_failed` row takes its decision from the decoded structure; AR and M1
rows keep the text rule. Used by the decomposition table and by the `refusal_decision` field of new eval
files. `r4e_report.py` is unchanged (rounds 4 and 5 depend on it). Check 26 tests it. Column "refusal ok /
false refusal / false call":

| arm | fresh3 old -> new | fresh2 old -> new |
|---|---|---|
| m3 | 242 / 28 / 30 -> 233 / 25 / 42 | 239 / 33 / 28 -> 235 / 30 / 35 |
| m2p | 235 / 32 / 33 -> 231 / 23 / 46 | 235 / 25 / 40 -> 233 / 20 / 47 |
| m2ptr | 237 / 31 / 32 -> 230 / 24 / 46 | 237 / 27 / 36 -> 232 / 23 / 45 |
| m2lang | 235 / 32 / 33 -> 231 / 23 / 46 | 235 / 25 / 40 -> 233 / 20 / 47 |
| os_m1 | 148 / 30 / 0 -> 178 / 0 / 0 | 150 / 28 / 0 -> 178 / 0 / 0 |
| os_m2p, os_m3 | 175 / 3 / 0 -> 178 / 0 / 0 | 177 / 1 / 0 -> 178 / 0 / 0 |

AR6 (230 / 17 / 53), r2_ar8, m2, cross, m3pruned are unchanged. The stage column "parse fail" is unchanged
and, for head arms, means failed renders (12 of M3's 15 on fresh3 are false calls). The `refusal_decision`
fields stored in the old eval files and in `results.jsonl` keep the old triples; use the errata tables.

**Verdicts.** None: exact, struct_acc and every H6 quantity never read this column. M3's apparent lead in
false calls over AR6 shrinks from 23 rows to 11.

## 12. H6c-5 label (second report)

Same defect as §8; fixed there. No verdict changes.

## 13. Speed ratios are decode-only; engine-calibrated M2 is 1.10 [0.96, 1.31]

**What was wrong.** The numbers are correct as decode-only ratios and the bars C1 / C2 are met as registered.
Round 6 had no speed table, so 18x / 68x / 20x circulated without the prefill, without the engine numbers, and
with the AR on its slowest device.

**Fix.** `r6_bench.py` now logs the prefill + decode ratio and an engine + head ratio for every run (§22,
§23). `r6_errata.py` recomputes the full table from the six stored bench files (`r6_errata_tables.md`; ratios
AR / arm, 64 fresh3 rows, paired bootstrap):

| arm | device | decode-only (as reported) | decode-only, AR lead forward removed (est.) | prefill + decode, cold prompt | same, lead removed | engine t1b/cpu | engine, lead removed | engine + head | engine + head, lead removed |
|---|---|---|---|---|---|---|---|---|---|
| M3 | cpu1 | 18.49 [15.56, 21.35] | 15.96 [13.05, 18.83] | 1.38 [1.31, 1.44] | 1.32 | undefined (0 forwards) | undefined | 5.54 [4.74, 6.32] | 5.09 [4.28, 5.87] |
| M3 | cpu4 | 20.27 [17.15, 23.31] | 17.88 [14.77, 20.93] | 1.51 [1.42, 1.60] | 1.45 | undefined | undefined | 5.23 | 4.80 |
| M3 | mps (AR on MPS vs M3 heads on CPU) | 68.29 [57.82, 78.79] | 58.07 [47.61, 68.60] | 5.63 [4.89, 6.38] | 4.93 | undefined | undefined | 4.38 | 4.02 |
| M2 | cpu1 | 3.52 [3.04, 4.10] | 3.05 [2.59, 3.58] | 1.25 [1.21, 1.30] | 1.21 | 1.10 [0.96, 1.31] | 1.01 [0.88, 1.19] | 0.80 [0.71, 0.93] | 0.74 [0.65, 0.85] |
| M2 | cpu4 | 3.73 [3.21, 4.36] | 3.29 [2.79, 3.87] | 1.35 [1.29, 1.41] | 1.29 | 1.10 | 1.01 | 0.78 | 0.72 |
| M2 | mps (launch-bound) | 7.88 [6.79, 9.27] | 6.73 [5.70, 8.00] | 3.70 [3.31, 4.12] | 3.25 | 1.10 | 1.01 | 0.76 | 0.70 |

Prefill per row: 201 ms on cpu1, 165 to 169 ms on cpu4, 74 ms on mps ("about 200 ms" was the cpu1 value).
"Engine + head" adds the measured PyTorch non-forward decode time to the engine forward cost on both sides,
so it is a lower bound of a head arm's advantage in a native port. The lead-removed columns are estimates
(§22). With a cached tool prefix the request ratio lies between the columns; the audit's probe, run under
load, gave about 4.0x to 4.6x for M3 and 2.3x to 2.5x for M2 on CPU.

**Verdicts.** H6d is unchanged: C1 and C2 hold under every measured-latency accounting (lowest interval bound
1.16: M2, prefill + decode on cpu1, lead removed). The engine-calibrated part of the design's H6d row is not
shown for M2 (interval includes 1).

## 14. AR6 is an over-trained comparator

**What was wrong.** A protocol weakness, not a bug. The registered checkpoint grid {2000, 3000, 4000} starts
after the AR's held-out loss minimum (CE 0.2017 at step 0, 0.1446 at step 300, 0.1822 at 2000, 0.2150 at
4000). Every candidate is below its init r2_ar8 on the selection sets (398 / 388 / 387 against 415 of 600).

**Fix.** None possible without training. Decision D1 already makes r2_ar8 (step 0) the comparator for H6a and
H6b. To settle whether an early AR6 beats r2_ar8: `r6_train_ar6.py --lr 1e-4 --steps 4000 --save-steps
250,500,1000 --save ckpt/r6_ar6e` stopped after step 1000 (about 16 min on MPS at 0.94 s/step), then
`r4_constrained_ar.py --cfg copy_range` on heldout_clean and heldout_fresh for the three checkpoints (about 20
min), with step 0 as a selection candidate: about 40 min. A comparison on fresh3 would be post hoc, so it
needs the next test set.

**Verdicts.** None changes. H6b passes against r2_ar8 by 2 rows; an AR with 163 of 300 on fresh3 would flip
it, and whether one exists is untested. Against r2_ar8 instead of AR6 the three pointer secondaries read
"fails" instead of "inconclusive" (0.781 / 0.787 / 0.781); the registration names AR6 for them.

## 15. The OSW oracle overstates the room for "lengths from copy spans"

Same reading problem as §7, with the same numbers (pointer string widths right in 44 to 46% of slots; the
projection 106/178 with M2-ptr spans and 100/178 with M3 spans, bar 119.7, was matched row for row by a real
arm on fresh2, heldout_clean and heldout_fresh in the audit). Even the AR's own string widths give 116/178.
No code fix, no verdict change. For planning: at most 8 of the 128 fill-correct rows can be lost to widths
before the bar is missed.

## 16. H6b PASS does not hold on the dev sets or pooled

**What was wrong.** Nothing computed wrongly; the verdict is a point estimate on fresh3.

**Fix.** `r6_errata.py` prints M3 against both ARs on every hand-written set:

| rows | M3 / r2_ar8 | ratio [CI] | margin over the 0.9 bar | noninf p | ratio to AR6 |
|---|---|---|---|---|---|
| heldout_clean (dev) | 181 / 213 | 0.850 [0.777, 0.925] | -10.7 rows | 0.901 | 0.905 |
| heldout_fresh (dev) | 182 / 202 | 0.901 [0.829, 0.975] | +0.2 | 0.493 | 0.919 |
| fresh2 (seen) | 168 / 184 | 0.913 [0.836, 0.995] | +2.4 | 0.374 | 0.928 |
| fresh3 (test) | 146 / 160 | 0.9125 [0.812, 1.021] | +2.0 | 0.408 | 0.942 |
| pooled 1200 | 677 / 759 | 0.892 [0.852, 0.932] | -6.1 | 0.653 | 0.922 |

**Verdicts.** H6b stays PASS as registered. It is a marginal pass: non-inferiority is not established on any
set, and both dev sets are dev for both arms.

## 17. AR6 trains on truncated targets for 2.3% of samples

**What was wrong.** AR6 uses a 56-token response block (the inherited r2 recipe, stated in the design), so
737 of 32,000 draws lose their tail (362 of 16,000 up to the shipped step 2000; 0.62% of target tokens; all
parallel rows; 63% are original train rows, not augmented ones). M3 uses those rows in full.

**Fix.** None without retraining: `r6_train_ar6.py --L 88` (longest target 84 tokens plus EOS), 4000 steps,
about 64 min on MPS, plus dev selection of the saved checkpoints (about 30 min): about 1.6 h.

**Verdicts.** None changes. No held-out target exceeds the block (maximum 54). Generous bound: AR6 155 -> 156
on fresh3, which leaves the bar (r2_ar8, 144 rows) where it is.

## 18. Held-out gold drops the leading "at" / "on" of time phrases; train never does

**What was wrong.** A convention mismatch, not a label error: the held-out builders document that a leading
for / at / on is not part of a time phrase, and the reference suite follows it; the train generator always
keeps at / on / in (kept: at 174, on 132, in 102; dropped: 0). A model that copies as trained is scored
wrong on fresh3 rows 0107, 0108, 0113, 0130 and fresh2 rows 0105, 0111, 0112, 0116.

**Fix.** Frozen gold untouched. Sensitivity table, every verdict recomputed by `r6_report` on rescored or
reduced rows (`r6_errata_tables.md`; corrected OS arms):

| scenario | n | r2_ar8 | AR6 | M2 | M3 | H6a | H6b (margin, noninf p) | H6c-1 | H6c-2 M2 / M3 | H6c-3 | H6c-3w | H6c-4 | H6c-5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fresh3 as scored | 300 | 160 | 155 | 106 | 146 | 0.6625 FAIL | 0.9125 PASS (+2.0, 0.408) | inconclusive | inconclusive / holds | 0.970 holds | fails | fails | holds |
| fresh3, train form accepted | 300 | 161 | 157 | 106 | 148 | 0.6584 FAIL | 0.9193 PASS (+3.1, 0.362) | inconclusive | inconclusive / holds | 0.956 holds | fails | fails | holds |
| fresh3, 4 rows dropped | 296 | 160 | 155 | 106 | 146 | 0.6625 FAIL | 0.9125 PASS (+2.0, 0.410) | inconclusive | inconclusive / holds | 0.962 holds | fails | fails | holds |
| fresh2 as scored | 300 | 184 | 181 | 119 | 168 | 0.6467 FAIL | 0.9130 PASS (+2.4, 0.374) | holds | inconclusive / holds | 0.985 holds | fails | fails | inconclusive |
| fresh2, train form accepted | 300 | 188 | 183 | 119 | 172 | 0.6330 FAIL | 0.9149 PASS (+2.8, 0.354) | holds | inconclusive / holds | 0.986 holds | fails | fails | holds (+0.057) |
| fresh2, 4 rows dropped | 296 | 184 | 181 | 119 | 168 | 0.6467 FAIL | 0.9130 PASS (+2.4, 0.377) | holds | inconclusive / holds | 0.971 holds | fails | fails | inconclusive |

**Verdicts.** H6a, H6b, H6c-1 to H6c-4 and the decision table are the same in every scenario. One cell moves:
H6c-5 on fresh2 goes from inconclusive to holds when the train form is accepted (the pointer arms gain 3
rows). H6d is not affected.

## 19. Ten fresh3 rows have a second defensible answer

**What was wrong.** Ambiguity, not an error. Rows 0000, 0053, 0103, 0107, 0109, 0130, 0131, 0148, 0149, 0254.
Only three alternates are ever output: 0149 by both ARs, 0109 and 0254 by M3. The alternate for 0254
("(212) 555-0136") fails the tool's own phone pattern.

**Fix.** Frozen gold untouched. Sensitivity (same method as §18; corrected OS arms):

| scenario | n | r2_ar8 | AR6 | M2 | M3 | H6a | H6b (margin, noninf p) | H6c-3 | other H6c |
|---|---|---|---|---|---|---|---|---|---|
| as scored | 300 | 160 | 155 | 106 | 146 | 0.6625 FAIL | 0.9125 PASS (+2.0, 0.408) | 0.970 holds | as registered |
| 10 alternates accepted | 300 | 161 | 156 | 106 | 148 | 0.6584 FAIL | 0.9193 PASS (+3.1, 0.359) | 0.970 holds | same |
| 10 rows dropped | 290 | 159 | 153 | 105 | 146 | 0.6604 FAIL | 0.9182 PASS (+2.9, 0.374) | 0.962 holds | same |
| 0149 only (worst case for M3) | 300 | 161 | 156 | 106 | 146 | 0.6584 FAIL | 0.9068 PASS (+1.1, 0.450) | 0.970 holds | same |
| 0149 + 0109, not the schema-invalid 0254 | 300 | 161 | 156 | 106 | 147 | 0.6584 FAIL | 0.9130 PASS (+2.1, 0.404) | 0.970 holds | same |
| §18 and §19 together, accepted | 300 | 162 | 158 | 106 | 150 | 0.6543 FAIL | 0.9259 PASS (+4.2, 0.314) | 0.956 holds | same |
| §18 and §19 together, 12 rows dropped | 288 | 159 | 153 | 105 | 146 | 0.6604 FAIL | 0.9182 PASS (+2.9, 0.370) | 0.954 holds | same |

**Verdicts.** No verdict changes in any scenario. The H6b margin ranges from +1.1 to +4.2 rows.

## 20. The 68x MPS figure compares AR on MPS with M3 heads on CPU

**What was wrong.** A labelling gap. In the mps runs the M3 decode does no MPS work (heads are loaded on CPU;
0 forwards; 4.9 of its 5.4 ms are process CPU time), while the AR pays 58.5 ms per forward on MPS against 12.5
ms on cpu1. MPS is the slowest decode device for the AR (371 ms per row against 81 ms). M2's 7.9x is a
same-device ratio, in the launch-bound MPS regime.

**Fix.** The speed table of §13 labels the MPS rows. Same-device decode-only ratios are 18.5x (cpu1) and 20.3x
(cpu4) for M3 and 3.5x / 3.7x for M2; AR on cpu1 against the M3 decode of the mps run is 14.8x. No MPS run was
made for this errata.

**Verdicts.** C1 names MPS as a device and still holds. 68x should not be quoted as a speed-up.

## 21. Decode-only speed excludes the prefill

Same content as §13: with the cold prefill every arm pays, M3 is 1.38x / 5.63x / 1.51x (cpu1 / mps / cpu4) and
M2 1.25x / 3.70x / 1.35x. The exclusion is registered and disclosed, so this is a reporting fix (the new log
line of `r6_bench.py`, the table of §13). No verdict changes.

## 22. The benchmark charges AR one extra forward on every row

**What was wrong.** `r5_bench.ARArm.decode` feeds the forced first token as its own decode forward; the
accuracy decoder carries it in the prefill chunk. On the 64 bench rows AR needs 5.33 forwards in the eval and
6.33 in the bench. The round-5 paper notes this; round 6 inherited it without correction.

**Fix.** `r6_bench.py` wraps `ARArm.decode`: the forced lead is fed before the decode clock and its time is
booked to the prefill, so AR forwards, chunks and engine cost equal the accuracy run's. AR `--ref` files are
verified on the fused chunks. `r5_bench.py` is unchanged (it is hashed in the prereg). Check 25: on 3 rows the
bench AR chunks equal the eval's `chunks[1:]`, texts are equal.

**Numbers.** Not re-benchmarked (the machine is shared and MPS is not allowed here). Estimates from the stored
files, with the lead forward's cost taken from a per-run regression of forward time on forwards, positions
and prompt length (§13 table): M3 18.49 -> 15.96 (cpu1), 68.29 -> 58.07 (mps), 20.27 -> 17.88 (cpu4); M2 3.52
-> 3.05, 7.88 -> 6.73, 3.73 -> 3.29; M2 engine t1b/cpu 1.10 -> 1.01 [0.88, 1.19]. The audit's direct re-run
under load measured a shrink factor of 0.883 (cpu1) and 0.884 (cpu4), which agrees. To replace the estimates:
the six runs of runbook step 15 on an idle machine under a new tag, about 20 min, MPS needed for two of them.

**Verdicts.** C1 and C2 still hold. All six ratios drop by 12 to 15%.

## 23. No engine-calibrated number existed for M3; the M3 bench runs crashed

**What was wrong.** Three code defects. (a) Design §5.6 defines M3's engine cost as 0 "plus the measured head
time"; `engine_costs` adds no head time, so the ratio was undefined. (b) The log line at `r5_bench.py:706`
raised a TypeError on that undefined ratio in all three M3 runs, after the JSON was written, so the runs
exited non-zero and their verify lines were never logged. (c) The three M3 JSON files contain bare `Infinity`.

**Fix.** In `r6_bench.py`, without touching `r5_bench.py`: the TypeError is caught once the JSON exists; the
file is rewritten as strict JSON; `engine_head` (engine forward cost plus measured non-forward decode time,
for the arm and for the AR) and the prefill + decode ratio are added to the summary and logged; an existing
bench file is never overwritten. Check 25 runs M3 with the AR arm, which crashed before, and parses the
result strictly. The three stored M3 files are left as they are (Python reads them; a strict parser does
not).

**Numbers** (§13): engine + head for M3 is 5.54 [4.74, 6.32] on t1b/cpu with cpu1 head times (5.23 and 4.38
with cpu4 and mps head times); for M2 it is 0.80 [0.71, 0.93], so with its Python head and Viterbi time
counted the AR is ahead on the engine model. Without head time M2 is 1.10 [0.96, 1.31].

**Verdicts.** The binding H6d claims (forwards per row, C1, C2 on measured latency) are unchanged.

## 24. M2|OSW 0.96 rests on gold widths; a random filler gets 0.29

Same defect as §3 and §5. Added numbers: the audit's no-model filler (random emissions through the same
skeleton and Viterbi) scores 0.292 on the 178 rows. The oracle-width ceilings on all 300 rows, recomputed in
`r6_errata_tables.md` with the corrected order: with M2's structure 140/300 = 0.467 (139 before), below the
0.480 bar; with M3's structure 166/300 = 0.553. On fresh2: 160 and 189. No verdict changes.

## 25. H6b PASS is carried by refusal rows

Same as §10, fixed there (call-row and refusal-row table, always-refuse floor). With M3's call rows and the
AR's refusal rows the total would be 138, under the bar of 144. No verdict changes.

## 26. "Same verdicts on fresh2" is not exact

**What was wrong.** A summary sentence. H6a, H6b, H6c-2, H6c-3, H6c-3w, H6c-4 and the decision table agree;
five three-way cells differ (unchanged by the errata):

| quantity | fresh3 | fresh2 |
|---|---|---|
| H6c-1 struct AR6 - M1-S2 | +0.087 inconclusive | +0.127 holds |
| H6c-5 M2P - M2 | +0.063 holds | +0.047 inconclusive |
| m2p / cross / m2ptr >= 0.9 x AR6 | 0.806 / 0.813 / 0.806 inconclusive | 0.735 / 0.801 / 0.762 fails |

Of the post-hoc quantities, M2P|OSW / AR6|OSW holds on fresh3 (0.939) and is inconclusive on fresh2 (0.921).
The fresh2 AR6 and M1-S2 files come from round-5 code and have no `struct_ok` field, so H6c-1 on fresh2 uses
the `stage()` fallback.

**Fix.** Wording: "same H6a / H6b verdicts and decision table; H6c-1, H6c-5 and three secondaries differ".

## 27. Decomposition table counts render-failed rows as refusals (second report)

Same defect as §11; fixed there. The corrected M3 triple equals the `cross` arm's (same heads, a fill that
never fails to render), and every OS arm now reads n / 0 / 0.

## 28. H6c-3 compares unequal oracle information (third report)

Same defect as §5; fixed there with the `osw_ar` arm. With the audit's tool-list order the equal-information
ratio was 0.865 [0.796, 0.935]; with the corrected order it is 0.872 [0.803, 0.941]. Inconclusive under the
three-way rule either way, not "fails". The arms that choose the span themselves under gold structure score
0.573 (M2P|OS) and 0.567 (M3|OS) against 0.747 for AR6|OS.

## 29. Decomposition column (third report)

Same defect as §11; fixed there.

## 30. Speed ratios are decode-only (third report)

Same content as §13, §20 and §21; the table of §13 replaces the bare 18x / 20x / 68x and 3.5x / 3.7x / 7.9x.

## 31. Found while fixing (not in the audit list)

- `test_r6.py` check 22 had been failing since the freeze: it expects `r6_bench.py` to refuse fresh3, but
  `r6_bench.py` names the real `r6_prereg.md`, which is now frozen and valid. The check now tests the guard
  against a temporary prereg file. The guard itself is unchanged.
- Check 12 compares MPS features with CPU features. It was not run, because MPS is not allowed for this task.
  Nothing it covers (`r6_feats.py`) was edited.
- The five edited files no longer match the hashes in `r6_prereg.md` §6. The frozen versions are in
  `r6_frozen_20261126/`.

## Open, not reproduced

None. Every finding in the audit list was confirmed by a second agent.

---

## What stands, what changed

**Stands, as registered**
- H6a FAIL: M2 0.353 against a bar of 0.480 (ratio 0.6625). It fails in every sensitivity scenario and with
  an oracle call order (0.357).
- H6b PASS: M3 0.487 against 0.480, by 2 rows, non-inferiority p 0.41. It passes in every label scenario, by
  +1.1 to +4.2 rows.
- H6c three-way verdicts on fresh3: H6c-1 inconclusive, H6c-2 inconclusive (M2) and holds (M3), H6c-3 holds,
  H6c-3w fails, H6c-4 fails, H6c-5 holds. Decision table: M2 inconclusive, M3 "fill".
- H6d: forwards per row and C1 / C2 on measured decode latency.
- Every 300-row exact number and struct_acc.

**Numbers that changed**
- Diffusion oracle arms, call-order correction: fresh3 M2|OSW 128 -> 129, M2|OS 79 -> 80, M1|OSW 98 -> 100,
  M1|OS 43 -> 45; fresh2 M2|OSW 130 -> 134, M2|OS 79 -> 80, M1|OSW 103 -> 104, factorial M1 x fill 115 -> 116.
  H6c-3 ratio 0.962 -> 0.970 (fresh2 0.956 -> 0.985); H6c-3w 0.594 -> 0.602 (fresh2 0.581 -> 0.588).
- Decomposition column "refusal ok / false refusal / false call" of the pointer arms and three OS arms (§11).
- Speed, when the AR's extra bench forward is removed: all six decode-only ratios drop by 12 to 15% (estimates).

**Readings that changed**
- "M2|OSW reaches 0.96 of the AR, so the fill is adequate once lengths are known" does not hold. With the same
  gold widths the AR scores 0.831 and the ratio is 0.87 (inconclusive, point below the bar); with gold string
  widths only the fill reaches 0.646 (ratio 0.865). The width oracle decides part of the value.
- H6c-5 compares width head + fill with the pointer. At equal widths pointer and fill are tied (+0.056
  [-0.017, 0.129]).
- H6b is a marginal pass that comes from refusal rows: on the 186 call rows M3 is at 0.77 of the AR. It is
  below the bar on the dev sets (0.875) and pooled (0.892).
- M2 and both M1 configurations score below "always refuse" (0.380).
- AR6 is not the best AR of its recipe; r2_ar8 is the effective comparator.
- Speed: 18x to 68x is decode-only, with the AR charged one extra forward and, on MPS, run on its slowest
  device. Per request with a cold prompt M3 is 1.3x to 1.5x faster on CPU and M2 1.2x to 1.3x; on the engine
  model M2 is not shown to be faster than the AR.

**Needs retraining to correct (not done)**
- Call order for head-structure fill arms (§1): about 5 to 6 h, or about 3 h for a head with an order output.
- AR6 checkpoint grid (§14): about 40 min. AR6 response block (§17): about 1.6 h.
- All three need the next test set to give a registered number.

**For round 7**
- A fill model must be trained and decoded in one call-order convention.
- Every oracle arm needs the same oracle on the AR side (`osw_ar`).
- Enum slots need a path to the query, or should be chosen by the fill at each value's own width.
- Register a call-row bar next to the all-row bar, and report the always-refuse floor.
- Give the AR comparator a checkpoint grid that brackets its optimum, with step 0 as a candidate.
- Use one rule for leading at / on in time phrases in train and test, or score both forms.
- Report decode-only, prefill + decode and engine + head speed side by side, benchmarked on an idle machine.

## Reproduce

```
cd experiments/diffsan
./r6_errata_chain.sh > r6_errata_chain.out      # about 12 min, CPU; refuses to overwrite: needs new tags
../../.venv-torch/bin/python r6_errata.py --suffix _ERRATA2      # reports + sensitivity + speed, seconds
../../.venv-torch/bin/python test_r6.py --checks 0,1,2,3,4,5,6,7,8,9,10,13,14,15,16,17,21,22,23,24,25,26,11 \
    --m2ptr-heads ckpt/r6_m2ptr_s1000.pt --m3-ckpt ckpt/r6_m3_s4000.pt
```
