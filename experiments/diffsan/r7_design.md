# Round 7 design: can a diffusion SAN reach 0.9 × AR once structure and length are decided outside the canvas?

Status: design, reconciled 2026-11-26 with the round-6 audit (`r6_ERRATA.md`, 30 confirmed findings) and the project lead's decisions (§9). The first version was revised after two critic reviews (Review log at the end); the changes made by the reconciliation are listed in the Reconciliation log after it. No round-7 code, checkpoint or model output exists yet.
Paths are relative to `experiments/diffsan/` unless they start with `data_dl/`.

- Every code reference was checked by reading the file.
- Numbers from the first version come from scratch scripts in `/private/tmp/claude-501/r7/` (Appendix): data-only runs, re-reads of existing round-6 eval files, and CPU probes (forward only, or forward + backward with no optimizer step).
- Numbers added by the reconciliation come from `r6_ERRATA.md` (quoted with their section), from a data-only count (`/private/tmp/claude-501/r7b/order_count.py`) and from a CPU prototype of the round-7 head on random features (`/private/tmp/claude-501/r7b/head7_proto.py`; no model, no data).
- Nothing was run on MPS. No model was run on heldout_fresh4. fresh3 rows and the existing round-6 fresh3 eval files were read for post-hoc composites.
- fresh4 facts in this file are data-only and come from `r7_fresh4_freeze.md`.
- **Round-6 code.** The audit edited `r6_eval.py`, `r6_decode.py`, `r6_report.py`, `r6_bench.py` and `test_r6.py` after the first version was drafted. Round 7 builds on the current files (hashes in `r7_selection_rule.md` §7); the pre-audit copies are in `r6_frozen_20261126/`. No round-1..6 file is edited by round 7.
- Places that rest on a round-6 result are tagged **[A1]**…**[A12]**; §7 gives the audit outcome for each.
- The project lead's decisions are in §9. `r7_selection_rule.md` (chmod 444, written with this revision) binds the rules of §2.4, §2.5 and §5.2; where this file and the rule differ, the rule wins.

---

## 0. Short version

- **Question.** Round 6 left two diffusion variants untested. Both take the structure decision off the masked canvas with heads. E1 fixes value lengths with a copy pointer, E2 with fixed-width slots. Does either reach 0.9 × the constrained AR on the new hand-written test set `heldout_fresh4`, on all 300 rows and on the 186 call rows?
- **Two trained models**, each ONE model on the 8-layer Needle-3 trunk, plus arms that reuse their checkpoints with no further training.

| Arm | Structure from | Widths from | Values from | Trunk | New params | Fill forwards |
|---|---|---|---|---|---|---|
| **M4** (E1, primary) | round-7 head (§2.2), trained end to end | start/end pointer over the query; enums by a scorer that attends to the query; numbers the M3 way; width = token length of the chosen value | ONE diffusion fill forward, copy+range, free among all values of that width | `r5_diff8_s4000` + 4000 joint steps | 995,861 (+1.91%) | ≤ 1 |
| M4W | same checkpoint | width head with a count readout (trained in the same run) | same fill | same | same | ≤ 1 |
| M4P | same | not needed | the pointer's value (M3 decode) | same | same | 0 |
| M4-PoE | same | as M4 | fill log-probs + pointer log-probs per candidate | same | same | ≤ 1 |
| M4-K2 | same | top-2 widths of the least confident slot; the fill picks between the two canvases | same fill | same | same | ≤ 2 |
| **M5** (E2, primary) | round-6 `SchemaHead`, structure parts only, trained end to end | none: every slot has its schema width (PAD-slot layout) | ONE fill forward on the PAD skeleton | `r4_diff8_pad_s2739` + 4000 joint steps | 659,971 (+1.27%) | ≤ 1 |
| M5-2F | same checkpoint | forward 1 commits the PAD boundary of each slot | forward 2 writes the values with the boundary visible | same | same | ≤ 2 |
| M5F | heads on frozen `r4_diff8_pad_s2739` states | none | frozen r4 fill | frozen | 733,715 (+1.41%) | ≤ 1 |
| x_m3_pad (two trunks) | `r6_m3_s4000` heads | none | frozen `r4_diff8_pad_s2739` fill | two trunks | n/a | ≤ 1 |

- **Comparator A\*:** the stronger of `r2_ar8` and AR6 (`ckpt/r6_ar6_s2000.pt`) on fresh4, for every bar. `r2_ar8` is step 0 of the AR6 recipe, so the AR grid is {0, 2000} and no AR is retrained (§9 decision 9).
- **Reference arms, no retraining:** `r2_ar8`, AR6, M1 S1/S2, M2, M3, M2P, M2-ptr and the round-6 oracle arms, all re-run on fresh4.
- **What the measurements already say (read this before the hypotheses).**
  1. **Gold widths are a strong hint, and round 6 gave them to one side only.** A free-string slot has a median of 66–73 copy candidates on heldout_clean / heldout_fresh / fresh2 (78 on fresh3), but only 5–6 of them have the gold width. Round 6's H6c-3 divided M2|OSW (gold structure and gold widths) by AR6|OS (gold structure only): 0.962 as registered, 0.970 in the corrected call order **[A2]**. With the same string widths the AR scores 0.831 and the ratio is 0.872 [0.803, 0.941], inconclusive (errata §5). With gold widths on string slots only the fill scores 115/178 = 0.646; against AR6|OSW (148/178) that is 0.78 (errata §3 counts; point value, no interval). 14 of the 178 rows are decided by enum widths with no forward.
  2. **At equal widths fill and pointer are tied.** M2P|OSW 139/178 = 0.781 against M2|OSW 129/178 = 0.725: +0.056 [−0.017, 0.129] (errata §8) **[A12]**.
  3. **A pointer does not supply gold widths.** Pointer string-width accuracy with gold structure is 0.44 (M3) and 0.46 (M2-ptr) against 0.67 for AR6. "Gold structure + pointer widths + frozen fill" scores 90/178 = 0.506 (M3 widths) and 96/178 = 0.539 (M2-ptr widths) on fresh3: below the pointer arms themselves (0.567 / 0.573) and at 0.68–0.72 of AR6|OS (errata §7, §15). The first version's own composite on all rows ("M3 structure + M3 pointer widths + r5 fill") was 0.540 / 0.450 against M3's 0.560 / 0.487 (fresh2 / fresh3).
  4. **So in M4 the pointer decides most of the outcome.** exact(M4) ≤ P(structure right and every chosen width right); the fill picks among about 6 same-width spans; 114 of 300 rows are refusals decided by the heads. A pass of H7a alone would not show that diffusion writes the values. §1.3 fixes, in advance, what may be claimed.
  5. **A fill must be decoded in the call order it was trained on (errata §1) [A11].** The r5 and r4 trunks were trained on gold order (query-mention order; equal to tool-list order in 1102 of 2221 two-call train rows). Round 6 laid skeletons out in tool-list order and crossed values on swapped rows. Corrected: M2|OSW 128 → 129 and M2|OS 79 → 80 on fresh3. Head-structure arms on a frozen fill cannot be corrected, because the head predicts no order. Round 7: one convention per trunk (§1.6).
  6. **The PAD layout moves the length decision, it does not remove it.** With oracle length the r4 PAD model has value accuracy given structure of 0.52 on fresh2 call rows (AR 0.77, M3 0.62), and 48 of its 82 wrong strings are truncations. "M3 structure × r4 PAD values" composes to 0.473 on fresh2, the same as the r4 PAD model alone (0.470). Better structure alone does not help M5; only a better in-slot boundary does.
  7. **Round 6's one pass came from refusal rows (errata §10, §16).** M3 is at 0.9125 of `r2_ar8` on all 300 fresh3 rows (146 against a bar of 144.0) and at 0.771 [0.637, 0.922] on the 186 call rows; pooled over the four hand-written sets it is 0.892 [0.852, 0.932]. "Always refuse" scores 0.380; M2 (0.353) and both M1 configurations are below it. Round 7 registers a call-row bar next to the all-row bar and prints the floor on every table (§1.1).
  8. **Two round-6 head parts are weak by construction.** The enum scorer reads the query through one vector only: M3|OS is right on 0.79 of enum slots against 0.95 for AR6|OS, and with every wrong enum set to gold M3 would have 161/300 against 160 for `r2_ar8` (errata §2). The width head's readout is an attention average, which carries no count: string-width accuracy 0.19–0.20 on held-out rows (errata §6) **[A1]**. M4's head changes both (§2.2). The M2 and M3 reference arms keep the round-6 head.
  9. **Speed has to be reported three ways (errata §13, §22, §23) [A8].** Round 6's 18× (M3) and 3.5× (M2) were decode-only with one extra AR forward. With that forward moved to the prefill, M2 on cpu1 is 3.05× decode-only, 1.21× with the prefill, and 0.74 [0.65, 0.85] on the engine model with head and host time: the AR is ahead there. M3: 15.96×, 1.32×, 5.09×.
- **Power.** At n = 300 the ratio's 95% interval has half-width about 0.10 (round-6 M3: 0.9125, [0.812, 1.021]); on the 186 call rows about 0.14 (M3: [0.637, 0.922]). A ratio must be about 0.95 or more to "hold" and about 0.80 or less to "fail". The expected M4 result (0.86 ± 0.07) lies inside the inconclusive band, so the conclusions are carried by paired within-model contrasts (half-width about 0.04), not by the primary verdict alone.
- **Honest priors:** H7a (M4, all rows) point pass ≈ 0.30; H7a with the call-row bar also passed ≈ 0.08; a pass that also meets the value-path condition ≈ 0.05; H7b (M5) ≈ 0.10, with its call-row bar ≈ 0.04 (§1.5).

---

## 1. Research question and hypotheses

**RQ7.** With the structure decided by heads trained end to end and the value length fixed outside the masked canvas (by a pointer, or by fixed-width slots), does one diffusion fill forward reach 0.9 × the constrained AR, on all rows and on call rows, and does that forward contribute to the result?

**Primary metric.** Exact match (`evaluate.score` / `D.calls_match`, cap 56) on all 300 heldout_fresh4 rows. Co-reported: the same metric on the 186 call rows (rows with a non-empty gold call list).

**Comparator A\*** (§9 decision 9).
- A\* = the AR with the higher exact on all 300 fresh4 rows among AR6 (`ckpt/r6_ar6_s2000.pt`) and `r2_ar8` (`ckpt/r2_ar8.pt`), both decoded with copy_range; AR6 on a tie.
- A\* is the comparator of **every** bar in round 7: H7a / H7b, the call-row co-bars, the secondaries, struct_acc, and the OS ratios (A\*|OS, A\*|OSW). The first version kept AR6|OS for the OS ratios; round 6 showed that a named weaker AR turns "fails" into "inconclusive" (errata §14), so one comparator is used throughout.
- A\* is chosen once, on all rows. It is not re-chosen on call rows or on the OS subset.
- Every ratio is also printed against the other AR, and against both ARs decoded with `copy_range+vr` (the numeric-refusal prior; on fresh3 it lifts `r2_ar8` from 160 to 165, errata §4). A cell whose label differs between these comparators is flagged "comparator-sensitive".
- `r2_ar8` is step 0 of the AR6 recipe. AR6's registered grid {2000, 3000, 4000} starts after its held-out loss minimum (errata §14); the round-7 grid is {0, 2000}. An AR checkpoint between step 0 and 2000 is not trained (§9 decision 9); the report says that whether one would beat `r2_ar8` is untested.
- Taking the maximum of two ARs that are within noise raises the bar by about 0.01 exact (round 6: 0.533 against 0.517). The report states this next to the verdict.

### 1.1 Hypotheses

| Id | Hypothesis | Bar (pre-registered) |
|---|---|---|
| **H7a** | M4 (seed 0) is non-inferior to A\* | Point verdict: PASS iff exact(M4) ≥ 0.9 × exact(A\*) on all 300 fresh4 rows. Reported with the four-way label of §1.2. |
| **H7b** | M5 is non-inferior to A\* | same with exact(M5) |
| **H7a-call, H7b-call** | The same on call rows (co-reported secondary verdict) | PASS iff exact on the 186 call rows ≥ 0.9 × exact(A\*) on the same rows. Four-way label. It cannot change the H7a / H7b point verdict; it fixes the wording (§1.3). |
| **H7c** | Decomposition ratios (continuity with round 6) | three-way rule |
| **H7e** | Paired lifts on the same fresh4 rows | lift rule (§1.2) |
| **H7d** | Speed claims S1–S3 (§5.6) | CI lower bound of the latency ratio > 1, per accounting |

Only M4 and M5 can produce a headline pass. A pass by M4P is a pointer result, by M4-PoE or M4-K2 a hybrid result, by x_m3_pad a two-trunk result; each is reported under that name.

**Always-refuse floor.** An arm that outputs `[]` on every row scores 114/300 = 0.380 on fresh4 (0 on call rows, 1 on refusal rows; data-defined). The floor is a row of every results table. An arm below it is flagged "below always-refuse". On fresh3 the floor was 0.713 of `r2_ar8`.

**Statistics**, descriptive only, as round 6: paired bootstrap B = 10,000 with `default_rng(0)`; one-sided non-inferiority p on x_i = d_i − 0.9 a_i with Holm over the family {M4, M5}, once for the all-row bars and once for the call-row bars; exact one-sided McNemar (`r5e_primary_stats.py`, `r4e_stats.paired`). M3, M2 and M1 are reference replications outside the Holm family.

**H7c ratios.** struct_ok and struct_acc as in round 6 (`r6_eval.struct_ok_of`) **[A4]**. OS subset = call rows whose gold block is in the Grammar4 copy+range language (`r6_eval.os_member`; the same rows in either call order, asserted) **[A3]**; 178 of 186 call rows are expected on fresh4. Every ratio has the same oracle on both sides (§1.6).

| Id | Quantity | Bar | Round-6 value it continues |
|---|---|---|---|
| H7c-1/M4, /M5 | struct_acc(model) − struct_acc(A\*) | ≥ −0.05 (diff) | against AR6: M2 −0.060 inconclusive; M3 +0.047 holds |
| **H7c-2′** | M4\|OSWs / A\*\|OSW: gold structure and the gold token widths of the copy-string slots on **both** sides | ≥ 0.9 | post hoc on fresh3: M2 115/178 against AR6\|OSW 148/178 = 0.78 (errata §3, §5; point only) **[A2]** |
| H7c-3 | M4\|OS (gold structure, pointer widths, M4 fill) / A\*\|OS | ≥ 0.9 | composite of round-6 parts: 0.68–0.72 (errata §7) |
| H7c-3w | M4W\|OS (gold structure, end-to-end width head with count readout, M4 fill) / A\*\|OS | ≥ 0.9 | M2\|OS 0.602 fails (0.594 as registered) **[A1]** |
| H7c-4 | M5\|OS (gold structure, PAD skeleton, M5 fill) / A\*\|OS | ≥ 0.9 | — |
| H7c-5 | exact(M4) − exact(M4P), same checkpoint and structure: pointer width + fill against the pointer's own value | ≥ 0 (diff), on two row sets (below) | none. Round 6's H6c-5 compared width head + fill with the pointer (+0.063) and is a different contrast (errata §8). |
| H7c-6 | M3 ≥ 0.9 × A\*, on all rows and on call rows | fresh4 one-shot point verdicts + four-way labels; pooled estimate (§5.5) | fresh3: 0.9125 all rows, 0.771 call rows; pooled over four sets 0.892 **[A5]** |

Printed without a verdict, because the oracle is unequal (the fill gets enum and number widths that the AR automaton does not): M4|OSW / A\*|OS (round 6's H6c-3: 0.962 registered, 0.970 corrected) and M4|OSW / A\*|OSW (the errata's post-hoc 0.872). They are continuity numbers and upper bounds for H7c-2′.

H7c-3, H7c-3w and H7c-4 are expected to miss their bars (§1.5). They stay as continuity rows; the informative versions are the paired lifts below.

**H7c-5 row sets.** M4P decodes in M3's language and renders a failed call when the pointer has no candidate; M4 falls back to the width head and a free fill, and writes e-mails as `str_free`. So the difference is computed on:
- (a) all 300 rows: the system-level number;
- (b) the M3-reachable rows without a format-string slot (data-defined by `r7_eval.py --reach`; 172 of 186 call rows are reachable): the choice-level number. **The decision-table sentence reads (b).**
- Rows with a fallback slot are printed separately. M4P is also reported at its own best dev checkpoint (M4P\*), because the shared checkpoint is selected to maximise M4.

**H7e paired lifts** (same rows, fresh4; every gold-structure arm is laid out in its own trunk's training order, §1.6, so the lifts are read on all OS rows and printed split into reordered and same-order two-call rows):

| Id | Contrast | Question | Rule |
|---|---|---|---|
| L1 | exact(osh_m4) − exact(os_m2) | Does an end-to-end width head with a count readout beat the frozen round-6 one? (two changes at once, §2.7) | lift |
| L2 | exact(os_m4) − exact(osh_m4) | Pointer or width head as the width source? | lift, two-sided |
| L3 | exact(osw_m4) − exact(osw_m2) | Did joint training erode the fill? (two fills, both with all gold widths) | ≥ −0.05, three-way |
| L4 | exact(os_m5) − exact(os_m5f) | Does joint training improve the PAD fill? | lift |
| L5 | truncated-string rows, os_m5 − os_m5f | Does it reduce truncation? | lift, expected sign negative |
| L6 | exact(M4-K2) − exact(M4) | Does letting the fill choose between two widths help? | lift |
| L7 | exact(M5-2F) − exact(M5) | Is one mean-field pass the cause of the PAD boundary errors? | lift |
| L8 | exact(M4) − exact(M4W); exact(M4) − exact(M3) | Pointer widths against width head; M4 against the best zero-forward model (M3 has the round-6 enum scorer, M4 the round-7 one) | lift, two-sided |
| L9 | exact(osws_m4) − exact(osws_m4p) | Fill against pointer when both get the same gold string widths | lift, two-sided. Round 6, post hoc: pointer ahead by 0.056, unresolved. |

**Named quantities printed with H7a** (no bar):
- refusal-row exact and ratio, and the number of `[]` outputs, next to the call-row co-verdict (`r6_report.t_callsplit`);
- slot-level pointer/fill disagreement rate (share of pointer-width slots where the fill's value differs from the pointer's);
- fill accuracy among same-width candidates against a uniform-choice baseline (mean of 1 / number of candidates of the chosen width), on slots of struct_ok rows whose chosen width is the gold width;
- value accuracy per slot kind (enum / number / string / format) on the gold-structure arms, the same slots for every arm (`r6_report.t_kind`); the enum column tests item 8 of §0;
- equal-information controls on the OS rows, all with gold structure and gold string widths: A\*|OSW, the other AR|OSW, M4|OSWs, M4P|OSWs, M3|OSWs, M2P|OSWs, M2|OSWs and the string-choice floor uniform|OSWs.

**Secondary arms**, bar exact ≥ 0.9 × exact(A\*) on all 300 rows, with the call-row co-verdict next to it: M4W, M4P, M4-PoE, M4-K2, M5F, M5-2F, x_m3_pad.

### 1.2 Rules

**Three-way rule (round 6, unchanged).** Paired bootstrap CI from `r4e_stats.paired`, applied by `r6_report.quantity` / `three_way`:
- holds: the point estimate clears the bar AND the 95% CI lower bound clears (bar − 0.05);
- fails: the 95% CI upper bound is below the bar;
- inconclusive: anything else. A table row that rests on an inconclusive cell is reported as inconclusive.

**Four-way label for H7a, H7b, their call-row co-verdicts and H7c-6** (the same rule, split by the point verdict), with the sentence the paper will use:

| Label | Condition | Sentence |
|---|---|---|
| pass-holds | ratio ≥ 0.9 and CI lower ≥ 0.85 | "X reaches 0.9 × the AR (ratio r, CI [lo, hi])." |
| pass-inconclusive | ratio ≥ 0.9 and CI lower < 0.85 | "X's point estimate clears the bar (r), but the interval [lo, hi] does not exclude a ratio below 0.85. At n = 300 this is not evidence of non-inferiority." |
| fail-inconclusive | ratio < 0.9 and CI upper ≥ 0.9 | "X's point estimate is below the bar (r). The interval [lo, hi] includes 0.9, so the test does not show that X is worse than 0.9 × the AR." |
| fails | CI upper < 0.9 | "X is below 0.9 × the AR (r, CI upper bound hi)." |

The sentences name the row set ("on all 300 rows" / "on the 186 call rows", with n in place of 300).

Minimum detectable gap, stated in the prereg: with a half-width of about 0.10 (0.14 on call rows), "pass-holds" needs a ratio of about 0.95 or more and "fails" about 0.80 or less. On the 186 call rows the two thresholds are about 0.99 and 0.76.

**Lift rule** (paired difference, bar 0, no slack): "up" iff the 95% CI lower bound > 0; "down" iff the upper bound < 0; otherwise "unresolved". Two arms from one checkpoint that disagree on about 10% of rows give a half-width of about 0.04.

### 1.3 What may be claimed (fixed before fresh4)

The value path is tested separately from the bars. **Value-path condition V:** H7c-3 holds, OR exact(M4) − exact(M4P) on the 186 call rows has a 95% CI lower bound > 0.

**M4** (§9 decision 5; first matching row):

| H7a (all rows) | H7a-call | V | Wording |
|---|---|---|---|
| PASS | PASS | met | "A diffusion SAN reaches 0.9 × the AR on all rows and on call rows", with both four-way labels. |
| PASS | PASS | not met | "M4 clears both bars through its head and pointer decisions. The diffusion pass changes k% of slots and does not beat the pointer." (k = the slot disagreement rate.) Reported as a head/pointer pass, not a diffusion pass. |
| PASS | FAIL | any | "M4 clears the all-row bar. On the 186 call rows it is at r of the AR ([lo, hi]); the pass is carried by refusal decisions." Reported as a refusal-row pass. If V is not met, the head/pointer sentence is added. No claim that diffusion writes the values. |
| FAIL | any | any | "M4 does not reach 0.9 × the AR", with the four-way label and the call-row ratio next to it. |

**M5.** There is no pointer: the fill writes every value token and the in-slot length, so no value-path condition is needed.

| H7b (all rows) | H7b-call | Wording |
|---|---|---|
| PASS | PASS | "Fixed-width slots with structure heads reach 0.9 × the AR on all rows and on call rows", with both labels. |
| PASS | FAIL | "M5 clears the all-row bar. On call rows it is at r of the AR; the pass is carried by refusal decisions." |
| FAIL | any | "M5 does not reach 0.9 × the AR", with the label and the call-row ratio. |

An arm below the always-refuse floor gets the sentence "X scores below an arm that refuses every request" in place of any ratio sentence.

### 1.4 How to read the decomposition (rows in order, first match wins)

**M4.**

| H7c-1/M4 | H7c-2′ (fill, same oracle) | H7c-3 (pointer widths) | Answer |
|---|---|---|---|
| holds | holds | holds | With structure and widths decided outside the canvas, one diffusion pass writes the values at the AR's level. Report H7a, H7a-call, H7c-5 (b), L8 and L9 with it: if M4 − M4P is not "up", the pointer that set the widths would have done as well alone. |
| holds | holds | fails | The width decision is still the cause, with a pointer too. Read L1, L2 and H7c-3w. If H7c-3w also fails, the width-head failure of round 6 was **not fixed by joint training and a count readout at the selected γ**; the three width accuracies (M2 frozen head, M4 width head, pointer top) and the logged head and token gradient norms are printed next to it. Which of the two changes mattered is not separated: that needs a width-only run, which this round does not have. |
| holds | fails | any | The fill is below the AR when both know the string widths. Read L3 and L9: if L3 fails, joint training cost the fill; if it holds, the fill was never at the AR's level at equal information (round 6: 0.78–0.87) and round 6's 0.96 was the width hint. |
| fails | any | any | End-to-end training from the diffusion checkpoint, at the selected γ and next to a token loss, did not bring structure to the AR's level. struct_acc(M3) on the same rows is printed. **Init, damping and loss competition are not separated** by this design. |

**M5.**

| H7c-1/M5 | H7c-4 (PAD fill, gold structure) | Answer |
|---|---|---|
| holds | holds | Fixed-width slots plus heads are enough. Report H7b and H7b-call with it. |
| holds | fails | The in-slot PAD boundary is the remaining cause. Read L7: if M5-2F − M5 is "up", one mean-field pass was the cause and a second forward repairs it (at its engine cost); if not, the model cannot place the boundary. Report L4, L5 and the truncated / longer / other counts. |
| fails | holds | Structure. |
| fails | fails | Both. |

If H7a and H7b both fail while M3 passes H7c-6 again on all rows, the round-6 conclusion stands with the errata's qualification: the working model is the pointer, it clears the bar through refusal rows, and a diffusion pass adds nothing on this task. If M3 fails H7c-6 on fresh4, the pooled estimate (§5.5) is the number to report and round 6's pass is read as a marginal single-set result.

### 1.5 Priors (stated, not bars; revised with the audit outcome)

| Quantity | Prior | Why |
|---|---|---|
| H7a (M4, all rows) | point PASS ≈ 0.30. Labels: pass-holds ≈ 0.05, pass-inconclusive ≈ 0.25, fail-inconclusive ≈ 0.45, fails ≈ 0.25. Expected ratio 0.86 ± 0.07. | §0 items 3–4: the composite of round-6 parts is 0.02–0.04 below M3, and M3 sat at 0.913 twice. Upside: joint training with r5_aug on the decode-time canvas and order; an enum scorer with a path to the query (errata §2 puts the enum headroom of a pointer arm at up to 15 rows on fresh3; how much of it the new scorer recovers is untested). |
| H7a-call (M4, 186 call rows) | point PASS ≈ 0.10; expected ratio 0.76 ± 0.10 | M3 is at 0.771 on fresh3 call rows and 0.795 on fresh2 (errata §10). M4 needs structure, every width and the fill right on a call row. |
| H7a PASS and H7a-call PASS | ≈ 0.08 | The two are strongly correlated. |
| H7a PASS, H7a-call PASS and V met | ≈ 0.05 | The fill must also beat the pointer or hold the OS ratio. |
| H7b (M5) | point PASS ≈ 0.10; expected ratio 0.75–0.82; H7b-call ≈ 0.04; M5 below the always-refuse floor ≈ 0.15 | §0 item 6. Value accuracy given structure must rise from 0.52 to about 0.70. The floor (0.380) is about 0.71 of the AR. |
| H7c-1 | M4 holds ≈ 0.55, M5 ≈ 0.50 | M3 (trained trunk) held; frozen heads did not. |
| H7c-2′ (same oracle) | holds ≈ 0.10; point ≥ 0.9 ≈ 0.20 | The frozen fill is at 0.78 with string widths only and 0.87 with all widths (§0 item 1). Training on the decode-time order adds a few rows; the enum and number widths now come from the pointer. |
| H7c-3, H7c-3w, H7c-4 | each holds ≈ 0.05–0.10 | Composite M4\|OS ≈ 0.68–0.72 × AR6\|OS; H6c-3w "would very likely still fail with pointer-quality widths" (errata §6); PAD value accuracy 0.52 against 0.77. |
| L1 (width head, end to end, count readout) | "up" ≈ 0.6 | String-width accuracy of the round-6 readout is at the level of a constant (0.19); a readout that can count should beat it. Whether it reaches the pointer (L2) is open. |
| L6 (K2), L7 (2F) | "up" ≈ 0.2 and ≈ 0.3 | An overconfident pointer makes the second width rarely right; a visible boundary may stop truncation. |
| L9, H7c-5 (b) | L9 "up" (fill ahead) ≈ 0.05, "down" ≈ 0.3; H7c-5 (b) point ≥ 0 ≈ 0.4, "up" ≈ 0.05 | Round 6 at equal widths: pointer ahead by 0.056, unresolved (§0 item 2); the 2×2 of the first version. |
| H7c-6 (M3) | fresh4 all rows: point PASS ≈ 0.45. Call rows: point PASS ≈ 0.05. Pooled fresh3 + fresh4 ratio ≥ 0.9 ≈ 0.45 | Two results at 0.913, both dev sets and the four-set pool below 0.9 (errata §16); call rows at 0.77. |
| H7d (§5.6) | S1 decode-only: M4 ≈ 0.95, M5 ≈ 0.90. S2 prefill + decode: M4 ≈ 0.90, M5 ≈ 0.85. S3 engine + head: M4 ≈ 0.03, M5 ≈ 0.02 | M2 in round 6, AR lead forward removed: 3.05×, 1.21×, 0.74 [0.65, 0.85] (errata §13). M4 adds pointer scoring and candidate tokenisation to M2's host work; M5's canvas is 1.33× longer. |

### 1.6 Conventions that hold for every arm (errata "For round 7"; §9 decision 9)

**(a) One call-order convention per trunk: a fill is decoded in the order it was trained on.**

| Trunk | Trained on | Arms | Skeleton order | In convention |
|---|---|---|---|---|
| M4, M5 (round 7) | tool-list order (`r7_common.seg_canon`, §2.3) | every M4 / M5 arm: head structures and gold structures (os_m4, osh_m4, osw_m4, osws_m4, os_m5, os_m5_2f) | tool-list | yes |
| `r5_diff8_s4000` (frozen) | gold = query-mention order | gold-structure arms: os_m2, osw_m2, osws_m2, os_m1, osw_m1 | gold (`r6_eval --os-order gold`, the audit's default) | yes |
| `r4_diff8_pad_s2739` (frozen) | gold order | gold-structure arm: os_m5f | gold | yes |
| the two frozen trunks | gold order | head-structure arms: m2, M5F, x_m3_pad | tool-list: the head predicts no order | **no**, on reordered two-call rows |
| AR, pointer arms | — | A\*, AR\|OS, AR\|OSW; M3, M4P, M2P, M2-ptr | no skeleton; `D.calls_match` ignores call order | n/a |

- fresh4 has 18 two-call rows; 7 are reordered (0030, 0080, 0179, 0180, 0228, 0230, 0278; data only). heldout_clean and heldout_fresh have 7 each.
- The three arms outside the convention cannot be brought into it without a head that outputs the call order, which round 7 does not train (§6.4). Each is reported as a lower bound, with the `--oracle-call-order` variant of the audit (`m2_oco`, `m5f_oco`, `x_m3_pad_oco`: the head structure is put in gold order when its tool set equals gold's) as a labelled upper-bound diagnostic. The two can differ by at most 7 rows. A bar verdict of M5F or x_m3_pad whose label differs between the two is flagged "order-sensitive". Round 6: the oracle order moved M2 from 106 to 107 on fresh3 (errata §1).
- For continuity with the round-6 files as run, `os_m2_canon`, `osw_m2_canon` and `os_m5f_canon` (frozen fills in tool-list order) are printed as diagnostics.

**(b) Every oracle arm has the same oracle on the AR side.**

| Oracle | Model-side arms | AR-side arm | Carries a verdict against the AR |
|---|---|---|---|
| gold structure | os_m4, osh_m4, os_m4p, os_m5, os_m5_2f, os_m5f, os_m2, os_m2p, os_m3, os_m1 | os_ar6, os_r2_ar8 (`r6_decode.ar_cn` + `OSCN`) | yes |
| gold structure + gold token widths of the copy-string slots (exactly the slots in the AR automaton's `RowConstraints.str`; asserted per row) | osws_m4, osws_m4p, osws_m3, osws_m2, osws_m2p, osws_unif | osw_ar6, osw_r2_ar8 (`r6_decode.ar_cn(widths=…)`, the audit's `osw_ar`) | yes |
| gold structure + gold widths of **all** slots | osw_m4, osw_m2, osw_m1, osw_m2p | none: the AR automaton restricts copy slots only | **no**. Used for fill-against-fill contrasts (L3) and printed against A\*\|OSW as an upper bound. |
| gold call order for a head structure (`_oco`) | m2_oco, m5f_oco, x_m3_pad_oco | not needed: the AR emits its own order and the scorer ignores order | diagnostic only |

- In an `osws` fill arm the enum and number widths come from the arm's own width source (M4: the selected `wsrc`; M2: its width head), as the AR chooses its own enums and numbers.
- In an `osws` pointer arm only the copy-string candidates are restricted to the gold width (`r6_eval.goldw_cands`, kept for those slots only).

**(c) Every table has the always-refuse row, and every all-row bar has its call-row co-verdict (§1.1).**

**(d) Time phrases.** fresh4 has no gold time phrase that directly follows "at" or "on" (`r7_fresh4_freeze.md` §2), so the train / test mismatch of errata §18 cannot occur on it. fresh3 has 4 such rows; the pooled analysis prints the estimate with and without them (§5.5).

---

## 2. Arm E1: M4 (end-to-end heads, pointer widths, one diffusion fill)

### 2.1 How one trunk serves the heads and the fill

- The prompt is causal and never attends to the block (`diffusion.build_attention_mask`, `prompt_sees_response=False`; `r2_train.anneal_mask(resp, valid, 1.0)` is the same mask). In a training forward over `[BOS] + prompt + block`, the prompt-position states are the states the decoder's causal prefill produces.
  - Measured on CPU with `r5_diff8_s4000`, 3 heldout_clean rows: max |joint − prefill| = 1.9e-5 (states reach 1.54). `test_r7` check 1 asserts < 3e-5.
- **Training:** one forward per batch. Heads and pointer read the prompt positions of `h`; the token loss reads the block positions of the same `h`.
- **Decode:** `r6_common.prefill_states` (causal KV prefill, every arm pays it) → heads, pointer and widths from `h_all` → ONE `r5_decode.cached_forward` on the skeleton. This is M2's decode path with a trained trunk and a different width source.

### 2.2 Heads: the round-7 head (`r7_common.SchemaHead7`)

`SchemaHead7` subclasses `r6_common.SchemaHead(widths=True, values=True)` (structure parts, width head, pointer parts: 930,323 parameters, confirmed by the critic) and adds two terms. Both answer a round-6 audit finding (§9 decision 7). `r6_common.py` is not edited.

| Part | Round-6 form | Defect (errata) | Round-7 form | Added parameters |
|---|---|---|---|---|
| Enum scorer | score(v) = a_v · W_enum z. z is built from `h_last` and the key anchor only. | §2: no path to the query tokens. M3\|OS enum accuracy 0.79 against 0.95 for the AR. | score(v) = a_v · W_enum z + max_i (W_eq a_v) · a_i over the query tokens i: each enum value looks for its own evidence in the query, as the span pointer does for positions. | `w_eq`: 256 × 256, no bias = 65,536 |
| Width readout | logits = width([z ; Σ_i att_i a_i]), att = softmax over query tokens | §6: an attention average carries no count. String-width accuracy 0.19–0.20 held out, 0.99 on dev. | logits_w − softplus(α) · \|c − w\| for w = 1…16, with the soft token count c = Σ_i σ((W_q z) · a_i / 16 + b): a sum over query tokens, not an average. | `cnt` = (b, α), initialised (0, −4) = 2 |

- **995,861 parameters.** Total 53,150,709 (+1.91%), under the +2% limit of 53,197,944. No LenHead.
- **Checked on random features** (CPU prototype, Appendix): with `w_eq = 0` and the count term off, both scorers equal the round-6 functions bit for bit; duplicating every query token leaves the round-6 width logits unchanged (7e-8) and changes the round-7 ones; replacing the query states leaves the round-6 enum scores unchanged (0.0) and changes the round-7 ones; `C.load_head` refuses a round-7 state dict (unexpected keys `cnt`, `w_eq.weight`), so an M4 checkpoint cannot be loaded as a round-6 head by mistake.
- **Not checked:** that either term helps on real states. The count is a feature, not the answer: a span's token count in the query can differ from the value's token count in isolation, and for enum and number slots the width is not a span length, so the base logits still carry those.
- **How the round-6 code sees the new head.** `r7_common.value_scores_row` and `width_logits_row` call the round-6 functions and add the new term only when the head is a `SchemaHead7`. They are installed on `r6_common` at import (§6.1), so `r6_train_heads.row_loss` / `evaluate` / `head_decode` and `r6_decode.head_widths` / `ptr_values` work unchanged. For a round-6 head the result is the original tensor.
- **What this means for comparisons, stated plainly.** M4, M4W, M4P, M4-PoE and M4-K2 use the round-7 head. M3, M2, M2P and M2-ptr use the round-6 head and are not retrained. M4P against M3 and M4W against M2 therefore include the head change (§4).

One checkpoint gives M4, M4W, M4P, M4-PoE and M4-K2. They are the same model with different decode rules, so contrasts between them carry no training noise.

### 2.3 Training rows and canvas

- **Rows:** `C.load_rows("train_r3")` + `C.load_rows("r5_aug")` through `C.Sampler(train, aug, seed)`: the round-6 sampler, unchanged **[A6]**.
- **Block in decode order: one convention for training and decoding (§1.6 a) [A11].** The decoder emits calls in tool-list order; `seg_ids` keeps gold order, which is query-mention order (1,119 of 7,387 train call rows and 1,528 of 8,447 aug rows differ; of the 2,221 two-call train rows 1,102 have the same order both ways, errata §1). M4 trains on the tool-list ("canonical") order: `r7_common.seg_canon(r, tok)`. The heads do not predict order, so this is the only order the decoder can render. The audit named the two ways to meet the convention: canonicalise the targets, or give the head a call-order output. Round 7 takes the first for M4 and M5.
  - Consequence at init: the starting checkpoint has never seen this order. On 20 sampler batches at M4's init, reordered rows have L_tok(t = 1) of 14.9 nats (median, n = 21) against 0.00 (median; mean 0.32, n = 82) for same-order rows. Whether 4000 steps teach the order is not known; it is logged (§2.5).
- **Noise: skeleton only.** Literals and EOS visible, value tokens masked with probability t per row, t = 1 with probability 0.5, else U(0, 1). No PAD tail.
  - Built by `r5_train.make_batch(rows, [2]*B, gen, A, device)` with `A = SimpleNamespace(slack_gen=0, skel_t1=0.5, pad_T=64, w_struct=2.0, pad_weight=0.5, pad_near=4, pad_far_weight=0.1)`. The critic ran this forward and backward on CPU.
  - Rows without a value slot (refusals, zero-argument calls) fall back to kind 0 inside `make_batch`; `r7_common.tok_loss` gives them weight 0.

### 2.4 Loss and the damping factor γ

```
h      = model.hidden(noisy, attn_mask=anneal_mask(resp, valid, 1.0), exit_depth=8)
feats  = feats_from_h(h, plen, preps, gamma)            # per row: h_last, query-token states, anchors
L_head = batch_loss([row_loss(head, f, r, p) ...])      # ncalls CE + tools BCE + keys BCE + width CE + pointer loss
L_tok  = mean over rows with a masked position of (mean CE over that row's masked value tokens)
L      = L_head + 1.0 * L_tok
```

- `row_loss` and `batch_loss` are `r6_train_heads`' functions, unchanged **[A7]**; through the wrappers of §2.2 their width and pointer terms use the round-7 scorers. All terms are teacher-forced on the gold structure. Every loss weight is 1.0.
- `feats_from_h` returns `gamma * x + (1 - gamma) * x.detach()`: the heads get the full gradient, the trunk gets γ × the head-loss gradient.
- **γ is chosen from {1.0, 0.1} by a dev-only pilot rule, not fixed.** The first draft fixed γ = 0.1 from a 2-batch probe on gold-order batches. The corrected probe (20 sampler batches in tool-list order, M4's init, t = 1, CPU, no optimizer step) gives:

| Trunk gradient norm | min | median | mean | max |
|---|---|---|---|---|
| token loss | 8.4 | 154 | 225 | 822 |
| head loss at γ = 1 | 11.6 | 33.7 | 46.5 | 98.6 |
| ratio token / head, γ = 1 | 0.09 | 5.5 | 6.9 | 31 |
| ratio token / head, γ = 0.1 | 0.95 | 55 | 69 | 309 |

  - On the 6 batches without a reordered row the two are at parity at γ = 1 (token 52, head 56, medians).
  - So at the start the token loss outweighs the head gradient, and γ = 0.1 would leave the heads about 50× weaker than the token loss in the trunk. M3 needed the full head gradient for 4000 steps to move from 0.538 to 0.605 on dev.
  - The opposite risk is late in training: M3's total gradient norm (head parameters included) grew to 320–450 after step 3000. Nothing measured here says how much of that reaches the trunk.
- **γ rule (frozen in `r7_selection_rule.md` §3, with the exact definitions of every quantity; §9 decision 3).** Run the 300-step pilot (§2.5) at γ = 1.0 and at γ = 0.1. Choose γ = 1.0 iff, at step 300 on hc + hf,
  - the teacher-forced fill exact at t = 1 (FX: every masked position's argmax equals its target, on the gold skeleton in tool-list order) at γ = 1.0 is at most 0.03 below the one at γ = 0.1, AND
  - L_head at γ = 1.0 is below L_head at γ = 0.1.
  - Otherwise γ = 0.1. A γ whose pilot diverges (§2.5) is out; if both diverge, both pilots are repeated at lr 5e-5 and the rule is applied to those; if both diverge again, the arm is not trained and the lead is told. No test set is involved.
  - **The γ not chosen is not trained**, also not as an ablation.
- The clip of 1.0 acts on the total norm, so early steps with a reordered row are dominated by the token loss at either γ.
- Both trunk gradient norms (head, token) are logged every 100 steps (one extra backward on those steps).

### 2.5 Init, optimizer, budget, seeds

- **Init: `ckpt/r5_diff8_s4000.pt`** (sha256 c6d4441e…), loaded with `common.load_model("zero_masked", dev, ckpt)`. Head: PyTorch defaults + `set_prior`, as M3.
  - Rejected: `r2_ar8` and `r6_m3_s4000`. Their trunks cannot fill: skeleton t = 1 token CE of 14–18 nats on `r6_m3_s2000` (CPU probe). Round 3 needed 12,000 steps from `r2_ar8` to learn to fill (heldout_clean S2: 0.397 at 2,000 steps, 0.457 at 12,000).
  - `r5_diff8_s4000` fills in gold order (same-order rows: mean CE 0.32). It still has to learn the tool-list order (§2.3).
- **Optimizer = the M3 recipe:** AdamW (0.9, 0.95), wd 0, trunk lr 1e-4, head lr ×10, warmup 200, cosine to 10% over the horizon, clip 1.0, B 8, `pad_T` 64, `torch.set_num_threads(4)`, `mps.empty_cache()` every 10 steps. All 52,154,848 ladder parameters and the head are trained.
- **Steps:** 4000; checkpoints at 2000, 3000, 4000 → `ckpt/r7_m4_sNNNN.pt` via `C.save_m3(..., round=7)`. The file is read with `r7_common.load_r7`, which builds a `SchemaHead7`; `C.load_r6` refuses it (strict keys, §2.2). An extension rerun writes `ckpt/r7_m4x_sNNNN.pt`, so no file is moved or overwritten.
- **LR pilot rule (frozen in `r7_selection_rule.md` §3).** 300 steps of the 4000-step schedule at lr 1e-4. At steps 0/100/200/300, on hc + hf, the pilot records **separately**: L_head (LH); L_tok at t = 1 (LT; all value positions masked, so no random mask is involved), also split into reordered and same-order rows; the head-decode exact (PX: M4P's exact for M4, structure accuracy for M5); the teacher-forced fill exact (FX). The arm is "diverged" iff
  - a loss or gradient norm is non-finite, or
  - L_tok alone ends more than 0.5 above its own minimum (`r6_train_m3.pilot_verdict` on that curve), or
  - the round-6 sum rule fires (L_head + L_tok ends more than 0.5 above its minimum) while the head-decode exact at step 300 is not above its step-100 value.
  - A diverged γ is out. If both γ pilots of an arm diverge, both are repeated at 5e-5 and the arm runs at 5e-5 (§2.4). Reason for the split: a fresh head's loss falls by more than 1 nat in 100 steps (M3 pilot: 5.03 → 3.71 → 3.80), so the sum hides a rising L_tok; and a rising L_head with rising exact is overconfidence, not divergence. `r5_diff8_s4000` came out of a phase run at 5e-5, so the pilot is the only test of 1e-4.
- **Extension rule (the stricter version, §9 decision 4; frozen in `r7_selection_rule.md` §4).** Round-6 text, with one added condition: rerun from the init with 8000 steps (cosine over 8000, checkpoints every 1000, selection among that run's {2000, …, 8000}) iff the hc + hf mean exact of M4 (`wsrc=top`) at s4000 exceeds s3000 by more than 0.02 AND the difference is positive on heldout_clean and on heldout_fresh separately. The added condition keeps a 0.02 difference that one seed can produce from doubling the budget. Applied to seed 0 only, at most once.
- **Seeds.** Seed 0 is the primary model, fixed before training. Seeds 1 and 2 are replicates with seed 0's γ, lr, schedule, selected step and knobs: no selection of their own, no best-of-seeds. **They are trained and evaluated after the primary fresh4 run (§9 decision 2; §5.3 step 10), so they cannot delay or influence it.** They are evaluated on hc + hf and on fresh4 and reported as a spread (min / mean / max of exact and of the ratio, on all rows and on call rows). The report adds "seed-robust" iff all three seeds give the same H7a point verdict. The primary result is seed 0 whatever the replicates show.
- **Monitoring every 500 steps (never used for selection):** `r6_train_heads.evaluate` on dev256 / hc / hf from prompt-only forwards (structure accuracy, width accuracy, pointer exact), printed next to M3's logged value at the same step; L_tok at t = 1 on reordered and same-order rows; the teacher-forced fill exact on hc64.

### 2.6 Decode (`r7_decode.m4_decoder`)

```
cache, h_all = C.prefill_states(model, rv);  f = C.row_feats(h_all, lay)
st, sl = X.head_structure(head, f, tools, C.admissible_fast(tools, query, tok))     # exact MAP, AR-language pruning only
slots  = C.slots_of(st)
if not slots: return direct render (refusal or zero-argument calls; no z, no forward)
z      = C.slot_z(head, f, sl["u"], slots)
ps     = C.value_scores_row(head, f, z, slots, cands)       # pointer scores per candidate (C.row_cands, words=True)
wl     = C.width_logits_row(head, f, z)                     # width head: fallback only
widths, ptr, src = ptr_widths(g, st, tools, slots, cands, ps, wl, tok, wsrc)        # None for a slot with no feasible width -> FAILED
d  = X.fill_decoder(g, st, widths, 0, tok)                  # g = X.grammar(rv, tok): Grammar4 contig, copy + range
lp = R5.cached_forward(model, cache, [d.canvas()])[0];  d.update([lp])              # the ONE forward, pinned Viterbi
```

- **Width of a candidate value** = its token count in isolation, the tokenisation the grammar and the targets use (`r7_decode.cand_width`): span → `len(tok.encode(text))`; enum → `len(tok.encode(literal))`; number → `len(tok.encode(json.dumps(C.number_value(v, schema))))`. On heldout_clean and heldout_fresh this equals the gold width for 279/279 and 286/286 gold slots (design measurement, not re-checked by the critics).
- **Width source `wsrc`** (dev knob). F_s = `C.slot_widths(g, uid)` is the grammar-feasible set.
  - `top`: the width of the highest-scoring candidate whose width is in F_s. This is the user's wording: the chosen span fixes the length.
  - `marg`: argmax over w ∈ F_s of the summed softmax mass of the candidates of width w.
  - Fallback: no candidate with a width in F_s → the width head masked to F_s (`C.choose_widths`). F_s empty → failed call, as in M2. Fallback slots are counted and their rows listed.
- **The fill is free among all grammar values of the chosen width.** Language = the AR's copy+range language (e-mail is `str_free`).
- **Pointer and fill disagree → the fill's value is the output.** The row file records per slot: pointer value, fill value, `agree`, `width_src` (ptr | head), the number of same-width candidates. `r7_report` prints the named quantities of §1.1 from these.
- **Enum slots.** The pointer's width for an enum slot is the token length of the value its scorer ranks first; the fill then chooses among the enum values of that width with the query in view. The round-7 scorer attends to the query (§2.2), which is the audit's first remedy for the enum gap; the fill's choice among same-width values is a partial form of the second.
- **A wrong width is a wrong row whatever the fill writes.** In M4 the fill has no say in the length. M4-K2 (§2.7) is the one variant where it has.
- `C.row_cands` raises `NotImplementedError` on boolean / const slots. No split has one today; `test_r7` asserts it.

### 2.7 Variants on the same checkpoint (no training)

- **Pinned fill decides nothing.** If the fill is pinned to the pointer's span, the output is the pointer's value for every slot whose candidate lies in the fill's language. That arm is M4P with one wasted forward and is not run; `test_r7` check 9 proves the identity on dev rows (restricted to candidates whose width is in F_s: number candidates wider than 6 tokens are outside the fill language).
- **M4P:** `X.ptr_values` + `X.ptr_decoder` on M4's structure. Zero fill forwards. An empty candidate list renders a failed call, as M3.
- **M4W:** `X.head_widths` + the same fill: M2's decode on the jointly trained checkpoint. M2 → M4W changes several things at once (trained trunk, pointer co-training, skeleton-only noise, tool-list order, 4000 head steps, **and the count readout of §2.2**), so L1 reads "end-to-end training with a count readout, as done here", not "trunk unfrozen" alone. M4W stays a secondary (§9 decision 7).
- **M4-PoE:** after the forward, each enumerable slot is re-chosen as argmax over its width-w candidates of Σ_i lp[p+i, tok_i] + log softmax(pointer scores)[c]. No temperature is fitted.
- **M4-K2:** the fill takes part in the length decision.
  - Slot s\* = the enumerable slot with the smallest top width mass under `marg`, among slots with at least two candidate widths in F_s. No such slot → M4-K2 = M4.
  - Two skeletons (top-1 and top-2 width of s\*, other slots as M4), one fill forward each. `cached_forward` needs equal lengths, so the port runs them one after the other; an engine with per-row masks would batch them. The engine model charges both forwards (`fwd_shapes` has two entries).
  - Output = the canvas with the higher score = Viterbi log-prob + log pointer mass of its width. Dev knob `k2 ∈ {sum, mean}` (Viterbi log-prob summed over value positions, or divided by their number); `sum` favours the shorter width, which is the known bias.
  - Bar: ≥ 0.9 × A\* (secondary, with its call-row co-verdict); contrast L6.

---

## 3. Arm E2: M5 (structure heads + PAD-slot skeleton + one fill)

### 3.1 Layout and skeleton

- Round-4 layout (`r4_train.py` docstring, `r4_layout.md`): every value slot has a fixed width from the schema alone: 16 for free strings, 6 for numbers, the longest listed value for enums. A value of k tokens fills the first k positions and PAD fills the rest.
- **Mapping the structure onto a PAD skeleton.**
  - Refusal `()` and zero-argument calls: no masked position, rendered directly, 0 forwards.
  - Two calls: both in tool-list order in one block, as in M4.
  - An optional key that is not in the decoded structure does not appear at all. Absence is a structure decision, never an all-PAD slot.
  - A slot with no feasible width (`C.slot_widths(gp, uid)` empty) → failed call, as `X.head_widths` does.
- **Grammar:** `gp = R4.get_grammar4(tools, query, tok, C.OPTS_CR.with_(layout="pad"))`. Not `r6_decode.grammar`: it forces `layout="contig"`.
- **Skeleton:** `C.skeleton(gp, st, {s: C.slot_widths(gp, uid)[0]}, 0)`. In the PAD grammar `slot_widths` returns `[max_len]`, so the round-6 skeleton code renders the PAD skeleton unchanged (critic: 40/40 oracle rows, and the frozen r4 fill scores 29/40 on the first 40 OS rows of heldout_clean given gold structure).

### 3.2 Model, training, decode

- **Head:** the round-6 `SchemaHead(widths=False, values=False)` = **659,971** parameters. Total 52,814,819 (+1.27%). It has no width head and no enum scorer, so neither audit finding on the round-6 head applies; in the PAD layout the fill chooses each enum value inside its slot. The checkpoint loads through `C.load_r6` and `r7_common.load_r7`.
- **Init: `ckpt/r4_diff8_pad_s2739.pt`** (r2_ar8 → r3 12,000 → r4 PAD 2,739 steps; it never saw r5_aug). It is the only checkpoint trained on this layout.
- **Rows:** the same sampler object and seed as M4. Each drawn row is rendered in tool-list order through `r4_train.add_pad` (caps 16 / 6). A drawn row with a string longer than 16 tokens (64 of 8,728 train rows, 14 of 8,447 aug rows) is replaced by a row from a **second** `C.Sampler(train, aug, seed + 1000)`, so the main random stream is untouched and M5 sees the row sequence M4 sees apart from those replacements.
- **Noise: skeleton only.** `r4_train.make_batch(rows, [1]*B, gen, A, device)`: all slot positions including the slot PADs are masked with probability t (t = 1 w.p. 0.5). Slot-PAD targets keep weight 1.0: the PAD boundary is the length decision. This is r4's loss on the decode-time canvas; nothing in training targets the mean-field boundary directly.
- **Loss:** L = L_ncalls + L_tools + L_keys + 1.0 × L_tok. γ by the same pilot rule, applied to M5 independently; the same optimizer, steps, LR pilot rule and extension rule as M4. One seed. Checkpoints `ckpt/r7_m5_s{2000,3000,4000}.pt` (rerun: `ckpt/r7_m5x_sNNNN.pt`).
- **Decode (`r7_decode.m5_decoder`):** prefill → structure MAP → PAD skeleton with forced positions committed → ONE forward → Viterbi in `gp`, which chooses value and length together from per-position marginals.
  - Dev knob `score ∈ {sum, norm}`: `norm` re-chooses each enumerable slot with `R4.norm_rescore`.
- **M5-2F (same checkpoint, no training).** Forward 1 as M5; only each slot's length k (the PAD boundary) is kept; the PADs are committed to the canvas. Forward 2 writes the value tokens with the boundary visible; the Viterbi is restricted to length k by masking PAD below k and non-PAD from k on. Partly visible slots are in the training distribution (t < 1). Two fill forwards, both charged.
- **Canvas cost.** Gold-structure canvases on heldout_fresh: PAD mean 36.0 positions (max 89) against 27.1 (max 55) contiguous, on the 55% of rows that have a slot.

### 3.3 M5F and the two-trunk contrast (no trunk step)

- **M5F:** heads on frozen `r4_diff8_pad_s2739` prompt states, r4 fill as is. `r6_feats.py --ckpt ckpt/r4_diff8_pad_s2739.pt`, run from `experiments/diffsan` (it has no chdir; new cache file of about 3 GB), then `r7_train_heads.py`: a 10-line wrapper that sets `r6_train_heads.TRUNK` and calls its `main(["--arm", "m2", "--save", "ckpt/r7_m5f_heads", "--tag", "r7_m5f"])`. Its log lines carry the prefix `r6:heads`; the runbook says so. This is the round-6 M2 head recipe (733,715 parameters): its width part is trained and never used by the PAD decode. The run takes 0.5–1.8 h on CPU (round 6: 109 min for the same 3000 steps on a shared machine), not next to an MPS job.
- **x_m3_pad:** `r6_m3_s4000` structure × frozen r4 PAD fill. **This is the literal reading of the user's option 2** ("fixed-width value slots with M3's structure heads"). It needs two trunks and two prefills, so it is not "one model within +2%" and cannot be a headline; it gets the A\* bar as a labelled secondary (§9 decision 8). It is run on hc + hf before M5 trains and its dev result is recorded in `r7_dev_facts.md`.
- **Both frozen-fill arms are outside the call-order convention on reordered two-call rows (§1.6 a).** Their head predicts no order, so they decode in tool-list order, which the r4 trunk never trained on (critic, hc + hf reordered rows with gold structure: 2/14 in tool-list order against 11/14 in gold order). Each is reported as a lower bound with its oracle-call-order upper bound (`m5f_oco`, `x_m3_pad_oco`); on fresh4 the two differ by at most 7 rows.
- **The gold-structure contrast is inside the convention:** `os_m5` runs in tool-list order and `os_m5f` in gold order, each the order its trunk trained on. So L4 and L5 read joint training without an order artefact. `os_m5f_canon` (the frozen fill in tool-list order) is printed as the size of the artefact.

---

## 4. Fairness

| | AR6 | r2_ar8 | M3 | **M4** | **M5** |
|---|---|---|---|---|---|
| Trunk | 8-layer ladder, 52,154,848 | same | same | same | same |
| Init lineage | r2_ar8 → +4000 AR, s2000 selected | needle3 → AR 2000 | r2_ar8 → +4000 | r2_ar8 → r3 12,000 → r5 4,000 → **+4000 joint** | r2_ar8 → r3 12,000 → r4 2,739 → **+4000 joint** |
| Head | — | — | round-6 `SchemaHead`, values | **round-7 head** (enum scorer with a query path, width head with a count readout) | round-6 `SchemaHead`, structure parts |
| Total params | 52,154,848 | 52,154,848 | 53,011,427 (+1.64%) | 53,150,709 (+1.91%) | 52,814,819 (+1.27%) |
| Data in the new 4000 steps | train_r3 + r5_aug, p_aug .35 | — | same | same sampler | same sampler (78 rows replaced) |
| Trunk optimizer steps in total | 4,000 selected (6,000 run) | 2,000 | 6,000 | 22,000 | 20,739 |
| Steps with r5_aug in the data | 2,000 selected (4,000 run) | 0 | 4,000 | 8,000 | 4,000 |
| New-step budget | 4000 | — | 4000 | 4000 (8000 on the extension rule) | 4000 (8000 on the rule) |
| Call order, training = decoding | canonical target; emits its own order | same | no fill | tool-list in both | tool-list in both |
| Value language | copy + range, email free | same | spans, enums, query numbers | copy + range, email free (= AR) | same as AR |
| Selection | none in round 7 (fixed checkpoint) | fixed | fixed (`r6_m3_s4000`) | hc+hf, 3 checkpoints × 2 `wsrc` (+ γ by the pilot rule) | hc+hf, 3 checkpoints × 2 `score` (+ γ) |

- **Parameters:** every candidate is within +2% (limit 53,197,944). x_m3_pad is not.
- **The M4 head is not the round-6 head (§9 decision 7).** It adds a query path to the enum scorer and a count to the width readout (§2.2; +65,538 parameters). The M3, M2, M2P and M2-ptr reference arms keep the round-6 head and are not retrained. So "M4P against M3" and "M4W against M2" each include the head change, and the report says so wherever the two are compared (L1, L8). M5 and M5F use round-6 head code: they have no enum scorer, and M5 has no width head.
- **Budget:** the new training is matched to round 6. The diffusion arms carry more earlier trunk steps than the AR, as M1 and M2 did, and M4 has seen r5_aug for twice as many steps as AR6 and M3.
- **The AR comparator.** AR6 is below its own step 0 (`r2_ar8`) on the selection sets at every registered checkpoint, and its response block truncated 2.3% of training targets (errata §14, §17); the bound on the second effect is 1 row on fresh3. A\* therefore takes the stronger of step 0 and step 2000 on fresh4. The AR recipe is not retrained with a finer grid or a longer block; both would need a further test set to give a registered number.
- **Which side carries the numeric-refusal prior (errata §4).** M4 and M5 prune structures with the AR's copy+range admissibility (`C.admissible_fast`), as M2 and M3 did. Pointer arms render a failed call when a chosen number slot has no candidate. The report prints, next to M4P and M3, their own-language-pruned variants (`m4p_pruned`, `m3pruned`) and both ARs with `copy_range+vr`. These are sensitivity rows and cannot change a verdict.
- **M4 against M5 is not a controlled comparison.** The two differ in init lineage, in r5_aug exposure and in the head as well as in the length mechanism. Any "pointer widths against fixed slots" reading is descriptive only; the prereg says so.
- **If M4 or M5 triggers the 8000-step rerun**, it gets a budget the ARs did not get. The report states it next to the verdict.
- **Language:** M4 and M5 decode in the AR's language. M4P decodes in M3's.
- **Selection freedom:** 6 dev configurations each for M4 and M5, as M2 had, plus the binary γ choice made in the pilot. M4W / M4P / M4-PoE use M4's selected checkpoint; M4-K2 and M5-2F add one binary dev knob or none. Seeds 1 and 2 of M4 have no selection at all (§2.5).
- **Comparators are not retrained.**

---

## 5. Evaluation protocol

### 5.1 heldout_fresh4 (frozen)

- `data_dl/diffsan/heldout_fresh4.jsonl`: 300 hand-written rows, 186 call rows (204 calls, 18 two-call rows of which 7 are reordered), 114 refusals. Built with the fresh3 recipe; `heldout_fresh3.jsonl` is in the reference sets of the novelty and overlap audits.
- **State, checked 2026-11-26 at the reconciliation:** jsonl mode 444, sha256 `08ccbd0c…a113`; `heldout_fresh4_src.py` mode 444, sha256 `ee8b14fe…64ba`; both equal `r7_fresh4_freeze.md`. `r7_fresh4_freeze.md` and `r7_selection_rule.md` are chmod 444.
- **Order of events, stated plainly.** A first build produced the data-only ceilings at 02:36. A blind second annotation then rewrote 5 queries (four leading "at"/"on" time phrases, one "per side"; reasons in `r7_fresh4_freeze.md` §2). The file was frozen at 02:45, the row cache was rebuilt at 02:46 and the ceilings were re-run on the frozen file. The ceilings did not change (292/300 copy+range, check-gold output identical apart from the timestamp; M3 reach 172/186 and 168/186). The rewrites were made without any model output, but after the ceilings of the first build existed. No edit is allowed from here on.
- **Cache.** `cache/heldout_fresh4.pt` (02:46) was compared with the frozen jsonl: 300/300 queries and gold calls agree. `r7_eval` repeats this assert on every load, because `common.build_examples` reuses caches blindly.
- **Build-stage guard.** `r7_train.py` refuses to start (pilots included) unless the jsonl and the src are read-only and their sha256 values appear in a read-only `r7_selection_rule.md`.
- **Loading:** `--split heldout_fresh4` through the branch the fresh4 task added to `common.build_examples`. `common.py` is therefore sha256 db79c074… instead of the cba12ccd… in `r6_prereg.md`; removing the five-line branch gives the old hash back. `r7_prereg.md` records both.
- fresh4 has no "at"/"on" time rows, where fresh2 and fresh3 had 4 each; it is up to about 1.3 points easier for every arm (freeze note §2). This also removes the label mismatch of errata §18 from the test set (§1.6 d).
- **heldout_fresh3: no model runs on it in round 7** (§9 decision 6). `r7_eval.py` and `r7_bench.py` refuse it unconditionally; the frozen `r6_prereg.md` does not lift that. Its existing eval files are re-read for the pooled analysis (§5.5). heldout_fresh2 is used once, labelled SEEN.

### 5.2 Selection and pre-registration

1. **`r7_selection_rule.md`**, chmod 444, written with this revision, before any round-7 code or model output existed. It fixes:
   - the fresh4 hashes and ceilings;
   - one criterion: mean exact over heldout_clean + heldout_fresh (600 rows), ties to the earlier checkpoint, then to the first knob value;
   - candidates: M4 {2000, 3000, 4000} × `wsrc` {top, marg}; M5 {2000, 3000, 4000} × `score` {sum, norm}; M5F {1000, 2000, 3000} with `score = sum`; after a rerun, that run's {2000, …, 8000};
   - M4W, M4P, M4-PoE, M4-K2 = M4's selected checkpoint (K2: knob `k2` by the same criterion); M4P\* = the best of M4's three checkpoints for M4P; M5-2F = M5's selected checkpoint;
   - the γ rule, the LR pilot rule and the extension rule of §2.4–2.5 with exact numeric definitions, applied to M4 and M5 independently; loss weights 1.0; the γ not chosen is not trained;
   - seeds: seed 0 primary; seeds 1–2 replicates with no selection, trained and evaluated after the primary fresh4 run;
   - the M5 sampler replacement rule (§3.2); the round-7 head of M4 (§2.2); the call-order convention (§1.6);
   - fixed references with hashes: `r2_ar8.pt`, `r6_ar6_s2000.pt`, `r5_diff8_s4000.pt` (S1, S2_rr4-align-l2-smix-fa), `r6_m2_heads_s1000.pt` tail 0, `r6_m2ptr_s1000.pt`, `r6_m3_s4000.pt`, `r4_diff8_pad_s2739.pt` **[A10]**;
   - the comparator rule (A\*), the call-row co-bar and the always-refuse floor of §1.
2. **Zero-training dev numbers** (hc + hf, CPU), recorded in `r7_dev_facts.md` before any training: x_m3_pad and `x_m3_pad_oco`; the order diagnostics `osw_m2_canon`, `os_m2_canon`, `os_m5f_canon` next to `osw_m2`, `os_m2`, `os_m5f` (gold structure and frozen fills, so no round-7 head is needed); the equal-information controls (`osw_ar6`, `osw_r2_ar8`, `osws_m3`, `osws_m2p`, `osws_m2`, `osws_unif`). They are recorded facts, not choices, so they are not part of the frozen rule (the rule had to exist before the code that produces them); the prereg repeats them.
3. **`r7_prereg.md`**, chmod 444, after selection and before any model touches fresh4, from `r7_prereg_template.md`: the selected configs with their selection log lines; H7a–e with all bars, including the call-row co-bars; the four-way labels and their sentences; the minimum detectable gap; the claim tables of §1.3; both decision tables; the conventions of §1.6; the secondaries; the pooled analysis (§5.5); the priors; the run order, with the statement that M4 seeds 1 and 2 are trained and evaluated after the primary fresh4 run and cannot change it; the γ, pilot and extension verdicts; the statements that M4 against M5 is descriptive, that x_m3_pad is the literal option 2, that M2, M5F and x_m3_pad decode two-call rows in an order their trunk never trained on, and that M4's head differs from the round-6 head of the reference arms; and a `## 6. sha256` block (fresh4 jsonl + src, every checkpoint, `r7_*.py`, the round-6 files as they are now, and the hash list of `r6_prereg.md` §6 for the files the audit did not edit).
4. **Guard.** `r7_eval.py`, `r7_bench.py` and `r7_guarded.py` refuse fresh4 (by split name, file name, realpath, or sha256) unless a file named exactly `r7_prereg.md` exists, is read-only, and its `## 6. sha256` block contains the fresh4 jsonl hash: the logic of `r6_eval.fresh3_guard`, so `r7_selection_rule.md` or the template cannot stand in for it. `--reach` is exempt (data only).
   - `r6_eval.py`, `r6_bench.py`, `r4_constrained_ar.py` and `r5e_primary.py` have no fresh4 guard. Every fresh4 model run goes through `r7_eval.py`, `r7_bench.py` or `r7_guarded.py`. The tests exercise the guard against a temporary directory holding a file named `r7_prereg.md`, never against the real one (errata §31).
5. **No overwrite.** `r7_eval.py`, `r7_report.py` and `r7_bench.py` refuse to write a file that exists (the audit added the same to the round-6 scripts).

### 5.3 Run order

MPS is allowed for the real runs: pilots, trainings, feature caches and the mps speed leg (§9 decision 1). The lead runs them strictly one at a time. Evals on CPU, `--threads 4` (`--threads 1` for AR arms). No CPU job next to a training job: the head loss runs on CPU, and round-6 M3 slowed from 1.0 to 3.3 s/step with evals beside it.

0. `test_r7.py` (all checks except the post-training one). `r7_eval.py --reach` on fresh4 (data only: OS count, reachable rows, format-slot rows, reordered two-call rows).
1. Zero-training dev arms → `r7_dev_facts.md` (§5.2 step 2). `r7_selection_rule.md` is already frozen.
2. M5F: `r6_feats.py` [MPS], `r7_train_heads.py` (CPU), dev evals.
3. Pilots, one at a time [MPS]: `r7_train.py --arm m4 --pilot 300 --gamma 1.0`, the same at `--gamma 0.1`; then the two for `--arm m5`. `r7_train.py --decide-gamma`.
4. `r7_train.py --arm m4 --seed 0` [MPS], then `--arm m5` [MPS], each at its chosen γ only.
5. Dev evals on hc + hf: per checkpoint and split one call with `--arms m4_top,m4_marg,m4p` and one with `--arms m5_sum,m5_norm`; then `m4k2`, `m5_2f` at the selected checkpoints.
6. `r7_train.py --decide-extension` per arm; rerun [MPS] and repeat step 5 if it says so. `r7_train.py --select`. `test_r7.py` post-training check.
7. Write and freeze `r7_prereg.md`.
8. fresh4 primary, tag `r7p`: `--arms ar` twice (AR6, `r2_ar8`) → A\*; `--arms m1` (S1, S2); `--arms m2,m3`; `--arms m4,m5`; then `r5e_primary_stats.py --ar <A*> --diff M4=… --diff M5=… --prereg r7_prereg.md --out r7_primary.json` (chmod 444), the same against the other AR, and the references → `r7_refs.json`. The call-row co-verdicts need no extra run: `r7_report.py` computes them from the same eval files (`r6_report.quantity(call_only=True)`, `r4e_stats.paired`, Holm over {M4, M5}) and writes them to `r7_verdicts.json` in step 9.
9. Secondaries, OS arms and controls (§5.4), the `copy_range+vr` ARs through `r7_guarded.py`, pooled analysis (§5.5), `r7_report.py` → `RESULTS_r7_tables.md`, `r7_verdicts.json`.
10. **After step 9:** M4 seeds 1 and 2 with seed 0's configuration [MPS]; dev evals and the fresh4 eval at the selected step, tag `r7p_seed1` / `r7p_seed2` → `RESULTS_r7_seeds.md`. Their checkpoint hashes go into `r7_prereg_addendum.md` before their fresh4 eval. Nothing in steps 8–9 waits for them or is recomputed from them.
11. heldout_fresh2, labelled SEEN, tag `r7s2`: the new arms only → `RESULTS_r7_tables_fresh2_SEEN.md`.
12. Speed (§5.6), machine idle, one leg at a time.

### 5.4 Oracle-structure arms, controls and secondaries

OS subset as round 6 after the audit, the same rows for every arm and in either call order (asserted). The PAD grammar accepts the same rows (asserted; otherwise M5 arms use the intersection and the report says so). Call order per trunk and oracle pairing: §1.6.

| Arm | What it does | Used by |
|---|---|---|
| os_ar6, os_r2_ar8 | AR with the reduced grammar (`r6_decode.ar_cn` + `OSCN`) **[A3]** | every OS ratio (A\*\|OS; the other AR printed) |
| osw_ar6, osw_r2_ar8 | the same AR with every copy slot restricted to request spans of the gold token width (`ar_cn(widths=…)`, added by the audit; delegated to `r6_eval`'s `osw_ar`) **[A12]** | H7c-2′; AR side of every `osws` control |
| osws_m4 | gold structure → gold widths on copy-string slots, pointer widths elsewhere → M4 fill | H7c-2′, L9 |
| osw_m4 | gold structure + gold widths on all slots → M4 fill | L3; continuity with H6c-3 (no verdict against an AR) |
| os_m4 | gold structure → pointer widths (selected `wsrc`) → M4 fill | H7c-3, L2 |
| osh_m4 | gold structure → width head → M4 fill | H7c-3w, L1, L2 |
| os_m4p, osws_m4p | gold structure → M4 pointer values; the same with the copy-string candidates restricted to the gold width | H7c-5 on gold structure; L9 |
| osws_m3, osws_m2p, osws_m2 | round-6 pointers and the round-6 fill at gold string widths | equal-information controls |
| osws_unif | uniform choice among gold-width candidates on copy-string slots, other slots taken as right: per-row expectation Π_s 1/n_s, no sampling | string-choice floor for every OSWs number |
| os_m5, os_m5_2f | gold structure (tool-list order) → PAD skeleton → M5 fill (one forward; two forwards) | H7c-4, L4, L5, L7 on gold structure |
| os_m5f | gold structure (gold order) → PAD skeleton → frozen r4 fill | L4, L5 |
| os_m2, osw_m2, os_m2p, os_m3, os_m1, osw_m1, osw_m2p | round-6 arms, unchanged checkpoints, gold order (`--os-order gold`) | replication of the errata values of H6c-3 / 3w / 4; M2 side of L1, L3 |
| os_m2_canon, osw_m2_canon, os_m5f_canon | the frozen fills with the skeleton in tool-list order (`--os-order canonical`: round 6 as run) | size of the order artefact **[A11]**; continuity with the registered round-6 files |
| m2_oco, m5f_oco, x_m3_pad_oco | head structure in gold call order when its tool set equals gold's (`--oracle-call-order`) | upper bound of the three arms outside the order convention |

Other secondaries (cannot change a verdict): M4W, M4P, M4P\*, M4-PoE, M4-K2, M5F, M5-2F, x_m3_pad, M2P and M2-ptr on all rows; `m4p_pruned` and `m3pruned`; both ARs with `copy_range+vr`; M4 seeds 1–2 (step 10); the round-6 decomposition table for every arm (first failing stage, refusal decisions by `r6_report.decisions6`, where a failed render counts as the call decision it is; struct_acc; value accuracy given structure; string anatomy truncated / longer / other); the call-row / refusal-row table with the always-refuse row; value accuracy per slot kind; pointer–fill agreement and the other named quantities; width accuracy by source (pointer `top`, pointer `marg`, M4 width head, M2 frozen width head) on struct_ok rows, split into string / enum / number slots; H7a / H7b without the 'invalid' category; terciles by r3a best_ratio.

**Every two-call table is split into reordered and same-order rows.** The 15-cell factorial of round 6 is not repeated.

### 5.5 Pooled fresh3 + fresh4 analysis (reference arms only; §9 decision 6)

- The reference checkpoints (M3 s4000, M2, M1, AR6 s2000, r2_ar8) were all frozen before fresh3 was run, so fresh3 and fresh4 are both unseen for them. The fresh3 eval files exist; no model runs on fresh3.
- Inputs from fresh3: the registered 300-row files (`eval_r6_r6p_*`; the audit changed none of them) and, for the OS arms, the audit's corrected-order files (tag `r6fix`).
- Pooled n = 600, bootstrap stratified by set, comparator = the stronger AR on the pooled rows. Quantities: M3 (H7c-6), M2, M1-S2 ratios on all rows and on the 372 call rows; AR6 against r2_ar8; the OS ratios on 356 OS rows; the always-refuse floor of the pool.
- Each pooled quantity is printed twice: as scored, and with fresh3's four leading at / on rows (0107, 0108, 0113, 0130) dropped (errata §18).
- **fresh4 alone is the one-shot verdict; the pooled ratio with its CI is the estimate.** fresh2 stays separate and labelled SEEN. M4 and M5 are not pooled: they may not run on fresh3.

### 5.6 Speed (H7d): three accountings, side by side

- **Protocol = round 6 after the audit:** `r6_bench.py` as it is now (64 rows = i·300//64 of fresh4; cpu1 / mps / cpu4; 5 reps with rotated arm order; median per row; AR/arm ratio with bootstrap CI; an existing bench file is never overwritten). AR arm = A\*, with the other AR on cpu1. New factories for m4, m4w, m4p, m4k2, m5, m5_2f. Each timing run must reproduce the accuracy run's texts and forward counts (`--ref`, `summary.verification`).
- **The AR's forced lead token is part of the prefill.** `r5_bench.ARArm.decode` fed it as its own decode forward (6.33 forwards per row in the bench against 5.33 in the eval, errata §22). `r6_bench.py` now feeds it before the decode clock and books its time to the prefill; AR forwards, chunks and engine cost equal the accuracy run's. Round 7 uses that path and no other.
- **Every arm and device is reported in three accountings, in one table:**

| Id | Accounting | Source |
|---|---|---|
| S1 | decode-only: decode ms after the prefill | `speedup_vs_<ar>.decode_ms` |
| S2 | prefill + decode, cold prompt: the whole prompt is prefilled per request | `speedup_vs_<ar>.prefill_decode_ms` (`r6_bench.end_to_end`) |
| S3 | engine model + measured head / host time: engine-calibrated forward cost (`engine_timing.json`) plus the measured non-forward decode ms (decode − forward), on both sides, so the AR's grammar time is counted too | `speedup_vs_<ar>.engine_head` (`r6_bench.engine_head`), clock t1b/cpu; `r7_report` adds the `ms_fl20` and `ms_fl8` logit variants with the same formula |

- **Host work is inside the timed decode.** M4 does more non-forward work than any earlier arm: exact structure MAP, enumeration and isolated tokenisation of about 70 candidates per slot, pointer scoring, Viterbi. The grammar cache is cleared per row (`R4._G4.clear()`) and candidate tokenisation is not precomputed.
- **Claims** (each: CI lower bound of the AR / arm ratio > 1, for M4 and for M5):
  - S1 on cpu1 (cpu4 and mps reported);
  - S2 on cpu1 (cpu4 and mps reported);
  - S3 on t1b/cpu with cpu1 host times, for the least favourable of the three logit variants (`ms`, `ms_fl20`, `ms_fl8`). "Faster on the engine" is claimed only if this holds.
  - The speed sentence of the paper quotes S2 and S3 together. S1 is never quoted alone.
- **Labels.** A zero-forward arm (M4P) does no MPS work; its mps row reads "AR on MPS against heads on CPU" and is not quoted as a speed-up (errata §20). MPS is the AR's slowest decode device.
- **Idle machine.** Speed runs start only when nothing else runs. The bench records the load average at start and end; `r7_report` prints both. A leg whose 1-minute load average at start is above 2.0 is repeated under a new tag before it is reported, and both files are kept.
- **Verification, not a hypothesis:** fill forwards per row ≤ 1 for M4 and M5 (≤ 2 for K2 and 2F). True by construction; checked by `summary.verification`.
- **Extrapolation.** `engine_timing.json` has C(k) up to k = 56; `r3_cost.c_of` extends linearly above. M4 canvases (max 55) are inside the table. M5 canvases reach 89 positions: the report prints the share of M5 forwards with L > 56 and labels that part "extrapolated".
- **Expected, stated now.** Round 6 on 64 fresh3 rows, cpu1, AR lead forward removed (estimates from the stored files, errata §13): M2 S1 3.05× [2.59, 3.58], S2 1.21×, S3 0.74 [0.65, 0.85]; M3 S1 15.96×, S2 1.32×, S3 5.09 [4.28, 5.87]. Prefill per row: 201 ms on cpu1, 165–169 ms on cpu4, 74 ms on mps. M4 has M2's canvas plus more host work: expected S1 about 2.5×, S2 about 1.15–1.2×, S3 about 0.6–0.75, so **the AR is expected to be ahead on the engine model**. M5's canvas is 1.33× longer: S1 about 2×, S2 about 1.15×, S3 about 0.5–0.65, as the paper found for the PAD layout. K2 and 2F cost about twice the fill. M4P is expected at M3's level.

---

## 6. Implementation plan

### 6.1 New files (no existing file is edited; `common.py` already carries the fresh4 branch)

Round-6 files are imported as they are **after the audit** (2026-11-26). What the audit added and round 7 reuses: `r6_eval.gold_struct(r, order)`, `os_member(r, tok, order)`, `goldw_cands`, the arms `osw_ar` / `osws_m2` / `osw_m2p`, `--os-order`, `--oracle-call-order`; `r6_decode.ar_cn(widths=…)`; `r6_report.decisions6`, `t_callsplit`, `t_kind`, `posthoc`; `r6_bench.ar_decode` (lead fused into the prefill), `engine_head`, `end_to_end`, `finish` (strict JSON), refuse-to-overwrite in all three scripts.

| File | Contents | Reuses |
|---|---|---|
| `r7_common.py` | `seg_canon`, `pad_canon`, `is_reordered`, `skel_batch(rows, gen, layout, device)` (imports `r5_train` / `r4_train` **lazily inside the function**), `feats_from_h(h, plen, preps, gamma)`, `tok_loss`, `fill_exact_t1`; **the round-7 head** (§2.2): `SchemaHead7(C.SchemaHead)`, `value_scores_row`, `width_logits_row` (the round-6 functions plus one term each, installed on `r6_common` as type-dispatching wrappers), `load_r7`; `ORDER` (trunk → call order, §1.6); constants (`HEAD_M4 = 995861`, `HEAD_M5 = 659971`, `OPTS_PAD`, `FRESH4_SHA`) | `r5_train.make_batch`, `r4_train.add_pad` / `make_batch`, `r2_train.anneal_mask`, `r3_common.grammar_for`, the gather of `r6_train_m3.m3_feats`, `r6_common` |
| `r7_train.py` | `--arm m4\|m5 --seed --gamma`; loop of `r6_train_m3.main` with the joint forward and loss; `--pilot` (separate curves, written to `r7_pilot_<arm>_g<γ>_lr<lr>.json`), `--decide-gamma`, `--decide-extension`, `--select` (the three rules as pure functions `pilot_diverged`, `decide_gamma`, `extension_needed7`), `--smoke`, `--out-dir`, `--no-log`, `--limit-train`, `--eval-limit`; the M5 replacement sampler; the freeze guard of §5.1; never overwrites a checkpoint; refuses any fresh3 / fresh4 eval set | `r6_train_m3.lr_at`, `default_save_steps`, `pilot_verdict` (once per curve), `hchf_exact`, `select_best`; `r6_train_heads.Prep`, `row_loss`, `batch_loss`, `evaluate`, `fmt`, `save_paths`, `check_free`, `make_logger`, `TRUNK_PARAMS`; `C.Sampler`, `C.SchemaHead`, `C.save_m3`; `diffusion.ladder_parameters`; `common.load_model` |
| `r7_train_heads.py` | M5F wrapper (§3.3) | `r6_train_heads.main`, `r6_feats.py` as is |
| `r7_decode.py` | `value_text` / `cand_width`, `ptr_widths`, `m4_decoder`, `k2_decode`, `m5_decoder`, `m5_2f`, `PadShot(X.Shot)`, `poe_rescore`, `agreement`, `goldw_str` (gold widths and gold-width candidates on copy-string slots only). **Does not import `r5_train`.** The AR\|OSW automaton is not written again: it is `X.ar_cn(widths=…)`. | `X.head_structure`, `head_widths`, `ptr_values`, `ptr_decoder`, `fill_decoder`, `Shot`, `ar_cn`, `OSCN`, `FAILED`, `os_path`; `C.skeleton`, `slot_widths`, `uid_of`, `choose_widths`, `row_cands`; `r6_eval.goldw_cands`; `R4.get_grammar4`, `norm_rescore`; `R5.cached_forward` |
| `r7_eval.py` | `fresh4_guard` (the logic of `r6_eval.fresh3_guard` with the fresh4 hash and the name `r7_prereg.md`), unconditional refusal of fresh3, cache assert; **its own `main`, loader and per-row memo clearing (about 60 lines)**: `r6_eval.main` cannot dispatch round-7 arms (`expand_arms`, `needs`, `load_models` are closed lists, and `load_models` asserts the heads' trunk equals `--m1-ckpt`). `Row7(r6_eval.Row)` with `forward(trunk, canvas)` **memoised by (trunk name, canvas)**, head / prefill lookup by trunk, and **the gold-structure order taken from `ORDER[trunk]`** instead of one `--os-order` for the whole run. Without the trunk in the memo key an M4 arm would silently reuse the frozen r5 log-probs for a canvas it shares with M2. Round-6 arm names (including `osw_ar`, `osws_m2`, `osw_m2p`, the `_canon` and `_oco` variants) are delegated to `r6_eval.arm_out`. Writer: `r6_eval.write_eval` with `no_log` set into a scratch directory, then the round-7 row fields are added, the file is written as `eval_r7_<tag>_<arm>.json` (refused if it exists) and a round-7 record is appended to `results.jsonl` / `progress.log` (not with `--no-log` / `--out-dir`). Asserts `R4.get_grammar4.__module__ == "r4_decode"`. `--reach`. | `r6_eval.Row`, `load_eval_rows`, `arm_rows`, `arm_out`, `write_eval`, `struct_ok_of`, `os_member`, `gold_struct`, `goldw_cands`, `reach_report`, `gold_values`, `_out` |
| `r7_guarded.py` | runs `r4_constrained_ar.py --cfg copy_range+vr` behind `fresh4_guard` (the 15 lines of `r6_guarded.py`) | `r7_eval.fresh4_guard` |
| `r7_report.py` | **Its own** `primary` (A\*; point verdicts on integer row counts, 10 × right ≥ 9 × right of A\*, as the selection rule writes them, not a float product; Holm over m4, m5; four-way labels; the call-row co-verdicts through `quantity(call_only=True)`), `h7c`, lifts, the claim tables of §1.3, the two decision tables (two `decide` calls with `r6_report.DECISION` swapped around each; the M5 rows padded with "any" as a third column), named quantities, the always-refuse row on every table, seed spread, comparator-sensitivity and order-sensitivity flags, the stratified pooled bootstrap (about 12 lines), the three-way speed table from the bench files, its own loader (`eval_r7_` prefix). Refuses to overwrite. `r6_report.py` is not changed. | `r6_report.vec`, `struct_ok`, `three_way`, `quantity`, `stronger_ar`, `decisions6`, `t_primary`, `t_quant`, `t_decomp`, `t_os`, `t_callsplit`, `t_kind`, `t_tercile` (the list-driven ones with `ALL_ARMS` / `OS_ARMS` swapped around the call); `r4e_stats.paired`; `r5e_primary_stats.holm`. Not reusable as they are: `primary`, `h6c`, `posthoc`, `decisions_r6`, `t_secondary`, `load_all`. |
| `r7_bench.py` | `fresh4_guard`, refusal of fresh3, the six factories, the `get_grammar4` module assert (so `_G4.clear()` really clears), then `r6_bench.main(argv)`. The lead-token fusion, the engine + head ratio, the prefill + decode ratio, strict JSON and refuse-to-overwrite come from `r6_bench.py` as it is. Its log lines carry the prefix `r6:bench` and its files are named `r5_bench_<tag>.json`; the runbook says so. | `r6_bench`, `r5_bench` |
| `test_r7.py` | assert-based checks (§6.2) | — |
| `r7_selection_rule.md` (frozen), `r7_prereg_template.md`, `r7_dev_facts.md`, `r7_prereg.md`, `r7_prereg_addendum.md`, `r7_RUNBOOK.md` | §5.2, §5.3 with commands | the round-6 files as templates |

Stats need no new code: `r5e_primary_stats.py` takes any `--diff NAME=FILE` list and `--prereg`.

Two module-level side effects, each pinned by an assert:
- Importing `r5_train` replaces `r4_decode.get_grammar4` by a cached version (confirmed by the critic). In a bench process that cache would survive `R4._G4.clear()` and hide the grammar build time, hence the lazy import and the two asserts.
- Importing `r7_common` rebinds `r6_common.value_scores_row` and `r6_common.width_logits_row` to wrappers that call the originals and add the round-7 term only for a `SchemaHead7`. This lets `r6_train_heads.row_loss` / `evaluate` / `head_decode` and `r6_decode.head_widths` / `ptr_values` serve the new head without about 95 duplicated lines. For a round-6 head the wrappers return the original tensors (asserted bit for bit, check 20; reference texts 300/300, check 12). Every round-7 decoder asserts that the wrappers are installed. The alternative is to copy those five functions into `r7_common.py`.

### 6.2 Self-checks in `test_r7.py` (dev / train data only; CPU)

1. Prompt states: for 8 rows, the prompt-position states of the joint forward equal `C.prefill_states` within 3e-5.
2. Canonical blocks: for all train_r3, r5_aug and dev rows, `tok.decode(seg_canon ids) == C.render_calls(…)[1] + D.IM_END`; slot widths equal `C.row_targets(…)["widths"]`; the PAD block equals `gp.target_block(canonical calls)` minus EOS on 200 rows; no row has two calls to one tool or more than two calls.
3. Candidate widths: for every gold slot of dev, hc and hf, `cand_width(gold value)` equals the gold width; every pointer candidate's width lies in `C.slot_widths(g, uid)` for copy and enum slots.
4. Skeleton oracles: gold structure + gold widths + oracle logits return the gold text on every OS row of hc and hf, for the contiguous and the PAD grammar, in tool-list order and in gold order; the PAD-language rows equal the OS rows.
5. `C.slot_widths(gp, uid) == [gp.slots[uid]["max_len"]]` for every slot of every dev structure; no split has a literal slot without enum (boolean / const).
6. Parameter counts 995,861 and 659,971; totals ≤ 1.02 × 52,154,848; a saved M4 smoke checkpoint loads through `r7_common.load_r7` with the right head class and flags, and `C.load_r6` refuses it (strict keys); a saved M5 smoke checkpoint loads through both.
7. Batches: masked positions ⊆ value positions (PAD layout: value tokens and slot PADs); literals and EOS visible; no tail; rows without slots have token weight 0; `tok_loss` of an all-refusal batch is 0 with no NaN; the M5 replacement leaves the main sampler stream identical to M4's.
8. γ: `feats_from_h` values are identical for γ = 1 and γ = 0.1; the trunk gradient of L_head at γ = 0.1 is 0.1 × the one at γ = 1.
9. Pinned = pointer: on 50 dev rows with random logits, a fill whose edge mask is restricted to the pointer's candidate returns the M4P text, for candidates whose width is in F_s.
10. `ptr_widths`: `marg` equals `top` for a one-hot pointer; an empty candidate list takes the width-head fallback; an empty feasible set gives `FAILED`; a structure with no slot never touches `z`.
11. PoE and K2: with all pointer scores equal, `poe_rescore` leaves the Viterbi output unchanged; K2 with a single candidate width equals M4; M5-2F with oracle logits equals M5.
12. Reference equivalence: `r7_eval.py --split heldout_fresh` and `--rows-file …` both reproduce 300/300 texts of the existing round-6 dev files for `m2`, `m3` and AR6 (output to scratch), with `r7_common` imported.
13. Guards: fresh4 is refused without the frozen prereg, by name and by hash, in `r7_eval`, `r7_bench` and `r7_guarded`, and is refused when the read-only file is `r7_selection_rule.md` or `r7_prereg_template.md` (tested against a temporary directory, never the real prereg); fresh3 is refused always; `--reach` passes; `r7_train` refuses a writable jsonl or a selection rule without the hash.
14. No overwrite: a second write of the same eval, report or bench file raises.
15. (after training) on 20 dev rows `R4.violations == []` for every round-7 arm (failed calls apart); fill forwards within the stated limits; M4P's text equals `r6_train_heads.head_decode`'s on the M4 head.
16. Training smoke on CPU, scratch outputs only: 30 steps per arm with `--smoke --limit-train 64 --eval-limit 8`; finite losses; both trunk gradient norms positive; the checkpoint decodes 8 hc rows through `r7_eval`.
17. **Per-trunk memo:** with the smoke checkpoint loaded, on 20 dev rows the `m4w` log-probs for a canvas shared with `m2` differ from the r5 ones.
18. Controls: `osws_unif` equals 1 on rows whose string slots each have one gold-width candidate; the gold value is among the gold-width candidates on every OS string slot; an `osws` arm given gold widths on all slots equals the `osw` arm.
19. **Call order (§1.6 a):** every arm of the registry has `ORDER[trunk]` equal to the order its trunk was trained on; M4 / M5 training blocks and decode skeletons are both tool-list order; with the frozen r5 trunk, heldout_clean_0028 is exact in gold order and crossed in tool-list order (the regression of `test_r6` check 26, through `Row7`); the OS row set is the same in both orders on hc, hf and fresh4 (data only); `is_reordered` gives 7 / 7 / 7 on hc / hf / fresh4.
20. **Round-7 head (§2.2):** with `w_eq = 0` and the count term off, `value_scores_row` / `width_logits_row` on a `SchemaHead7` equal the round-6 functions bit for bit; a round-6 head through the installed wrappers gives the original tensors; duplicating every query token leaves the round-6 width logits unchanged (< 1e-6) and changes the round-7 ones; replacing the query states leaves the round-6 enum scores unchanged and changes the round-7 ones; with hand-set gates on m tokens the count term's argmax width is m for m = 1…16.
21. **Same oracle (§1.6 b):** on every OS row of hc and hf the slots restricted on the AR side (`RowConstraints.str` of the reduced grammar) equal the copy-string slots of `goldw_str`; the `osw_ar` automaton accepts the gold block and rejects a span of another width (as `test_r6` check 26).
22. **Call-row bar and floor:** on synthetic vectors the call-row verdict uses the A\* chosen on all rows, also when the other AR is stronger on call rows; the floor equals refusals / n; every table of a smoke report contains the always-refuse row.
23. **Speed:** on a 3-row smoke bench (scratch, `--no-log`) the AR chunks equal the eval's `chunks[1:]`, the summary holds all three ratios for a round-7 factory, and the file parses as strict JSON (as `test_r6` check 25).
24. **Rules:** `pilot_diverged`, `decide_gamma` and `extension_needed7` on synthetic curves, one case per branch of `r7_selection_rule.md` §3–§4 (including both-diverged, the 0.03 and 0.5 boundaries, a positive mean with one negative dev set); selection ties go to the earlier checkpoint, then to the first knob.

### 6.3 Wall-clock on this machine (M3 Max, 48 GB), MPS allowed for the real runs (§9 decision 1)

Basis: round-6 logs give 0.9–1.0 s/step in short probes and 1.5–2.2 s/step over full runs on MPS (M3 took 239 min for 4000 steps on a shared machine; AR6 64 min at 0.95 s/step; the r5 trunk 1.47 s/step); the M2 head run took 109 min for 3000 steps on a shared CPU (0.54 s/step when idle, 2.2 s/step at the end); `r6_eval` 0.22 s/row; constrained AR 0.4 s/row at 1 thread. Critic's CPU measurement of the planned M4 joint step (B 8, T 704, 4 threads, forward + backward): 12.2 s, so the trainings are not run on CPU.

| Step | Time (one job at a time, machine otherwise idle) |
|---|---|
| `test_r7` (all but the post-training check) | 40–50 min CPU |
| Zero-training dev arms → `r7_dev_facts.md` | ~30 min CPU |
| M5F: feats [MPS] + heads (CPU) + dev evals | 14 min + 0.5–1.8 h + 10 min |
| Four pilots (2 arms × 2 γ, 300 steps + four dev measurements each) [MPS] | ~55 min |
| M4 seed 0, 4000 steps at 1.3–2.0 s [MPS] | 1.5–2.5 h (up to 4 h if the machine is shared, as M3 in round 6) |
| M5, 4000 steps (blocks up to 126 positions) [MPS] | 1.6–2.6 h |
| Dev evals, selection, K2 / 2F / M4P\* | ~1 h CPU |
| Prereg | agent time, ~20 min |
| fresh4 primary + references | ~25 min CPU |
| **Subtotal to the primary verdict** | **8–11.5 h** |
| Secondaries, OS arms, controls, `+vr` ARs, pooled analysis, report | ~1.1 h CPU |
| fresh2 SEEN, new arms | ~10 min CPU |
| Speed: 6 factories × 3 devices, one leg at a time | ~80 min |
| **Core total (M4 seed 0 + M5)** | **10.5–14 h** |
| M4 seeds 1 and 2 [MPS] + their dev and fresh4 evals, after the primary run | +3.3–5.3 h |
| **Total with the two replicate seeds** | **14–19.5 h** |
| Extension rerun, per arm that triggers it (before the prereg) | +3–5 h each |

The γ not chosen is not trained (§9 decision 3), so no ablation run is in the budget.

### 6.4 Risks and fallbacks

1. **The fill does not learn the tool-list order in 4000 steps.** Seen in L_tok on reordered rows (pilot and every 500 steps) and in the reordered / same-order split of two-call rows. No rescue run; the report states it. At most 7 fresh4 rows are affected.
2. **The head loss erodes the fill, or the token loss starves the heads.** The γ rule decides between the two at step 300; it cannot see late training. L3 and H7c-2′ measure erosion on the test set, H7c-1 and the monitoring curve next to M3's show starvation.
3. **The heads overfit.** Round-6 M3 ended with train loss 0.26 and hc / hf loss 5.38 / 5.51, above its step-0 loss, while exact kept rising **[A7]**. Pointer probabilities are overconfident: `marg` will mostly equal `top`, PoE is uncalibrated, and K2's second width is rarely right. No temperature is fitted.
4. **The two new head terms are untested on real states.** Their algebra is checked on random features (Appendix); whether the enum query path closes the 0.79 against 0.95 gap, and whether the count readout generalises span length, is only known after training. Fallback: none is needed for correctness, since both terms start near zero effect (the count scale starts at softplus(−4) ≈ 0.018) and the heads can ignore them.
5. **PAD truncation persists.** The "holds / fails" row of the M5 table; L5 and L7 measure it.
6. **A headline pass that comes from refusal rows.** Registered in advance: the call-row co-bar and the wording of §1.3.
7. **Seed noise.** One seed for M5; three for M4, the two replicates after the primary run.
8. **Shared CPU** slows training 3–10×. Run trainings alone.
9. **fresh4 differs from fresh3** in difficulty, or the stronger AR flips. Verdicts use ratios; both ARs are on every table; comparator-sensitive cells are flagged.
10. **Round-6 scripts on fresh4.** They have no fresh4 guard; only `r7_eval.py`, `r7_bench.py` and `r7_guarded.py` may touch fresh4.
11. **Memory.** One MPS job, B 8, `empty_cache` every 10 steps; the feature cache is about 3 GB (172 GB free).

**Left out on purpose:** a second M4 init; a width-only training run (so "frozen trunk", "count readout" and "width head" are not cleanly separated); a γ sweep beyond the two pilot values and any full-length run at the γ not chosen; seed replicates of M5; multi-round fills beyond the two two-forward secondaries; a pointer temperature; a shorter string cap for the PAD layout; the round-6 factorial; normalisers for e-mail, phone or units; any model run on fresh3; **a head that outputs the call order** (it would bring m2, M5F and x_m3_pad into the order convention, about 3 h per the errata; M4 and M5 do not need it because they train on tool-list order); **an AR checkpoint between step 0 and step 2000, and an AR with an 88-token block** (errata §14, §17: about 40 min and 1.6 h, each needing a further test set).

---

## 7. Audit outcome for every round-6 result this design depends on

The round-6 audit closed on 2026-11-26 (`r6_ERRATA.md`: 30 findings, all reproduced by a second agent; no pre-registered verdict changes). The table gives, for each dependency the first version tagged, what the audit found and what this design does about it.

| Tag | Round-6 result relied on | Audit outcome (errata section) | Effect on this design |
|---|---|---|---|
| **A1** | The width head fails given gold structure | **Stands** (H6c-3w fails: M2\|OS 80/178, ratio 0.602 in the corrected order). The reading changed (§6): the readout is an attention average and cannot count; string-width accuracy 0.19–0.20 on held-out rows. About 40% of the OS → OSW gap is the head, the rest is span selection. | M4W stays a secondary (§9 decision 7). The round-7 width head gets a count readout (§2.2). L1 now reads two changes at once. Priors re-derived (§1.5). |
| **A2** | M2\|OSW = 0.962 × AR6\|OS | **Number stands, reading overturned** (§3, §5, §9, §24, §28). Corrected order: 0.970. Same string widths on the AR side: 0.872 [0.803, 0.941], inconclusive. String widths only on the fill side: 0.646, i.e. 0.865 of AR6\|OS and 0.78 of AR6\|OSW. A random filler through the same skeleton scores 0.292. | H7c-2 carries no verdict any more. H7c-2′ uses the same oracle on both sides (string widths only). §0 items 1–2 and the priors rewritten. |
| **A3** | OS subset and AR\|OS decode (178 rows) | **Stands.** AR\|OS is order-free (0 of 178 texts differ). `os_member` and `gold_struct` now take the call order. | `r7_eval` passes the order per trunk (§1.6 a); the OS row set is asserted equal in both orders. |
| **A4** | `struct_ok_of` counts a right structure with a failed render as struct_ok | **Stands** for struct_acc. A separate column was wrong (§11): the decomposition counted failed renders as refusals. Fixed by `r6_report.decisions6`. | Round 7 uses `decisions6` and the corrected triples. |
| **A5** | Comparator levels: r2_ar8 0.533, AR6 0.517, M3 0.487 | **Numbers stand; the comparator is weaker than it looked and the pass is thinner** (§10, §14, §16, §17, §18, §19). AR6 is below its step 0 at every registered checkpoint; M3's pass is by 2 rows and comes from refusal rows (0.771 on call rows); pooled over four sets 0.892; label sensitivity moves the margin between +1.1 and +4.2 rows. | A\* for every bar (§1); call-row co-bars and the always-refuse floor (§1.1, §1.3); pooled analysis with the at / on sensitivity (§5.5); H7c-6 priors lowered. |
| **A6** | `C.Sampler` and `load_rows("r5_aug")` reproduce the r5 draw; no leakage | **No finding.** | Unchanged. |
| **A7** | `Prep`, `row_loss`, `batch_loss`, `evaluate`, `row_cands`, `is_positive`, `value_scores_row` are correct | **No code defect.** A design weakness (§2): the enum scorer has no path to the query; M3\|OS enum accuracy 0.79 against 0.95 for the AR. | Round-7 enum scorer with a query path (§2.2), for M4 only; the reference arms keep the round-6 scorer and the report says so. Per-kind value accuracy is printed (`t_kind`). |
| **A8** | Speed protocol: decode-only latency, engine ratios count forwards only | **Three defects** (§13, §20–§23): one extra AR forward per row in the bench; no engine number for a zero-forward arm and a crash after writing the JSON; the prefill and the head time were left out. Fixed in `r6_bench.py`. | §5.6: three accountings side by side through the fixed bench, the lead token in the prefill, the mps label for zero-forward arms, an idle-machine rule. Priors of H7d re-derived: the AR is expected to be ahead on the engine model. |
| **A9** | `token_spans`, `prompt_layout`, `schema_anchors` | **No finding.** | Unchanged. |
| **A10** | The selected reference checkpoints | **Stand.** | Hashes in `r7_selection_rule.md` §7. |
| **A11** | Skeleton arms decode two-call rows in tool-list order with a fill trained on gold order | **Confirmed** (§1). Gold-structure arms fixed in `r6_eval.py` (`--os-order gold`); head-structure arms cannot be fixed without retraining; an oracle-order diagnostic bounds the loss (M2 106 → 107 on fresh3). | §1.6 a: one convention per trunk; `_oco` bounds for the three arms outside it; `_canon` diagnostics for continuity. The lifts are no longer restricted to non-reordered rows, because both sides are now in their own order. |
| **A12** | Audit scratch numbers at equal information | **Confirmed as arms** (§5, §8): AR6\|OSW 148/178 = 0.831; M2P\|OSW 139/178 = 0.781; M2\|OSW 129/178 = 0.725. | `osw_ar` is reused from `r6_eval.py`; `r7_decode.py` writes no AR automaton. Controls re-measured on fresh4 in the string-only form. |

**Observations the first version passed to the audit, and what became of them.**
(i) `r6_eval.write_eval` overwrote existing files: fixed, `r6_eval.main` now refuses (errata §0).
(ii) `r6_decode.grammar` forces `layout="contig"`: unchanged; round 7 builds the PAD grammar itself (§3.1).
(iii) M3's held-out loss ends above its step-0 loss: not a finding; the split pilot rule of §2.5 stays.
(iv) AR6's 737 truncated targets: confirmed, bound 1 row (errata §17).
(v) CPU evals next to an MPS training job: not an audit item; §5.3 forbids it.
(vi) `r6_eval.Row.forward` memoises by canvas only: unchanged in round 6 (one fill trunk); `Row7` keys by trunk (check 17).

**Round-6 defects found during this reconciliation:** none in code. One number in the first version was wrong against the round-6 log: the M5F head run was budgeted at 20 min; the same 3000-step run took 109 min in round 6 (§6.3 corrected).

---

## 8. Decisions taken where the brief left a choice

| # | Decision | Alternative | Why |
|---|---|---|---|
| 1 | M4 init = `r5_diff8_s4000` | `r2_ar8`, `r6_m3_s4000` | Only this trunk can fill. Learning to fill took round 3 12,000 steps; tuning heads in 4000 is proven (M3). |
| 2 | One checkpoint with structure, pointer and width heads | Separate runs for M4, M4W, M4P | Contrasts on one model, one run; still under +2%. |
| 3 | Primary M4: the fill is free among same-width values and wins a disagreement | Pinned to the pointer's span | Pinned = M4P; the forward would decide nothing. |
| 4 | What may be claimed is fixed by a value-path condition (§1.3) | H7a alone | exact(M4) is bounded by heads and pointer; a pass alone would repeat M3's pass under a diffusion label. |
| 5 | Width source is a dev knob {top, marg}; K2 is a secondary | K2 as the primary | The user's wording is "the span fixes the length"; K2 costs a second forward. |
| 6 | Width-head fallback when the pointer has no feasible candidate | Failed call, as M3 | The fill can still write an in-range number or a `str_free` value. H7c-5 is therefore read on reachable rows. |
| 7 | Train on the skeleton canvas only, tool-list call order, no tail | The r5 mix; gold order | M4 and M5 never run a plan forward, and the heads cannot predict order. |
| 8 | γ ∈ {1.0, 0.1} by a dev-only pilot rule | Fixed 0.1 (first draft); a full ablation run | The corrected probe removes the case for 0.1 at init. The lead decided that the γ not chosen is not trained (§9 decision 3). |
| 9 | M5 = joint fine-tune of `r4_diff8_pad_s2739` with structure heads only; M5F, M5-2F and x_m3_pad as secondaries | Frozen heads as the primary; the two-trunk composite as the candidate | Frozen heads gave inconclusive structure in round 6; two trunks break "one model within +2%". |
| 10 | M5 dev knob `score` {sum, norm} | `sum` only | `norm` targets the known truncation and exists in `r4_decode`. |
| 11 | A\* (the stronger AR on fresh4) for every bar, OS ratios included; everything printed against the other AR too | AR6\|OS for the OS ratios (first version) | §9 decision 9 and R1; sensitivity is flagged instead of hidden. |
| 12 | Holm family {M4, M5}; M3 a reference outside it, with a pooled estimate | M3 inside the family | M3 is not a round-7 model. |
| 13 | Seed 0 is the primary; seeds 1–2 are a reported spread, trained and evaluated after the primary fresh4 run | Per-row mean over three seeds | "One model" stays one checkpoint, as in every earlier round, and the speed runs measure that checkpoint (§9 decision 2). |
| 14 | fresh3 not run; its existing files pooled for reference arms; fresh2 once, labelled SEEN | New arms on fresh3 | The hard rule on fresh3. |
| 15 | Speed in three accountings side by side (S1 decode-only, S2 prefill + decode, S3 engine + head, least favourable logits variant), the AR's lead token in the prefill | Forward-only engine ratio; decode-only alone | M4's host work is the largest of any arm; errata §13, §22, §23; §9 decision 9. |
| 16 | The extension rule needs a positive difference on both dev sets | Round-6 text alone | A 0.02 dev difference is within one-seed noise and would double the budget against the ARs. Confirmed by the lead (§9 decision 4). |
| 17 | K2 runs its two skeletons as two forwards and is charged for both | One padded batch charged as b = 2 | `cached_forward` needs equal lengths; a PAD tail is outside M4's training canvas. |
| 18 | M4's head = the round-6 head + an enum query path + a count readout; the reference arms are not retrained | The round-6 head unchanged; or M3 / M2 retrained with the new head | §9 decision 7. Retrained references would need a further test set. |
| 19 | Call order per trunk: M4 / M5 train and decode in tool-list order; gold-structure arms of the frozen fills run in gold order; the three head-on-frozen-fill arms are bounds | A head with a call-order output | §1.6 a, §9 R3. M4 and M5 need no order output. |
| 20 | "Same oracle" = gold widths of the copy-string slots on both sides; all-width ratios against an AR carry no verdict | Restrict the AR's enums and numbers too | §1.6 b, §9 R4: the audit's AR automaton restricts copy slots only. |
| 21 | Call-row co-bar against the A\* chosen on all rows; the always-refuse row on every table | Call-row ratio as a named quantity without a bar | §9 decision 9, R2. |
| 22 | The round-7 scorers are installed on `r6_common` as type-dispatching wrappers | Copy five round-6 functions into `r7_common.py` | About 95 fewer duplicated lines; identity for round-6 heads is asserted (§6.1). |
| 23 | Round-7 scripts refuse fresh3 unconditionally | The round-6 guard | `r6_prereg.md` is frozen and valid, so that guard would not stop a round-7 arm (§9 R7). |

---

## 9. Decisions

### 9.1 Project-lead decisions (2026-11-26; answers to the open points of the first version)

| # | Decision | Where it is applied |
|---|---|---|
| 1 | **MPS is allowed for the real runs** (pilots, trainings, feature caches, the mps speed leg). The lead runs them strictly one at a time. During the build stage: smoke runs only (≤ 30 steps, under 3 minutes each, CPU preferred). | §5.3, §6.3 |
| 2 | **M4 seeds 1 and 2: yes**, as replicates with no selection, at the step of the selected seed-0 checkpoint. They are trained and evaluated **after** the primary fresh4 run, so they cannot delay or influence it. | §2.5, §5.3 step 10, selection rule §2, prereg template §5 |
| 3 | **γ by the dev-only pilot rule.** The γ not chosen is not trained. | §2.4, selection rule §3 |
| 4 | **Extension rule: the stricter version** (more than 0.02 on the hc + hf mean and a positive difference on each dev set). | §2.5, selection rule §4 |
| 5 | **The M4 claim rule is adopted.** An H7a pass without the value-path condition is reported as a head / pointer pass, not a diffusion pass. | §1.3 |
| 6 | **The pooled fresh3 + fresh4 analysis may re-read existing fresh3 eval files** for reference arms. No model runs on fresh3. | §5.1, §5.5; `r7_eval.py` / `r7_bench.py` refuse fresh3 |
| 7 | **The audit did not overturn the width-head failure, so M4W stays a secondary.** The audit found that the round-6 width readout cannot count and that the enum scorer cannot attend to the query. The design's `SchemaHead` reuse inherited both, so both are fixed in the round-7 head (new code in `r7_common.py`; `r6_common.py` is not edited). M4's head therefore differs from the round-6 head, and the M3 / M2 reference arms do not get the change. | §2.2, §4, L1, L8 |
| 8 | **x_m3_pad stays a labelled secondary.** | §3.3, §5.4 |
| 9 | **All "For round 7" lessons of the errata are mandatory:** one call-order convention for training and decoding of every fill arm; every oracle arm has the same oracle on the AR side; a call-row bar (0.9 × the stronger AR on the 186 call rows) registered next to the all-row bar as a co-reported secondary verdict, and the always-refuse floor on every table; speed reported three ways (decode-only, prefill + decode, engine model + measured head / host time) with the AR's forced lead token in the prefill; comparator = the stronger of `r2_ar8` and `ckpt/r6_ar6_s2000.pt` on fresh4 (`r2_ar8` is the AR recipe's step-0 checkpoint, so no AR is retrained). | §1, §1.1, §1.3, §1.6, §5.6 |

### 9.2 How the reconciliation applied them (choices the decisions left open; each can be overruled by the lead before the prereg is frozen, except R6, which is already frozen in the selection rule)

| # | Choice | Alternative | Why |
|---|---|---|---|
| R1 | A\* is the comparator of **every** bar, including the OS ratios and struct_acc | AR6\|OS for the OS ratios, as the first version had | Decision 9 names one comparator. Round 6 showed that a named weaker AR softens verdicts (errata §14). The other AR is printed next to every number. |
| R2 | The call-row co-bar uses the A\* chosen on all rows | The stronger AR on call rows | One comparator of record; re-choosing per row set would be a second selection on the test set. The other AR is printed and a differing label is flagged. |
| R3 | M5F, x_m3_pad and the M2 reference are reported as lower bounds with an oracle-call-order upper bound (at most 7 rows apart) | Train a head with a call-order output (about 3 h); or drop the arms | They are head-structure arms on a frozen fill: the convention cannot be met without retraining heads, and decision 8 keeps x_m3_pad. No headline or co-verdict rests on them. **This is the one place where the call-order mandate is met by a labelled bound and not by construction.** |
| R4 | "Same oracle" for width arms = gold widths on copy-string slots only, on both sides (`osws_*` against `osw_ar*`) | Restrict the AR's enum and number automata by gold token width as well | The audit's AR automaton restricts copy slots only; a string-only fill oracle already exists (`osws_m2`). All-width `osw` ratios against an AR keep no verdict. |
| R5 | The head change goes to M4 only: + one k × k matrix for the enum query path and 2 scalars for the count readout (995,861 parameters, +1.91%) | Also retrain M3 / M2 with the new head | Decision 7. Retraining the references would need a further test set. M5 has neither a width head nor an enum scorer. |
| R6 | The zero-training dev numbers go into `r7_dev_facts.md`, not into the selection rule | Freeze the rule after they exist | The rule must exist before any round-7 model is trained and before round-7 code exists; the numbers are recorded facts, not choices. |
| R7 | `r7_eval.py` and `r7_bench.py` refuse fresh3 unconditionally | Rely on the round-6 guard | `r6_prereg.md` is frozen and valid, so the round-6 guard would let a round-7 arm through. |
| R8 | Time phrases: fresh4 has no leading at / on row; the pooled analysis prints fresh3 with and without its four | Lenient scoring of both forms | The frozen test set already removes the mismatch; scoring stays `D.calls_match` everywhere. |
| R9 | H7d has three claims per arm (S1, S2, S3); the paper's speed sentence quotes S2 and S3 together | Keep C1–C3 of the first version | Decision 9; the first version's C3 is S3, and its "headline including the prefill" is S2, now with a bar. |

---

## Appendix: measurements made for this design

Scripts in `/private/tmp/claude-501/r7/`; none writes into the project. The scratch directory can be cleared by a reboot.

| Script | What | Result used |
|---|---|---|
| `design_stats.py`, `design_stats2.py` | Data only + re-read of `eval_r6_r6s2_*` / `eval_r6_r6p_*` | Canvas lengths and engine ms; 66–73 copy candidates against 5–6 of the gold width; pointer all-widths-right 0.635 / 0.624, frozen width head 0.517 / 0.511; 2×2 pointer against fill [[5, 3], [10, 95]] (fresh2) and [[3, 7], [18, 83]] (fresh3); composites 0.540 and 0.450. **Not re-checked by the critics.** |
| (inline) | Re-read of r4 / r5 / r6 fresh2 files with `r4e_report.stage` | Value accuracy given structure on call rows: AR 0.77–0.78, M3 0.62, M2-ptr 0.54, r4 PAD oracle-length S2 0.52, M2 0.42; 48 truncated of 82 wrong strings; composite M3 structure × PAD 0.473 |
| `feas.py` | Data only, hc + hf | Head sizes (confirmed by the critic); value-text width = gold width 279/279 and 286/286; skeleton oracles 186/186 and 179/179 |
| `train_stats.py` | Data only, train_r3 + r5_aug | 1,119 and 1,528 rows reordered; 64 and 14 rows not PAD-renderable; PAD block mean 40.1 / 47.1 (max 126) against 29.5 / 32.6 |
| `prompt_state_check.py` | CPU, 3 rows, forward only | Joint-forward prompt states = prefill states within 1.9e-5 |
| `grad_probe.py` | CPU, 2 gold-order batches | **Superseded** by `rev_gn20.py` |
| `rev_gn20.py` → `rev_gn20.out`, `rev_gn20.json` | CPU, 20 sampler batches of 8 in tool-list order at M4's init, t = 1, forward + backward, no optimizer step | The table of §2.4; row L_tok reordered (n = 21) median 14.9, same-order (n = 82) median 0.00, mean 0.32; 14 of 20 batches hold a reordered row |
| `crit_order.py`, `crit_order2.py`, `crit_gn.py`, `crit_joint.py`, `crit_pad.py`, `crit_ckpt.py` (critic) | CPU | Order artefact (A11); 12.2 s per joint step on CPU; the joint forward and the PAD batch run; checkpoints hold 308 ladder tensors |
| `a10_ar_osw.py`, `audit_arosw.py`, `ptr_goldw.py` (audit scratch) | CPU, fresh3 OS rows | A12. Since confirmed as arms of `r6_eval.py` (`osw_ar`, `osw_m2p`; errata §5, §8). |
| `/private/tmp/claude-501/r7b/order_count.py` (reconciliation) | Data only, the five hand-written sets | Reordered two-call rows: heldout_clean 7, heldout_fresh 7, fresh2 6, fresh3 5, fresh4 7, of 18 each. Every set has 186 call rows and 114 refusals (always-refuse 0.380). |
| `/private/tmp/claude-501/r7b/head7_proto.py` (reconciliation) | CPU, random features, no model, no data | Head sizes 930,323 (round 6, both flags) / 995,861 (round 7) / 659,971 (M5); totals +1.909% and +1.265%; new terms off = round-6 scores bit for bit; query duplicated: round-6 width logits move by 7e-8, round-7 by 3.8; query states replaced: round-6 enum scores move by 0.0, round-7 by 2.3; `C.load_head` refuses a round-7 state dict. |
| `r6_ERRATA.md`, `r6_errata_tables.md` (reconciliation) | Read only | Every number tagged "errata §n" |
| progress.log (reconciliation) | Read only | Round-6 head runs: M2 109 min and M2-ptr 159 min for 3000 steps on CPU |
| (inline, this revision) | Data only | fresh4 modes and hashes; cache against frozen jsonl 300/300; check-gold output of the first build and of the frozen file identical apart from the timestamp |
| progress.log, `r6_chain_a.out` | Read only | M3 gradient norms 68–450 and step times 0.92–10.3 s; AR6 0.95 s/step and 737 truncated targets; M3 hc / hf loss 4.95 / 5.12 at step 0 and 5.38 / 5.51 at step 4000 |

---

## Review log

Two critics reviewed the first draft. Every issue is listed with what was done. "Fixed" means the text above was changed as the critic proposed. Where this log says "§9 item n", it means the open-decision list of the first version; §9.1 now answers those items in the same order. Later changes are in the Reconciliation log below; where the two logs differ, the Reconciliation log is current (it supersedes items 2, 12 and 14 in part, and the arm names `ar_osw_cn`, `osw_m3`, `osw_unif`, `*_go`).

| # | Issue (section of the first draft) | Action |
|---|---|---|
| 1 | Blocker: H7a cannot show that diffusion writes the values | Fixed: claim table §1.3 with value-path condition V and fixed wording; named quantities in §1.1 (disagreement rate, uniform baseline, call-row ratio, M4 − M3); §0 item 4. |
| 2 | H7c-2 compares a fill with gold widths to an AR without | Fixed: H7c-2′ and the controls `osw_ar*`, `osw_m4p`, `osw_m3`, `osw_m2p`, `osw_unif` (§1.1, §5.4); the decision table reads H7c-2′; old H7c-2 kept for continuity. The AR control restricts copy slots only, which is conservative against the AR. |
| 3 | Power at n = 300 | Fixed: four-way labels with sentences and the minimum detectable gap (§1.2); weight moved to paired lifts (H7e). |
| 4 | Third single-set test of M3 resolves nothing | Fixed: pooled fresh3 + fresh4 analysis for reference arms (§5.5). Flagged for the lead (§9 item 6). |
| 5 | One training seed | Fixed for M4: seed 0 primary, seeds 1–2 as spread, no selection (§2.5). Depends on MPS (§9 items 1–2). M5 not replicated, as the critic proposed. |
| 6 | γ = 0.1 fixed from a 2-batch probe; attributions confounded | Fixed: option (a), the dev-only γ rule (§2.4); rows 3–4 of the M4 table and the H7c-3w answer reworded; monitoring printed next to M3's curve. The full γ ablation run is offered to the lead (§9 item 3), not planned. |
| 7 | No mechanism lets the fill affect the width | Fixed: M4-K2 (§2.7) with bar and contrast L6. Changed from the proposal: two forwards charged separately instead of one b = 2 batch, because `cached_forward` needs equal lengths and a PAD tail is off M4's training canvas. |
| 8 | M4 − M4P confounded by coverage | Fixed: H7c-5 on two row sets, fallback rows listed, M4P\* at its own best checkpoint (§1.1). |
| 9 | M5 changes nothing that targets its failure | Fixed: M5-2F (§3.2), lifts L4, L5, L7, x_m3_pad named as the literal option 2 with the stronger-AR bar and run on dev before the selection rule (§3.3, §5.2). L5 uses `os_m5f` (frozen r4 fill, same skeleton and rows) as the r4 PAD reference instead of a separate r4 run. |
| 10 | Bars expected to be missed; the informative lift has no rule | Fixed: H7e L1–L3 on the same fresh4 rows (§1.1), lift rule (§1.2). |
| 11 | Freeze order | Already done by the fresh4 task after the review (frozen 02:45, cache and ceilings redone 02:46); verified here and described plainly, including that 5 queries were rewritten after the first build's ceilings existed (§5.1). Build-stage guard added. |
| 12 | Engine estimate ignores host work; "forwards ≤ 1" is not a hypothesis | Fixed: C3 on engine ms + measured host ms; forwards moved to verification; including-prefill ratio is the headline (§5.6). |
| 13 | Init lineage and r5_aug exposure | Fixed: fairness table row and the statement that M4 against M5 is descriptive (§4). |
| 14 | Comparator inconsistencies | Fixed: both ARs on every ratio with a sensitivity flag, stronger-AR bar for secondaries, only M4 / M5 can be a headline (§1, §1.1). The OS verdict comparator stays AR6\|OS for continuity. |
| 15 | Pilot and extension rules (critic 1) | Fixed: separate curves and the divergence test of §2.5; extension needs both dev sets. Flagged as a departure from the brief (§9 item 4). |
| 16 | Scope: post-hoc numbers not re-verified | Accepted: marked in the Appendix; §1.5 and §7 say the priors are re-derived if A1 or A2 change. |
| 17 | Frozen fills break in tool-list order; γ probe wrong | Fixed: A11, gold-order diagnostic arms, reordered / same-order split, prereg statement, 20-batch probe redone (`rev_gn20.py`) and γ re-derived from it (§0 item 5, §2.3–2.4, §3.3, §5.4, §7). Tool-list-order training kept, as proposed. |
| 18 | Pilot rule on the sum cannot see fill erosion (critic 2) | Fixed with issue 15 (§2.5). The sum rule is kept but only counts when the head-decode exact did not rise, so overconfidence is not read as divergence. |
| 19 | M4W cannot separate "frozen trunk" from "width head" | Fixed: table row reworded to "not fixed by joint training at the selected γ"; three width accuracies and gradient norms printed; the missing width-only run is named (§1.4, §6.4). |
| 20 | Wall-clock assumes MPS | Fixed: both budgets in §6.3; decision passed to the lead (§9 item 1). |
| 21 | `Row7.forward` memo must include the trunk | Fixed: §6.1, check 17; own `main` of about 60 lines. |
| 22 | `r7_common` imports `r5_train` | Fixed: `cand_width` / `value_text` moved to `r7_decode`, lazy imports in `skel_batch`, module asserts in `r7_eval` and `r7_bench` (§6.1). |
| 23 | `r7_report` reuse of `r6_report` | Fixed as proposed (§6.1). |
| 24 | Decoder edge cases | Fixed: `if not slots` guard, FAILED on a slot without width, check 9 restricted, boolean / const assert (§2.6, §3.1, §6.2). |
| 25 | M5 sampler redraw shifts the stream | Fixed: replacement from a second sampler (§3.2, check 7). |
| 26 | M5 total trunk steps | Fixed: 20,739 (§4). |
| 27 | C(k) extrapolated above 56 | Fixed: share of forwards with L > 56 reported and labelled (§5.6). |
| 28 | `write_eval` logging; M5F tag; `r6_feats` working directory | Fixed (§3.3, §6.1). |
| 29 | H7c-5 mixes a language difference | Fixed with issue 8: set (b) excludes format-string slots and is the one the decision sentence reads. |
| 30 | "Verified, no change needed" list | No change. The unverified items it names (post-hoc composites, 1.9e-5, 279/279, anything on MPS) are marked as such where they are used. |

---

## Reconciliation log (2026-11-26)

What the reconciliation changed, by source. "Errata" is `r6_ERRATA.md`; "D n" is a project-lead decision of §9.1.

| Source | Change | Sections |
|---|---|---|
| Errata §1; D 9 | One call-order convention per trunk. Gold-structure arms of the frozen fills run in gold order (the audit's default), M4 / M5 arms in tool-list order. The three head-structure arms on a frozen fill are lower bounds with an oracle-call-order upper bound. The `*_go` diagnostics became `*_canon` (the direction flipped with the default). Lifts are read on all OS rows. | §0 item 5, §1.1, §1.6 a, §2.3, §3.3, §5.4, checks 4 and 19 |
| Errata §3, §5, §9, §24, §28; D 9 | Every oracle arm has the same oracle on the AR side. H7c-2 lost its verdict; H7c-2′ is M4\|OSWs / A\*\|OSW with string widths on both sides. The pointer controls are string-only. New lift L9. `osw_ar` is reused from `r6_eval.py`; `r7_decode.ar_osw_cn` was dropped from the file plan. | §0 items 1–2, §1.1, §1.4, §1.6 b, §5.4, §6.1, checks 18 and 21 |
| Errata §2, §6; D 7 | Round-7 head for M4: enum scorer with a query path, width head with a count readout (995,861 parameters, +1.91%). M4W stays a secondary. Reference arms keep the round-6 head; said in §2.2, §4, L1, L8. Per-kind value accuracy table. | §0 item 8, §2.2, §2.6, §2.7, §4, §6.1, checks 6 and 20 |
| Errata §10, §16, §25; D 9 | Call-row co-bars H7a-call / H7b-call (and for H7c-6 and the secondaries) against the A\* chosen on all rows; always-refuse row on every table; claim tables extended with the refusal-row pass. | §0 item 7, §1.1–§1.3, §1.5, check 22 |
| Errata §14, §17; D 9 | A\* = the stronger of `r2_ar8` (step 0) and AR6 s2000 on fresh4, for every bar including the OS ratios. No AR retrain; the untested early checkpoint and the 88-token block are named in §6.4. | §1, §4, §6.4, §8 row 11 |
| Errata §4 | Sensitivity rows for the numeric-refusal prior: `m3pruned`, `m4p_pruned`, both ARs with `copy_range+vr` through `r7_guarded.py`. | §1, §4, §5.4, §6.1 |
| Errata §8, §12 | H7c-5 is labelled "pointer width + fill against the pointer's own value"; the equal-width contrast is L9. | §1.1 |
| Errata §11, §27, §29 | Refusal decisions through `r6_report.decisions6`. | §5.4, §7 A4 |
| Errata §13, §20–§23, §30; D 9 | Speed in three accountings side by side through the fixed `r6_bench.py`; the AR's lead token in the prefill; mps label for zero-forward arms; idle-machine rule; claims S1–S3 replace C1–C3; priors re-derived (AR expected ahead on the engine model). | §0 item 9, §1.5, §5.6, check 23 |
| Errata §18 | Time phrases: nothing to do on fresh4; pooled analysis printed with and without fresh3's four rows. | §1.6 d, §5.5 |
| Errata §31 | Guard tests use a temporary directory, never the real prereg. | §5.2, check 13 |
| D 1 | MPS for the real runs, one at a time; the CPU-only budget column was removed. | §5.3, §6.3 |
| D 2 | M4 seeds 1–2 after the primary fresh4 run; `r7_prereg_addendum.md` for their hashes. | §2.5, §5.3 step 10, §6.3 |
| D 3, D 4 | γ not chosen is not trained; stricter extension rule kept. Both with exact definitions in `r7_selection_rule.md`. | §2.4, §2.5 |
| D 5 | Claim rule adopted and extended by the call-row co-verdict. | §1.3 |
| D 6 | Pooled analysis re-reads fresh3 files; round-7 scripts refuse fresh3. | §5.1, §5.5 |
| D 8 | x_m3_pad stays a labelled secondary, with its `_oco` bound. | §3.3, §5.4 |
| Audit edits of round-6 code | File plan and reuse lists rewritten for the current `r6_eval.py`, `r6_decode.py`, `r6_report.py`, `r6_bench.py`; `r7_bench.py` shrank to guard + factories. | §6.1 |
| Selection rule frozen before round-7 code | The zero-training dev numbers moved to `r7_dev_facts.md`. | §5.2, §9 R6 |
| Round-6 log | M5F head run re-budgeted from 20 min to 0.5–1.8 h. Totals: 8–11.5 h to the primary verdict, 10.5–14 h core, 14–19.5 h with the replicate seeds. | §3.3, §6.3 |

The first version as it stood before the reconciliation is kept at `/private/tmp/claude-501/r7b/r7_design_pre_reconcile.md` (scratch; sha256 2235309b…).
