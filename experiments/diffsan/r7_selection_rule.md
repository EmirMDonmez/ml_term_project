# Round 7 selection rule (r7_design.md §5.2 step 1)

Written 2026-11-26, after the heldout_fresh4 freeze and the round-6 audit (`r6_ERRATA.md`), and before any round-7 code existed, any round-7 model was trained, or any model produced an output on heldout_fresh4.
This file is chmod 444. `r7_train.py` must refuse to start (pilots included) unless this file is read-only and contains the two fresh4 hashes of §1. `r7_prereg.md` must repeat §1, §5 and §6 word for word and the rest by reference.
Where `r7_design.md` and this file differ, this file wins. The project-lead decisions it applies are in `r7_design.md` §9.1.

## 1. Frozen test set: heldout_fresh4

| File | sha256 | Mode |
|---|---|---|
| `data_dl/diffsan/heldout_fresh4.jsonl` | `08ccbd0c23bd9e3545c15389e8f77aec69db2042ad9f81c71a30c93e544da113` | 444 |
| `experiments/diffsan/heldout_fresh4_src.py` | `ee8b14fedc25a6f5a7d4fea3e5c0e918e5d4642803efe2d024594330862064ba` | 444 |
| `experiments/diffsan/build_heldout_fresh4.py` | `48f23353791ca8662603026b641881851e9f81cb1797ef8f1b6e2c71c334fa31` | (builder) |
| `experiments/diffsan/r7_fresh4_audit.json` | `33eb70b983c472a8a906d3624b00400834425660c1561b7331ba63eea313bca9` | (per-row audit) |
| `experiments/diffsan/r7_fresh4_freeze.md` | `4d9dd6f33e4d9b6157f793fc4c69df5b10972d7dacd6d257ccfc96cf4dcaabbf` | 444 from 2026-11-26 |
| `experiments/diffsan/common.py` | `db79c074928a4767ae6f95bf72106a32e9831e4b76f1fe5c9a91b9e4d26eb03d` | (has the `heldout_fresh4` split branch) |

- All hashes were recomputed on 2026-11-26 when this file was written and equal `r7_fresh4_freeze.md` §1.
- `r7_fresh4_freeze.md` was made read-only together with this file; its content was not changed. Its line 4 ("This file is not chmod 444") describes its state when it was written.
- Second annotation, audits and the order of events: `r7_fresh4_freeze.md` §2–§4. Five queries were rewritten after the first build's data-only ceilings existed and before the freeze; no model output existed. No edit is allowed after the freeze.

**Composition (data only).** 300 rows, 6 envs × 50. 186 call rows (204 calls) and 114 refusal rows. 18 two-call rows; in 7 of them the gold call order differs from the tool-list order (0030, 0080, 0179, 0180, 0228, 0230, 0278). No gold time phrase directly follows "at" or "on".

**Gold-language ceilings (data only, measured on the frozen file).**

| Language | Call rows | Ceiling (300 rows) |
|---|---|---|
| AR / M1 / M2 / M4 / M5, Grammar4 copy+range | 178/186 (the OS subset) | 292/300 = 0.9733 |
| M3 / M4P, words=True | 172/186 | 286/300 = 0.9533 |
| M3, words=False | 168/186 | 282/300 = 0.9400 |

**Always-refuse floor (data only).** An arm that outputs `[]` on every row scores 114/300 = 0.3800 on all rows, 0 on call rows and 1 on refusal rows.

**Use of the test sets.**
- No model runs on heldout_fresh4 before `r7_prereg.md` is frozen. It is never used for selection, for a pilot, for monitoring or for any decision in this file.
- No model runs on heldout_fresh3 in round 7. Its existing eval files may be re-read for the pooled analysis of reference arms.
- heldout_fresh2 is never used for selection (it is a seen test set).

## 2. Selection (one criterion for every trained arm)

- **Criterion E:** mean exact over heldout_clean + heldout_fresh (300 + 300 rows, `evaluate.score`, cap 56), from `r7_eval.py` on CPU. Ties go to the earlier checkpoint, then to the first knob value in the order written below. Values are compared after rounding to 9 decimals (`r6_train_m3.select_best`).
- **Candidates.**

| Arm | Checkpoints | Knob (first value wins a tie) | Number of candidates |
|---|---|---|---|
| M4, seed 0 (`ckpt/r7_m4_sNNNN.pt`) | {2000, 3000, 4000} | `wsrc` ∈ {top, marg} | 6 |
| M5 (`ckpt/r7_m5_sNNNN.pt`) | {2000, 3000, 4000} | `score` ∈ {sum, norm} | 6 |
| M5F heads (`ckpt/r7_m5f_heads_sNNNN.pt`) | {1000, 2000, 3000} | none (`score` = sum) | 3 |
| after an extension rerun (§4), in place of the first line of that arm | {2000, 3000, …, 8000} of the rerun only (`ckpt/r7_m4x_sNNNN.pt`, `ckpt/r7_m5x_sNNNN.pt`) | the same knob | 14 |

- **Arms that inherit a selection.**
  - M4W, M4P, M4-PoE: M4's selected checkpoint; no knob.
  - M4-K2: M4's selected checkpoint and `wsrc`; knob `k2` ∈ {sum, mean} by criterion E.
  - M4P\*: the best of M4's candidate checkpoints for the M4P decode by criterion E. It is a labelled secondary and never a headline.
  - M5-2F: M5's selected checkpoint and `score`; no knob.
  - x_m3_pad and every reference arm: fixed checkpoints (§7), no selection.
- **Seeds.** The primary M4 is seed 0, fixed here. Seeds 1 and 2 are replicates: seed 0's γ, learning rate, schedule horizon, selected step and `wsrc`; no selection of their own and no best-of-seeds. They are trained and evaluated after the primary fresh4 run and cannot change it. M5 has one seed (0).
- **Fixed for both arms:** every loss weight 1.0; batch 8; trunk learning rate as decided in §3, head learning rate × 10; warmup 200; cosine to 10% over the horizon; clip 1.0; AdamW (0.9, 0.95), weight decay 0; init M4 = `ckpt/r5_diff8_s4000.pt`, M5 = `ckpt/r4_diff8_pad_s2739.pt`; training rows from `r6_common.Sampler(train_r3, r5_aug, seed)`; training blocks and decode skeletons in tool-list order.
- **M4 head:** the round-7 head (`r7_design.md` §2.2: the round-6 `SchemaHead(widths=True, values=True)` plus a query term in the enum scorer and a count term in the width readout; 995,861 parameters). M5 head: the round-6 `SchemaHead(widths=False, values=False)`, 659,971 parameters.
- **M5 rows.** A drawn row with a string value longer than 16 tokens is replaced by the next row drawn from a second `r6_common.Sampler(train_r3, r5_aug, seed + 1000)`; the main sampler's stream is not touched.
- dev256 loss and every training-time monitoring number are logged and never used for selection.

## 3. Pilot rules: divergence, learning rate and γ

Applied to M4 and to M5 independently. No test set is involved.

**Pilot run.** The first 300 optimizer steps of the 4000-step run (seed 0, the schedule of §2), at a given γ and trunk learning rate. No checkpoint is saved. The full run later starts again from the init.

**Pilot set and measurement steps.** PS = heldout_clean + heldout_fresh (600 rows). Slot rows = the call rows of PS whose gold calls have at least one value slot. Measurements are taken at s ∈ {0, 100, 200, 300}; s = 0 is before the first update. They are written to `r7_pilot_<arm>_g<γ>_lr<lr>.json` rounded to 6 decimals, and every comparison below uses the written values.

| Symbol | Definition |
|---|---|
| LH(s) | Head loss. For each of the two sets: the sum over loss terms of the mean over the rows that have the term (`r6_train_heads.batch_loss` over all 300 rows; terms for M4: ncalls, tools, keys, width, value; for M5: ncalls, tools, keys), teacher-forced on the gold structure: the `loss` field of `r6_train_heads.evaluate` for that set. LH = the mean of the two set values. |
| LT(s) | Token loss at t = 1. For each slot row: the block in tool-list order, every value position masked (M5: value tokens and slot PADs), literals and EOS visible; the mean cross-entropy in nats over that row's masked positions. LT = the mean over all slot rows of PS. |
| FX(s) | Teacher-forced fill exact at t = 1: the share of slot rows for which, in the same forward as LT, the argmax over the full vocabulary equals the target token at every masked position. |
| PX(s) | M4: the share of the 600 rows on which the head decode (structure MAP over the AR-language-admissible set, pointer values, no fill; `r6_train_heads.head_decode`) is an exact match: the mean over the two sets of the `exact` field of `r6_train_heads.evaluate`. M5: the share of the 600 rows whose decoded structure equals the gold structure: the mean of the `struct` field. |
| finite | every training-step loss and total gradient norm of steps 1…300, and every LH, LT above, is a finite number. |

LT on the reordered two-call rows and on the other slot rows is logged separately; no rule reads it.

**Divergence.** A pilot is DIVERGED iff at least one of:
- (a) `finite` is false;
- (b) LT(300) > min over s of LT(s) + 0.5;
- (c) LH(300) + LT(300) > min over s of [LH(s) + LT(s)] + 0.5, and PX(300) ≤ PX(100).

**Procedure and γ rule.**
1. Run two pilots at trunk learning rate 1e-4: γ = 1.0 and γ = 0.1.
2. If neither diverged: **γ = 1.0 iff FX₁.₀(300) ≥ FX₀.₁(300) − 0.03 and LH₁.₀(300) < LH₀.₁(300); otherwise γ = 0.1.** The run uses 1e-4.
3. If exactly one diverged: the other γ is chosen. The run uses 1e-4.
4. If both diverged: run both pilots again at 5e-5 and apply steps 2–3 to them. The run uses 5e-5.
5. If both diverged at 5e-5 too: the arm is not trained. The report says so and the lead is told. No other learning rate, γ or recipe is tried without a dated addendum written before the run.

**The γ not chosen is not trained**, at any length beyond its pilot.

## 4. Extension rule

Applied once to M4 seed 0 and once to M5, after the 4000-step run and its dev evaluations.

- E_all(s), E_hc(s), E_hf(s): exact of the arm's first-knob decode (M4 `wsrc` = top; M5 `score` = sum) at checkpoint s on the 600 rows, on heldout_clean and on heldout_fresh.
- **Rerun iff** round(E_all(4000) − E_all(3000), 9) > 0.02 **and** E_hc(4000) − E_hc(3000) > 0 **and** E_hf(4000) − E_hf(3000) > 0.
- The rerun starts from the same init with the same γ, learning rate and seed, steps = 8000, warmup 200, cosine over the 8000-step horizon, checkpoints every 1000, under the prefix `ckpt/r7_m4x` / `ckpt/r7_m5x`. Selection is then among that run's {2000, …, 8000} × knob only (§2); the 4000-step run is kept as a logged curve.
- There is no second extension. Replicate seeds follow the horizon of the run the selected checkpoint came from.
- An arm that is extended has a budget the AR comparators did not get; the report states it next to the verdict.

## 5. Comparator rule

- **A\*** = the AR with the higher exact on all 300 heldout_fresh4 rows among
  - AR6: `ckpt/r6_ar6_s2000.pt`, and
  - r2_ar8: `ckpt/r2_ar8.pt`, the step-0 checkpoint of the AR6 recipe,

  both decoded with the constrained AR decoder, configuration `copy_range` (`r7_eval.py --arms ar`, which is `r4_constrained_ar.py --cfg copy_range`). On a tie A\* is AR6. No AR is retrained.
- A\* is chosen once, on all rows. It is the comparator of every bar of round 7: H7a, H7b, the call-row co-bars of §6, H7c (struct_acc, A\*|OS, A\*|OSW), H7c-6 and every secondary. It is not chosen again on call rows, on the OS subset or on pooled rows of other sets (the pooled analysis picks the stronger AR on its own pooled rows and says so).
- **Bar of H7a / H7b:** PASS iff exact(arm) ≥ 0.9 × exact(A\*) on all 300 rows, i.e. 10 × (rows right for the arm) ≥ 9 × (rows right for A\*). Point estimate. H7a is M4 seed 0 at its selected configuration; H7b is M5 at its selected configuration.
- A\*'s per-row vector is the comparator in the descriptive statistics (`r5e_primary_stats.py --ar <A* json>`: paired bootstrap B = 10,000 with `default_rng(0)`, one-sided non-inferiority p on x_i = d_i − 0.9 a_i with Holm over {M4, M5}, exact McNemar).
- Every ratio is also printed against the other AR and against both ARs decoded with `copy_range+vr`. A verdict whose label differs under one of these is flagged "comparator-sensitive"; the verdict of record is the one against A\*.
- A ratio against an AR carries a verdict only when both sides have the same oracle: none; the gold structure (A\*|OS); or the gold structure and the gold token widths of the copy-string slots (A\*|OSW against an `osws` arm).

## 6. Call-row co-bar and floor

- Call rows = the 186 heldout_fresh4 rows whose gold call list is not empty.
- **H7a-call / H7b-call:** PASS iff exact(arm) on the 186 call rows ≥ 0.9 × exact(A\*) on the same 186 rows, i.e. 10 × (call rows right for the arm) ≥ 9 × (call rows right for A\*), with the A\* of §5.
- It is a co-reported secondary verdict. It is registered next to the all-row bar, reported with the same four-way label and its own Holm over {M4, M5}, and printed wherever H7a / H7b is printed.
- It cannot change the H7a / H7b point verdict. It decides the wording: an all-row PASS with a call-row FAIL is reported as a pass carried by refusal decisions (`r7_design.md` §1.3).
- The same co-bar is computed for H7c-6 (M3) and for every secondary arm that has an all-row bar.
- The always-refuse row (0.3800 / 0 / 1, §1) is printed on every results table. An arm whose all-row exact is below 0.3800 is flagged "below always-refuse".

## 7. Fixed references and code state

**Checkpoints (no re-selection).**

| File | sha256 | Role |
|---|---|---|
| `ckpt/r2_ar8.pt` | `6aa660d0d5834f7bf39e9f176fe67a839ddd2f0fa8b6c55c7d00c9abfc518264` | AR comparator candidate (step 0) |
| `ckpt/r6_ar6_s2000.pt` | `b0f56c936f9efae40465aedd4e8c70fb55526d3911fdf5e859eb619e088b82bd` | AR comparator candidate |
| `ckpt/r5_diff8_s4000.pt` | `c6d4441e129b99be046afafbad97fcc77752dd7819b59d6dbe25f46a769d90c1` | M4 init; M1 (configs S1, S2_rr4-align-l2-smix-fa); M2 trunk |
| `ckpt/r4_diff8_pad_s2739.pt` | `02d9b614b02a99243a7e4c3c6fe30f230675048f5be74c6854c1744211b89ae3` | M5 init; M5F and x_m3_pad fill |
| `ckpt/r6_m3_s4000.pt` | `65e6e8da74dfd85af6d96f23dad921269021c21bdab30ff69b485a7c7efa3387` | M3; x_m3_pad structure |
| `ckpt/r6_m2_heads_s1000.pt` | `513a358334e6a34ba4b8b84cfb0553b02d82e836fd45305df58d1f9ed91472be` | M2 (tail 0) |
| `ckpt/r6_m2ptr_s1000.pt` | `5f255b7a8b5bdfb06080de4b6b4a9b4747f09253ebe25d412a156890cc73b50f` | M2-ptr, M2P |

**Round-6 code as it is after the audit of 2026-11-26** (round 7 imports these and edits none; the pre-audit copies are in `r6_frozen_20261126/`). The prereg lists the hashes again; a difference from this list must be explained there.

| File | sha256 |
|---|---|
| `r6_common.py` | `4cc9396521b8816e93f0e4d39e058d2fab022122b6997ba93650d480a7b76b5c` |
| `r6_decode.py` | `f6301a987ed652442ccc57e41ffb4a7fd1bbcc969d426556d08db676cbcf58d3` |
| `r6_eval.py` | `6a8442a0640dbf396e51dbf58ac52d0afcaa6fb66d62cc45ba5e5dd18edffbfb` |
| `r6_report.py` | `bada1f11222e64334fa4d060566b513518cbdb87d277410aca0fd50dfb7ca194` |
| `r6_bench.py` | `b6c8ae1ec66ad27975714e7c3c6af2def63e04db8710784b7a655cf252b45b89` |
| `r6_train_m3.py` | `48f90b95cc6dc1f07c640d1795ba69c94850eafa8d232202e90c453c17031ec3` |
| `r6_train_heads.py` | `9d69014561a8a036f2b966b68d7475d0ba4ccbd79b82c9c424a3b66121d8b5cd` |
| `r6_feats.py` | `eeeb1976aa2ae6c6049d678da556a992594d556a665b22082d7e4c11821833ab` |
| `r4_constrained_ar.py` | `8a5fac6092cbd43f5424b0b4ccd6bbd823ffcaec54752e2237cb86907b170eef` |
| `r5_bench.py` | `97350f1bf6e00999a1308ae89a9ceb01d20a005f9c176ad67769f1b5b8831ca9` |
| `r5e_primary_stats.py` | `d4cf8197c79dc7130af9d692f927735f6c456f5433e8c28b043e83ce84940c07` |
| `r4e_stats.py` | `f14b87346f5c932b35aaa73117b3cebf2a107e9ebb7dae473c8a6536199237db` |
| `evaluate.py` | `7e84415650371ecfb20f1696df023e262b90bf05ad18555d3e2b365196bcfe8a` |
| `data.py` | `cfeae7db60887001f6735eec0e3838b4f28545c29e479ca6ccc807eca874f1f5` |
| `engine_timing.json` | `09c12cb173ef1dea3b63a6849c542ca56cd8ab86b33695f75b1d5f3b53b3f433` |

## 8. What this file does not fix

- The zero-training dev numbers (x_m3_pad, the call-order diagnostics, the equal-information controls on heldout_clean + heldout_fresh). They are recorded in `r7_dev_facts.md` before any training and repeated in the prereg. They are facts, not choices, and nothing in §2–§6 depends on them.
- The selected configurations, the pilot and extension verdicts, the hypotheses with their decision tables, the run order on heldout_fresh4 and the hashes of the round-7 code and checkpoints. They go into `r7_prereg.md` (from `r7_prereg_template.md`), which is frozen after selection and before any model touches heldout_fresh4.
