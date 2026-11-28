# Round 6 selection rule (r6_design.md §5.2 step 1)

Written 2026-11-25, after the heldout_fresh3 freeze and before any round-6 model was trained or produced any output.
No model has been run on heldout_fresh3. This file is chmod 444; r6_prereg.md repeats the hashes below.

## 1. Frozen test set: heldout_fresh3

| File | sha256 | Mode |
|---|---|---|
| `data_dl/diffsan/heldout_fresh3.jsonl` | `24b2d18c551ea6a00af9e546a4883b4ba5db182071ae1c0d2825927d62c1ad56` | 444 |
| `experiments/diffsan/heldout_fresh3_src.py` | `1d7a5c01e1975394e75fcbef028ed3cfc28faf0084d13f4c2d975e40c25ad129` | 444 |
| `experiments/diffsan/build_heldout_fresh3.py` | `0191dfdb54277f2a512fc89fce4e12207f406fc60b0081a333e495e3a61cb624` | (builder) |

Re-running `build_heldout_fresh3.py` on the frozen file rebuilds it in memory and asserts byte equality; it never writes.

**Composition.** 300 rows, 6 envs × 50: positive 28, parallel 3, missing 6, irrelevant 5, negation 5, invalid 3 per env. 186 call rows (204 calls), 114 refusal rows. All §5.1 quotas hold exactly: 3 two-call rows per env; number_not_in_query rows smart_home 2, media_player 1, kitchen_appliance 2, data_capture 2, productivity 0, wearable 0; string value_not_in_query rows only in data_capture (11 normalized, 2 case-only); e-mail rows only in data_capture (6). Invalid rows: 8 enum, 8 numeric range, 2 semantic. 122 free-string gold values.

**Validation and audits (all passed; any failure would have blocked the write).**
- build_heldout_fresh2 steps 1-8 unchanged: schemas == `needle.environments`, jsonschema + env function on every gold call, grounding notes, wb checks, exact mix, no duplicate queries, no query equal to one in synth_env_prompts, teacher_synth_env, gold_env_suite, heldout_clean, heldout_fresh or heldout_fresh2.
- Target length: max 52 tokens (cap 54).
- Value novelty: 0 free-string gold values equal (casefold) a free-string value of train, r5_aug, teacher_synth_env, gold_env_suite, heldout_clean, heldout_fresh or heldout_fresh2, and 0 occur inside any of their queries.
- Phrasing, vs train, teacher_synth_env, gold_env_suite, heldout_clean, heldout_fresh and heldout_fresh2: 0 exact queries, 0 masked-template matches (same env or any env), nearest difflib ratio < 0.8 on every row (max per reference: train 0.742, teacher_synth_env 0.640, gold_env_suite 0.757, heldout_clean 0.781, heldout_fresh 0.790, heldout_fresh2 0.691; median vs train 0.543). r3a_overlap / r4c_overlap reproduce these (`r3a_overlap_heldout_fresh3.json`, `r4c_overlap_heldout_fresh3_vs_*.json`).
- n-gram share of query words seen in same-env train (`[a-z0-9']+`, the definition that gives fresh2 0.109): 2-gram 0.182, **3-gram 0.053** (bar ≤ 0.11; fresh2 0.109), 4-gram 0.009. 10.44 words per query (fresh2 10.41). fresh3 is therefore less train-like than fresh2 (risk 8, §6.4). Per-row best ratio and 3-gram share: `r6_fresh3_audit.json`.
- Grammar and token fit (no model): `r2e_decisions.py heldout_fresh3` 300/300 in grammar; `r3a_check_fit.py heldout_fresh3` max target 52, 0 rows > 55, longest string value 14 tokens.

**Gold-language ceilings, measured after the audits; nothing was edited after them.**

| Language | Command | Call rows | Ceiling (300 rows) |
|---|---|---|---|
| AR / M1 / M2, Grammar4 copy+range | `r4_constrained_ar.py --check-gold --split heldout_fresh3 --cfg copy_range` | 178/186 accepted (8 rejected: 2 case-only names, 3 names in parts, 2 spoken-plus phones, 1 parenthesised phone) | 292/300 = **0.9733** |
| M3, words=True (primary M3 language) | `build_heldout_fresh3.py --reach heldout_fresh3.jsonl` | 172/186 | 286/300 = **0.9533** |
| M3, words=False | same | 168/186 | 282/300 = 0.9400 |

The reach function is pinned on the earlier sets in test_r6 check 15 (fresh2 172/186 and 168/186, heldout_clean 186/186, the §3.4 numbers). `r6_eval.py --reach` must reproduce 172/186 here. Outputs: `r6c_checkgold_heldout_fresh3.out`, `r6c_reach_heldout_fresh3.out`.

## 2. Selection rule (one criterion for every trained arm)

- **Criterion:** mean exact over heldout_clean + heldout_fresh (300 + 300 rows, `evaluate.score`, cap 56). Ties go to the earlier checkpoint, then to the smaller tail.
- **Candidates:**
  - AR6 (`ckpt/r6_ar6_sNNNN.pt`) and M3 (`ckpt/r6_m3_sNNNN.pt`): {2000, 3000, 4000}; after a rerun, {2000, 3000, …, 8000} of the rerun only.
  - M2 (`ckpt/r6_m2_heads_sNNNN.pt`): {1000, 2000, 3000} × tail {0, 8}.
  - M2-ptr (`ckpt/r6_m2ptr_sNNNN.pt`): {1000, 2000, 3000}.
- **Extension rule (§3.5), applied to AR6 and M3 independently:** if hc+hf mean exact at s4000 exceeds s3000 by more than 0.02, rerun from `ckpt/r2_ar8.pt` with steps = 8000, the same warmup, a cosine over the 8000-step horizon and checkpoints every 1000. Selection is then among that run's {2000, …, 8000} only; the 4000-step run is kept as a logged curve.
- **LR pilot rule (§6.4 item 4), applied to AR6 and M3 independently:** a 300-step pilot at lr 1e-4; if dev loss diverges, that arm uses 5e-5 (the r5 phase-3 lr) for its run.
- **Fixed, no re-selection:** M1 = `ckpt/r5_diff8_s4000.pt` with the r5 configs `S1` and `S2_rr4-align-l2-smix-fa`; `ckpt/r2_ar8.pt` as is.
- dev256 loss is logged and never used for selection. **heldout_fresh2 is never used for selection** (it is the seen round-5 test). heldout_fresh3 is never used for selection or for any decision before r6_prereg.md is frozen.

## 3. Comparator for H6a / H6b (user decision, r6_design.md Decisions D1)

- The comparator is the **stronger of AR6 and r2_ar8 on heldout_fresh3**, both decoded with `r4_constrained_ar.py --cfg copy_range` on all 300 rows.
- **Bar:** PASS iff exact(M2) ≥ 0.9 × max(exact(AR6), exact(r2_ar8)) for H6a, and the same with exact(M3) for H6b. Point estimate, as in r4/r5.
- "Stronger" = the higher fresh3 exact. On a tie it is AR6.
- The stronger AR's per-row vector is the comparator in the descriptive statistics (`r5e_primary_stats.py --ar <stronger AR json>`: paired bootstrap B = 10,000 with `default_rng(0)`, one-sided non-inferiority p on x_i = d_i − 0.9 a_i with Holm over {M2, M3}, exact McNemar). The run with the other AR is reported next to it.
- H6c, the OS arms and the secondaries keep AR6 (and AR6|OS) as their comparator, as the design states. Both ARs appear on every table.
- r6_prereg.md must repeat this section word for word.
