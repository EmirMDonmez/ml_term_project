# Round 7: heldout_fresh4 second annotation and freeze

Written 2026-11-26 after the blind second annotation. No model has been run on heldout_fresh4.
The two frozen files are chmod 444. This file is not chmod 444; a round-7 prereg should repeat the hashes.

## 1. Frozen test set

| File | sha256 | Mode |
|---|---|---|
| `data_dl/diffsan/heldout_fresh4.jsonl` | `08ccbd0c23bd9e3545c15389e8f77aec69db2042ad9f81c71a30c93e544da113` | 444 |
| `experiments/diffsan/heldout_fresh4_src.py` | `ee8b14fedc25a6f5a7d4fea3e5c0e918e5d4642803efe2d024594330862064ba` | 444 |
| `experiments/diffsan/build_heldout_fresh4.py` | `48f23353791ca8662603026b641881851e9f81cb1797ef8f1b6e2c71c334fa31` | 644 (builder, unchanged) |
| `experiments/diffsan/r7_fresh4_audit.json` | `33eb70b983c472a8a906d3624b00400834425660c1561b7331ba63eea313bca9` | 644 (per-row audit of the frozen rows) |
| `experiments/diffsan/common.py` | `db79c074928a4767ae6f95bf72106a32e9831e4b76f1fe5c9a91b9e4d26eb03d` | 644 (has the `heldout_fresh4` split branch) |

- The author's pre-annotation build was jsonl `32dbfff6…`, src `119e4091…`. Those hashes are superseded.
- Rebuild proof: after the chmod, `build_heldout_fresh4.py` printed `frozen jsonl reproduced byte-for-byte, nothing written`, exit 0, and the same sha256 `08ccbd0c…`.
- heldout_fresh3 was not touched: jsonl `24b2d18c…` and src `1d7a5c01…` still equal `r6_selection_rule.md`.

## 2. Blind second annotation

**Method.**
- Conventions were learned from heldout_fresh2, heldout_fresh3, gold_env_suite, the train templates, the env schemas and `data.calls_match`.
- The 300 queries were printed shuffled inside each environment, without gold, category or row id.
- I labelled all 300 from the query and the tool schemas alone, then compared by script.

**Result.**
- 300 of 300 labels equal the author's gold: same calls, same arguments, same strings including case.
- All 114 refusal rows got the same category (missing, irrelevant, negation, invalid).
- There was no disagreement to arbitrate and no gold value was wrong.
- The labels are in `/private/tmp/claude-501/r7/blind_annot.py` (sha256 `748b6f79…`) with the id map `blind_map.json`. This is a scratch path and can be cleared by a reboot.

**Rows changed: 5 of 300.** All five are query rewrites for rows where a second answer was defensible. I had marked two of them (0104, 0168) as unsure in the blind file before seeing gold.

| Row | Before | After | Gold | Why |
|---|---|---|---|---|
| 0104 | have a timer go off at 3:35pm, that's when the ferry boards | 3:35pm is when the ferry boards, so have a timer go off then | `3:35pm` (same) | leading "at" |
| 0110 | at 9:40 tonight I'd like a reminder to unplug the soldering iron | I'd like a reminder, 9:40 tonight, to unplug the soldering iron | `9:40 tonight` (same) | leading "at" |
| 0112 | Fencing lesson is on Monday at 6:15pm, please calendar that | Fencing lesson is Monday at 6:15pm, please calendar that | `Monday at 6:15pm` (same) | leading "on" |
| 0129 | remind me at 7:05am to milk the goats, and note that the gate latch sticks | remind me tomorrow at 7:05am to milk the goats, plus a note that the gate latch sticks | `7:05am` -> `tomorrow at 7:05am` | leading "at" |
| 0168 | plantains get 11 minutes per side, label the timer plantains | plantains get 11 minutes in the hot oil, label the timer plantains | 11 (same) | "per side" allowed 22 |

**Why the at/on rows were ambiguous.**
- Gold in gold_env_suite and every held-out set drops a leading "at" or "on" from a time phrase.
- The training templates keep it: 174 "at …" and 132 "on …" time values in `synth_env_prompts.jsonl`, 0 dropped. The `set_timer` schema example is itself `'at 13:30'`, and the system prompt says to copy time phrases verbatim.
- So both forms were defensible, and the trained models produce the kept form. On fresh3 this cost rows that were otherwise correct:
  - 0107 ("a reminder on the 3rd of August"): AR6 and M3 both output `on the 3rd of August`.
  - 0113 ("Jury duty on November 18th at 8am"): AR6, r2_ar8 and M3 all output `on November 18th at 8am`.
- After the rewrite no fresh4 gold time phrase directly follows "at" or "on". The src docstring says so.
- Not changed: a leading "for" ("a reminder for June 12th at 10am", "on the calendar for Sunday at 6am") is dropped by train and gold alike, and "in ninety minutes" is kept by both. Timer labels are all named explicitly ("timer called X").

**Consequence for comparability.** fresh2 and fresh3 each had 4 such at/on rows (fresh3: 0107, 0108, 0113, 0130). fresh4 had 4 and now has 0, so it is up to about 1.3 points easier than a fresh3-style set for every arm. The effect is the same for AR and diffusion arms.

**Convention rows kept as written** (one answer under the set's conventions, agreed blind):
- 0004: "bring the bedroom lights down to 8 percent" is dim 8.
- 0173: "three hours" is 180 minutes. 0275: "a quarter liter" is 250 ml.
- The vague music requests ("play the tune from that toothpaste advert", "whatever the barista was playing") are missing rows, as in gold_env_suite ("play whatever you think I'd like").
- "remind me to rotate the mattress" is a missing row, as in gold_env_suite ("remind me to take out the recycling").
- "emergency priority", "the 32nd of May" and "26 o'clock" are invalid rows, as fresh3's "urgent priority" and "February 30th".

## 3. Composition (asserted by the builder)

- 300 rows, 6 envs x 50: positive 28, parallel 3, missing 6, irrelevant 5, negation 5, invalid 3 per env.
- 186 call rows (204 calls), 114 refusal rows.
- Two-call rows: 3 per env.
- number_not_in_query rows: smart_home 2, media_player 1, kitchen_appliance 2, data_capture 2, productivity 0, wearable 0.
- String value_not_in_query rows only in data_capture: 11 normalized, 2 case-only. E-mail rows only in data_capture: 6.
- Invalid rows: 8 enum, 8 numeric range, 2 semantic. 123 free-string gold values.
- Positive tool mix per env is unchanged by the edits.

## 4. Audits on the frozen rows (0 errors)

- Builder steps 1-11: schemas equal `needle.environments`, jsonschema and the env function accept every gold call, grounding notes, would-be calls, exact mix, quotas, no duplicate query.
- Value novelty: 0 free-string gold values equal a value of, or occur inside a query of, train, r5_aug, teacher_synth_env, gold_env_suite, heldout_clean, heldout_fresh, heldout_fresh2 or heldout_fresh3.
- Phrasing: 0 exact queries, 0 masked-template matches, every nearest difflib ratio below 0.8.

| Reference | Max ratio |
|---|---|
| train | 0.762 |
| teacher_synth_env | 0.649 |
| gold_env_suite | 0.762 |
| heldout_clean | 0.735 |
| heldout_fresh | 0.714 |
| heldout_fresh2 | 0.712 |
| heldout_fresh3 | 0.686 |

- Median ratio vs train 0.5385.
- Share of n-grams seen in same-env train: 2-gram 0.2072, 3-gram 0.0805 (bar 0.11; fresh2 0.109, fresh3 0.053), 4-gram 0.0274.
- 10.78 words per query (fresh3 10.44).
- Max target 53 tokens (cap 54).
- Re-run on the frozen file and in agreement: `r3a_overlap.py` (0 rows at ratio 0.8 or above, 0 masked templates), `r4c_overlap.py` against 6 references (0 exact, 0 masked, max ratios as above), `r2e_decisions.py` (300/300 in grammar), `r3a_check_fit.py` (max target 53, 0 rows over 55, longest string value 14 tokens).
- These runs overwrote the author's `*_heldout_fresh4*` audit files, which described the superseded build. Copies of the old files are in `/private/tmp/claude-501/r7/pre_annot/`.

## 5. No-model ceilings on the frozen file

| Language | Call rows | Ceiling (300 rows) |
|---|---|---|
| AR copy+range, `r4_constrained_ar.py --check-gold --cfg copy_range` | 178/186 | 292/300 = 0.9733 |
| M3 reach, words=True, `build_heldout_fresh4.py --reach` | 172/186 | 0.9533 |
| M3 reach, words=False | 168/186 | 0.9400 |

- All three equal the pre-annotation build and equal fresh3.
- The 8 AR rejects are rows 0254-0261: 3 names given in parts, 2 spoken-plus phones, 1 parenthesised phone, 2 lower-case names.
- The 14 M3 misses are those minus the 2 lower-case names, plus 5 spoken e-mails (0250-0253, 0278) and 3 number or unit rows (0155: 120, 0173: 180 min, 0275: 250 ml).
- Outputs: `r7c_checkgold_heldout_fresh4.out`, `r7c_reach_heldout_fresh4.out`. The check-gold run appended one `[r7:C]` line to `progress.log`.

## 6. Note on round 6 (fresh3), found while checking the at/on convention

- Counting an output as correct when it differs from gold only by a leading "at" or "on" on a time phrase adds 2 rows to AR6 (155 -> 157), 1 to r2_ar8 (160 -> 161), 2 to M3 (146 -> 148) and 0 to M2 and M1-S2.
- The H6b bar would be 0.9 x 161 = 144.9 rows, and M3 would have 148. M2 stays at 106. Both round-6 verdicts are unchanged.
- This is read from the existing `eval_r6_r6p_*.json` files. No model was run and no round-6 file was modified.
