# Round 4 pre-registration (task E): value-constrained diffusion SAN vs equally-constrained AR on heldout_fresh

Written 2026-10-17 ~12:40, BEFORE any model has been run on `data_dl/diffsan/heldout_fresh.jsonl`
(progress.log has only task C's `[r4:C]` build line for heldout_fresh; results.jsonl has 0 heldout_fresh records).
This file is not edited after it is written. Anything that deviates from it is reported as a deviation in
`RESULTS_r4.md`.

## What was seen before writing this

- Task A-D build reports (heldout_clean / dev / 64-row sanity numbers; nothing on heldout_fresh).
- Two task E smoke runs on 48 **dev** rows (train distribution) with the final checkpoint, CPU and MPS (identical
  texts 48/48): default decoder S=1 0.396 / S=2 0.646; exact-length variant (below) S=1 0.625 / S=2 0.792.
- Code change made by task E before this file (no effect on defaults): `r4_decode.py` / `r4_eval.py` gain
  `--len-mode exact` (task D's exact-length plan on top of task A's decoder: plan canvas = length-head argmax,
  EOS forced at the last position, fall back to the q=0.9 length if no structure has that length). With the
  default `--len-mode head` the decoder is byte-for-byte the same logic; checked: 48/48 identical dev texts and
  forward counts before/after the edit.

File hashes (sha256) at registration:
- `data_dl/diffsan/heldout_fresh.jsonl` b4aef70bcf25082bc4352045f51907356ebbb887d08cfbe9cec99db681ad8d7d (300 rows)
- `ckpt/r4_diff8_pad_s2739.pt` 02d9b614b02a99243a7e4c3c6fe30f230675048f5be74c6854c1744211b89ae3 (task D final, `ckpt/r4_train.DONE` status ok, step 2739)
- `ckpt/r2_ar8.pt` 6aa660d0d5834f7bf39e9f176fe67a839ddd2f0fa8b6c55c7d00c9abfc518264
- `r4_decode.py` eeda746b..., `r4_eval.py` 6554e877..., `r4_constrained_ar.py` 8a5fac60..., `r4_constraints.py` d2725269...

## Primary

**Diffusion arm.** Task D's final checkpoint `ckpt/r4_diff8_pad_s2739.pt`, task A's decoder with its DEFAULT flags:
layout `pad` (exact-width PAD-filled slots; str_cap auto -> 16), COPY-from-query for free strings on
(trim_punct on, copy_formats off), numbers `range` (schema min/max), num_words off, fill `slot`, score `sum`,
length head q=0.9 (`--len-mode head`), max_calls 2, batch 16, CPU 4 threads (r4_eval default device). S = 1 and S = 2.

```
../../.venv-torch/bin/python r4_eval.py --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file ../../data_dl/diffsan/heldout_fresh.jsonl \
    --split heldout_fresh --steps 1,2 --tag r4e_primary_fresh --log-tag E-primary
```

**Comparator.** Constrained AR `ckpt/r2_ar8.pt` with the SAME copy + range constraints (task B cfg `copy_range`
= task A's default Opts; no `+vr` refusal rule, because the diffusion decoder has no such rule), CPU 1 thread:

```
python3 r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --rows-file ../../data_dl/diffsan/heldout_fresh.jsonl \
    --cfg copy_range --threads 1 --tag r4e_car_fresh --log-tag r4:E-primary
```

**Set and scorer.** All 300 rows of heldout_fresh; the unchanged scorer `evaluate.score` (exact = same call set
as gold, strings compared casefolded, refusal rows exact iff `[]`). Rows flagged `value_not_in_query` (20 rows:
gold value not a verbatim query span / number not written in digits) are INCLUDED in the primary: they are the
realistic cost of the constraints and hit both arms alike. They are also reported separately (secondary).

**Bar.** At each S separately: PASS iff diffusion exact >= 0.9 x comparator exact (point estimates, 300 rows).
The verdict is stated per S ("passes at S=1", "passes at S=2", or "fails at both").

**Statistics (reported for each S, not part of the pass rule).** Paired over the same 300 rows, 10,000 bootstrap
resamples of row indices, numpy seed 0:
- 95% percentile CIs for diffusion exact, comparator exact, the ratio of means, and the paired difference
  (diffusion - AR), with discordant counts (rows only diffusion right / only AR right).
- One-sided non-inferiority test at the bar: per-row x_i = d_i - 0.9 a_i, H0: E[x] <= 0 vs H1: E[x] > 0;
  bootstrap p = share of resamples with mean(x*) <= 0. Holm correction over the two S values.
- One-sided exact McNemar (binomial on discordant pairs), H1: AR better than diffusion.

The primary result is written to `r4_primary.json` before any secondary run on heldout_fresh.

## Secondary (pre-listed; none can change the primary verdict)

On heldout_fresh unless noted; diffusion runs may use MPS (batched) after the primary; MPS == CPU texts is checked
on the primary config.
1. **Exact-length variant** (task D's recommendation): primary flags + `--len-mode exact`, S=1,2 (and S=4). Same
   bar and statistics reported, labelled secondary.
2. Diffusion S=4 with the primary flags; diffusion `--num-mode appear` (copy + appear), head and exact length.
3. Constrained AR cfgs `base` (no new constraints, = rounds 2-3), `copy_appear`, `copy_range+vr`, `copy_appear+vr`.
4. Diffusion without copy/range: (a) the round-3 decoder (`--r3`) on the new checkpoint; (b) task A's pad decoder
   with `--no-copy --num-mode free` on the new checkpoint (layout change only); (c) the round-3 decoder on
   `ckpt/r3_diff8_s12000.pt` (round-3 primary config); (d) task A's contig decoder with copy + range on
   `ckpt/r3_diff8_s12000.pt`.
5. Per-category and per-environment tables; value-error anatomy (wrong values, repetition); the 20
   `value_not_in_query` rows vs the other 280 (copy ceiling: share of rows whose gold is in the constrained language).
6. Same primary-config diffusion and AR `copy_range` / `base` on heldout_clean (300), gold_env_suite (192, shares
   templates with train) and gold_droidcall (200, out of distribution, max_calls 4).
7. Speed: (a) engine-calibrated cost per row (`engine_timing.json`, `r3_cost.c_of`, runs t1b/cpu primary,
   t2/wall_p10, t4native/wall; prefill excluded on both sides, grammar assumed native): diffusion =
   C(L_b) for the plan forward + (forwards-1) x C(L_fill); constrained AR = C(forced leading tokens) + sum C(chunk)
   after the prefill; plus the full-logits correction of round 3. Against constrained AR `copy_range` on the
   same rows. (b) Port: CPU, 1 thread, process time, batch 1, prompt KV cache, 64 heldout_fresh rows evenly spaced
   by id, one process with both models, arms interleaved per row (diffusion S=1, S=2 primary config; constrained
   AR copy_range), 2 warm-up rows; prefill excluded (AR: minus a separately timed prompt prefill, median of 3, and
   alternatively minus the first chunk); reported forward-only and including Python grammar (+ automaton build).

Outputs: `r4_primary.json`, `RESULTS_r4.md`, results.jsonl (kinds `r4_eval`, `eval` round r4, `r4_primary`,
`r4_timing`, `r4_engine_cost`), progress.log lines tagged `[r4:E-...]`.
