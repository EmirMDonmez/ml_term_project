# Round 5 pre-registration (task E): final diffusion SAN vs equally-constrained AR on heldout_fresh2

Written 2026-10-17 ~18:20. No model had been run on `data_dl/diffsan/heldout_fresh2.jsonl` at that time:
progress.log has only task C's `[r5:C]` build and grammar-check lines for it, and results.jsonl has 0
heldout_fresh2 records. This file is not edited after it is written. Any deviation from it is reported as a
deviation in `RESULTS_r5.md`.

## What was seen before writing this
- Task A–D build reports, all on the dev sets (heldout_clean, heldout_fresh) and the training distribution.
- Task E selection (`r5e_selection_rule.md`, written and set read-only before the selection runs; sha256
  24f533e2...): 5 contiguous checkpoints x 6 S=2 decoders, plus S1, on both dev sets
  (`r5e_select.md` / `r5e_select.json`). The constrained-AR comparator was re-run on both dev sets and matches
  the round-4 files 300/300 in texts and chunks (heldout_fresh 0.673, heldout_clean 0.710).
- Equivalence checks, all on dev data:
  - `r5e_primary.py` reproduces `r5_dev.py` on heldout_fresh 300/300 in text, exact, rounds, batch rows,
    positions and L_b, for both arms (`r5e_verify.out`).
  - The `r5e_plugin` bench path reproduces the eval texts and forward counts on 16 heldout_fresh rows (CPU,
    round-3 checkpoint, open+rr4 config) and on 64 heldout_fresh rows (MPS, selected config, both arms plus AR
    with chunks): 64/64 (`r5e_mps_smoke_dev.out`).
- Indicative MPS smoke on those 64 dev rows, 1 rep, machine loaded (load average 12–26):
  - S=1: 5.27x [4.29, 6.38] measured decode.
  - S=2: 2.10x [1.81, 2.48] measured decode.
  - Engine t1b/cpu: 0.79x at S=1, 0.16x at S=2.
  - For S=2 the grammar/Viterbi Python share is large: 134 ms/row of 275 ms/row.

File hashes (sha256) at registration:
- `data_dl/diffsan/heldout_fresh2.jsonl` 332941df81375cb0d2ef3d132879d535451462b97569617dbec8f76fc228ff27 (300 rows)
- `ckpt/r5_diff8_s4000.pt` c6d4441e129b99be046afafbad97fcc77752dd7819b59d6dbe25f46a769d90c1 (Task A phase 3, branched from s2000, no value substitution, lr 5e-5, saved 17:23)
- `ckpt/r2_ar8.pt` 6aa660d0d5834f7bf39e9f176fe67a839ddd2f0fa8b6c55c7d00c9abfc518264
- Code:

  | file | sha256 |
  |---|---|
  | `r5_decode.py` | a274aa1b4b29ad084e6ee1e051c4239e14f7b85c6efb1b4f33df262695f309b9 |
  | `r4_decode.py` | eeda746b8c52b786f23fdb7b755725722a6223f80c92981f744bcb48e5911418 |
  | `r4_constraints.py` | d2725269471d65a40cf84dc2ade50aeac492075f10b774adda301ff8dfc22781 |
  | `r4_constrained_ar.py` | 8a5fac6092cbd43f5424b0b4ccd6bbd823ffcaec54752e2237cb86907b170eef |
  | `r5e_primary.py` | 4039df0195d2e68655e01740ac7829110ed59985dfccc3e6e03ee1ffc508085e |
  | `r5e_primary_stats.py` | d4cf8197c79dc7130af9d692f927735f6c456f5433e8c28b043e83ce84940c07 |
  | `r4e_stats.py` | f14b87346f5c932b35aaa73117b3cebf2a107e9ebb7dae473c8a6536199237db |
  | `r5e_plugin.py` | 188b8bfc5aec6170ecb4983d11004395a33be4e458301e5ebbfc358707487b6a |
  | `r5_bench.py` | 97350f1bf6e00999a1308ae89a9ceb01d20a005f9c176ad67769f1b5b8831ca9 |
  | `r5_bench_eval.sh` | 10fa7574dc777c8c45d9f31d83ba578dede6359fd1c2585c50e36f8e507967b2 |
  | `kvcache.py` | afb077dcaf75a8fce663e3e60559233693c6a06c3998b66985ffec447e4ecbbb |
  | `evaluate.py` | 7e84415650371ecfb20f1696df023e262b90bf05ad18555d3e2b365196bcfe8a |
  | `engine_timing.json` | 09c12cb173ef1dea3b63a6849c542ca56cd8ab86b33695f75b1d5f3b53b3f433 |

## Selected configuration (by the pre-stated rule; dev numbers, optimistic because of the selection)
- **Checkpoint:** `ckpt/r5_diff8_s4000.pt`, contiguous layout, 8 layers.
- **Decoder at S=2:** `r5_decode.Dec5(S=2, rerank=4, rr_sig="align", rr_score="mix", rr_lam=2.0,
  rr_fwd_all=True)`. Truncation fix off (`open="none"`). Name `S2_rr4-align-l2-smix-fa`.
- **Options:** `r4_decode.Opts(layout="contig", copy=True, trim_punct=True, copy_formats=False,
  num_mode="range")`, i.e. the Opts defaults with layout contig. Length head q=0.9, max_calls 2.
- **S=1 arm:** same checkpoint and options, `Dec5(S=1)` (`S1`). Reranking needs S>=2, so at S=1 the rule's
  config reduces to `S1`.
- **Constraints:** come only from the prompt (copy-from-query spans plus schema numeric range). Gold is read
  only by the scorer.
- **Dev results** (ratio vs constrained AR copy_range):

  | | heldout_fresh | heldout_clean | mean |
  |---|---|---|---|
  | S=2 | 0.507 (ratio 0.752 [0.677, 0.828]) | 0.567 (ratio 0.798 [0.724, 0.875]) | 0.537 (322/600) |
  | S=1 | 0.410 (ratio 0.609) | 0.487 (ratio 0.685) | 0.448 |

  The runner-up configurations scored 320/600. The PAD-layout round-4 reference (not eligible) scored 327/600.
- **Expected outcome:** the dev point ratios are 0.75–0.80, so a PASS at 0.9 is **not expected**. The test is
  run as registered.

## Primary (accuracy)
Run in this order, CPU, after this file is read-only. Commands run from `experiments/diffsan`.

1. Comparator: constrained AR r2_ar8 with the SAME copy + range constraints (cfg `copy_range`, no `+vr`),
   1 thread.
   ```
   ../../.venv-torch/bin/python r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_fresh2 --cfg copy_range \
       --threads 1 --tag r5p_car_fresh2 --log-tag r5:E-primary
   ```
   Output: `eval_r5p_car_fresh2_copy_range_SNone.json`.
2. Diffusion, S=1 and S=2 in one process:
   ```
   ../../.venv-torch/bin/python r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh2 \
       --configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r5p_primary_fresh2 \
       --ar-ref eval_r5p_car_fresh2_copy_range_SNone.json --log-tag E-primary
   ```
   Outputs: `eval_r5_r5p_primary_fresh2_S1.json` and `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json`.
3. Statistics:
   ```
   ../../.venv-torch/bin/python r5e_primary_stats.py --ar eval_r5p_car_fresh2_copy_range_SNone.json \
       --diff S1=eval_r5_r5p_primary_fresh2_S1.json --diff S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json \
       --out r5_primary.json
   ```
   `r5_primary.json` is written before any secondary or speed run on heldout_fresh2.

**Set and scorer.** All 300 rows; unchanged `evaluate.score` (exact = same call set as gold, strings casefolded,
refusal rows exact iff `[]`). The 20 `value_not_in_query` rows are INCLUDED, including the 8 whose gold lies
outside the copy+range language for both arms. They are also reported separately.

**Bar (pass rule).** At each S separately: PASS iff diffusion exact >= 0.9 x comparator exact, on point
estimates over the 300 rows. The verdict is stated per S.

**Statistics (as round 4, reported per S, not part of the pass rule).** Paired over the same 300 rows,
10,000 bootstrap resamples of row indices, numpy `default_rng(0)` (`r4e_stats.compare`):
- 95% percentile CIs of diffusion exact, comparator exact, the ratio of means and the paired difference, with
  discordant counts.
- One-sided non-inferiority bootstrap test at 0.9: x_i = d_i − 0.9 a_i, H0: E[x] <= 0, p = P*(mean x* <= 0).
  Holm correction over S in {1, 2}.
- One-sided exact McNemar, H1: AR better.

## Speed claims to be tested (hardware-dependent; per-row DECODE latency, prefill excluded on both sides)
Harness `r5_bench.py` (task D):
- the 64 heldout_fresh2 rows evenly spaced by id (`idx = i*300//64`);
- fp32, 8 layers for both arms, batch 1 per row (the rerank round is one batched forward of its candidates);
- one untimed warm-up pass over all rows and arms plus 2 rows;
- 5 reps per row with arm order rotated; per-row latency = median over reps; summary = mean over rows;
- ratio = AR / diffusion, with a paired bootstrap 95% CI over rows (seed 0, B=10,000).

The headline number is the measured wall decode time, which includes the Python grammar/Viterbi work of both
arms. Forward-only and build-inclusive variants are also reported.

Run after the primary (and after the accuracy secondaries), strictly one job at a time with nothing else of ours
running, MPS first:
```
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan"
R5_CKPT=ckpt/r5_diff8_s4000.pt R5_DECODER=r5e_plugin:make_bench_decoder \
R5_CFG='{"rerank":4,"rr_sig":"align","rr_score":"mix","rr_lam":2.0,"rr_fwd_all":true}' R5_STEPS=1,2 \
AR_REF=eval_r5p_car_fresh2_copy_range_SNone.json DIFF_REF_S1=eval_r5_r5p_primary_fresh2_S1.json \
DIFF_REF_S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json ./r5_bench_eval.sh
```
This runs MPS, then CPU 1 thread, then CPU 4 threads, and writes `r5_bench_r5e_bench_fresh2_{mps,cpu1,cpu4}.json`
and `r5e_bench_fresh2_report.md`. The texts must match the accuracy files: any mismatch is reported, and on MPS
it is reported per row.

Claims, each stated at S=1 and S=2:
- **C1 (GPU, forward-dominated regime).** On MPS, the measured decode latency ratio AR/diffusion is > 1.
  - Supported iff the 95% CI lower bound is > 1.
  - Prediction from the dev calibration (`r5e_mps_calib.json`, forwards-equivalent): about 3.3x at S=2 and
    about 6.9x at S=1, before Python grammar time.
- **C2 (CPU port, 1 thread).** The measured decode latency ratio AR/diffusion on CPU, 1 thread.
  - Supported iff the CI lower bound is > 1.
  - This is our PyTorch port, which has a large fixed per-call overhead. It is not an on-device estimate.
- **C3 (CPU engine-calibrated, position-dominated regime).** The engine-calibrated ratio on the same 64 rows
  and decode traces: t1b/cpu primary, t2/wall_p10 and t4native/wall secondary, with the full-logits variants.
  - Diffusion cost = Σ C(batch × L).
  - AR cost = Σ C(chunk).
  - Prediction: < 1 at S=2 (dev about 0.17x) and < 1 at S=1 on t1b/cpu (dev about 0.8x). The registered claim
    is that on the position-dominated CPU engine the selected diffusion decoder is SLOWER than constrained AR
    at S=2, i.e. the t1b/cpu ratio CI upper bound is < 1.
- **Overall hardware-dependence claim:** C1 holds and C3 holds at S=2. That is, the speed advantage of diffusion
  depends on the hardware regime.
- **Load:** the load average at the start and end of each run is logged. If a CPU run starts with a 1-minute
  load average > 16 (the core count), it is repeated once on a quieter machine and both runs are reported.
  The MPS run is primary for C1 regardless.

## Secondary (pre-listed; none can change the primary verdict)
On heldout_fresh2, after `r5_primary.json`:
1. Diffusion on the same checkpoint with `S2`, `S2_open-copy-mmt` and `S2_open-copy-mmt_rr4-align-l2-smix-fa`
   (one `r5e_primary.py` process; S1 is re-decoded there as a determinism check). The round-3 checkpoint
   `ckpt/r3_diff8_s12000.pt` with `S1` and `S2_rr4-align-l2-smix-fa`.
2. The round-4 PAD-layout reference: `r4_eval.py --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file
   ../../data_dl/diffsan/heldout_fresh2.jsonl --split heldout_fresh2 --steps 1,2` (round-4 primary flags).
   Constrained AR cfg `base`.
3. Error stages (refusal-vs-call, tool names, #calls/keys, value), string anatomy (truncated / longer / other),
   per-category and per-environment tables, and the 20 `value_not_in_query` rows vs the other 280. Same rule for
   both arms.
4. Engine-calibrated cost on all 300 rows (`r5e_select.py` conventions) and the MPS forwards-equivalent model,
   for every secondary arm.

Outputs: `r5_primary.json`, `RESULTS_r5.md`, results.jsonl (kinds `r5_eval`, `r5_bench`), and progress.log
lines tagged `[r5:E-primary]` and `[r5:E-bench]`.
