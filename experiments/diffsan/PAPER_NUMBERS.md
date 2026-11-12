# Numbers the term paper cites (rounds 1-5), each with its source file

All files are in `experiments/diffsan/` unless a path is given. "Exact" = `evaluate.score` exact call-set match
(strings casefolded, refusal rows exact iff `[]`). Ratios are diffusion / AR on the same rows. CIs are 95%
paired percentile bootstraps (10,000 resamples, seed 0). Speed ratios are AR time / diffusion time, so above 1
means diffusion is faster. Prefill is excluded on both sides.

## Setting
| item | value | source |
|---|---|---|
| Model | Cactus Needle 3 SAN, 8 of 20 layers (ladder 0,4,6,9,11,14,16,19), engram `zero_masked`, call-only targets | `RESULTS.md` §1 |
| AR control / comparator | `ckpt/r2_ar8.pt` (2000 steps); from round 3 on, grammar-constrained with jump-forward over forced tokens | `RESULTS.md` §8.2, `r4_constrained_ar.py` |
| Final diffusion model | `ckpt/r5_diff8_s4000.pt`: contiguous layout, from `r2_ar8` -> r3 12k diffusion steps -> r5 fine-tune | `r5_prereg.md` |
| Forced tokens | 69% of DroidCall gold call tokens fixed by JSON/schema; 71% of constrained-AR tokens forced on gold_env_suite (13.09 of 18.52/row) | `RESULTS.md` intro, §8.2 |
| Engine cost per token | 2-bit `needle3.cact` engine, 1 thread: decode 1.87-1.98 ms/token; C(18) = 20-22 ms (10-12 decode steps), C(56) = 66-71 ms (34-38 steps); cost is about linear in positions | `engine_timing.md`, `engine_timing.json` |
| MPS port (our PyTorch) | launch-bound: 1-token AR step 73.5 ms; diffusion block forward, batch 1 with 24 positions 86 ms, batch 4 92 ms | `r5e_mps_calib.json` |

## Accuracy, by round (primary rows only)
| round | set (rows) | AR | diffusion S=1 | diffusion S=2 | ratio S=1 / S=2 [95% CI] | verdict vs 0.9 bar | source |
|---|---|---|---|---|---|---|---|
| 1 | gold_env_suite (192) | 0.615 (ar8, 500 steps) | 0.000 (unconstrained; 0.000 up to S=16, 0.120 at S=32) | 0.000 | – | fail | `RESULTS.md` §2 |
| 2 | gold_env_suite (192) | 0.766 (r2_ar8; constrained AR is also 0.766) | 0.234 skeleton / 0.255 grammar | 0.255 (skeleton) | 0.33 / 0.33; best at any S: 0.427 at S=32 (0.56) | fail | `RESULTS.md` §0, §3a, §8.2; `results_r2.jsonl` |
| 3 (prereg) | heldout_clean (300) | 0.703 constrained | 0.440 [0.383, 0.497] | 0.457 [0.400, 0.513] | 0.626 [0.550, 0.705] / 0.649 [0.575, 0.726] | FAIL | `r3_primary.json`, `RESULTS_r3.md` §0 |
| 4 (prereg) | heldout_fresh (300) | 0.673 copy+range | 0.463 [0.407, 0.520] | 0.527 [0.470, 0.583] | 0.688 [0.616, 0.761] / 0.782 [0.713, 0.852] | FAIL | `r4_primary.json`, `RESULTS_r4.md` §0 |
| 5 dev (selection, optimistic) | heldout_fresh / heldout_clean | 0.673 / 0.710 | 0.410 / 0.487 | 0.507 / 0.567 (rr4) | 0.609 / 0.685 at S=1; 0.752 / 0.798 at S=2 | – | `r5e_select.md` |
| **5 (prereg, final)** | **heldout_fresh2 (300, new hand-written)** | **0.613** [0.557, 0.670] copy+range | **0.330** [0.277, 0.383] | **0.380** [0.327, 0.433] (rr4) | **0.538** [0.459, 0.619] / **0.620** [0.538, 0.702] | **FAIL at both S** | `r5_primary.json` |

Round-5 primary statistics (`r5_primary.json`):
- Paired diff: S=1 -0.283 [-0.343, -0.223] (11 rows only diffusion right / 96 only AR right); S=2 -0.233 [-0.290, -0.177] (13/83).
- Non-inferiority at 0.9, one-sided bootstrap: p = 1.000 at both S (Holm 1.000).
- McNemar, one-sided: p = 2.2e-18 (S=1) and 6.0e-14 (S=2).

## Round 5 secondaries on heldout_fresh2 (comparator AR copy_range 0.613)
Source: `r5f_tables.md` / `r5f_tables.json` (eval files named there). Groups: pre = listed in the prereg; x = added by
task F; UB = upper bound using the gold length.

| arm | exact | ratio [95% CI] | group |
|---|---|---|---|
| AR base (grammar only, no new value constraints) | 0.613 | 1.000 | pre |
| AR copy_range + value-refusal | 0.637 | 1.038 | x |
| s4000 S2, no rerank, no open | 0.337 | 0.549 [0.471, 0.630] | pre |
| s4000 S2_open (truncation fix) | 0.350 | 0.571 | pre |
| s4000 S2_open_rr4 | 0.400 | 0.652 [0.571, 0.735] | pre |
| s4000 S2_rr8 | 0.397 | 0.647 | x |
| s4000 S3 / S3_rr4 | 0.337 / 0.380 | 0.549 / 0.620 | x |
| s4000 copy+appear S2_rr4 | 0.410 | 0.668 | x |
| s4000 without copy/range, S2 | 0.313 | 0.511 | x |
| round-3 checkpoint, S2_rr4 | 0.417 | 0.679 [0.599, 0.762] | pre |
| round-4 PAD-layout model, S2 (not eligible) | **0.470** | **0.766** [0.684, 0.853] | pre |
| UB: s4000 with oracle length, S2 | 0.633 | 1.033 [0.925, 1.153] | UB |
| UB: oracle length, gold call rows only (186) | 0.409 vs AR 0.602 | 0.68 | UB |

- Ablation at S=2, paired: copy+range constraints +0.023 [0.007, 0.043]; open +0.013 [0.003, 0.027]; rerank k=4
  +0.043 [0.017, 0.073]; S=2 -> S=3 +0.000.
- Retraining hurt here: round-3 checkpoint -> s4000 is -0.037 [-0.070, -0.003] with rr4.
- Source for all ablation numbers: `r5f_tables.md`, "Ablation ladder".
- Where rows are lost, S=2 vs AR (`r5f_tables.md`, "Where the rows are lost"):
  - Tool names wrong: 34 vs 16.
  - #calls / key set wrong: 24 vs 2.
  - Structure right, value wrong: 60 vs 33.
  - Refusal-vs-call wrong: 68 vs 65.
  - Parallel rows exact: 3/18 vs 14/18.
  - Positive rows exact: 0.244 vs 0.583.
- Dev -> fresh2 drop: AR 0.673 -> 0.613; selected diffusion S=2 0.507 -> 0.380. The ratio fell from 0.752 (fresh) /
  0.798 (clean) to 0.620. Source: `r5f_tables.md`, "Dev sets vs heldout_fresh2".

## Speed (round 5, final; 64 heldout_fresh2 rows; per-row decode latency, median of 5 reps; ratio AR / diffusion [95% CI])
Source: `r5e_bench_fresh2_report.md` and `r5_bench_r5e_bench_fresh2_{mps,cpu1,cpu4}.json` (first runs). The CPU
repeats are in `r5_bench_r5e_bench_fresh2_rep_{cpu1,cpu4}.json` and `r5e_bench_fresh2_rep_report.md`. Texts match the
accuracy files on 64/64 rows for every arm and device.

| regime | S=1 | S=2 (rr4) | AR decode ms/row | diffusion ms/row S=1 / S=2 |
|---|---|---|---|---|
| **MPS (Apple M3 Max GPU), measured wall** | **4.94x** [3.90, 6.11] | **1.92x** [1.49, 2.43] | 528.7 | 107.0 / 275.7 |
| MPS, forward time only | 7.62x | 3.66x | 525.9 | 69.0 / 143.8 |
| CPU port, 1 thread, measured wall | 3.16x [2.62, 3.68] | 0.78x [0.63, 0.93] | 139.9 | 44.3 / 179.2 |
| CPU port, 4 threads, measured wall | 2.17x [1.70, 2.67] | 0.53x [0.43, 0.64] | 216.7 | 99.9 / 406.5 |
| **Engine-calibrated CPU, t1b/cpu (1 thread, on-device estimate)** | **0.67x** [0.57, 0.79] | **0.13x** [0.11, 0.16] | 19.5 | 28.9 / 144.8 |
| Engine t4native/wall (4 threads) | 0.97x [0.81, 1.13] | 0.21x [0.17, 0.24] | 37.8 | 39.1 / 182.4 |

CPU repeat on a quieter machine (prereg load rule; `r5_bench_r5e_bench_fresh2_rep_{cpu1,cpu4}.json`; start load 14.6 /
16.9). [Task G: only the CPU1 repeat started below the 16-core threshold; no CPU4 run meets the load rule.]

| run | S=1 | S=2 |
|---|---|---|
| CPU 1 thread | 3.23x [2.62, 3.85] | 0.81x [0.67, 0.95] |
| CPU 4 threads | 3.01x [2.53, 3.52] | 0.76x [0.64, 0.88] |

Cite the repeat for the CPU 4-thread number, because the first run was contended (load 39); the repeat (16.9) is
still marginally above the threshold. Prefer the CPU1 repeat for the CPU-port claim.

- On MPS the S=2 decoder spends 125.7 of its 275.7 ms per row in Python grammar/Viterbi work. That is 2.5x the
  quiet CPU1-repeat grammar time (50.3 ms) for the same host code, so it is inflated by machine load. With the quiet
  grammar time substituted, the MPS ratio would be about 6.6x [5.4, 7.9] at S=1 and 2.6x [2.2, 3.2] at S=2. This is
  an estimate (`r5g_review.json`), not a measurement.
- [Task G] **The MPS port is the slowest device for every arm.** One AR step costs 95 ms on MPS and 24 ms on CPU1.
  Same-arm time ratio, CPU1 repeat / MPS: AR 0.25x [0.22, 0.29], S1 0.39x [0.33, 0.46], S2 0.60x [0.50, 0.73]. With
  each arm on its fastest device here (CPU1), diffusion is 3.23x [2.62, 3.85] faster at S=1 and 0.81x [0.67, 0.95]
  (slower) at S=2. AR on CPU1 against diffusion on MPS: 1.25x [0.96, 1.59] at S=1 and 0.48x [0.37, 0.64] at S=2.
  Source: `r5g_review.py` / `r5g_review.json`. C1 describes a launch-bound regime (cost per forward is flat), not a
  recommendation to deploy on this GPU.
- Engine cost on all 300 rows (`r5f_tables.md`): t1b/cpu 0.70x at S=1 and 0.14x at S=2.
- The MPS forwards-equivalent model (300 rows, excludes grammar time) gives 6.46x and 3.11x. It is about 15% below
  the forward-only measurement on the 64 timed rows (7.62x / 3.66x) [task G correction: earlier text said it "agrees"].

Earlier rounds' speed numbers (all superseded by the table above):
- Round 3, `RESULTS_r3.md` §0 (`r3_timing.json`, `r3_engine_cost_primary.json`): port CPU-1 forward-only 4.25x / 2.33x;
  engine t1b/cpu 0.97x / 0.53x.
- Round 4, `RESULTS_r4.md` §0 (`r4_timing.json`), PAD layout: engine t1b/cpu 0.67x / 0.35x.
- Round 2 roofline, `RESULTS.md` §4b, 56-token block: at most 0.87x at S=1.

## Pre-registered claims, round 5 (`r5_prereg.md`)
| claim | S=1 | S=2 |
|---|---|---|
| Accuracy: diffusion >= 0.9 x AR | FAIL (0.538) | FAIL (0.620) |
| C1: MPS measured ratio CI lower bound > 1 | SUPPORTED | SUPPORTED |
| C2: CPU port 1 thread CI lower bound > 1 | SUPPORTED | NOT SUPPORTED (diffusion slower: CI upper bound 0.93) |
| C3: engine t1b/cpu ratio < 1 (registered at S=2: CI upper bound < 1) | < 1 as predicted (0.67x [0.57, 0.79]) | SUPPORTED (0.13x [0.11, 0.16]) |
| Hardware dependence: C1 and C3 both hold at S=2 | – | SUPPORTED |
