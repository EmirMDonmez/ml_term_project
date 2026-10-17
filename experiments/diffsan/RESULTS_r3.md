# Round 3 results: length-matched skeleton diffusion SAN (task C), evaluated per `r3_eval_plan.md`

Written 2026-10-17 after the run. Checkpoint `ckpt/r3_diff8_s12000.pt`: 8 layers, initialised from `ckpt/r2_ar8.pt`,
then 12,000 diffusion steps. `ckpt/r3_train.DONE` reports `status ok`. Everything below was run in this order:
1. the primary, recorded first in `r3_primary.json` (progress.log `[r3:primary]` 04:52);
2. the secondary grid (`r3_secondary.sh`, 55 commands, 0 failed, MPS, strictly sequential, 04:54-05:28);
3. constrained AR on `r2_ar8_s1000` (CPU, 1 thread);
4. the same-process CPU timing (`r3_timing.py`, 05:28-05:31);
5. the engine cost (`r3_eval_all.sh STAGE=cost` -> `r3_cost_s12000.md`, plus `r3_engine_cost_primary.json`).

Tables come from `r3_report.py` -> `r3_tables.md`, `r3_errors.py`, `r3_stats.py`, `r3_timing.json`.

## 0. Answer

**The pre-registered primary FAILS the 0.633 bar at S=1 and at S=2.**

| primary (s12000, skel, head q=0.9, heldout_clean, 300 rows) | exact [95% CI] | fwd/row | ratio vs constrained AR 0.703 [95% CI] | paired diff vs constrained AR [95% CI] | bar 0.633 |
|---|---|---|---|---|---|
| S=1 | **0.440** [0.383, 0.497] | 0.73 | 0.626 [0.550, 0.705] | −0.263 [−0.323, −0.203] (14 rows only diffusion right / 93 only AR right) | **fail** |
| S=2 | **0.457** [0.400, 0.513] | 1.29 | 0.649 [0.575, 0.726] | −0.247 [−0.307, −0.187] (13 / 87) | **fail** |

- The 90% bar would require a ratio of 0.900. Both upper CI bounds (0.70 and 0.73) are far below it.
- The CIs are from `r3_primary.json`: pure-Python bootstrap, 10,000 resamples, seed 0. The tables in section 2 use
  a numpy bootstrap, so they can differ in the third decimal.
- parse_fail is 0.000.
- **No secondary setting passes either.** The best eligible point on heldout_clean is 0.470 (skel S=4).
  - Oracle length reaches 0.633 at S=1 and 0.667 at S=2. It is not eligible: it leaks the refusal decision and the
    call length.
  - Those oracle numbers come almost entirely from refusals. With the oracle, all 114 refusal rows are exact by
    construction.

**Speed at the primary setting.** Prefill is excluded on both sides.

| | S=1 | S=2 |
|---|---|---|
| Port, measured: CPU, 1 thread, process time, 64 heldout rows, same process, forward time only | **4.25x** vs constrained AR, 10.6x vs free AR | **2.33x** vs constrained AR, 5.8x vs free AR |
| Port, including Python grammar time on both sides | 3.75x vs constrained AR | 2.06x vs constrained AR |
| Engine-calibrated, t1b/cpu (1 thread), 300 rows, per-row L_b | **0.97x** vs constrained AR, 1.56x vs free AR | **0.53x** vs constrained AR, 0.86x vs free AR |
| Engine-calibrated, with the full-logits correction | 0.91x (20L head share) / 0.83x (8L share) | 0.50x / 0.45x |
| Engine-calibrated, t4native/wall (the engine's default 4 threads) | 1.41x vs constrained AR | 0.77x |
| Engine-calibrated, t2/wall_p10 | 1.05x | 0.57x |

- The port numbers overstate the advantage. In our PyTorch port a ~27-token block forward costs 27 ms, against 15 ms
  for a constrained-AR chunk and 12 ms for a 1-token AR step: fixed per-call overhead dominates.
- On the real engine C(27) is about 14 decode steps.
- The engine-calibrated numbers are therefore the relevant on-device estimate. At S=1 diffusion is break-even at
  1 thread and 1.4x at 4 threads, at 63% of AR's accuracy. At S=2 it is slower than constrained AR on every engine
  configuration.

## 1. What was run (exact)

**Primary.** Unchanged from the plan, with only a distinct tag:

```
../../.venv-torch/bin/python r3_eval.py --ckpt ckpt/r3_diff8_s12000.pt --log-tag eval --split heldout_clean --decoder skel --steps 1,2 --len-mode head --len-q 0.9 --tag primary_s12000_heldout_clean_skel_head90
```

- Settings: MPS, batch 16, max_calls 2, grammar m_str 16 / m_num 6, merges=False.
- Output files: `eval_r3_primary_s12000_heldout_clean_skel_head90_S{1,2}.json`.
- The secondary grid re-ran the same configuration under tags `s12000_heldout_clean_skel_head90` and
  `curve_s12000_heldout_clean`. Both reproduced 0.440 / 0.457 exactly.
- The decode on CPU (cached, batch 1, `r3_timing.py`) gave **identical texts and L_b on 64/64 rows** to the MPS
  batched decode, at S=1 and at S=2.

**Secondary** (`r3_secondary.sh`). All runs use the final checkpoint unless noted.

| group | settings | splits |
|---|---|---|
| main grid | skel and gram, head q=0.9, S=1..4 | heldout_clean, gold, gold_droidcall |
| oracle length (upper bound) | skel, S=1,2,4 | heldout_clean, gold, gold_droidcall |
| fixed 56 block | skel, S=1,2,4 | heldout_clean, gold, gold_droidcall |
| length quantiles | skel, q in {0.5, 0.7, 0.8, 0.95, 0.99}, S=1,2 (q=0.9 is in the main grid) | heldout_clean, gold, gold_droidcall |
| learning curve | s2000..s12000, skel, head q=0.9, S=1,2 | heldout_clean, gold |
| r2_diff8 ablation | `ckpt/r2_diff8.pt` with the r3 decoder, oracle and fixed 56, S=1,2,4 | heldout_clean, gold |

- The task asked for quantiles {0.5, 0.7, 0.9, 0.95}; the plan listed {0.5, 0.8, 0.95, 0.99}. All six values were run.

**Baselines.**
- **Constrained AR**, r2_ar8: heldout `eval_r3a_car_r2_ar8_heldout_SNone.json` (task A), gold
  `eval_r2e_car_r2_ar8_gold_SNone.json`, droidcall `eval_r2e_car_r2_ar8_dc_SNone.json`.
- **Free AR**: `eval_r3a_far_r2_ar8_heldout_SNone.json`, `eval_r2e_far_r2_ar8_gold_SNone.json`,
  `eval_r2d_r2_ar8_dc_SNone.json`.
- **New run:** constrained AR with `ckpt/r2_ar8_s1000.pt` on heldout_clean (tag `r3e_car_r2_ar8s1000_heldout`):
  **0.693** at 7.06 fwd/row.

**Matched-steps AR control: none exists, and none was trained.**
- Training budgets:
  - r3 diffusion inherits r2_ar8's 2,000 AR fine-tune steps and adds 12,000 diffusion steps.
  - The AR baseline has 2,000 steps.
  - (r2_diff8, 2,000 diffusion steps, is a separate round-2 run and not the r3 init.)
- A matched extra 12,000 AR steps would take about 4.0 h at the logged 1.21 s/step (`r2_train_ar8.log`), well over
  the 45 min limit. So it was not run, and **the asymmetry stands: diffusion got 7x the optimizer steps of the AR
  baseline.**
- The asymmetry favours diffusion, so it cannot explain the failure. AR is also saturated:
  - teacher-forced train accuracy is 1.000 and loss 0.0021 at step 2000;
  - constrained AR on heldout moves only 0.693 -> 0.703 from s1000 to s2000.

**Timing** (`r3_timing.py`, new).
- One process holds both models. CPU, `torch.set_num_threads(1)`, batch 1, prompt-prefix KV cache, process CPU time.
- Rows: 64 heldout_clean rows, evenly spaced by id. Per row all 4 arms run back to back (diffusion S=1, diffusion
  S=2, constrained AR, free AR), after 2 untimed warm-up rows per arm.
- AR prefill is removed in two ways: (a) subtract a separately timed prompt-only prefill (median of 3); (b) drop the
  first chunk. They agree within 5%.
- Load average was 7.4 -> 6.9 (16 cores); another user's jobs were running earlier.

**Engine cost.**
- `r3_cost.py` uses task B's C(k) from `engine_timing.json`, for runs t1b/cpu (primary), t2/wall_p10 and
  t4native/wall. Formulas:
  - diffusion = Σ_forwards C(L_b) with each row's own L_b;
  - constrained AR = C(leading forced) + Σ C(chunk) after the prefill;
  - free AR = (forwards − 1) × C(1).
- Grammar is assumed native and prefill is excluded on both sides.
- Full-logits caveat: the engine's C(k) is a suffix prefill with logits at the last position only, but a diffusion
  forward needs logits at every block position. Corrected cost: C'(L) = C(L) + (L−1)·h·p, where p = (C(56)−C(18))/38
  ms/token, and the head share h is 0.069 (20L engine) or about 0.17 (8L student, head ≈ 2.5x larger relative to the
  body).

## 2. Accuracy tables

### 2.1 heldout_clean (300 rows, no template overlap with train)

Columns:
- **pos/row**: positions per row, the sum of L_b over forwards.
- **0-fwd**: rows where the length head chose L_b=5, which only fits `[]`, so the refusal was decided by the length
  head with no forward.
- **len cov**: share of rows with L_b ≥ true length.
- **plan refusal / names / struct**: plan-decision accuracy of the first forward.
- **paired diff**: diffusion − constrained AR [95% CI]; in parentheses, rows only diffusion got right / rows only AR
  got right.

| arm | exact [95% CI] | names | fwd/row | pos/row | 0-fwd | L_b / true | len cov | plan refusal / names / struct | grammar ms/row | paired diff vs constrained AR [95% CI] | ratio vs constrained AR |
|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR r2_ar8 (baseline) | 0.703 [0.650, 0.753] | 0.773 | 6.72 (incl. prefill) | – | – | – | – | – | 2.0 | – | 1 |
| constrained AR r2_ar8_s1000 | 0.693 | 0.757 | 7.06 | – | – | – | – | – | 3 | – | 0.986 |
| free AR r2_ar8 | 0.697 [0.643, 0.747] | 0.763 | 18.91 | – | – | – | – | – | 0.4 | −0.007 [−0.017, +0.000] | 0.991 |
| **skel head .9 S=1 (PRIMARY)** | **0.440** [0.383, 0.497] | 0.760 | 0.73 | 19.6 | 82 | 20.9 / 17.6 | 0.887 | 0.827 / 0.760 / 0.707 | 7.3 | −0.263 [−0.323, −0.203] (14/93) | 0.626 [0.551, 0.703] |
| **skel head .9 S=2 (PRIMARY)** | **0.457** [0.400, 0.513] | 0.760 | 1.29 | 35.6 | 82 | 20.9 / 17.6 | 0.887 | same | 12.8 | −0.247 [−0.307, −0.187] (13/87) | 0.649 [0.577, 0.725] |
| skel head .9 S=3 | 0.463 [0.407, 0.520] | 0.760 | 1.75 | 49.1 | 82 | | | same | 17.8 | −0.240 [−0.300, −0.180] | 0.659 |
| skel head .9 S=4 | 0.470 [0.413, 0.527] | 0.760 | 2.11 | 60.3 | 82 | | | same | 21.8 | −0.233 [−0.290, −0.173] | 0.668 [0.596, 0.744] |
| gram head .9 S=1 | 0.440 [0.383, 0.497] | 0.760 | 0.73 | 19.6 | 82 | | | same | 6.8 | −0.263 | 0.626 |
| gram head .9 S=2 | 0.447 [0.390, 0.503] | 0.763 | 1.34 | 36.8 | 82 | | | same | 13.1 | −0.257 [−0.313, −0.197] | 0.635 |
| gram head .9 S=3 | 0.460 [0.403, 0.517] | 0.763 | 1.80 | 50.8 | 82 | | | same | 17.8 | −0.243 | 0.654 |
| gram head .9 S=4 | 0.450 [0.393, 0.507] | 0.760 | 2.19 | 62.4 | 82 | | | same | 21.3 | −0.253 | 0.640 |
| skel ORACLE len S=1 (upper bound, not eligible) | 0.633 [0.577, 0.687] | 0.920 | 0.62 | 15.7 | 114 | 17.6 / 17.6 | 1.000 | 0.963 / 0.920 / 0.880 | 5.8 | −0.070 [−0.143, +0.000] (52/73) | 0.900 [0.805, 1.000] |
| skel ORACLE len S=2 (upper bound) | 0.667 [0.613, 0.720] | 0.920 | 1.10 | 28.8 | 114 | | | | 11.5 | −0.037 [−0.103, +0.030] | 0.948 |
| skel ORACLE len S=4 (upper bound) | 0.687 [0.633, 0.737] | 0.920 | 1.72 | 47.6 | 114 | | | | 18.6 | −0.017 [−0.083, +0.050] | 0.976 |
| skel fixed 56 S=1 | 0.363 [0.310, 0.417] | 0.730 | 1.00 | 56.0 | 0 | 56 / 17.6 | 1.000 | 0.807 / 0.730 / 0.670 | 15.3 | −0.340 [−0.400, −0.280] | 0.517 |
| skel fixed 56 S=2 | 0.373 [0.320, 0.427] | 0.730 | 1.62 | 90.9 | 0 | | | | 26.5 | −0.330 | 0.531 |
| skel fixed 56 S=4 | 0.380 [0.327, 0.433] | 0.730 | 2.57 | 143.7 | 0 | | | | 40.9 | −0.323 | 0.540 |

### 2.2 gold_env_suite (192 rows; shares templates with train) and gold_droidcall (200 rows, out of distribution, max_calls 4)

| split | arm | exact [95% CI] | fwd/row | L_b / true | len cov | plan refusal / names / struct | paired diff vs constrained AR [95% CI] | ratio |
|---|---|---|---|---|---|---|---|---|
| gold | constrained AR r2_ar8 | 0.766 [0.703, 0.823] | 6.43 | – | – | – | – | 1 |
| gold | free AR | 0.766 | 18.42 | – | – | – | +0.000 | 1.000 |
| gold | skel head .9 S=1 | 0.573 [0.505, 0.641] | 0.76 | 19.8 / 17.1 | 0.906 | 0.870 / 0.854 / 0.797 | −0.193 [−0.266, −0.125] | 0.748 |
| gold | skel head .9 S=2 | 0.604 [0.536, 0.672] | 1.36 | | | | −0.161 [−0.229, −0.094] | 0.789 [0.707, 0.872] |
| gold | skel head .9 S=3 / S=4 | 0.609 / 0.615 | 1.80 / 2.11 | | | | −0.156 / −0.151 | 0.796 / 0.803 |
| gold | gram head .9 S=1 / 2 / 3 / 4 | 0.573 / 0.599 / 0.604 / 0.615 | 0.76 / 1.39 / 1.77 / 2.12 | | | | −0.193 / −0.167 / −0.161 / −0.151 | |
| gold | skel ORACLE S=1 / 2 / 4 (upper bound) | 0.708 / 0.740 / 0.760 | 0.62 / 1.12 / 1.75 | 17.1 / 17.1 | 1.000 | 0.995 / 0.979 / 0.922 | −0.057 / −0.026 / −0.005 | 0.925 / 0.966 / 0.993 |
| gold | skel fixed 56 S=1 / 2 / 4 | 0.505 / 0.516 / 0.526 | 1.00 / 1.66 / 2.51 | 56 | 1.000 | 0.823 / 0.818 / 0.760 | −0.260 / −0.250 / −0.240 | |
| droidcall | constrained AR r2_ar8 | 0.230 [0.175, 0.290] (parse_fail 0.195) | 9.62 | – | – | – | – | 1 |
| droidcall | free AR | 0.190 (parse_fail 0.280) | 35.81 | – | – | – | −0.040 [−0.070, −0.010] | 0.826 |
| droidcall | skel head .9 S=1 / 2 / 3 / 4 | 0.025 / 0.025 / 0.030 / 0.030 | 0.71 / 1.32 / 1.91 / 2.44 | 36.1 / 50.5 | 0.295 | 0.650 / 0.435 / 0.325 | −0.205 [−0.265, −0.150] at S=1 | 0.109 |
| droidcall | gram head .9 S=1 / 2 / 3 / 4 | 0.025 / 0.025 / 0.025 / 0.030 | 0.71 / 1.14 / 1.73 / 2.30 | | | | −0.205 | |
| droidcall | skel ORACLE S=1 / 2 / 4 (upper bound) | 0.045 / 0.050 / 0.055 | 0.99 / 1.68 / 2.80 | 50.5 / 50.5 | 1.000 | 0.730 / 0.515 / 0.370 | −0.185 / −0.180 / −0.175 | |
| droidcall | skel fixed 56 S=1 / 2 / 4 | 0.050 / 0.045 / 0.045 | 1.00 / 1.71 / 2.92 | 56 | 0.745 | 0.765 / 0.550 / 0.405 | −0.180 | |

On gold, the S=2 ratio of 0.789 also misses 0.9 (as a diagnostic: gold is train-template data).

parse_fail is 0.000 for every diffusion arm on every split.

### 2.3 Length-quantile sensitivity (skel)

| q | heldout S=1 | heldout S=2 | heldout L_b / cov / 0-fwd | gold S=1 | gold S=2 | droidcall S=1 / S=2 |
|---|---|---|---|---|---|---|
| 0.5 | 0.450 [0.393, 0.507] | 0.467 [0.410, 0.523] | 20.5 / 0.877 / 85 | 0.583 | 0.609 | 0.015 / 0.015 |
| 0.7 | 0.450 | 0.467 | 20.6 / 0.880 / 84 | 0.578 | 0.609 | 0.015 / 0.015 |
| 0.8 | 0.440 | 0.457 | 20.8 / 0.880 / 82 | 0.573 | 0.604 | 0.015 / 0.015 |
| **0.9** | **0.440** | **0.457** | 20.9 / 0.887 / 82 | 0.573 | 0.604 | 0.025 / 0.025 |
| 0.95 | 0.437 | 0.450 | 21.2 / 0.897 / 81 | 0.568 | 0.599 | 0.025 / 0.025 |
| 0.99 | 0.430 | 0.443 | 22.1 / 0.923 / 76 | 0.568 | 0.594 | 0.025 / 0.030 |

- The length head is very peaked: q from 0.5 to 0.99 moves the mean L_b by only 1.6 tokens.
- Higher q raises coverage (0.877 -> 0.923) but lowers exact, because it also lowers the number of length-head
  refusals.
- No quantile changes the verdict. The q=0.5/0.7 results would not pass even if they had been pre-registered.

### 2.4 Learning curve (skel, head q=0.9; checkpoint not selected on heldout)

| step | heldout S=1 [95% CI] | heldout S=2 | heldout plan refusal / struct | heldout L_b / cov | gold S=1 / S=2 | dev64 (train distribution): plan-acc / skel-val-acc / len-acc / len-cov / len-over |
|---|---|---|---|---|---|---|
| 2000 | 0.380 [0.327, 0.433] | 0.397 | 0.837 / 0.650 | 22.3 / 0.947 | 0.438 / 0.479 | 0.477 / 0.857 / 0.625 / 0.953 / 1.62 |
| 4000 | 0.420 | 0.433 | 0.837 / 0.703 | 22.1 / 0.930 | 0.531 / 0.578 | 0.623 / 0.958 / 0.750 / 0.984 / 1.38 |
| 6000 | 0.433 | 0.453 | 0.840 / 0.720 | 21.5 / 0.913 | 0.521 / 0.557 | 0.660 / 0.969 / 0.766 / 0.969 / 0.89 |
| 8000 | 0.453 [0.397, 0.510] | 0.460 | 0.847 / 0.717 | 21.5 / 0.903 | 0.562 / 0.594 | 0.717 / 0.997 / 0.797 / 0.953 / 0.62 |
| 10000 | 0.437 | 0.457 | 0.837 / 0.713 | 21.1 / 0.903 | 0.578 / 0.609 | 0.744 / 0.997 / 0.812 / 0.922 / 0.31 |
| 12000 | 0.440 [0.383, 0.497] | 0.457 | 0.827 / 0.707 | 20.9 / 0.887 | 0.573 / 0.604 | 0.752 / 1.000 / 0.875 / 0.953 / 0.22 |

- Heldout accuracy plateaus at about 0.44-0.46 from step 6000 on, while the train-distribution dev metrics keep
  improving.
- No checkpoint on the curve comes within its CI of 0.633. The best is s8000 S=1 at 0.453 [0.397, 0.510].
- **Selecting a checkpoint would not change the verdict.**

### 2.5 Per-category exact

| category | heldout n | constrained AR | skel S=1 (primary) | skel S=2 (primary) | skel S=4 | oracle S=1 (upper bound) | free AR | paired diff S=1 vs constrained AR [95% CI] |
|---|---|---|---|---|---|---|---|---|
| positive | 168 | 0.726 | 0.298 | 0.321 | 0.345 | 0.423 | 0.714 | −0.429 [−0.512, −0.345] |
| parallel | 18 | 0.833 | 0.278 | 0.333 | 0.333 | 0.278 | 0.833 | −0.556 [−0.778, −0.333] |
| negation | 30 | 0.933 | 0.933 | 0.933 | 0.933 | 1.000 | 0.933 | +0.000 |
| irrelevant | 30 | 0.767 | 0.667 | 0.667 | 0.667 | 1.000 | 0.767 | −0.100 [−0.267, +0.067] |
| missing | 36 | 0.528 | 0.639 | 0.639 | 0.639 | 1.000 | 0.528 | +0.111 [+0.000, +0.250] |
| invalid | 18 | 0.222 | 0.333 | 0.333 | 0.333 | 1.000 | 0.222 | +0.111 [+0.000, +0.278] |

| category | gold n | constrained AR | skel S=1 | skel S=2 | skel S=4 | oracle S=1 | free AR | paired diff S=1 vs constrained AR |
|---|---|---|---|---|---|---|---|---|
| positive | 108 | 0.852 | 0.537 | 0.593 | 0.611 | 0.556 | 0.852 | −0.315 [−0.407, −0.213] |
| parallel | 12 | 0.750 | 0.250 | 0.250 | 0.250 | 0.333 | 0.750 | −0.500 [−0.750, −0.250] |
| negation | 18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 |
| irrelevant | 18 | 0.722 | 0.611 | 0.611 | 0.611 | 1.000 | 0.722 | −0.111 |
| missing | 24 | 0.583 | 0.750 | 0.750 | 0.750 | 1.000 | 0.583 | +0.167 [+0.042, +0.333] |
| invalid | 12 | 0.083 | 0.167 | 0.167 | 0.167 | 1.000 | 0.083 | +0.083 |

### 2.6 Per-environment exact

| env | heldout n | constrained AR | skel S=1 | skel S=2 | skel S=4 | oracle S=1 | paired diff S=1 [95% CI] | gold: constrained AR / S=1 / S=2 |
|---|---|---|---|---|---|---|---|---|
| data_capture | 50 | 0.620 | 0.260 | 0.340 | 0.340 | 0.400 | −0.360 [−0.520, −0.200] | 0.688 / 0.344 / 0.469 |
| kitchen_appliance | 50 | 0.720 | 0.440 | 0.460 | 0.460 | 0.660 | −0.280 [−0.420, −0.140] | 0.719 / 0.594 / 0.594 |
| media_player | 50 | 0.660 | 0.440 | 0.460 | 0.480 | 0.660 | −0.220 [−0.360, −0.080] | 0.844 / 0.656 / 0.656 |
| productivity | 50 | 0.600 | 0.260 | 0.240 | 0.300 | 0.400 | −0.340 [−0.500, −0.180] | 0.594 / 0.281 / 0.312 |
| smart_home | 50 | 0.760 | 0.580 | 0.580 | 0.580 | 0.920 | −0.180 [−0.320, −0.040] | 0.938 / 0.812 / 0.844 |
| wearable | 50 | 0.860 | 0.660 | 0.660 | 0.660 | 0.760 | −0.200 [−0.340, −0.060] | 0.812 / 0.750 / 0.750 |

On heldout the deficit is significant in every environment. It is largest in the free-text-heavy data_capture and
productivity environments.

### 2.7 Decoder vs training: r2_diff8 (round 2) under the round-3 decoder

| ckpt | split | length | S=1 | S=2 | S=4 | plan refusal / names / struct |
|---|---|---|---|---|---|---|
| r2_diff8 | heldout | oracle (upper bound) | 0.587 | 0.600 | 0.607 | 1.000 / 0.873 / 0.817 |
| r2_diff8 | heldout | fixed 56 | 0.173 | 0.180 | 0.190 | 0.690 / 0.537 / 0.470 |
| r3 s12000 | heldout | oracle (upper bound) | 0.633 | 0.667 | 0.687 | 0.963 / 0.920 / 0.880 |
| r3 s12000 | heldout | fixed 56 | 0.363 | 0.373 | 0.380 | 0.807 / 0.730 / 0.670 |
| r2_diff8 | gold | oracle (upper bound) | 0.625 | 0.677 | 0.688 | 1.000 / 0.932 / 0.880 |
| r2_diff8 | gold | fixed 56 | 0.250 | 0.250 | 0.260 | 0.656 / 0.599 / 0.531 |
| r3 s12000 | gold | oracle (upper bound) | 0.708 | 0.740 | 0.760 | 0.995 / 0.979 / 0.922 |
| r3 s12000 | gold | fixed 56 | 0.505 | 0.516 | 0.526 | 0.823 / 0.818 / 0.760 |

- Round-3 training roughly doubles the fixed-56 accuracy (0.17 -> 0.36 on heldout) and adds about 0.05-0.09 under
  the oracle.
- Most of the oracle number is the decoder plus the length leak: r2_diff8 already reaches 0.587 with the oracle.

### 2.8 Where the primary loses (`r3_errors.py`; first failing stage)

| heldout_clean, skel head q=0.9 | exact | L_b < true length | refusal-vs-call wrong | tool names wrong | #calls / key set wrong | structure right, a value wrong |
|---|---|---|---|---|---|---|
| S=1 | 132 | 34 | 40 | 16 | 12 | 66 |
| S=2 | 137 | 34 | 40 | 16 | 12 | 61 |
| S=4 | 141 | 34 | 40 | 16 | 12 | 57 |
| oracle S=2 (upper bound) | 200 | 0 | 11 | 13 | 12 | 64 |

- **Refusals are not the problem.** Diffusion is exact on 77/114 gold-refusal rows, against constrained AR's 74/114.
  - 82 rows got L_b=5 (a refusal decided by the length head with no forward); 12 of them were actually calls.
- **The whole deficit is on calls.**
  - Exact on the 186 call rows: diffusion S=1 55 (0.296), constrained AR 137 (0.737).
  - 34 call rows (18%) received a block shorter than the call, which cannot be exact.
  - The largest bucket is right structure with a wrong value: 66 at S=1, falling only to 57 at S=4.
  - Under the oracle length the value bucket is still 64. Value filling, not length, is the main failure the oracle
    cannot remove.
  - Extra fill forwards (S=2..4) recover only 5-9 rows.

## 3. Speed (primary setting)

### 3.1 Port, measured

Settings: CPU, 1 thread, process CPU time, batch 1, prefix KV cache, 64 heldout rows, same process, interleaved,
prefill excluded.

| arm | exact (64 rows) | forwards/row | ms per forward | forward ms/row | Python grammar ms/row | forward + grammar ms/row | speedup of skel S=1 / S=2 (forward only; incl. grammar) |
|---|---|---|---|---|---|---|---|
| diffusion skel head .9 S=1 | 0.422 | 0.69 (block forwards; prefill not counted) | 27.1 (mean L_b 19.4, 26.9 over rows with a forward) | **18.6** | 2.8 | 21.4 | – |
| diffusion skel head .9 S=2 | 0.438 | 1.22 | 27.9 | **34.0** | 5.1 | 39.1 | – |
| constrained AR r2_ar8 | 0.703 | 6.36 incl. prefill; 5.36 decode | 15.4 per chunk | **79.1** (prefill-subtracted; 82.8 with the first chunk dropped) | 1.4 | 80.5 | **4.25x / 2.33x**; 3.75x / 2.06x |
| free AR r2_ar8 | 0.703 | 18.03 incl. prefill; 17.03 decode | 11.7 | **197.1** (198.8) | 0.3 | 197.3 | **10.6x / 5.8x**; 9.2x / 5.0x |

- The prompt prefill (BOS + prompt, median of 3) is 252 ms/row. It is shared by all arms and excluded.
- The diffusion length head reads the prefill's final hidden state, so it costs no extra forward.

### 3.2 Engine-calibrated (`engine_timing.json` C(k), each row's chosen L_b, 300 heldout rows)

| run / clock | constrained AR ms/row | free AR ms/row | skel S=1 ms/row | S=1 vs constrained AR | S=1 vs free AR | S=2 ms/row | S=2 vs constrained AR | S=2 vs free AR |
|---|---|---|---|---|---|---|---|---|
| **t1b / cpu (primary)** | 22.0 | 35.4 | 22.7 | **0.97x** | 1.56x | 41.4 | **0.53x** | 0.86x |
| full-logits correction, 20L head share 0.069 | | | | 0.91x | 1.46x | | 0.50x | 0.80x |
| full-logits correction, 8L head share about 0.17 | | | | 0.83x | 1.33x | | 0.45x | 0.73x |
| t2 / wall_p10 | 13.4 | 24.7 | 12.8 | 1.05x (full-logits 0.98 / 0.90) | 1.93x | 23.3 | 0.57x | 1.06x |
| t4native / wall | 43.7 | 89.2 | 31.0 | 1.41x (full-logits 1.32 / 1.22) | 2.88x | 56.5 | 0.77x | 1.58x |

- On the 64-row timing subset the t1b/cpu numbers are 1.01x (S=1) and 0.56x (S=2), with full-logits 0.95x / 0.52x.
- Grammar cost is assumed native on both sides. The measured Python grammar time is **2.7 ms/row (S=1) and 5.2 ms/row
  (S=2)** on 300 rows at 1 thread (audit, section 6; the earlier 7.3 / 12.8 were process time of the 12-thread MPS
  run), against 2.0 ms/row for constrained AR and 78-127 ms/row in round 2.
- The fixed-56 block costs 66.2 ms/row at S=1 (0.33x).
- The oracle length would give 1.21x at t1b/cpu S=1 (upper bound only).

**Why port and engine disagree.**
- In the fp32 PyTorch port, per-forward fixed overhead dominates: a 27-token block costs 2.3x a 1-token step.
- In the 2-bit C++ engine, C(27) is about 14x d (1 thread).
- The engine-calibrated figure is the on-device estimate. The port figure is an upper bound on what an
  overhead-dominated runtime would give.

## 4. Contamination and caveats

- **heldout_clean** shares no template with train (task A: 0/300 masked templates, max difflib 0.784).
- **gold_env_suite** shares templates with train. Its higher numbers (0.573 / 0.604) are partly in-distribution.
- **dev64** is train distribution. Its plan-acc 0.752 and skel-val-acc 1.000 are health checks only.
  - The gap between dev64 (skel-val-acc 1.000) and heldout (66 value errors out of 300 at S=1) is a
    generalisation gap in value filling.
- **Device.** Accuracy runs were on MPS; timing on CPU. CPU texts are identical to MPS on 64/64 rows at both S.
- **Training budget asymmetry.** Diffusion had 12,000 diffusion steps on top of the 2,000-step AR init; the AR
  baseline had 2,000 steps. No matched AR control was trained: about 4 h, over the 45 min limit. AR appears
  saturated (s1000 -> s2000: 0.693 -> 0.703).
- **Mild selection** (not used for the verdict): the q sweep and the S=3/4 arms were looked at after the primary.
  None passes.

## 5. Files

| file | contents |
|---|---|
| `r3_primary.json` | pre-registered primary, recorded first |
| `eval_r3_primary_*_S{1,2}.json` | primary per-row outputs |
| `eval_r3_s12000_*`, `eval_r3_curve_*`, `eval_r3_r2diff8_*` | secondary per-row outputs |
| `r3_secondary.sh`, `r3_secondary.out` | secondary grid script and output |
| `r3_tables.md` (`r3_report.py`) | all tables, with numpy bootstrap CIs |
| `r3_stats.py` | bootstrap and paired statistics |
| `r3_errors.py` | error decomposition |
| `r3_timing.py`, `r3_timing.json` | same-process port timing |
| `r3_cost_s12000.md` (`r3_eval_all.sh STAGE=cost`) | engine cost for every eval file |
| `r3_engine_cost_primary.json` | engine cost for the primary, including AR and the full-logits variants |
| `eval_r3e_car_r2_ar8s1000_heldout_SNone.json` | constrained AR on `r2_ar8_s1000`, heldout |
| `results.jsonl` | records: kinds `r3_eval` (all runs), `eval` (AR s1000), `r3_timing`, `r3_primary`, `r3_engine_cost` |
| `progress.log` | lines tagged `[r3:primary]`, `[r3:eval]`, `[r3:timing]`, `[r3:cost]` |

## 6. Adversarial audit (2026-10-17 05:38-05:43, `r3_audit.py` -> `r3_audit.out`, results.jsonl kind `r3_audit`, progress.log `[r3:audit]`)

New runs: one CPU re-decode of the primary (`r3_eval.py ... --timing --device cpu --threads 1 --tag
audit_s12000_heldout_clean_skel_head90_cpu1`, 300 rows, S=1,2) and the read-only `r3_audit.py`. No MPS job, no training.

**Checks that passed (no change to any number):**
- (a) No gold reaches the decoder in `--len-mode head`: L_b comes from the length head on the prompt-only (causal)
  last-prompt hidden state; the grammar is built from the prompt's `tools` list; `seg_len` (gold) is used only by
  `--len-mode oracle` and for reporting. In training the prompt is causal too, so the length head never saw the block.
- (b) The primary command, checkpoint (`r3_train.DONE` final_ckpt s12000), decoder, q, S and split match the plan
  exactly; no r3 diffusion checkpoint was evaluated on heldout_clean before the primary (progress.log).
- (d) Re-scoring the stored texts of the primary and of constrained AR with `data.parse_call`/`calls_match` gives
  0.440 / 0.457 / 0.703 with 0 disagreements; same 300 ids; `cache/heldout_clean.pt` == the jsonl.
- (f) train_r3 ∩ dev = 0 ids; 0 heldout_clean and 0 gold prompts occur in train_r3.
- CPU 1-thread decode == MPS decode on **300/300** rows at S=1 and S=2 (was 64/64).

**Corrections / clarifications:**
1. Diffusion Python grammar time: 2.7 / 5.2 ms/row (1 thread, 300 rows), not 7.3 / 12.8 (that was process time
   summed over 12 threads in the MPS run). Constrained AR: 2.0 ms/row (1 thread).
2. Forward counts, prefill excluded on both sides: constrained AR **5.72** decode forwards/row (the 6.72 includes the
   prefill chunk); diffusion 0.73 (S=1) / 1.29 (S=2). 218 rows run exactly 1 block forward at S=1; 82 rows run 0
   (prefill + the 0.23M-parameter length-head MLP only). Those 82 are a genuine model decision on the prefill state:
   70 correct, 12 wrong (gold is a call); constrained AR is exact on 71 of the same 82 rows.
3. Engine-calibrated speed with the measured 1-thread Python grammar added on BOTH sides (pessimistic for a native
   grammar): t1b/cpu S=1 0.95x (full-logits 0.89x / 0.82x), S=2 0.52x; t4native S=1 1.36x (1.28x / 1.18x), S=2 0.74x.
4. Plan deviation (now flagged): the plan specified port timing on the same 300 rows; the same-process port timing
   used 64 rows. The 300-row diffusion CPU forward time is 19.5 ms/row (26.9 ms/fwd) at S=1 and 37.7 ms/row at S=2,
   consistent with the 64-row 18.6 / 34.0. The port speedups (4.25x / 2.33x) remain 64-row, port-only figures.

**Failure anatomy (new):**
- Refusal-vs-call decision is equally good: 248/300 correct for both diffusion S=1 and constrained AR
  (diffusion: 15 false refusals, 37 false calls; AR: 12 / 40). The whole deficit is inside calls.
- Value errors (structure right, a value wrong; S=2): 95 wrong values in 75 rows (constrained AR: 17 in 16 rows).
  Only 16/95 have the right token length (45 longer, 34 shorter) and 52/95 contain adjacent repeated tokens
  (e.g. `80`->`808`, `45`->`45454545`, `Fleetwood Mac`->`Fleet Mac Mac`); AR: 0/17. At S=4 the repetition falls to
  30/88 but only 8/88 have the right length. With oracle block length the value errors flip to mostly too short
  (41 shorter / 13 longer of 83). Diagnosis: the plan forward fixes the value-slot token lengths, slack in L_b is
  absorbed into values, and the one-shot fill shows the conditional-independence stutter. This is a systematic
  weakness of the layout/decoder, largest in the free-text environments (data_capture, productivity).
