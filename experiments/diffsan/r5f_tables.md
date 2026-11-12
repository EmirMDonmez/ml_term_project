### Primary (from `r5_primary.json`)

| S | diffusion exact [95% CI] | constrained AR copy_range exact [95% CI] | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inferiority p (one-sided; Holm) | McNemar p (AR better) | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **0.330** [0.277, 0.383] | 0.613 [0.557, 0.670] | 0.552 | 0.538 [0.459, 0.619] | -0.283 [-0.343, -0.223] (11/96) | 1.0000 (1.0000) | 2.2e-18 | **FAIL** |
| 2 | **0.380** [0.327, 0.433] | 0.613 [0.557, 0.670] | 0.552 | 0.620 [0.538, 0.702] | -0.233 [-0.290, -0.177] (13/83) | 1.0000 (1.0000) | 6.0e-14 | **FAIL** |

### heldout_fresh2 (300 rows): every arm, paired against constrained AR copy_range

group: P = pre-registered primary, pre = pre-listed secondary, x = additional task-F arm (not pre-registered), UB = upper bound with the gold length (not eligible). MPS adv and engine columns are AR / diffusion (>1 = diffusion faster), cost models on the 300 rows' decode traces, prefill excluded.

| arm | group | exact [95% CI] | names | rounds/row | batch rows/row | pos/row | L_b | 0-fwd rows | viol | paired diff vs AR [95% CI] (only arm / only AR) | ratio vs AR [95% CI] | non-inf p (0.9) | MPS FE adv | engine t1b/cpu (full-logits 20L/8L) | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR copy_range (comparator) | P | 0.613 [0.557, 0.670] | 0.730 | 4.72 decode chunks | – | – | – | – | 0 | – | – | – | 1 | 1 | 1 | 1 |
| constrained AR base (no new constraints) | pre | 0.613 [0.557, 0.667] | 0.730 | 6.02 decode chunks | – | – | – | – | 0 | +0.000 [-0.010, 0.010] (1/1) | 1.000 [0.984, 1.016] | 0.000 | 1 | 1 | 1 | 1 |
| constrained AR copy_appear | x | 0.610 [0.553, 0.667] | 0.723 | 4.53 decode chunks | – | – | – | – | 0 | -0.003 [-0.010, 0.000] (0/1) | 0.995 [0.983, 1.000] | 0.000 | 1 | 1 | 1 | 1 |
| constrained AR copy_range+vr | x | 0.637 [0.580, 0.693] | 0.750 | 4.71 decode chunks | – | – | – | – | 0 | +0.023 [0.007, 0.040] (7/0) | 1.038 [1.011, 1.070] | 0.000 | 1 | 1 | 1 | 1 |
| **diff s4000 S1 (primary S=1)** | P | 0.330 [0.277, 0.383] | 0.630 | 0.77 | 0.77 | 25.2 | 26.3 | 68 | 0 | -0.283 [-0.343, -0.223] (11/96) | 0.538 [0.459, 0.619] | 1.000 | 6.46x | 0.70x (0.66 / 0.60) | 0.74x | 1.00x |
| **diff s4000 S2_rr4 (primary S=2)** | P | 0.380 [0.327, 0.433] | 0.660 | 1.55 | 3.84 | 125.6 | 26.3 | 68 | 0 | -0.233 [-0.290, -0.177] (13/83) | 0.620 [0.538, 0.702] | 1.000 | 3.11x | 0.14x (0.13 / 0.12) | 0.15x | 0.21x |
| diff s4000 S1 (re-decode) | pre | 0.330 [0.277, 0.383] | 0.630 | 0.77 | 0.77 | 25.2 | 26.3 | 68 | 0 | -0.283 [-0.343, -0.223] (11/96) | 0.538 [0.459, 0.619] | 1.000 | 6.46x | 0.70x (0.66 / 0.60) | 0.74x | 1.00x |
| diff s4000 S2 (no rerank, no open) | pre | 0.337 [0.283, 0.390] | 0.630 | 1.33 | 1.33 | 44.4 | 26.3 | 68 | 0 | -0.277 [-0.333, -0.217] (11/94) | 0.549 [0.471, 0.630] | 1.000 | 3.73x | 0.40x (0.37 / 0.34) | 0.42x | 0.57x |
| diff s4000 S2_open (truncation fix only) | pre | 0.350 [0.297, 0.403] | 0.630 | 1.33 | 1.33 | 44.4 | 26.3 | 68 | 0 | -0.263 [-0.323, -0.203] (11/90) | 0.571 [0.492, 0.652] | 1.000 | 3.73x | 0.40x (0.37 / 0.34) | 0.42x | 0.57x |
| diff s4000 S2_open_rr4 | pre | 0.400 [0.347, 0.457] | 0.670 | 1.55 | 3.84 | 125.6 | 26.3 | 68 | 0 | -0.213 [-0.270, -0.157] (14/78) | 0.652 [0.571, 0.735] | 1.000 | 3.11x | 0.14x (0.13 / 0.12) | 0.15x | 0.21x |
| diff r3 ckpt S1 | pre | 0.337 [0.283, 0.390] | 0.643 | 0.75 | 0.75 | 23.2 | 24.5 | 76 | 0 | -0.277 [-0.337, -0.217] (11/94) | 0.549 [0.469, 0.631] | 1.000 | 6.69x | 0.77x (0.72 / 0.65) | 0.80x | 1.08x |
| diff r3 ckpt S2_rr4 | pre | 0.417 [0.360, 0.473] | 0.680 | 1.49 | 3.70 | 115.6 | 24.5 | 76 | 0 | -0.197 [-0.253, -0.140] (15/74) | 0.679 [0.599, 0.762] | 1.000 | 3.23x | 0.15x (0.14 / 0.13) | 0.16x | 0.23x |
| diff r4 PAD ref S=1 (round-4 primary flags) | pre | 0.420 [0.363, 0.477] | 0.707 | 0.68 | 0.68 | 28.5 | 30.1 | 96 | 0 | -0.193 [-0.253, -0.133] (21/79) | 0.685 [0.599, 0.776] | 1.000 | 7.42x | 0.62x (0.58 / 0.53) | 0.65x | 0.90x |
| diff r4 PAD ref S=2 | pre | 0.470 [0.413, 0.527] | 0.707 | 1.28 | 1.28 | 55.0 | 30.1 | 96 | 0 | -0.143 [-0.200, -0.087] (19/62) | 0.766 [0.684, 0.853] | 0.999 | 3.92x | 0.32x (0.30 / 0.27) | 0.34x | 0.47x |
| diff s4000 S2_rr4 (re-decode) | x | 0.380 [0.327, 0.433] | 0.660 | 1.55 | 3.84 | 125.6 | 26.3 | 68 | 0 | -0.233 [-0.290, -0.177] (13/83) | 0.620 [0.538, 0.702] | 1.000 | 3.11x | 0.14x (0.13 / 0.12) | 0.15x | 0.21x |
| diff s4000 S2_rr2 | x | 0.357 [0.303, 0.410] | 0.650 | 1.55 | 2.32 | 75.6 | 26.3 | 68 | 0 | -0.257 [-0.313, -0.197] (12/89) | 0.582 [0.503, 0.665] | 1.000 | 3.12x | 0.23x (0.22 / 0.20) | 0.25x | 0.34x |
| diff s4000 S2_rr8 | x | 0.397 [0.340, 0.453] | 0.667 | 1.55 | 6.72 | 222.8 | 26.3 | 68 | 0 | -0.217 [-0.273, -0.160] (13/78) | 0.647 [0.566, 0.729] | 1.000 | 2.78x | 0.08x (0.07 / 0.07) | 0.08x | 0.12x |
| diff s4000 S2_rr4 struct-sig chain-score | x | 0.333 [0.280, 0.387] | 0.620 | 1.49 | 2.47 | 83.2 | 26.3 | 68 | 0 | -0.280 [-0.337, -0.220] (10/94) | 0.543 [0.465, 0.624] | 1.000 | 3.25x | 0.21x (0.20 / 0.18) | 0.22x | 0.32x |
| diff s4000 S2_rr4 without fwd-all | x | 0.370 [0.317, 0.423] | 0.653 | 1.50 | 3.24 | 109.4 | 26.3 | 68 | 0 | -0.243 [-0.303, -0.183] (13/86) | 0.603 [0.523, 0.687] | 1.000 | 3.22x | 0.16x (0.15 / 0.14) | 0.17x | 0.24x |
| diff s4000 S3 | x | 0.337 [0.283, 0.390] | 0.630 | 1.62 | 1.62 | 54.8 | 26.3 | 68 | 0 | -0.277 [-0.333, -0.217] (11/94) | 0.549 [0.471, 0.630] | 1.000 | 3.06x | 0.32x (0.30 / 0.28) | 0.34x | 0.46x |
| diff s4000 S3_rr4 | x | 0.380 [0.327, 0.433] | 0.660 | 1.82 | 4.11 | 135.4 | 26.3 | 68 | 0 | -0.233 [-0.290, -0.177] (13/83) | 0.620 [0.538, 0.702] | 1.000 | 2.66x | 0.13x (0.12 / 0.11) | 0.14x | 0.20x |
| diff s4000 S3_open_rr4 | x | 0.390 [0.337, 0.447] | 0.667 | 1.94 | 4.23 | 139.8 | 26.3 | 68 | 0 | -0.223 [-0.283, -0.167] (14/81) | 0.636 [0.554, 0.719] | 1.000 | 2.49x | 0.13x (0.12 / 0.11) | 0.13x | 0.19x |
| diff s4000 copy+appear S1 | x | 0.350 [0.297, 0.403] | 0.630 | 0.77 | 0.77 | 25.1 | 26.3 | 69 | 0 | -0.263 [-0.323, -0.203] (13/92) | 0.571 [0.491, 0.654] | 1.000 | 6.48x | 0.71x (0.66 / 0.60) | 0.74x | 1.00x |
| diff s4000 copy+appear S2 | x | 0.357 [0.303, 0.410] | 0.630 | 1.26 | 1.26 | 42.3 | 26.3 | 69 | 0 | -0.257 [-0.317, -0.197] (13/90) | 0.582 [0.500, 0.665] | 1.000 | 3.94x | 0.42x (0.39 / 0.36) | 0.44x | 0.60x |
| diff s4000 copy+appear S2_rr4 | x | 0.410 [0.353, 0.467] | 0.673 | 1.54 | 3.81 | 125.1 | 26.3 | 69 | 0 | -0.203 [-0.260, -0.147] (16/77) | 0.668 [0.586, 0.754] | 1.000 | 3.13x | 0.14x (0.13 / 0.12) | 0.15x | 0.21x |
| diff s4000 contig copy+range via r4_eval S=1 | x | 0.330 [0.277, 0.383] | 0.630 | 0.77 | 0.77 | 25.2 | 26.3 | 68 | 0 | -0.283 [-0.343, -0.223] (11/96) | 0.538 [0.459, 0.619] | 1.000 | 6.46x | 0.70x (0.66 / 0.60) | 0.74x | 1.00x |
| diff s4000 contig copy+range via r4_eval S=2 | x | 0.337 [0.283, 0.390] | 0.630 | 1.33 | 1.33 | 44.4 | 26.3 | 68 | 0 | -0.277 [-0.333, -0.217] (11/94) | 0.549 [0.471, 0.630] | 1.000 | 3.73x | 0.40x (0.37 / 0.34) | 0.42x | 0.57x |
| diff s4000 contig NO copy/range S=1 | x | 0.307 [0.257, 0.360] | 0.650 | 0.77 | 0.77 | 25.2 | 26.3 | 68 | 0 | -0.307 [-0.367, -0.247] (10/102) | 0.500 [0.422, 0.580] | 1.000 | 6.46x | 0.70x (0.66 / 0.60) | 0.74x | 1.00x |
| diff s4000 contig NO copy/range S=2 | x | 0.313 [0.263, 0.367] | 0.650 | 1.34 | 1.34 | 44.8 | 26.3 | 68 | 0 | -0.300 [-0.360, -0.240] (10/100) | 0.511 [0.432, 0.593] | 1.000 | 3.71x | 0.40x (0.37 / 0.34) | 0.41x | 0.56x |
| UPPER BOUND s4000 contig ORACLE length S=1 | UB | 0.597 [0.540, 0.650] | 0.850 | 0.62 | 0.62 | 16.2 | 18.1 | 114 | 0 | -0.017 [-0.087, 0.053] (55/60) | 0.973 [0.867, 1.093] | 0.099 | 8.19x | 1.11x (1.04 / 0.95) | 1.15x | 1.56x |
| UPPER BOUND s4000 contig ORACLE length S=2 | UB | 0.633 [0.580, 0.687] | 0.850 | 1.05 | 1.05 | 28.8 | 18.1 | 114 | 0 | +0.020 [-0.050, 0.087] (58/52) | 1.033 [0.925, 1.153] | 0.007 | 4.79x | 0.62x (0.58 / 0.53) | 0.65x | 0.87x |
| UPPER BOUND r4 PAD ORACLE length S=1 | UB | 0.563 [0.507, 0.620] | 0.870 | 0.62 | 0.62 | 21.0 | 22.9 | 114 | 0 | -0.050 [-0.123, 0.020] (53/68) | 0.918 [0.811, 1.036] | 0.377 | 8.10x | 0.85x (0.79 / 0.72) | 0.89x | 1.21x |
| UPPER BOUND r4 PAD ORACLE length S=2 | UB | 0.620 [0.563, 0.673] | 0.870 | 1.12 | 1.12 | 39.6 | 22.9 | 114 | 0 | +0.007 [-0.060, 0.073] (53/51) | 1.011 [0.907, 1.126] | 0.018 | 4.47x | 0.45x (0.42 / 0.38) | 0.47x | 0.64x |

Comparator cost per row: MPS FE 5.89 AR-step units; engine t1b/cpu 20.8 ms, t2/wall_p10 12.2 ms, t4native/wall 39.8 ms; 4.72 decode chunks/row.

### Determinism and cross-implementation checks (text identity, row by row)

| check | identical texts | identical forwards |
|---|---|---|
| primary S1 vs re-decode (pre-listed S1 in r5f_sec_s4000) | 300/300 | 300/300 |
| primary S2_rr4 vs re-decode (r5f_x_s4000) | 300/300 | 300/300 |
| r5e_primary S1 vs r4_eval contig copy+range S=1 | 300/300 | 300/300 |
| r5e_primary S2 vs r4_eval contig copy+range S=2 | 300/300 | 300/300 |

### Ablation ladder at S=2 (selected checkpoint s4000; paired on the 300 rows)

| step | from | to | exact from -> to | paired diff [95% CI] (better / worse rows) |
|---|---|---|---|---|
| value constraints (copy + range) | `eval_r4_r5f_contig_noval_fresh2_S2.json` | `eval_r5_r5f_sec_s4000_S2.json` | 0.313 -> 0.337 | +0.023 [0.007, 0.043] (7 / 0) |
| truncation fix (open) alone | `eval_r5_r5f_sec_s4000_S2.json` | `eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json` | 0.337 -> 0.350 | +0.013 [0.003, 0.027] (4 / 0) |
| plan reranking k=2 | `eval_r5_r5f_sec_s4000_S2.json` | `eval_r5_r5f_x_s4000_S2_rr2-align-l2-smix-fa.json` | 0.337 -> 0.357 | +0.020 [0.000, 0.040] (8 / 2) |
| plan reranking k=4 (selected) | `eval_r5_r5f_sec_s4000_S2.json` | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | 0.337 -> 0.380 | +0.043 [0.017, 0.073] (16 / 3) |
| k=4 -> k=8 | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | `eval_r5_r5f_x_s4000_S2_rr8-align-l2-smix-fa.json` | 0.380 -> 0.397 | +0.017 [0.003, 0.033] (5 / 0) |
| rr4: struct-sig/chain-score -> align/mix/fa | `eval_r5_r5f_x_s4000_S2_rr4.json` | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | 0.333 -> 0.380 | +0.047 [0.020, 0.073] (16 / 2) |
| rr4: fwd-all off -> on | `eval_r5_r5f_x_s4000_S2_rr4-align-l2-smix.json` | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | 0.370 -> 0.380 | +0.010 [-0.007, 0.027] (5 / 2) |
| open on top of rr4 | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | `eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json` | 0.380 -> 0.400 | +0.020 [0.007, 0.037] (6 / 0) |
| S=2 -> S=3 (plain) | `eval_r5_r5f_sec_s4000_S2.json` | `eval_r5_r5f_x_s4000_S3.json` | 0.337 -> 0.337 | +0.000 [0.000, 0.000] (0 / 0) |
| S=2 -> S=3 (rr4) | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | `eval_r5_r5f_x_s4000_S3_rr4-align-l2-smix-fa.json` | 0.380 -> 0.380 | +0.000 [0.000, 0.000] (0 / 0) |
| S=1 -> S=2 plain | `eval_r5_r5p_primary_fresh2_S1.json` | `eval_r5_r5f_sec_s4000_S2.json` | 0.330 -> 0.337 | +0.007 [0.000, 0.017] (2 / 0) |
| range -> appear (rr4) | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | `eval_r5_r5f_x_appear_S2_rr4-align-l2-smix-fa.json` | 0.380 -> 0.410 | +0.030 [0.010, 0.053] (10 / 1) |
| retraining: r3 ckpt -> s4000 (rr4) | `eval_r5_r5f_sec_r3_S2_rr4-align-l2-smix-fa.json` | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | 0.417 -> 0.380 | -0.037 [-0.070, -0.003] (9 / 20) |
| retraining: r3 ckpt -> s4000 (S1) | `eval_r5_r5f_sec_r3_S1.json` | `eval_r5_r5p_primary_fresh2_S1.json` | 0.337 -> 0.330 | -0.007 [-0.040, 0.023] (11 / 13) |
| layout: r4 PAD S2 -> s4000 contig S2_rr4 | `eval_r4_r5f_pad_fresh2_S2.json` | `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` | 0.470 -> 0.380 | -0.090 [-0.133, -0.047] (10 / 37) |
| AR: base -> copy_range | `eval_r5f_car_fresh2_base_SNone.json` | `eval_r5p_car_fresh2_copy_range_SNone.json` | 0.613 -> 0.613 | +0.000 [-0.010, 0.010] (1 / 1) |

### Where the rows are lost (output-based, first failing stage; same rule for both arms)

| arm | exact | parse fail | refusal-vs-call wrong | tool names wrong | #calls / key set wrong | structure right, value wrong | refusal decision correct (false refusals / false calls) | wrong values (str / num) | with repetition | gold value not a query substring | wrong strings: truncated / longer / other | parallel rows exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AR copy_range (comparator) | 184 | 0 | 65 | 16 | 2 | 33 | 235/300 (23 / 42) | 36 (34 / 2) | 0 | 15 | 13 / 6 / 15 | 14/18 |
| AR base | 184 | 0 | 65 | 16 | 3 | 32 | 235/300 (23 / 42) | 35 (33 / 2) | 0 | 14 | 11 / 5 / 17 | 14/18 |
| diff primary S=1 | 99 | 0 | 70 | 41 | 22 | 68 | 230/300 (26 / 44) | 90 (74 / 16) | 6 | 9 | 19 / 15 / 40 | 3/18 |
| diff primary S=2 (rr4) | 114 | 0 | 68 | 34 | 24 | 60 | 232/300 (24 / 44) | 79 (67 / 12) | 6 | 10 | 22 / 14 / 31 | 3/18 |
| diff s4000 S2 plain | 101 | 0 | 70 | 41 | 22 | 66 | 230/300 (26 / 44) | 86 (70 / 16) | 5 | 7 | 21 / 17 / 32 | 3/18 |
| diff s4000 S2_open | 105 | 0 | 70 | 41 | 22 | 62 | 230/300 (26 / 44) | 80 (64 / 16) | 5 | 7 | 17 / 20 / 27 | 3/18 |
| diff s4000 S2_open_rr4 | 120 | 0 | 67 | 32 | 24 | 57 | 233/300 (24 / 43) | 73 (61 / 12) | 6 | 10 | 14 / 18 / 29 | 3/18 |
| diff s4000 S3_rr4 | 114 | 0 | 68 | 34 | 24 | 60 | 232/300 (24 / 44) | 78 (66 / 12) | 5 | 10 | 21 / 14 / 31 | 3/18 |
| diff s4000 no copy/range S2 | 94 | 0 | 71 | 34 | 17 | 84 | 229/300 (26 / 45) | 117 (98 / 19) | 72 | 14 | 4 / 3 / 91 | 2/18 |
| diff r3 ckpt S2_rr4 | 125 | 0 | 65 | 31 | 23 | 56 | 235/300 (21 / 44) | 74 (62 / 12) | 7 | 11 | 22 / 13 / 27 | 6/18 |
| diff r4 PAD S2 | 141 | 0 | 68 | 20 | 11 | 60 | 232/300 (31 / 37) | 81 (75 / 6) | 2 | 20 | 44 / 0 / 31 | 6/18 |
| UB contig oracle-length S2 | 190 | 0 | 30 | 15 | 14 | 51 | 270/300 (30 / 0) | 76 (62 / 14) | 5 | 10 | 20 / 7 / 35 | 5/18 |
| UB PAD oracle-length S2 | 186 | 0 | 26 | 13 | 9 | 66 | 274/300 (26 / 0) | 88 (82 / 6) | 2 | 22 | 48 / 0 / 34 | 8/18 |

### heldout_fresh2 per category (exact)

| group | n | AR base | AR copy_range | diff S=2 (rr4) | diff S=1 | diff S2 plain | r3 ckpt S2_rr4 | r4 PAD S2 | paired diff diff S=2 (rr4) vs AR copy_range [95% CI] | paired diff diff S=1 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| invalid | 18 | 0.111 | 0.111 | 0.278 | 0.222 | 0.222 | 0.167 | 0.278 | +0.167 [-0.056, 0.389] | +0.111 [-0.111, 0.333] |
| irrelevant | 30 | 0.767 | 0.767 | 0.633 | 0.667 | 0.667 | 0.667 | 0.733 | -0.133 [-0.267, -0.033] | -0.100 [-0.233, 0.033] |
| missing | 36 | 0.500 | 0.500 | 0.472 | 0.472 | 0.472 | 0.500 | 0.583 | -0.028 [-0.139, 0.083] | -0.028 [-0.139, 0.083] |
| negation | 30 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | 0.967 | +0.000 [-0.100, 0.100] | +0.000 [-0.100, 0.100] |
| parallel | 18 | 0.778 | 0.778 | 0.167 | 0.167 | 0.167 | 0.333 | 0.333 | -0.611 [-0.833, -0.389] | -0.611 [-0.833, -0.389] |
| positive | 168 | 0.583 | 0.583 | 0.244 | 0.155 | 0.167 | 0.292 | 0.345 | -0.339 [-0.423, -0.256] | -0.429 [-0.506, -0.345] |

### heldout_fresh2 per environment (exact)

| group | n | AR base | AR copy_range | diff S=2 (rr4) | diff S=1 | diff S2 plain | r3 ckpt S2_rr4 | r4 PAD S2 | paired diff diff S=2 (rr4) vs AR copy_range [95% CI] | paired diff diff S=1 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| data_capture | 50 | 0.500 | 0.480 | 0.280 | 0.260 | 0.260 | 0.300 | 0.400 | -0.200 [-0.340, -0.060] | -0.220 [-0.360, -0.080] |
| kitchen_appliance | 50 | 0.680 | 0.680 | 0.460 | 0.420 | 0.420 | 0.460 | 0.580 | -0.220 [-0.380, -0.060] | -0.260 [-0.420, -0.100] |
| media_player | 50 | 0.520 | 0.520 | 0.400 | 0.380 | 0.380 | 0.500 | 0.560 | -0.120 [-0.260, 0.020] | -0.140 [-0.280, 0.000] |
| productivity | 50 | 0.500 | 0.520 | 0.180 | 0.180 | 0.180 | 0.180 | 0.220 | -0.340 [-0.480, -0.220] | -0.340 [-0.480, -0.220] |
| smart_home | 50 | 0.700 | 0.700 | 0.440 | 0.400 | 0.420 | 0.460 | 0.480 | -0.260 [-0.400, -0.100] | -0.300 [-0.460, -0.140] |
| wearable | 50 | 0.780 | 0.780 | 0.520 | 0.340 | 0.360 | 0.600 | 0.580 | -0.260 [-0.400, -0.140] | -0.440 [-0.580, -0.300] |

### value_not_in_query rows (20, task C) vs the other 280; 8 of the flagged golds are outside the copy + range language (task C check-gold)

| arm | flagged rows: exact | of which out-of-language rows: exact | other rows: exact | all 300 | ratio vs AR copy_range on the other rows |
|---|---|---|---|---|---|
| AR base | 4/20 | 2/8 | 0.643 | 0.613 | 0.994 |
| AR copy_range | 3/20 | 1/8 | 0.646 | 0.613 | 1.000 |
| diff S=2 (rr4) | 1/20 | 0/8 | 0.404 | 0.380 | 0.624 |
| diff S=1 | 1/20 | 0/8 | 0.350 | 0.330 | 0.541 |
| diff S2 plain | 1/20 | 0/8 | 0.357 | 0.337 | 0.552 |
| r3 ckpt S2_rr4 | 1/20 | 0/8 | 0.443 | 0.417 | 0.685 |
| r4 PAD S2 | 1/20 | 0/8 | 0.500 | 0.470 | 0.773 |
| UB contig oracle-length S2 | 2/20 | 1/8 | 0.671 | 0.633 | 1.039 |
| UB PAD oracle-length S2 | 1/20 | 0/8 | 0.661 | 0.620 | 1.022 |

### Dev sets vs heldout_fresh2 (same configuration, same comparator)

| arm | heldout_fresh (dev) | heldout_clean (dev) | heldout_fresh2 (primary set) |
|---|---|---|---|
| constrained AR copy_range | 0.673 | 0.710 | 0.613 |
| diff s4000 S1 | 0.410 (ratio 0.609) | 0.487 (ratio 0.685) | 0.330 (ratio 0.538 [0.459, 0.619]) |
| diff s4000 S2_rr4 (selected) | 0.507 (ratio 0.752) | 0.567 (ratio 0.798) | 0.380 (ratio 0.620 [0.538, 0.702]) |
| diff s4000 S2 plain | 0.427 (ratio 0.634) | 0.507 (ratio 0.714) | 0.337 (ratio 0.549 [0.471, 0.630]) |
| diff s4000 S2_open_rr4 | 0.503 (ratio 0.748) | 0.560 (ratio 0.789) | 0.400 (ratio 0.652 [0.571, 0.735]) |
| diff r3 ckpt S2_rr4 | 0.520 (ratio 0.772) | 0.547 (ratio 0.770) | 0.417 (ratio 0.679 [0.599, 0.762]) |
| diff r4 PAD S2 (reference) | 0.527 (ratio 0.782) | 0.563 (ratio 0.793) | 0.470 (ratio 0.766 [0.684, 0.853]) |

