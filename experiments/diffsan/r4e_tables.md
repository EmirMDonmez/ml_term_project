## Primary (from r4_primary.json)

| S | diffusion exact [95% CI] | constrained AR copy_range exact [95% CI] | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inferiority p (one-sided, Holm) | McNemar p (AR better) | fwd/row | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **0.463** [0.407, 0.520] | 0.673 [0.620, 0.727] | 0.606 | 0.688 [0.616, 0.761] | -0.210 [-0.267, -0.153] (11/74) | 1.0000 (1.0000) | 6.4e-13 | 0.68 | **FAIL** |
| 2 | **0.527** [0.470, 0.583] | 0.673 [0.620, 0.727] | 0.606 | 0.782 [0.713, 0.852] | -0.147 [-0.200, -0.097] (12/56) | 0.9997 (1.0000) | 3.1e-08 | 1.27 | **FAIL** |

### heldout_fresh (300 rows): every arm, paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base (no new constraints) | 0.673 [0.620, 0.727] | 0.767 | 6.84 incl. prefill (5.84 decode) | – | – | – | – | – | – | 0 | +0.000 [-0.010, 0.010] (1/1) | 1.000 [0.986, 1.015] | 0.000 |
| **constrained AR copy_range (comparator)** | 0.673 [0.620, 0.727] | 0.767 | 5.75 incl. prefill (4.75 decode) | – | – | – | – | – | – | 0 | – | – | – |
| constrained AR copy_appear | 0.673 [0.620, 0.727] | 0.757 | 5.58 incl. prefill (4.58 decode) | – | – | – | – | – | – | 0 | +0.000 [-0.013, 0.013] (2/2) | 1.000 [0.980, 1.020] | 0.000 |
| constrained AR copy_range+vr | 0.700 [0.647, 0.753] | 0.793 | 5.74 incl. prefill (4.74 decode) | – | – | – | – | – | – | 0 | +0.027 [0.010, 0.047] (8/0) | 1.040 [1.015, 1.071] | 0.000 |
| constrained AR copy_appear+vr | 0.703 [0.650, 0.753] | 0.783 | 5.50 incl. prefill (4.50 decode) | – | – | – | – | – | – | 0 | +0.030 [0.007, 0.053] (11/2) | 1.045 [1.010, 1.083] | 0.000 |
| **diff r4 primary S=1** (pad, copy, range, head q.9; CPU) | 0.463 [0.407, 0.520] | 0.733 | 0.68 | 26.4 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.210 [-0.267, -0.153] (11/74) | 0.688 [0.616, 0.761] | 1.000 |
| **diff r4 primary S=2** | 0.527 [0.470, 0.583] | 0.733 | 1.27 | 50.5 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.147 [-0.200, -0.097] (12/56) | 0.782 [0.713, 0.852] | 1.000 |
| diff r4 primary flags S=4 (MPS) | 0.527 [0.470, 0.583] | 0.733 | 1.60 | 66.5 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.147 [-0.200, -0.097] (12/56) | 0.782 [0.713, 0.852] | 1.000 |
| diff r4 exact-length S=1 | 0.450 [0.393, 0.507] | 0.697 | 0.64 | 24.8 | 26.8 | 0.903 | 108 | 298 (2) | 293 | 0 | -0.223 [-0.280, -0.170] (10/77) | 0.668 [0.594, 0.739] | 1.000 |
| diff r4 exact-length S=2 | 0.490 [0.433, 0.547] | 0.697 | 1.27 | 49.3 | 26.8 | 0.903 | 108 | 298 (2) | 293 | 0 | -0.183 [-0.237, -0.133] (10/65) | 0.728 [0.656, 0.798] | 1.000 |
| diff r4 exact-length S=4 | 0.483 [0.427, 0.540] | 0.697 | 1.79 | 75.3 | 26.8 | 0.903 | 108 | 298 (2) | 293 | 0 | -0.190 [-0.243, -0.140] (9/66) | 0.718 [0.647, 0.787] | 1.000 |
| diff r4 copy+appear S=1 | 0.503 [0.447, 0.560] | 0.730 | 0.67 | 26.2 | 28.0 | 0.913 | 99 | – | 286 | 0 | -0.170 [-0.227, -0.117] (16/67) | 0.748 [0.673, 0.824] | 1.000 |
| diff r4 copy+appear S=2 | 0.543 [0.487, 0.600] | 0.730 | 1.16 | 47.6 | 28.0 | 0.913 | 99 | – | 286 | 0 | -0.130 [-0.183, -0.077] (16/55) | 0.807 [0.735, 0.880] | 0.993 |
| diff r4 copy+appear exact-length S=1 | 0.490 [0.433, 0.547] | 0.697 | 0.61 | 24.0 | 26.9 | 0.903 | 118 | 285 (15) | 286 | 0 | -0.183 [-0.240, -0.130] (12/67) | 0.728 [0.653, 0.801] | 1.000 |
| diff r4 copy+appear exact-length S=2 | 0.507 [0.450, 0.563] | 0.697 | 1.15 | 46.5 | 26.9 | 0.903 | 118 | 285 (15) | 286 | 0 | -0.167 [-0.220, -0.117] (11/61) | 0.752 [0.681, 0.823] | 1.000 |
| diff r4 pad, no copy/range S=1 | 0.433 [0.377, 0.490] | 0.733 | 0.68 | 26.4 | 28.0 | 0.913 | 97 | – | 300 | 0 | -0.240 [-0.297, -0.183] (11/83) | 0.644 [0.569, 0.719] | 1.000 |
| diff r4 pad, no copy/range S=2 | 0.480 [0.423, 0.537] | 0.733 | 1.27 | 50.5 | 28.0 | 0.913 | 97 | – | 300 | 0 | -0.193 [-0.250, -0.140] (11/69) | 0.713 [0.640, 0.785] | 1.000 |
| diff r4 pad, no copy/range, exact-length S=1 | 0.417 [0.360, 0.473] | 0.697 | 0.64 | 24.8 | 26.8 | 0.903 | 108 | 298 (2) | 300 | 0 | -0.257 [-0.313, -0.203] (9/86) | 0.619 [0.545, 0.692] | 1.000 |
| diff r4 pad, no copy/range, exact-length S=2 | 0.443 [0.387, 0.500] | 0.697 | 1.27 | 49.3 | 26.8 | 0.903 | 108 | 298 (2) | 300 | 0 | -0.230 [-0.287, -0.177] (8/77) | 0.658 [0.585, 0.730] | 1.000 |
| diff r4 ckpt, round-3 decoder S=1 | 0.397 [0.340, 0.453] | 0.723 | 0.68 | 26.4 | 28.0 | 0.920 | 97 | – | 300 | 0 | -0.277 [-0.337, -0.220] (11/94) | 0.589 [0.514, 0.665] | 1.000 |
| diff r4 ckpt, round-3 decoder S=2 | 0.413 [0.357, 0.470] | 0.723 | 1.20 | 48.6 | 28.0 | 0.920 | 97 | – | 300 | 0 | -0.260 [-0.320, -0.203] (11/89) | 0.614 [0.538, 0.688] | 1.000 |
| diff r3 ckpt, round-3 decoder S=1 (round-3 primary config) | 0.377 [0.323, 0.433] | 0.733 | 0.73 | 21.8 | 23.2 | 0.880 | 82 | – | 300 | 0 | -0.297 [-0.357, -0.240] (8/97) | 0.559 [0.485, 0.634] | 1.000 |
| diff r3 ckpt, round-3 decoder S=2 | 0.403 [0.347, 0.460] | 0.733 | 1.31 | 39.9 | 23.2 | 0.880 | 82 | – | 300 | 0 | -0.270 [-0.327, -0.213] (9/90) | 0.599 [0.524, 0.674] | 1.000 |
| diff r3 ckpt, contig copy+range S=1 | 0.413 [0.357, 0.470] | 0.740 | 0.73 | 21.8 | 23.2 | 0.880 | 82 | – | 293 | 0 | -0.260 [-0.320, -0.203] (10/88) | 0.614 [0.538, 0.688] | 1.000 |
| diff r3 ckpt, contig copy+range S=2 | 0.443 [0.387, 0.500] | 0.740 | 1.31 | 39.9 | 23.2 | 0.880 | 82 | – | 293 | 0 | -0.230 [-0.290, -0.173] (13/82) | 0.658 [0.581, 0.734] | 1.000 |
| diff r3 ckpt, contig copy+appear S=1 | 0.453 [0.397, 0.510] | 0.727 | 0.72 | 21.7 | 23.2 | 0.880 | 84 | – | 286 | 0 | -0.220 [-0.277, -0.167] (10/76) | 0.673 [0.600, 0.746] | 1.000 |
| diff r3 ckpt, contig copy+appear S=2 | 0.460 [0.403, 0.517] | 0.727 | 1.22 | 37.6 | 23.2 | 0.880 | 84 | – | 286 | 0 | -0.213 [-0.270, -0.160] (12/76) | 0.683 [0.608, 0.758] | 1.000 |
| POST-HOC diff primary flags + score norm S=1 | 0.460 [0.403, 0.517] | 0.733 | 0.68 | 26.4 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.213 [-0.267, -0.160] (10/74) | 0.683 [0.611, 0.756] | 1.000 |
| POST-HOC diff primary flags + score norm S=2 | 0.520 [0.463, 0.577] | 0.733 | 1.27 | 50.5 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.153 [-0.207, -0.103] (13/59) | 0.772 [0.700, 0.844] | 1.000 |
| POST-HOC diff primary flags + fill iter S=2 | 0.473 [0.417, 0.530] | 0.733 | 0.96 | 39.8 | 28.0 | 0.913 | 97 | – | 293 | 0 | -0.200 [-0.253, -0.147] (11/71) | 0.703 [0.631, 0.776] | 1.000 |
| UPPER BOUND diff primary flags, ORACLE length S=1 | 0.600 [0.543, 0.657] | 0.870 | 0.62 | 20.9 | 22.8 | 1.000 | 114 | – | 293 | 0 | -0.073 [-0.143, -0.003] (45/67) | 0.891 [0.797, 0.994] | 0.579 |
| UPPER BOUND diff primary flags, ORACLE length S=2 | 0.663 [0.610, 0.717] | 0.870 | 1.13 | 39.4 | 22.8 | 1.000 | 114 | – | 293 | 0 | -0.010 [-0.073, 0.053] (47/50) | 0.985 [0.893, 1.086] | 0.035 |

- MPS vs CPU, primary config S=1: identical text and forward count on 300/300 rows.
- MPS vs CPU, primary config S=2: identical text and forward count on 300/300 rows.

### heldout_fresh: where the rows are lost (output-based, first failing stage; same rule for both arms)

| arm | exact | parse fail | refusal-vs-call wrong | tool names wrong | #calls / key set wrong | structure right, value wrong | refusal decision correct (false refusals / false calls) | wrong values (str / num) | with repetition | gold value not a query substring |
|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 202 | 0 | 54 | 16 | 4 | 24 | 246/300 (14 / 40) | 26 (22 / 4) | 0 | 9 |
| constrained AR copy_range | 202 | 0 | 54 | 16 | 4 | 24 | 246/300 (14 / 40) | 26 (22 / 4) | 0 | 10 |
| diff primary S=1 | 139 | 0 | 61 | 19 | 11 | 70 | 239/300 (29 / 32) | 96 (77 / 19) | 3 | 12 |
| diff primary S=2 | 158 | 0 | 61 | 19 | 11 | 51 | 239/300 (29 / 32) | 65 (59 / 6) | 2 | 10 |
| diff exact-length S=1 | 135 | 0 | 60 | 31 | 19 | 55 | 240/300 (23 / 37) | 71 (57 / 14) | 0 | 5 |
| diff exact-length S=2 | 147 | 0 | 60 | 31 | 19 | 43 | 240/300 (23 / 37) | 53 (48 / 5) | 0 | 3 |
| diff pad no copy/range S=2 | 144 | 0 | 61 | 19 | 13 | 63 | 239/300 (29 / 32) | 86 (78 / 8) | 31 | 9 |
| diff r3 ckpt r3 decoder S=2 | 121 | 0 | 57 | 23 | 20 | 79 | 243/300 (19 / 38) | 107 (88 / 19) | 51 | 16 |
| diff r3 ckpt contig copy+range S=2 | 133 | 0 | 57 | 21 | 26 | 63 | 243/300 (19 / 38) | 76 (61 / 15) | 6 | 11 |
| POST-HOC diff primary flags + score norm S=1 | 138 | 0 | 61 | 19 | 11 | 71 | 239/300 (29 / 32) | 99 (80 / 19) | 3 | 13 |
| POST-HOC diff primary flags + score norm S=2 | 156 | 0 | 61 | 19 | 11 | 53 | 239/300 (29 / 32) | 70 (64 / 6) | 2 | 9 |
| POST-HOC diff primary flags + fill iter S=2 | 142 | 0 | 61 | 19 | 11 | 67 | 239/300 (29 / 32) | 85 (69 / 16) | 3 | 11 |
| UPPER BOUND diff primary flags, ORACLE length S=1 | 180 | 0 | 23 | 16 | 10 | 71 | 277/300 (23 / 0) | 97 (77 / 20) | 3 | 12 |
| UPPER BOUND diff primary flags, ORACLE length S=2 | 199 | 0 | 23 | 16 | 10 | 52 | 277/300 (23 / 0) | 67 (61 / 6) | 2 | 11 |

### heldout_fresh per category (exact)

| group | n | AR base | AR copy_range | diff S=2 | diff S=1 | diff exact-len S=2 | r3 ckpt r3 dec S=2 | paired diff diff S=2 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|
| invalid | 18 | 0.056 | 0.056 | 0.278 | 0.278 | 0.278 | 0.222 | +0.222 [0.056, 0.444] |
| irrelevant | 30 | 0.833 | 0.833 | 0.800 | 0.800 | 0.733 | 0.733 | -0.033 [-0.100, 0.000] |
| missing | 36 | 0.528 | 0.528 | 0.667 | 0.667 | 0.611 | 0.611 | +0.139 [0.028, 0.250] |
| negation | 30 | 0.967 | 0.967 | 0.967 | 0.967 | 0.933 | 0.933 | +0.000 [0.000, 0.000] |
| parallel | 18 | 0.778 | 0.778 | 0.333 | 0.167 | 0.500 | 0.278 | -0.444 [-0.667, -0.222] |
| positive | 168 | 0.679 | 0.679 | 0.417 | 0.321 | 0.363 | 0.238 | -0.262 [-0.333, -0.190] |

### heldout_fresh per environment (exact)

| group | n | AR base | AR copy_range | diff S=2 | diff S=1 | diff exact-len S=2 | r3 ckpt r3 dec S=2 | paired diff diff S=2 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|
| data_capture | 50 | 0.560 | 0.540 | 0.400 | 0.300 | 0.360 | 0.320 | -0.140 [-0.260, -0.020] |
| kitchen_appliance | 50 | 0.660 | 0.660 | 0.620 | 0.520 | 0.560 | 0.360 | -0.040 [-0.160, 0.080] |
| media_player | 50 | 0.720 | 0.720 | 0.580 | 0.540 | 0.600 | 0.440 | -0.140 [-0.240, -0.060] |
| productivity | 50 | 0.580 | 0.600 | 0.280 | 0.260 | 0.280 | 0.240 | -0.320 [-0.460, -0.180] |
| smart_home | 50 | 0.740 | 0.740 | 0.600 | 0.520 | 0.480 | 0.420 | -0.140 [-0.260, -0.020] |
| wearable | 50 | 0.780 | 0.780 | 0.680 | 0.640 | 0.660 | 0.640 | -0.100 [-0.220, 0.020] |

### heldout_fresh: rows whose gold value is not a verbatim query span (`value_not_in_query`, task C) vs the rest

| arm | flagged rows (20): exact | in-language (diffusion grammar) | other 280 rows: exact | all 300 |
|---|---|---|---|---|
| AR base | 4/20 (0.200) | – | 0.707 | 0.673 |
| AR copy_range | 3/20 (0.150) | – | 0.711 | 0.673 |
| diff S=2 | 1/20 (0.050) | 13/20 | 0.561 | 0.527 |
| diff S=1 | 0/20 (0.000) | 13/20 | 0.496 | 0.463 |
| diff exact-len S=2 | 1/20 (0.050) | 13/20 | 0.521 | 0.490 |
| r3 ckpt r3 dec S=2 | 1/20 (0.050) | 20/20 | 0.429 | 0.403 |
| AR copy_appear | 2/20 (0.100) | – | 0.714 | 0.673 |
| diff copy+appear S=2 | 0/20 (0.000) | 6/20 | 0.582 | 0.543 |
| diff pad no copy/range S=2 | 1/20 (0.050) | 20/20 | 0.511 | 0.480 |

### heldout_clean: paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.703 [0.650, 0.753] | 0.773 | 6.72 incl. prefill (5.72 decode) | – | – | – | – | – | – | 0 | -0.007 [-0.020, 0.007] (1/3) | 0.991 [0.971, 1.009] | 0.000 |
| constrained AR copy_range | 0.710 [0.657, 0.760] | 0.770 | 5.63 incl. prefill (4.63 decode) | – | – | – | – | – | – | 0 | – | – | – |
| diff r4 primary flags S=1 | 0.520 [0.463, 0.577] | 0.767 | 0.69 | 24.2 | 25.7 | 0.927 | 93 | – | 300 | 0 | -0.190 [-0.250, -0.130] (19/76) | 0.732 [0.657, 0.810] | 1.000 |
| diff r4 primary flags S=2 | 0.563 [0.510, 0.620] | 0.767 | 1.29 | 46.6 | 25.7 | 0.927 | 93 | – | 300 | 0 | -0.147 [-0.203, -0.090] (18/62) | 0.793 [0.721, 0.868] | 0.997 |
| diff r4 exact-length S=1 | 0.510 [0.453, 0.567] | 0.757 | 0.64 | 22.4 | 24.5 | 0.907 | 107 | 298 (2) | 300 | 0 | -0.200 [-0.253, -0.147] (12/72) | 0.718 [0.649, 0.789] | 1.000 |
| diff r4 exact-length S=2 | 0.530 [0.473, 0.587] | 0.757 | 1.26 | 44.4 | 24.5 | 0.907 | 107 | 298 (2) | 300 | 0 | -0.180 [-0.237, -0.127] (13/67) | 0.746 [0.676, 0.817] | 1.000 |

### gold: paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.766 [0.703, 0.823] | 0.849 | 6.43 incl. prefill (5.43 decode) | – | – | – | – | – | – | 0 | -0.005 [-0.016, 0.000] (0/1) | 0.993 [0.979, 1.000] | 0.000 |
| constrained AR copy_range | 0.771 [0.708, 0.828] | 0.849 | 5.55 incl. prefill (4.55 decode) | – | – | – | – | – | – | 0 | – | – | – |
| diff r4 primary flags S=1 | 0.651 [0.583, 0.719] | 0.865 | 0.74 | 24.0 | 25.3 | 0.990 | 50 | – | 192 | 0 | -0.120 [-0.188, -0.052] (12/35) | 0.845 [0.762, 0.930] | 0.897 |
| diff r4 primary flags S=2 | 0.698 [0.630, 0.760] | 0.865 | 1.39 | 46.2 | 25.3 | 0.990 | 50 | – | 192 | 0 | -0.073 [-0.135, -0.010] (11/25) | 0.905 [0.829, 0.985] | 0.440 |
| diff r4 exact-length S=1 | 0.677 [0.609, 0.740] | 0.875 | 0.69 | 22.9 | 24.7 | 0.984 | 59 | 192 (0) | 192 | 0 | -0.094 [-0.156, -0.031] (10/28) | 0.878 [0.804, 0.957] | 0.699 |
| diff r4 exact-length S=2 | 0.714 [0.646, 0.776] | 0.875 | 1.36 | 45.4 | 24.7 | 0.984 | 59 | 192 (0) | 192 | 0 | -0.057 [-0.115, 0.000] (10/21) | 0.926 [0.855, 1.000] | 0.238 |

### gold_droidcall: paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.230 [0.175, 0.290] | 0.575 | 9.62 incl. prefill (8.62 decode) | – | – | – | – | – | – | 39 | -0.005 [-0.030, 0.020] (3/4) | 0.979 [0.870, 1.095] | 0.080 |
| constrained AR copy_range | 0.235 [0.175, 0.295] | 0.580 | 7.44 incl. prefill (6.44 decode) | – | – | – | – | – | – | 34 | – | – | – |
| diff r4 primary flags S=1 | 0.005 [0.000, 0.015] | 0.110 | 0.45 | 38.4 | 49.3 | 0.220 | 110 | – | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |
| diff r4 primary flags S=2 | 0.010 [0.000, 0.025] | 0.110 | 0.69 | 58.4 | 49.3 | 0.220 | 110 | – | 75 | 0 | -0.225 [-0.285, -0.170] (0/45) | 0.043 [0.000, 0.108] | 1.000 |
| diff r4 exact-length S=1 | 0.005 [0.000, 0.015] | 0.120 | 0.41 | 35.8 | 46.1 | 0.185 | 118 | 84 (116) | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |
| diff r4 exact-length S=2 | 0.005 [0.000, 0.015] | 0.120 | 0.65 | 56.3 | 46.1 | 0.185 | 118 | 84 (116) | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |

### Engine-calibrated cost (engine_timing.json C(k); prefill excluded both sides; grammar native)

| arm (heldout_fresh, 300 rows) | exact | fwd/row | pos/row | t1b/cpu ms/row | constrained AR copy_range ms/row | speedup t1b/cpu (full-logits 20L / 8L) | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|
| primary S=1 | 0.463 | 0.68 | 26.4 | 31.0 | 20.8 | 0.67x (0.63 / 0.57) | 0.70x | 0.97x |
| primary S=2 | 0.527 | 1.27 | 50.5 | 59.4 | 20.8 | 0.35x (0.33 / 0.30) | 0.37x | 0.51x |
| exact-length S=1 | 0.450 | 0.64 | 24.8 | 29.1 | 20.8 | 0.72x (0.67 / 0.61) | 0.75x | 1.03x |
| exact-length S=2 | 0.490 | 1.27 | 49.3 | 57.9 | 20.8 | 0.36x (0.34 / 0.31) | 0.38x | 0.52x |
| r3 ckpt r3 decoder S=1 | 0.377 | 0.73 | 21.8 | 25.4 | 20.8 | 0.82x (0.76 / 0.70) | 0.85x | 1.16x |
| r3 ckpt r3 decoder S=2 | 0.403 | 1.31 | 39.9 | 46.6 | 20.8 | 0.45x (0.42 / 0.38) | 0.47x | 0.63x |

### Port timing (r4e_timing.py: CPU 1 thread, process time, batch 1, prompt KV cache, 64 heldout_fresh rows, one process, interleaved)

| arm | exact (64) | fwd/row | ms/forward | forward ms/row (prefill excluded) | grammar ms/row | build ms/row | fwd+grammar | fwd+grammar+build |
|---|---|---|---|---|---|---|---|---|
| diffusion primary S=1 | 0.469 | 0.69 | 45.4 (L 39.1) | 31.2 | 9.6 | 12.0 | 40.8 | 52.9 |
| diffusion primary S=2 | 0.531 | 1.33 | 43.7 (L 39.8) | 58.1 | 16.9 | 11.7 | 75.0 | 86.7 |
| constrained AR copy_range | 0.641 | 6.31 incl. prefill (5.31 decode) | 24.8 per decode chunk | 132.1 (excl. first chunk 131.5) | 1.6 | 4.5 | 133.8 | 138.3 |
| constrained AR base | 0.641 | 7.53 incl. prefill (6.53 decode) | 21.5 per decode chunk | 137.9 (excl. first chunk 140.2) | 1.8 | 1.2 | 139.7 | 140.9 |

- diffusion S=1 vs constrained AR copy_range: forward-only 4.23x (excl. first chunk 4.21x), incl. grammar 3.27x, incl. grammar + build 2.61x; vs AR base forward-only 4.42x.
- diffusion S=2 vs constrained AR copy_range: forward-only 2.28x (excl. first chunk 2.26x), incl. grammar 1.78x, incl. grammar + build 1.59x; vs AR base forward-only 2.37x.
- prompt prefill 324.4 ms/row (excluded); loadavg start [17.4892578125, 19.40966796875, 20.60791015625] end [14.10205078125, 17.39453125, 19.53564453125].

