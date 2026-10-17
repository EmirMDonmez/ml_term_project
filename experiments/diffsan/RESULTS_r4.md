# Round 4 results: value-constrained diffusion SAN (copy-from-query + numeric range, PAD-slot layout) vs equally-constrained AR, on the fresh held-out set

Written 2026-10-17 by task E, after the runs. The plan is `r4_prereg.md`. It was written and set read-only
(sha256 6aacaa2d...) before any model was run on `heldout_fresh`. The primary was then run and recorded in
`r4_primary.json` before any secondary run.

## 0. Answer

**The pre-registered primary FAILS the 90% bar at S=1 and at S=2.**

| heldout_fresh, 300 rows | diffusion (r4_diff8_pad_s2739, task A default decoder: pad + copy + range, head q=0.9) | constrained AR r2_ar8, same copy + range | bar (0.9 x AR) | ratio [95% CI] | paired diff [95% CI] (only diffusion right / only AR right) | verdict |
|---|---|---|---|---|---|---|
| S=1 | **0.463** [0.407, 0.520], 0.68 fwd/row | 0.673 [0.620, 0.727], 4.75 decode fwd/row | 0.606 | 0.688 [0.616, 0.761] | −0.210 [−0.267, −0.153] (11/74) | **FAIL** |
| S=2 | **0.527** [0.470, 0.583], 1.27 fwd/row | 0.673 | 0.606 | 0.782 [0.713, 0.852] | −0.147 [−0.200, −0.097] (12/56) | **FAIL** |

Statistical tests:
- **Non-inferiority at 0.9**, one-sided bootstrap: p = 1.000 at S=1 and 0.9997 at S=2; Holm-corrected, both 1.000.
- **One-sided exact McNemar** (H1: AR is better): p = 6.4e-13 at S=1 and 3.1e-08 at S=2.
- Both ratio upper bounds (0.76 and 0.85) are below 0.9. No secondary diffusion arm that does not use the oracle
  length gets its CI upper bound past the bar either: copy + appear at S=2 reaches 0.807 [0.735, 0.880].

**What the constraints achieved (the bonus question).** They did move diffusion back toward AR, but not far
enough.

1. **Stutter is gone.** Wrong values with repeated tokens fell from 51 (round-3 checkpoint and decoder, S=2) to 31
   (PAD-slot checkpoint, no value constraints) to **2** (primary).
2. **Diffusion gained on the fresh set.** At S=2, round-3 config 0.403 → PAD-slot checkpoint without constraints
   0.480 → with copy + range **0.527**. The ratio to AR moved from 0.60 to 0.78.
   - The layout and fine-tune give +0.077 and the constraints +0.047.
   - With copy + appear, diffusion reaches 0.543 (ratio 0.807).
3. **AR does not move.** AR base and AR copy_range are both 0.673 on heldout_fresh: one row fixed, one broken.
   The constraints help diffusion only.

**Why it still fails.** Three causes, all output-based, scored by the same rule for both arms (section 3):

- **Value errors.** Diffusion still has 51 call rows with the right structure and a wrong value, against 24 for AR
  (65 wrong values against 26).
  - 59 of the 65 are free strings, and 43 of those 59 are **truncated query spans**. Examples: 'Uptown Funk' →
    'Uptown', 'Thank you, see you Tuesday' → 'Thank', 'renew the parking permit' → 'renew the'.
  - The copy constraint makes the value a legal span, but the PAD boundary comes too early. The mean-field PAD
    score prefers short spans, and `--score norm` does not fix it (post-hoc: 0.520).
- **Structure.** Tool names or key set are wrong in 30 rows for diffusion and 20 for AR. Parallel calls score 0.333
  against 0.778.
- **Refusal decision.** Slightly worse: 239/300 correct for diffusion, 246/300 for AR.
  - Diffusion has 29 false refusals and 32 false calls; AR has 14 and 40.
  - Diffusion is better on invalid (+0.222) and missing (+0.139), and worse on positive (−0.262) and parallel
    (−0.444).

**Only the oracle length clears the bar, and it is not eligible.** With the gold block length (post-hoc upper
bound), S=2 reaches 0.663: ratio 0.985 [0.893, 1.086], non-inferiority p = 0.035. The gold length leaks the
refusal decision and most of the structure: refusal is correct on 277/300 rows with 0 false calls. So
plan/length-head decisions are about half of the gap, and string truncation is the rest.

**Speed at the primary setting.** The PAD-slot canvas is longer, so on the engine diffusion is now **slower than
constrained AR**. Plan L_b is 28.0 on average, and the forwards that run average about 39 positions.

| | S=1 | S=2 |
|---|---|---|
| Engine-calibrated t1b/cpu, 300 rows | **0.67x** (full-logits 0.63 / 0.57) | **0.35x** |
| Engine-calibrated t4native/wall | 0.97x | 0.51x |
| Port, CPU 1 thread, 64 rows, forward only | 4.23x | 2.28x |
| Port, including Python grammar | 3.27x | 1.78x |
| Port, including grammar and automaton build | 2.61x | 1.59x |

Round 3 at S=1 was 0.97x on t1b/cpu. Copy constraints also cut AR forwards from 5.84 to 4.75 decode forwards per
row.

**Pre-registered exact-length variant (task D's recommendation).** It is *worse* on the fresh set: 0.450 at S=1 and
0.490 at S=2. On dev48 it had been better (0.625 / 0.792). Out of distribution, the length head's argmax picks the
wrong structure more often: tool names are right on 0.697 of rows against 0.733. It is better only on gold_env_suite
(0.714 against 0.698), which shares templates with train.

## 1. Primary (from `r4_primary.json`)

| S | diffusion exact [95% CI] | constrained AR copy_range exact [95% CI] | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inferiority p (one-sided, Holm) | McNemar p (AR better) | fwd/row | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **0.463** [0.407, 0.520] | 0.673 [0.620, 0.727] | 0.606 | 0.688 [0.616, 0.761] | -0.210 [-0.267, -0.153] (11/74) | 1.0000 (1.0000) | 6.4e-13 | 0.68 | **FAIL** |
| 2 | **0.527** [0.470, 0.583] | 0.673 [0.620, 0.727] | 0.606 | 0.782 [0.713, 0.852] | -0.147 [-0.200, -0.097] (12/56) | 0.9997 (1.0000) | 3.1e-08 | 1.27 | **FAIL** |

## 2. All tables (generated by `r4e_tables.py`, also in `r4e_tables.md`)

### 2.1 heldout_fresh (300 rows): every arm, paired against constrained AR copy_range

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

## 3. Failure anatomy

### 3.1 heldout_fresh: where the rows are lost (output-based, first failing stage; same rule for both arms)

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

Wrong free-string values, split by how they relate to the gold value:

| run | wrong strings | proper sub-span of gold (truncated) | other | super-span of gold (longer) |
|---|---|---|---|---|
| diffusion S=2 | 59 | **43** | 16 | 0 |
| diffusion S=1 | 77 | 30 | 47 | 0 |
| oracle-length S=2 | 61 | 45 | 16 | 0 |
| AR copy_range | 22 | 6 | 14 | 2 |

Truncation is the dominant diffusion value error, and the oracle length does not remove it.
Email values (`format: email`) are not copy-constrained and still stutter, e.g. 'amaraototototot...'.

### 3.2 heldout_fresh per category (exact)

| group | n | AR base | AR copy_range | diff S=2 | diff S=1 | diff exact-len S=2 | r3 ckpt r3 dec S=2 | paired diff diff S=2 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|
| invalid | 18 | 0.056 | 0.056 | 0.278 | 0.278 | 0.278 | 0.222 | +0.222 [0.056, 0.444] |
| irrelevant | 30 | 0.833 | 0.833 | 0.800 | 0.800 | 0.733 | 0.733 | -0.033 [-0.100, 0.000] |
| missing | 36 | 0.528 | 0.528 | 0.667 | 0.667 | 0.611 | 0.611 | +0.139 [0.028, 0.250] |
| negation | 30 | 0.967 | 0.967 | 0.967 | 0.967 | 0.933 | 0.933 | +0.000 [0.000, 0.000] |
| parallel | 18 | 0.778 | 0.778 | 0.333 | 0.167 | 0.500 | 0.278 | -0.444 [-0.667, -0.222] |
| positive | 168 | 0.679 | 0.679 | 0.417 | 0.321 | 0.363 | 0.238 | -0.262 [-0.333, -0.190] |

### 3.3 heldout_fresh per environment (exact)

| group | n | AR base | AR copy_range | diff S=2 | diff S=1 | diff exact-len S=2 | r3 ckpt r3 dec S=2 | paired diff diff S=2 vs AR copy_range [95% CI] |
|---|---|---|---|---|---|---|---|---|
| data_capture | 50 | 0.560 | 0.540 | 0.400 | 0.300 | 0.360 | 0.320 | -0.140 [-0.260, -0.020] |
| kitchen_appliance | 50 | 0.660 | 0.660 | 0.620 | 0.520 | 0.560 | 0.360 | -0.040 [-0.160, 0.080] |
| media_player | 50 | 0.720 | 0.720 | 0.580 | 0.540 | 0.600 | 0.440 | -0.140 [-0.240, -0.060] |
| productivity | 50 | 0.580 | 0.600 | 0.280 | 0.260 | 0.280 | 0.240 | -0.320 [-0.460, -0.180] |
| smart_home | 50 | 0.740 | 0.740 | 0.600 | 0.520 | 0.480 | 0.420 | -0.140 [-0.260, -0.020] |
| wearable | 50 | 0.780 | 0.780 | 0.680 | 0.640 | 0.660 | 0.640 | -0.100 [-0.220, 0.020] |

### 3.4 heldout_fresh: rows whose gold value is not a verbatim query span (`value_not_in_query`, task C) vs the rest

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

### 3.5 Other splits

#### heldout_clean: paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.703 [0.650, 0.753] | 0.773 | 6.72 incl. prefill (5.72 decode) | – | – | – | – | – | – | 0 | -0.007 [-0.020, 0.007] (1/3) | 0.991 [0.971, 1.009] | 0.000 |
| constrained AR copy_range | 0.710 [0.657, 0.760] | 0.770 | 5.63 incl. prefill (4.63 decode) | – | – | – | – | – | – | 0 | – | – | – |
| diff r4 primary flags S=1 | 0.520 [0.463, 0.577] | 0.767 | 0.69 | 24.2 | 25.7 | 0.927 | 93 | – | 300 | 0 | -0.190 [-0.250, -0.130] (19/76) | 0.732 [0.657, 0.810] | 1.000 |
| diff r4 primary flags S=2 | 0.563 [0.510, 0.620] | 0.767 | 1.29 | 46.6 | 25.7 | 0.927 | 93 | – | 300 | 0 | -0.147 [-0.203, -0.090] (18/62) | 0.793 [0.721, 0.868] | 0.997 |
| diff r4 exact-length S=1 | 0.510 [0.453, 0.567] | 0.757 | 0.64 | 22.4 | 24.5 | 0.907 | 107 | 298 (2) | 300 | 0 | -0.200 [-0.253, -0.147] (12/72) | 0.718 [0.649, 0.789] | 1.000 |
| diff r4 exact-length S=2 | 0.530 [0.473, 0.587] | 0.757 | 1.26 | 44.4 | 24.5 | 0.907 | 107 | 298 (2) | 300 | 0 | -0.180 [-0.237, -0.127] (13/67) | 0.746 [0.676, 0.817] | 1.000 |

#### gold_env_suite (192 rows, shares templates with train): paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.766 [0.703, 0.823] | 0.849 | 6.43 incl. prefill (5.43 decode) | – | – | – | – | – | – | 0 | -0.005 [-0.016, 0.000] (0/1) | 0.993 [0.979, 1.000] | 0.000 |
| constrained AR copy_range | 0.771 [0.708, 0.828] | 0.849 | 5.55 incl. prefill (4.55 decode) | – | – | – | – | – | – | 0 | – | – | – |
| diff r4 primary flags S=1 | 0.651 [0.583, 0.719] | 0.865 | 0.74 | 24.0 | 25.3 | 0.990 | 50 | – | 192 | 0 | -0.120 [-0.188, -0.052] (12/35) | 0.845 [0.762, 0.930] | 0.897 |
| diff r4 primary flags S=2 | 0.698 [0.630, 0.760] | 0.865 | 1.39 | 46.2 | 25.3 | 0.990 | 50 | – | 192 | 0 | -0.073 [-0.135, -0.010] (11/25) | 0.905 [0.829, 0.985] | 0.440 |
| diff r4 exact-length S=1 | 0.677 [0.609, 0.740] | 0.875 | 0.69 | 22.9 | 24.7 | 0.984 | 59 | 192 (0) | 192 | 0 | -0.094 [-0.156, -0.031] (10/28) | 0.878 [0.804, 0.957] | 0.699 |
| diff r4 exact-length S=2 | 0.714 [0.646, 0.776] | 0.875 | 1.36 | 45.4 | 24.7 | 0.984 | 59 | 192 (0) | 192 | 0 | -0.057 [-0.115, 0.000] (10/21) | 0.926 [0.855, 1.000] | 0.238 |

#### gold_droidcall (200 rows, out of distribution, max_calls 4): paired against constrained AR copy_range

| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| constrained AR base | 0.230 [0.175, 0.290] | 0.575 | 9.62 incl. prefill (8.62 decode) | – | – | – | – | – | – | 39 | -0.005 [-0.030, 0.020] (3/4) | 0.979 [0.870, 1.095] | 0.080 |
| constrained AR copy_range | 0.235 [0.175, 0.295] | 0.580 | 7.44 incl. prefill (6.44 decode) | – | – | – | – | – | – | 34 | – | – | – |
| diff r4 primary flags S=1 | 0.005 [0.000, 0.015] | 0.110 | 0.45 | 38.4 | 49.3 | 0.220 | 110 | – | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |
| diff r4 primary flags S=2 | 0.010 [0.000, 0.025] | 0.110 | 0.69 | 58.4 | 49.3 | 0.220 | 110 | – | 75 | 0 | -0.225 [-0.285, -0.170] (0/45) | 0.043 [0.000, 0.108] | 1.000 |
| diff r4 exact-length S=1 | 0.005 [0.000, 0.015] | 0.120 | 0.41 | 35.8 | 46.1 | 0.185 | 118 | 84 (116) | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |
| diff r4 exact-length S=2 | 0.005 [0.000, 0.015] | 0.120 | 0.65 | 56.3 | 46.1 | 0.185 | 118 | 84 (116) | 75 | 0 | -0.230 [-0.290, -0.175] (0/46) | 0.021 [0.000, 0.070] | 1.000 |

### 3.6 Speed: engine-calibrated cost (engine_timing.json C(k); prefill excluded both sides; grammar native)

| arm (heldout_fresh, 300 rows) | exact | fwd/row | pos/row | t1b/cpu ms/row | constrained AR copy_range ms/row | speedup t1b/cpu (full-logits 20L / 8L) | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|
| primary S=1 | 0.463 | 0.68 | 26.4 | 31.0 | 20.8 | 0.67x (0.63 / 0.57) | 0.70x | 0.97x |
| primary S=2 | 0.527 | 1.27 | 50.5 | 59.4 | 20.8 | 0.35x (0.33 / 0.30) | 0.37x | 0.51x |
| exact-length S=1 | 0.450 | 0.64 | 24.8 | 29.1 | 20.8 | 0.72x (0.67 / 0.61) | 0.75x | 1.03x |
| exact-length S=2 | 0.490 | 1.27 | 49.3 | 57.9 | 20.8 | 0.36x (0.34 / 0.31) | 0.38x | 0.52x |
| r3 ckpt r3 decoder S=1 | 0.377 | 0.73 | 21.8 | 25.4 | 20.8 | 0.82x (0.76 / 0.70) | 0.85x | 1.16x |
| r3 ckpt r3 decoder S=2 | 0.403 | 1.31 | 39.9 | 46.6 | 20.8 | 0.45x (0.42 / 0.38) | 0.47x | 0.63x |

### 3.7 Speed: port timing (r4e_timing.py: CPU 1 thread, process time, batch 1, prompt KV cache, 64 heldout_fresh rows, one process, interleaved)

| arm | exact (64) | fwd/row | ms/forward | forward ms/row (prefill excluded) | grammar ms/row | build ms/row | fwd+grammar | fwd+grammar+build |
|---|---|---|---|---|---|---|---|---|
| diffusion primary S=1 | 0.469 | 0.69 | 45.4 (L 39.1) | 31.2 | 9.6 | 12.0 | 40.8 | 52.9 |
| diffusion primary S=2 | 0.531 | 1.33 | 43.7 (L 39.8) | 58.1 | 16.9 | 11.7 | 75.0 | 86.7 |
| constrained AR copy_range | 0.641 | 6.31 incl. prefill (5.31 decode) | 24.8 per decode chunk | 132.1 (excl. first chunk 131.5) | 1.6 | 4.5 | 133.8 | 138.3 |
| constrained AR base | 0.641 | 7.53 incl. prefill (6.53 decode) | 21.5 per decode chunk | 137.9 (excl. first chunk 140.2) | 1.8 | 1.2 | 139.7 | 140.9 |

- diffusion S=1 vs constrained AR copy_range: forward-only 4.23x (excl. first chunk 4.21x), incl. grammar 3.27x, incl. grammar + build 2.61x; vs AR base forward-only 4.42x.
- diffusion S=2 vs constrained AR copy_range: forward-only 2.28x (excl. first chunk 2.26x), incl. grammar 1.78x, incl. grammar + build 1.59x; vs AR base forward-only 2.37x.
- prompt prefill 324.4 ms/row (excluded); loadavg start [17.4892578125, 19.40966796875, 20.60791015625] end [14.10205078125, 17.39453125, 19.53564453125].


## 4. Reading the secondary results

- **Constraints, on their own:**
  - For the r4 checkpoint at S=2: pad without constraints 0.480 → copy + range 0.527 → copy + appear 0.543.
  - For the round-3 checkpoint with the contig decoder at S=2: 0.403 → 0.443 (copy + range) → 0.460 (copy + appear).
  - AR gains nothing. Copy only removes AR forwards: 5.84 → 4.75 decode forwards per row.
- **PAD-slot fine-tune, on its own:**
  - Same r4 checkpoint, round-3 decoder: 0.413 at S=2.
  - Round-3 checkpoint with the round-3 decoder: 0.403.
  - Task A's pad decoder without value constraints: 0.480.
  - So the layout plus its matching decoder is the larger single step.
- **More forwards do not help.** S=4 equals S=2 (0.527), and exact-length S=4 is 0.483.
- **Post-hoc fill and scoring variants, not pre-registered:**
  - `--score norm`: 0.460 / 0.520.
  - `--fill iter`: 0.473 at S=2.
  - Neither fixes the truncation.
- **Other splits, primary flags:**
  - **heldout_clean:** 0.520 / 0.563 against AR copy_range 0.710. Ratio 0.793 at S=2; round 3 was 0.649.
  - **gold_env_suite** (shares templates with train): 0.651 / 0.698 against 0.771. Ratio 0.905 at S=2, with CI
    [0.829, 0.985] and non-inferiority p = 0.44. On train-like data the point estimate clears 0.9 but is not
    significant. Exact-length at S=2: 0.714, ratio 0.926.
  - **gold_droidcall** (out of distribution, max_calls 4): 0.005 / 0.010 against 0.235.
    - Only 75 of 200 gold rows are in the copy language, because many DroidCall values are not query spans.
    - Length-head coverage is only 0.22.
    - Diffusion does not transfer here.
- **value_not_in_query rows** (20, task C), at S=2:
  - Diffusion is exact on 1 of 20, AR copy_range on 3 of 20, AR base on 4 of 20.
  - 13 of the 20 golds are in the diffusion copy + range language; that ceiling falls to 6 of 20 with appear.
  - These rows cost diffusion about 0.03 of the 300-row mean.
  - On the other 280 rows the S=2 ratio is about the same: 0.561 / 0.711 = 0.79. **The verdict does not depend on
    them.**

## 5. What was run (exact, in order)

1. **Smoke runs on dev**, 48 rows, before the pre-registration. Tags `r4e_smoke_dev48`, `r4e_smoke_dev48b`,
   `r4e_smoke_dev48_cpu` and `r4e_smoke_dev48_exact`, MPS and CPU. MPS and CPU texts were identical on 48/48 rows.
2. **Code change before the pre-registration.** `--len-mode exact` was added to `r4_decode.py` and `r4_eval.py`
   (`make_decoder` / `_lengths` / `decode_row_cached4`; `RowDecoder4(exact=True)` forces EOS at position L−1).
   With the default flags the dev48 texts and forward counts were identical before and after the edit.
   Pre-edit copies are in the session scratchpad.
3. **`r4_prereg.md` written and set read-only.**
4. **Primary.** Run concurrently on CPU:
   - `../../.venv-torch/bin/python r4_eval.py --ckpt ckpt/r4_diff8_pad_s2739.pt --rows-file ../../data_dl/diffsan/heldout_fresh.jsonl --split heldout_fresh --steps 1,2 --tag r4e_primary_fresh --log-tag E-primary`
     (CPU, 4 threads)
   - `python3 r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --rows-file ../../data_dl/diffsan/heldout_fresh.jsonl --cfg copy_range --threads 1 --tag r4e_car_fresh --log-tag r4:E-primary`

   Then `r4e_stats.py` produced `r4_primary.json` and results.jsonl kind `r4_primary`, logged in progress.log as
   `[r4:E-primary]`.
5. **Secondary grid.**
   - `r4e_secondary.sh diff`: only its first command ran (`r4e_fresh_head_mps`). The chain was then stopped and
     continued as `r4e_secondary2.sh fresh` on MPS, strictly sequential, with the same commands.
   - `r4e_secondary2.sh splits`: heldout_clean, gold and gold_droidcall on CPU with 4 threads instead of MPS, so
     that it could run alongside the fresh chain.
   - `r4e_secondary.sh ar`: CPU, 1 thread.
   - heldout_clean AR numbers are task B's files (`eval_r4b_car_hc_{base,copy_range}`), not re-run.
6. **Post-hoc** (`r4e_posthoc.sh`, MPS, not pre-registered): `--score norm`, `--len-mode oracle` and `--fill iter`.
7. **Port timing.** `r4e_timing.py`, 64 rows, run alone among our jobs. A 4-row smoke run preceded it and was not
   recorded.
   - Timing texts equal the batch-eval texts on 64/64 rows for diffusion S=1, S=2 and AR.
   - Load: load average 14–20, from another user's processes (about 800% CPU). Process time limits the effect, but
     the absolute ms are noisier than in round 3. The prompt prefill was 324 ms against 252 ms in round 3.
8. **Engine cost.** `r4e_cost.py`, called from `r4e_tables.py`, writes results.jsonl kind `r4_engine_cost`.
   - Reproduction check: on the round-3 primary file it gives 22.7 ms/row, AR 22.0, 0.97x, t2 1.05x and t4native
     1.41x, the same as `RESULTS_r3.md`.
   - Then `r4e_tables.py` writes `r4e_tables.md` and `r4e_tables.json`.

**MPS use.** One MPS job at a time, after task D's training had finished. Nothing in `needle/`, `dust/` or
`constrained.py` was modified.

**Deviations from `r4_prereg.md`:**
- The secondary chain was split, as in item 5. The commands did not change; the other splits ran on CPU.
- Timing has an extra arm, constrained AR base.
- Three post-hoc arms were added and are labelled as such. None of them affects the verdict.

## 6. Files

All in `experiments/diffsan/`:

| file | contents |
|---|---|
| `r4_prereg.md` | the pre-registration (read-only) |
| `r4_primary.json` | the primary result and its statistics |
| `eval_r4_r4e_primary_fresh_S{1,2}.json`, `eval_r4e_car_fresh_copy_range_SNone.json` | primary per-row files |
| `eval_r4_r4e_fresh_*`, `eval_r4_r4e_{heldout_clean,gold,gold_droidcall}_{head,exact}_S*.json` | secondary diffusion files |
| `eval_r4e_car_fresh2_*`, `eval_r4e_car_gold_*`, `eval_r4e_car_dc_*` | secondary AR files |
| `r4e_stats.py` | paired bootstrap statistics, non-inferiority test, McNemar |
| `r4e_report.py` | error stages, value anatomy, refusal decisions |
| `r4e_cost.py` | engine-calibrated cost |
| `r4e_timing.py` → `r4_timing.json` | same-process port timing |
| `r4e_tables.py` → `r4e_tables.md` / `.json` | all tables |
| `r4e_secondary.sh`, `r4e_secondary2.sh`, `r4e_posthoc.sh` | run scripts; logs in the matching `*.out` |
| `r4e_primary_{diff,car}.out` | primary run logs |
| results.jsonl | kinds `r4_eval`, `eval` (round r4), `r4_primary`, `r4_timing`, `r4_engine_cost` |
| progress.log | tags `[r4:E-primary]`, `[r4:E-sec]`, `[r4:E-posthoc]`, `[r4:E-timing]`, `[r4:E-cost]`, `[r4:E-smoke]` |

## 7. Task F adversarial review (added after task E; nothing above was changed)

Checks (all pass; no number above changes):
- **Prompt-only constraints.** `r4_decode` derives every value set from `query_of_prompt(prompt_ids)` + the tool schemas; gold enters only through `--len-mode oracle` (labelled upper bound), the in-language ceiling and scoring. `r4_constraints.py` (AR) calls the same `copy_spans` / `RangeDFA` / `number_candidates` with the same `Opts(copy=True, num_mode='range')`. AR may additionally use the in-context tokenization and merged exit pieces; that is extra freedom for the comparator only (test_r4: isolated == in-context tokenization 107/107).
- **Prereg order.** `r4_prereg.md` mtime 12:39:19, read-only, sha256 6aacaa2d... = hash recorded in `r4_primary.json`; data / ckpt / code hashes in the prereg match the files now. First model run on heldout_fresh logged 12:39:29 (`[r4:E-primary]`); every earlier heldout_fresh mention in progress.log is task C's build line or task B's "fresh untouched" line. `r4_primary.json` (12:45:08) predates the first secondary line (12:45:34).
- **Scoring.** Independent re-scorer (parse + casefold set comparison against the gold in heldout_fresh.jsonl) agrees with `evaluate.score` on 300/300 rows for diffusion S=1, S=2, AR copy_range and AR base; the 20 `value_not_in_query` rows are scored identically for both arms. Bootstrap stats in `r4_primary.json` reproduced exactly (seed 0, B=10,000).
- **Disjointness.** 0 exact query overlaps of heldout_fresh with heldout_clean, gold_env_suite, synth_env_prompts, teacher_synth_env (spot check; task C's masked-template / difflib checks stand).
- **Cost.** `r4e_cost.py` uses each row's own `L_b`, `L_fill` and forward count (0 for length-head refusals) and the AR's own chunk list. The engine C(k) is close to linear in k (t1b/cpu: C(8)=9.4, C(28)=32.5, C(56)=66.2 ms), so the cost tracks positions, not forwards; with PAD slots the mean diffusion block is 39.0 positions on rows that run a forward. That is why 0.68 forwards per row (vs 4.75 AR decode forwards) still costs more (0.67x at S=1, 0.35x at S=2). The port-timing speedups (S=1 2.6-4.2x) come from fixed per-call overhead and are not the on-device estimate.

POST-HOC fix attempt for the truncation failure (not pre-registered; `r4f_padbias.py`, `r4f_tune.sh`). At the fill forwards only (structure already fixed by the plan forward), subtract beta from log p(PAD) at the still-masked slot positions. This is a length penalty and uses no gold. beta was tuned on heldout_clean at S=2: beta 0 / 3 / 6 / 12 / 20 / 40 gave 0.563 / 0.570 / 0.587 / **0.603** / 0.580 / 0.480 (beta 0 reproduces task E's 0.563 on MPS). With beta=12 it was then run once on heldout_fresh at S=2 (MPS): **0.533** (primary 0.527). Against AR copy_range that is ratio 0.792 [0.721, 0.861], paired diff -0.140 [-0.193, -0.090] (13/55), non-inferiority p 0.999. The fix did not transfer, so the truncation is not just PAD calibration.

What the constraints did, paired on heldout_fresh (bootstrap 95% CI, discordant rows better / worse):
- diffusion, constraints only (PAD-slot no copy/range -> primary): S=2 +0.047 [0.023, 0.073] (15/1); S=1 +0.030 [0.013, 0.050] (9/0)
- diffusion, round-3 setup -> round-4 primary: S=2 +0.123 [0.080, 0.167] (43/6); S=1 +0.087 [0.050, 0.127] (32/6)
- constrained AR, base -> copy_range: +0.000 [-0.010, 0.010] (1/1)
- ratio to AR: 0.599 (round-3 setup, S=2) -> 0.782 (primary S=2) -> 0.807 (copy+appear S=2, secondary)
