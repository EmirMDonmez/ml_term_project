# Round 5 results: final diffusion SAN vs equally-constrained AR on the new fresh set (heldout_fresh2)

Written 2026-10-17 by task F, after the runs. The plan is `r5_prereg.md`: read-only, sha256 c5933db0..., written
18:20. Hashes of data, checkpoints and code were re-checked at 18:19, before the first run, and all match.

Order of work:
1. The comparator ran first, at 18:19.
2. The diffusion primary ran at 18:22-18:24.
3. `r5_primary.json` was written at 18:24 and set read-only.
4. Then the secondaries ran (18:24-18:37).
5. Then the speed runs: MPS, CPU 1 thread, CPU 4 threads, strictly one at a time with no other job of ours running
   (18:37-19:12).
6. Then the pre-registered CPU repeat under the load rule.

## 0. Answer

**Accuracy: the pre-registered primary FAILS the 90% bar at S=1 and at S=2, by a wider margin than on the
development sets.**

| heldout_fresh2, 300 rows | diffusion `r5_diff8_s4000` (contig, copy+range, head q=0.9) | constrained AR `r2_ar8`, same copy+range | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inf p (Holm) | McNemar p | verdict |
|---|---|---|---|---|---|---|---|---|
| S=1 (`S1`) | **0.330** [0.277, 0.383] | 0.613 [0.557, 0.670] | 0.552 | 0.538 [0.459, 0.619] | -0.283 [-0.343, -0.223] (11/96) | 1.000 (1.000) | 2.2e-18 | **FAIL** |
| S=2 (`S2_rr4-align-l2-smix-fa`) | **0.380** [0.327, 0.433] | 0.613 | 0.552 | 0.620 [0.538, 0.702] | -0.233 [-0.290, -0.177] (13/83) | 1.000 (1.000) | 6.0e-14 | **FAIL** |

**Speed: the pre-registered hardware-dependence claim is SUPPORTED.**
- On the launch-bound Mac GPU (MPS), the selected diffusion decoder is faster than constrained AR at both S.
- On the position-dominated CPU engine, it is slower at both S.
- In our CPU port it is faster at S=1 and slower at S=2.

| claim (64 heldout_fresh2 rows, per-row decode latency, ratio AR / diffusion [95% CI]) | S=1 | S=2 | registered test | verdict |
|---|---|---|---|---|
| **C1** MPS, measured wall (includes Python grammar) | **4.94x** [3.90, 6.11] | **1.92x** [1.49, 2.43] | CI lower bound > 1 | **SUPPORTED at S=1 and S=2** |
| **C2** CPU port, 1 thread, measured wall | **3.16x** [2.62, 3.68] | **0.78x** [0.63, 0.93] | CI lower bound > 1 | **SUPPORTED at S=1; NOT supported at S=2** (diffusion significantly slower) |
| **C3** engine-calibrated CPU, t1b/cpu | **0.67x** [0.57, 0.79] | **0.13x** [0.11, 0.16] | at S=2, CI upper bound < 1 (prediction: < 1 at both S) | **SUPPORTED** (S=2 registered claim; the S=1 prediction holds too) |
| **Hardware dependence**: C1 holds and C3 holds at S=2 | | | both | **SUPPORTED** |

The first CPU runs started at a 1-minute load average above 16: 33.8 for CPU1 and 39.4 for CPU4, from other
processes on the machine. The prereg load rule therefore required one repeat. It ran once the load had fallen to
14.6 for CPU1 and 16.9 for CPU4.

| repeat | S=1 | S=2 |
|---|---|---|
| CPU1 | 3.23x [2.62, 3.85] | 0.81x [0.67, 0.95] |
| CPU4 | 3.01x [2.53, 3.52] | 0.76x [0.64, 0.88] |

Both runs are reported, and the C2 verdict is the same in both.

These speed ratios compare decoders of **very different accuracy**. On these 64 rows, AR is exact on 0.688, diffusion
S=1 on 0.344 and S=2 on 0.469. There is no diffusion operating point here that is both accurate enough and faster on
the engine.

**Why the final test is so much worse than dev.** Three things, in order of size.

1. **The new set is harder for both arms, and much harder for diffusion.**
   - AR: 0.673 (heldout_fresh) → 0.613.
   - Selected diffusion S=2: 0.507 → 0.380.
   - Almost all of the loss is on rows with a gold call:
     - on the 186 call rows, diffusion S=2 scores 0.237 against AR's 0.602;
     - on the 114 refusal rows, they are about level: 0.614 against 0.632.
   - heldout_fresh2 is 300 new hand-written rows with 0 masked-template overlap with training (task C).
   - The selected diffusion model transfers worse to these phrasings than AR does: positive rows 0.244 against
     0.583, parallel 3/18 against 14/18.
2. **Selection optimism and a ranking flip.** The configuration was chosen out of 35 candidates by dev exact (the rule
   allowed this).
   - On heldout_fresh2, two arms that were not selected do better:
     - the round-3 checkpoint with the same rr4 decoder: 0.417, paired +0.037 [0.003, 0.070] over the selected model;
     - the round-4 PAD-layout model, which was ineligible: 0.470 (ratio 0.766).
   - So the round-5 retraining hurt out of distribution, and the PAD layout transfers best.
   - Even the best of them (0.766 [0.684, 0.853]) has its CI upper bound below 0.9.
3. **Structure, not values, dominates.** At S=2, against AR, the first failing stage is:
   - tool names wrong: 34 vs 16;
   - #calls / key set wrong: 24 vs 2;
   - structure right, value wrong: 60 vs 33;
   - refusal-vs-call wrong: 68 vs 65.

   With the oracle (gold) length, S=2 reaches 0.633 (ratio 1.033), but that number is misleading: the length leaks
   the refusal decision (114/114 refusal rows right, 0 false calls). On the 186 call rows even the oracle length
   gives only 0.409 against AR's 0.602.

**What each decoder improvement did on the test set** (paired, S=2, selected checkpoint). Every change is small
and non-negative, and none is close to closing the gap [task G: rerank k=2 is +0.020 [0.000, 0.040] and fwd-all is
+0.010 [-0.007, 0.027], so not every step is significant; k=8, appear and the open+rr4 combination are task-F
additions chosen on this test set, not pre-registered]:
- copy+range constraints: +0.023 [0.007, 0.043]
- truncation fix (open): +0.013 [0.003, 0.027]
- plan reranking k=4: +0.043 [0.017, 0.073]; k=8 adds another +0.017
- open on top of rr4: +0.020 [0.007, 0.037]
- numeric "appear" in place of "range": +0.030
- S=3 in place of S=2: +0.000, plain or with rr4

The value_not_in_query rows do not change the verdict. On the other 280 rows the S=2 ratio is 0.624.

## 1. Primary (from `r5_primary.json`; run exactly as registered)

Commands, from `experiments/diffsan`:
1. `r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_fresh2 --cfg copy_range --threads 1 --tag r5p_car_fresh2 --log-tag r5:E-primary`
   (117 s): exact 0.613, 4.72 decode forwards per row.
2. `r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh2 --configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r5p_primary_fresh2 --ar-ref eval_r5p_car_fresh2_copy_range_SNone.json --log-tag E-primary`
   (122 s).
3. `r5e_primary_stats.py ... --out r5_primary.json` gives the table in section 0.
   - `r5_primary.json` records the prereg sha256.
   - It was written at 18:24:03, before any secondary run (first secondary line 18:24:51), and then set read-only.

Accounting for the primary arms:

| arm | rounds/row | batch rows/row | positions/row | L_b | zero-forward rows | violations | grammar ms/row |
|---|---|---|---|---|---|---|---|
| S1 | 0.77 | 0.77 | 25.2 | 26.3 | 68 | 0 | see `eval_r5_r5p_primary_fresh2_S1.json` |
| S2_rr4 | 1.55 | 3.84 | 125.6 | 26.3 | 68 | 0 | see `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json` |

The 68 zero-forward rows are rows where the length head picks a block length that only fits `[]`. The mean
L_b is 26.3, against a mean gold length of 18.1. Length-head coverage is 0.903.

## 2. Speed (pre-registered claims C1-C3)

Harness `r5_bench.py` via the registered `r5_bench_eval.sh` command:
- The 64 rows are `idx = i*300//64` of heldout_fresh2.
- fp32, 8 layers for both arms, batch 1 per row; the rerank round is one batched forward.
- 1 untimed warm-up pass plus 2 rows, then 5 reps with rotated arm order.
- The table reports the per-row median, then the mean over rows. The bootstrap is over rows.

**Text identity:** on every device and for every arm, the decoded texts and forward counts match the accuracy
files on 64/64 rows, and AR's chunk lists match too. Cross-device texts (MPS vs CPU1, CPU4 vs CPU1) are identical
on 64/64. No rep mismatches.

| run | arm | exact (64) | fwd/row | pos/row | decode ms/row (p50 / p90) | forward | grammar | expand | build | prefill | measured ratio vs AR [95% CI] | engine t1b/cpu | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MPS | car copy_range | 0.688 | 5.52 | 14.8 | 528.7 (429.1 / 1095.8) | 525.9 | 1.9 | 0.0 | 5.1 | 114.6 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| MPS | diff S1 | 0.344 | 0.75 | 24.7 | 107.0 (95.2 / 155.5) | 69.0 | 36.2 | 0.0 | 7.2 | 120.3 | **4.94x [3.90, 6.11]** (forward-only 7.62x, incl. build 4.67x) | 28.9 ms (0.67x [0.57, 0.79]) | 0.70x [0.59, 0.82] | 0.97x [0.81, 1.13] |
| MPS | diff S2_rr4 | 0.469 | 1.50 | 123.1 | 275.7 (233.6 / 436.5) | 143.8 | 125.7 | 1.9 | 7.2 | 117.8 | **1.92x [1.49, 2.43]** (forward-only 3.66x, incl. build 1.89x) | 144.8 ms (0.13x [0.11, 0.16]) | 0.14x [0.12, 0.17] | 0.21x [0.17, 0.24] |
| CPU 1 thread | car copy_range | 0.688 | 5.52 | 14.8 | 139.9 (110.8 / 347.6) | 137.6 | 1.8 | 0.0 | 5.2 | 360.5 | – | | | |
| CPU 1 thread | diff S1 | 0.344 | 0.75 | 24.7 | 44.3 (40.2 / 86.4) | 32.2 | 11.3 | 0.0 | 7.4 | 365.0 | **3.16x [2.62, 3.68]** (cpu-time 3.07x, forward-only 4.28x, incl. build 2.80x) | same as MPS row | | |
| CPU 1 thread | diff S2_rr4 | 0.469 | 1.50 | 123.1 | 179.2 (150.8 / 334.7) | 120.2 | 54.7 | 1.6 | 8.0 | 355.4 | **0.78x [0.63, 0.93]** (cpu-time 0.79x, forward-only 1.15x, incl. build 0.77x) | same | | |
| CPU 4 threads | car copy_range | 0.688 | 5.52 | 14.8 | 216.7 (139.3 / 518.6) | 214.4 | 1.8 | 0.0 | 4.8 | 618.8 | – | | | |
| CPU 4 threads | diff S1 | 0.344 | 0.75 | 24.7 | 99.9 (70.5 / 259.9) | 61.5 | 34.3 | 0.0 | 11.9 | 623.4 | 2.17x [1.70, 2.67] (forward-only 3.49x) | same | | |
| CPU 4 threads | diff S2_rr4 | 0.469 | 1.50 | 123.1 | 406.5 (302.2 / 1026.9) | 237.8 | 157.1 | 2.8 | 9.6 | 614.8 | 0.53x [0.43, 0.64] (forward-only 0.90x) | same | | |

**CPU repeat (prereg load rule; `r5f_bench_repeat.sh`; texts 64/64 identical to the accuracy files and to MPS).
[Task G correction: only the CPU1 repeat started below 16 (14.6); the CPU4 repeat started at 16.9, so no CPU4 run
meets the load rule. C2 is the 1-thread claim, so no verdict changes.]**

| run | start load (1-min) | arm | decode ms/row (p50 / p90) | forward | grammar | build | prefill | measured ratio vs AR [95% CI] |
|---|---|---|---|---|---|---|---|---|
| CPU 1 thread (repeat) | 14.6 | car copy_range | 133.3 (100.8 / 324.9) | 130.9 | 1.7 | 5.3 | 342.3 | – |
| CPU 1 thread (repeat) | | diff S1 | 41.3 (44.6 / 72.6) | 30.4 | 9.4 | 7.5 | 343.1 | **3.23x [2.62, 3.85]** (cpu-time 3.16x, forward-only 4.30x, incl. build 2.84x) |
| CPU 1 thread (repeat) | | diff S2_rr4 | 164.9 (158.7 / 315.2) | 108.8 | 50.3 | 7.3 | 336.9 | **0.81x [0.67, 0.95]** (cpu-time 0.79x, forward-only 1.20x, incl. build 0.80x) |
| CPU 4 threads (repeat) | 16.9 | car copy_range | 118.0 (91.9 / 282.5) | 116.2 | 1.5 | 4.5 | 246.3 | – |
| CPU 4 threads (repeat) | | diff S1 | 39.2 (37.5 / 80.9) | 27.4 | 11.6 | 6.5 | 245.2 | 3.01x [2.53, 3.52] (forward-only 4.24x) |
| CPU 4 threads (repeat) | | diff S2_rr4 | 156.1 (142.1 / 328.6) | 99.9 | 54.2 | 6.6 | 245.2 | 0.76x [0.64, 0.88] (forward-only 1.16x) |

The first CPU4 run, at load 39, was contended. With the machine quieter, the 4-thread ratios move to the 1-thread
ones: 3.0x at S=1 and 0.76x at S=2. C2 (1 thread) gives the same verdict in both runs.

Reading:
- **MPS (forward-dominated).**
  - Per forward, AR's 5.52 chunks cost 95.4 ms each and the diffusion forwards cost 92-96 ms each, even with the
    rerank batch of about 3.8 canvases. A forward costs the same whatever it holds, so fewer forwards win: 0.75 and
    1.50 rounds per row against 5.52.
  - The prediction from the dev calibration (forwards-equivalent, without grammar) was 6.9x / 3.3x. On these 300 rows
    the model gives 6.46x / 3.11x. Forward-only measured 7.62x / 3.66x.
  - At S=2, Python grammar/Viterbi is 125.7 of 275.7 ms. This is what brings the measured ratio down to 1.92x.
  - [Task G] In absolute terms the MPS port is the SLOWEST device for every arm: one AR step costs 95 ms on MPS
    vs 24 ms on CPU 1 thread (CPU1-repeat time / MPS time: AR 0.25x [0.22, 0.29], S1 0.39x [0.33, 0.46], S2 0.60x
    [0.50, 0.73]; `r5g_review.json`). The MPS regime is dispatch/launch-bound (many tiny kernels per forward, e.g.
    20 Sinkhorn iterations per mHC layer), so it illustrates a forward-count-dominated regime but is not a
    deployment recommendation. Grammar time on MPS (125.7 ms at S=2) is 2.5x the quiet CPU1-repeat grammar time
    (50.3 ms) for the same host code, i.e. inflated by machine load; with the quiet grammar time substituted the MPS
    ratio would be about 6.6x [5.4, 7.9] at S=1 and 2.6x [2.2, 3.2] at S=2 (estimate, not a measurement).
- **CPU port (overhead plus positions).** At 1 thread one AR chunk costs 25 ms and one diffusion canvas round
  43-80 ms. The rerank round costs about 3.8 canvases of positions on CPU. So S=2 rr4 is slower than AR, at 0.78x,
  even in the port. S=1 stays faster, at 3.16x, thanks to the port's fixed per-call overhead.
- **Engine-calibrated (position-dominated, the on-device estimate).** The engine's C(k) is roughly linear in k.
  - Diffusion pays for 24.7 positions per row at S=1 and 123.1 at S=2, against AR's 14.8.
  - The result is 0.67x at S=1 and 0.13x at S=2.
  - On all 300 rows: 0.70x and 0.14x. At the engine's default 4 threads: 1.00x and 0.21x.
- **Load.** Other processes on the machine (not part of this project; e.g. a large Rust build) kept the 1-minute load average at 9-70 on 16 cores.
  - MPS started at 9.1. CPU1 started at 33.8 and CPU4 at 39.4.
  - The CPU runs started above 16, so under the prereg load rule both CPU runs were repeated once (table above),
    at a start load of 14.6 and 16.9.
  - The MPS run is primary for C1 regardless.

## 3. Secondary arms on heldout_fresh2 (all paired against AR copy_range)

Groups:
- P = the registered primary.
- pre = listed in `r5_prereg.md`.
- x = added by task F, not pre-registered.
- UB = upper bound with the gold length, not eligible.

None of these can change the primary verdict. The cost columns are cost models over the 300 rows' decode traces:
- MPS FE = forwards-equivalent model from `r5e_mps_calib.json`, without grammar. B=8 is extrapolated.
- engine = `engine_timing.json` C(k).

| arm | group | exact [95% CI] | ratio vs AR [95% CI] | paired diff (only arm / only AR) | rounds | batch rows | pos/row | MPS FE adv | engine t1b/cpu | t4native |
|---|---|---|---|---|---|---|---|---|---|---|
| AR copy_range (comparator) | P | 0.613 [0.557, 0.670] | – | – | 4.72 decode chunks | | 14.8 (64-row trace) | 1 | 1 | 1 |
| AR base (no new constraints) | pre | 0.613 | 1.000 [0.984, 1.016] | +0.000 (1/1) | 6.02 | | | | | |
| AR copy_appear | x | 0.610 | 0.995 | -0.003 (0/1) | 4.53 | | | | | |
| AR copy_range+vr | x | 0.637 | 1.038 [1.011, 1.070] | +0.023 (7/0) | 4.71 | | | | | |
| **s4000 S1 (primary)** | P | **0.330** | 0.538 [0.459, 0.619] | -0.283 (11/96) | 0.77 | 0.77 | 25.2 | 6.46x | 0.70x | 1.00x |
| **s4000 S2_rr4 (primary)** | P | **0.380** | 0.620 [0.538, 0.702] | -0.233 (13/83) | 1.55 | 3.84 | 125.6 | 3.11x | 0.14x | 0.21x |
| s4000 S1 re-decode | pre | 0.330 (300/300 identical) | | | | | | | | |
| s4000 S2 (plain) | pre | 0.337 | 0.549 [0.471, 0.630] | -0.277 (11/94) | 1.33 | 1.33 | 44.4 | 3.73x | 0.40x | 0.57x |
| s4000 S2_open | pre | 0.350 | 0.571 [0.492, 0.652] | -0.263 (11/90) | 1.33 | 1.33 | 44.4 | 3.73x | 0.40x | 0.57x |
| s4000 S2_open_rr4 | pre | 0.400 | 0.652 [0.571, 0.735] | -0.213 (14/78) | 1.55 | 3.84 | 125.6 | 3.11x | 0.14x | 0.21x |
| r3 ckpt S1 | pre | 0.337 | 0.549 [0.469, 0.631] | -0.277 (11/94) | 0.75 | 0.75 | 23.2 | 6.69x | 0.77x | 1.08x |
| r3 ckpt S2_rr4 | pre | 0.417 | 0.679 [0.599, 0.762] | -0.197 (15/74) | 1.49 | 3.70 | 115.6 | 3.23x | 0.15x | 0.23x |
| r4 PAD reference S=1 | pre | 0.420 | 0.685 [0.599, 0.776] | -0.193 (21/79) | 0.68 | 0.68 | 28.5 | 7.42x | 0.62x | 0.90x |
| **r4 PAD reference S=2** | pre | **0.470** | **0.766 [0.684, 0.853]** | -0.143 (19/62) | 1.28 | 1.28 | 55.0 | 3.92x | 0.32x | 0.47x |
| s4000 S2_rr2 | x | 0.357 | 0.582 | -0.257 (12/89) | 1.55 | 2.32 | 75.6 | 3.12x | 0.23x | 0.34x |
| s4000 S2_rr8 | x | 0.397 | 0.647 [0.566, 0.729] | -0.217 (13/78) | 1.55 | 6.72 | 222.8 | 2.78x | 0.08x | 0.12x |
| s4000 S2_rr4 struct-sig, chain score | x | 0.333 | 0.543 | -0.280 (10/94) | 1.49 | 2.47 | 83.2 | 3.25x | 0.21x | 0.32x |
| s4000 S2_rr4 without fwd-all | x | 0.370 | 0.603 | -0.243 (13/86) | 1.50 | 3.24 | 109.4 | 3.22x | 0.16x | 0.24x |
| s4000 S3 | x | 0.337 | 0.549 | -0.277 (11/94) | 1.62 | 1.62 | 54.8 | 3.06x | 0.32x | 0.46x |
| s4000 S3_rr4 | x | 0.380 | 0.620 | -0.233 (13/83) | 1.82 | 4.11 | 135.4 | 2.66x | 0.13x | 0.20x |
| s4000 S3_open_rr4 | x | 0.390 | 0.636 | -0.223 (14/81) | 1.94 | 4.23 | 139.8 | 2.49x | 0.13x | 0.19x |
| s4000 copy+appear S1 | x | 0.350 | 0.571 | -0.263 (13/92) | 0.77 | 0.77 | 25.1 | 6.48x | 0.71x | 1.00x |
| s4000 copy+appear S2 | x | 0.357 | 0.582 | -0.257 (13/90) | 1.26 | 1.26 | 42.3 | 3.94x | 0.42x | 0.60x |
| s4000 copy+appear S2_rr4 | x | 0.410 | 0.668 [0.586, 0.754] | -0.203 (16/77) | 1.54 | 3.81 | 125.1 | 3.13x | 0.14x | 0.21x |
| s4000 contig, NO copy/range S1 | x | 0.307 | 0.500 | -0.307 (10/102) | 0.77 | 0.77 | 25.2 | 6.46x | 0.70x | 1.00x |
| s4000 contig, NO copy/range S2 | x | 0.313 | 0.511 | -0.300 (10/100) | 1.34 | 1.34 | 44.8 | 3.71x | 0.40x | 0.56x |
| UB s4000 oracle length S1 | UB | 0.597 | 0.973 [0.867, 1.093] | -0.017 (55/60) | 0.62 | 0.62 | 16.2 | 8.19x | 1.11x | 1.56x |
| UB s4000 oracle length S2 | UB | 0.633 | 1.033 [0.925, 1.153] | +0.020 (58/52) | 1.05 | 1.05 | 28.8 | 4.79x | 0.62x | 0.87x |
| UB r4 PAD oracle length S1 | UB | 0.563 | 0.918 [0.811, 1.036] | -0.050 (53/68) | 0.62 | 0.62 | 21.0 | 8.10x | 0.85x | 1.21x |
| UB r4 PAD oracle length S2 | UB | 0.620 | 1.011 [0.907, 1.126] | +0.007 (53/51) | 1.12 | 1.12 | 39.6 | 4.47x | 0.45x | 0.64x |

Comparator cost per row on the 300 rows: MPS FE 5.89 AR-step units; engine t1b/cpu 20.8 ms; t4native 39.8 ms.

**Exact on gold-call rows (186) and refusal rows (114):**

| arm | AR copy_range | s4000 S1 | s4000 S2_rr4 | r3 ckpt S2_rr4 | r4 PAD S2 | UB contig oracle S1 | UB contig oracle S2 | UB PAD oracle S2 |
|---|---|---|---|---|---|---|---|---|
| call rows | 0.602 | 0.156 | 0.237 | 0.296 | 0.344 | 0.349 | 0.409 | 0.387 |
| refusal rows | 0.632 | 0.614 | 0.614 | 0.614 | 0.675 | 1.000 | 1.000 | 1.000 |

The oracle-length parity therefore comes from the leaked refusal decision. On call rows, the diffusion model with the
gold length is still at 0.68 of AR.

**Determinism and cross-implementation checks:** all 300/300 rows, in text and in forward count.
- Primary S1 vs its re-decode.
- Primary S2_rr4 vs its re-decode.
- `r5e_primary` S1 / S2 vs the independent `r4_eval.py --layout contig` path.

## 4. Ablation ladder (paired on the 300 rows; better / worse rows)

| step | exact from -> to | paired diff [95% CI] (better / worse) |
|---|---|---|
| value constraints off -> copy + range (S2 plain) | 0.313 -> 0.337 | +0.023 [0.007, 0.043] (7 / 0) |
| + truncation fix (open) | 0.337 -> 0.350 | +0.013 [0.003, 0.027] (4 / 0) |
| + plan reranking k=2 | 0.337 -> 0.357 | +0.020 [0.000, 0.040] (8 / 2) |
| + plan reranking k=4 (**selected**) | 0.337 -> 0.380 | +0.043 [0.017, 0.073] (16 / 3) |
| k=4 -> k=8 | 0.380 -> 0.397 | +0.017 [0.003, 0.033] (5 / 0) |
| rr4 struct-sig / chain score -> align / mix / fwd-all | 0.333 -> 0.380 | +0.047 [0.020, 0.073] (16 / 2) |
| rr4 fwd-all off -> on | 0.370 -> 0.380 | +0.010 [-0.007, 0.027] (5 / 2) |
| open on top of rr4 | 0.380 -> 0.400 | +0.020 [0.007, 0.037] (6 / 0) |
| S=1 -> S=2 (plain) | 0.330 -> 0.337 | +0.007 [0.000, 0.017] (2 / 0) |
| S=2 -> S=3 (plain / rr4) | 0.337 -> 0.337 / 0.380 -> 0.380 | +0.000 / +0.000 |
| num range -> appear (rr4) | 0.380 -> 0.410 | +0.030 [0.010, 0.053] (10 / 1) |
| retraining: r3 ckpt -> s4000 (rr4) | 0.417 -> 0.380 | **-0.037 [-0.070, -0.003]** (9 / 20) |
| retraining: r3 ckpt -> s4000 (S1) | 0.337 -> 0.330 | -0.007 [-0.040, 0.023] (11 / 13) |
| layout: r4 PAD S2 -> s4000 contig S2_rr4 | 0.470 -> 0.380 | **-0.090 [-0.133, -0.047]** (10 / 37) |
| AR: base -> copy_range | 0.613 -> 0.613 | +0.000 [-0.010, 0.010] (1 / 1) |

The decoder work of round 5 is a consistent positive: the best combination (open+rr4) adds +0.063 over plain S2.
The checkpoint work of round 5 is a negative on the test set. The layout choice of round 5 (contiguous, chosen from
dev and engine cost) is also a negative on the test set.

## 5. Failure anatomy, per category / environment, value_not_in_query

See the tables "Where the rows are lost", "per category", "per environment" and "value_not_in_query" in the appendix
(generated by `r5f_tables.py`). Key points:

- **Where the rows are lost.** First failing stage, S=2 rr4 vs AR, out of 300 rows:
  - refusal-vs-call wrong: 68 vs 65;
  - tool names wrong: 34 vs 16;
  - #calls / key set wrong: 24 vs 2;
  - structure right, value wrong: 60 vs 33.
- **Wrong strings** split into truncated / longer / other:
  - S=2: 22 / 14 / 31. Truncation is no longer the main value error; on heldout_fresh it was 43 of 59 for PAD r4.
  - PAD r4 S2 on fresh2: 44 / 0 / 31. The PAD layout still truncates. The contiguous decoder truncates less, and
    open reduces it further (S2_open_rr4: 14 / 18 / 29), but truncation is not eliminated [task G wording fix].
- **Without copy/range**, 72 wrong values contain repetition (stutter). With the constraints it is 6.
- **Categories.** Diffusion is better on invalid (+0.167, CI includes 0) and much worse on the following (paired diff
  against AR):

  | category | diff |
  |---|---|
  | positive | -0.339 [-0.423, -0.256] |
  | parallel | -0.611 [-0.833, -0.389] |
  | irrelevant | -0.133 [-0.267, -0.033] |

- **Environments.**
  - Every environment is worse than AR. The largest gap is productivity (-0.340), then wearable and smart_home
    (-0.260).
  - media_player is the smallest gap: -0.120, with a CI that includes 0.
- **value_not_in_query (20 rows; 8 out of the copy+range language).**
  - Diffusion S=2 is exact on 1/20 and AR on 3/20.
  - On the other 280 rows the S=2 ratio is 0.624 and the S=1 ratio is 0.541. The verdict does not depend on these rows.

## 6. Dev sets vs the primary set

| arm | heldout_fresh (dev) | heldout_clean (dev) | heldout_fresh2 |
|---|---|---|---|
| constrained AR copy_range | 0.673 | 0.710 | 0.613 |
| s4000 S1 | 0.410 (0.609) | 0.487 (0.685) | 0.330 (0.538) |
| **s4000 S2_rr4 (selected)** | 0.507 (0.752) | 0.567 (0.798) | 0.380 (0.620) |
| s4000 S2 plain | 0.427 (0.634) | 0.507 (0.714) | 0.337 (0.549) |
| s4000 S2_open_rr4 | 0.503 (0.748) | 0.560 (0.789) | 0.400 (0.652) |
| r3 ckpt S2_rr4 | 0.520 (0.772) | 0.547 (0.770) | 0.417 (0.679) |
| r4 PAD S2 (reference) | 0.527 (0.782) | 0.563 (0.793) | 0.470 (0.766) |

- The selection rule chose correctly on dev, by a single row out of 600.
- On the new set the order reversed: PAD > r3 ckpt > s4000. The round-4 reference that "would have won" on dev
  (327/600, but ineligible) is the best arm on heldout_fresh2.
- AR loses 0.06-0.10. The selected diffusion S=2 loses 0.13-0.19, and the r3 checkpoint with rr4 loses 0.10-0.13.
- Only the round-4 PAD model loses about as little as AR (0.06-0.09). The contiguous-layout checkpoints, and most
  of all the round-5 fine-tune, transfer worst to the new hand-written phrasings.

## 7. What was run, and deviations from `r5_prereg.md`

1. **Primary**: exactly the registered commands (section 1). Hashes were re-checked before the run.
2. **Secondary**: `r5f_secondary.sh`, CPU, several processes in parallel (accuracy only; deterministic, and checked
   by re-decodes).
   - Groups `pre_s4000`, `pre_r3`, `pre_pad` and `pre_arbase` are the pre-listed items 1-2.
   - Groups `x_s4000`, `x_appear`, `x_contig`, `x_oracle` and `x_ar` are task-F additions. Each table labels them.
3. **Tables**: `r5f_tables.py` → `r5f_tables.md` / `r5f_tables.json`. Stages, decisions and value anatomy use
   `r4e_report`; string anatomy uses `r5_dev.str_anatomy`; statistics use `r4e_stats.compare`. Costs follow the
   `r5e_select.py` conventions, generalised to S=3.
4. **Speed**: the registered `r5_bench_eval.sh` command. It ran after the primary and all accuracy secondaries had
   finished, with no other job of ours running. Then `r5f_bench_repeat.sh` (load rule).

Deviations:
- **PAD reference log tag.** The registered command was `r4_eval.py ...`. It was run through `r5f_r4wrap.py`, which
  only rewrites the hard-coded `[r4:...]` progress.log prefix to `[r5:...]` and then runs the unchanged
  `r4_eval.py`. `--tag r5f_pad_fresh2` was added, as `--tag` is a required argument.
- **Secondaries in parallel.** The secondaries ran as parallel CPU processes, not one after another. Accuracy does
  not depend on this: re-decodes are 300/300 identical.
- **Upper-bound arms added.** The oracle-length upper bounds and the other task-F arms are not pre-registered and are
  labelled.
- **MPS forwards-equivalent for rr8.** B=8 lies outside the calibration (B ≤ 5), so it is extrapolated linearly
  in B.
- **Speed-ratio CIs.** The forward-only and build-inclusive speed ratios are reported as point values. Only the
  headline measured ratio and the engine ratios have CIs (`r5_bench.py` output).

## 8. Files (all in `experiments/diffsan/`)

| file | contents |
|---|---|
| `r5_primary.json` (read-only) | primary statistics + prereg sha256 |
| `eval_r5p_car_fresh2_copy_range_SNone.json`, `eval_r5_r5p_primary_fresh2_{S1,S2_rr4-align-l2-smix-fa}.json` | primary per-row files |
| `eval_r5_r5f_sec_*`, `eval_r4_r5f_pad_fresh2_S*`, `eval_r5f_car_fresh2_base_SNone.json` | pre-listed secondaries |
| `eval_r5_r5f_x_*`, `eval_r4_r5f_contig_*`, `eval_r4_r5f_pad_oracle_*`, `eval_r5f_xcar_fresh2_*` | task-F additions |
| `r5f_secondary.sh`, `r5f_r4wrap.py`, `r5f_*.out` | secondary run script, log-tag wrapper, logs |
| `r5f_tables.py` → `r5f_tables.md`, `r5f_tables.json` | all accuracy/cost tables |
| `r5_bench_r5e_bench_fresh2_{mps,cpu1,cpu4}.json`, `r5e_bench_fresh2_report.md`, `r5f_bench_eval.out` | speed runs |
| `r5f_bench_repeat.sh`, `r5_bench_r5e_bench_fresh2_rep_{cpu1,cpu4}.json`, `r5e_bench_fresh2_rep_report.md` | CPU repeat (load rule) |
| `PAPER_NUMBERS.md` | numbers for the term paper, rounds 1-5, with sources |
| results.jsonl | kinds `r5_eval`, `r4_eval` (r5f tags), `eval` (r4 car, r5 tags), `r5_bench`, `r5_primary` |
| progress.log | `[r5:E-primary]`, `[r5:E-sec]`, `[r5:E-extra]`, `[r5:E-bench]` |

## 9. Task G: adversarial review of round 5 (2026-10-17 ~19:40)

**Checked and confirmed (no change needed):**
- *Selection was made on dev only, and fixed before heldout_fresh2 was used.* The file times are: selection rule
  17:54:56 (r/o); `r5e_select.md` 18:11:09; prereg 18:17:58 (r/o, sha c5933db0 matches). The first model run on
  heldout_fresh2 was at 18:19:49; `r5_primary.json` was written at 18:24:03 (r/o); the first secondary at 18:24:51;
  the bench at 18:37. Before 18:19 the only heldout_fresh2 lines in progress.log are task C's build and check-gold
  lines. The `r4e_car_fresh2*` records at 12:47 come from split=heldout_fresh; only the tag name is misleading.
  Training code (`r5_train.py`) reads heldout_clean and heldout_fresh only. The selection table follows the
  written rule: 322/600 vs 320/600; PAD is reference only.
- *The primary matches the prereg.* The commands, checkpoint, decoder name and options are as registered. All 16
  registered hashes match now (data, both checkpoints, 13 code/json files). An independent recomputation from the
  per-row files reproduces the exact rates, ratio CIs (seed 0) and discordant counts 11/96 and 13/83, and gives
  McNemar p 2.2e-18 / 6.0e-14.
- *heldout_fresh2 is disjoint.* 300 unique queries and ids, with 0 exact (normalised) query overlap with every
  other jsonl in `data_dl/diffsan` (train pools, synth, teacher, gold suites, heldout_clean, heldout_fresh). Task
  C's masked-template and difflib checks also pass. The category mix is identical to both dev sets (168/36/30/30/18/18),
  so the dev-to-test drop is not a composition effect.
- *Constraints come only from the prompt and are identical across arms.* Both arms build them from
  `query_of_prompt(prompt_ids)` + tools through the same `r4_decode.Opts` (copy, trim_punct, num range, str_cap 16,
  max_calls 2). The bench and eval decoders get only the prompt view (id, tools, prompt_ids). The gold-reading code
  is `oracle_len`, which is used only by the UB arms (and refused by the bench), plus the scorer and check-gold.
- *Rerank cost is counted honestly.* The rerank round is one batched forward of all k candidates; it is timed as
  such on the device, the cache expansion is timed, and engine cost = Σ C(batch × L) (all candidate positions). Bench
  forward counts equal the eval files 64/64.
- *Timing is fair.* Same process, device, fp32, threads, warm-up pass, and compile off for both arms. Prefill code is
  identical and excluded on both sides. AR uses the KV cache with jump-forward; diffusion uses the prompt prefix
  cache. MPS is synchronised before and after decode, and each step's logits go to the host on both arms. Grammar is
  inside decode for both arms. The asymmetries that remain go against diffusion: the per-env AR automaton is cached
  and never charged, the length head and decoder construction are charged to diffusion, and diffusion moves
  B×L×V log-probs to the host.
- PAPER_NUMBERS.md entries were checked against `r5_primary.json`, `r5f_tables.json`, the bench JSONs,
  `r5e_mps_calib.json`, and `r3_primary.json` / `r4_primary.json`. All match except the items corrected below.

**Findings, with what was fixed:**
1. *Load rule (fixed in text).* The CPU4 repeat started at 16.9 > 16, so no CPU4 run meets the rule. Only the CPU1
   repeat (14.6) does. C2 is unaffected.
2. *The MPS "GPU regime" is a dispatch-bound port, not a fast GPU (added).* The MPS port is 2-4x slower than CPU 1
   thread for every arm (table below). On this Mac the fastest device for both models is the CPU. With each arm on
   the CPU (CPU1 repeat), diffusion is 3.23x faster at S=1 and 0.81x (slower) at S=2. C1 is still a valid statement
   about a regime where the cost per forward is flat, and the paper must say so.
3. *Grammar time on MPS is inflated by load (added as a sensitivity estimate).* It is 2.5x the quiet CPU1 grammar time
   for the same host code. The registered 1.92x is therefore conservative for diffusion; the estimate is about 2.6x.
4. *Wording (fixed).* (a) "every decoder improvement is positive": rr2 [0.000, 0.040] and fwd-all [-0.007, 0.027] are
   not significant. (b) "the contiguous decoder with open does not truncate": it reduces truncation (22 to 14) but
   does not eliminate it. (c) PAPER_NUMBERS "MPS FE model agrees with forward-only": the model predicts 6.46x/3.11x
   on 300 rows against 7.62x/3.66x measured on 64 rows, about 15% low.
5. *Not fixable here (limitations).*
   - C1 vs C3 compares two implementations (PyTorch port on MPS against an engine-calibrated cost model of the 2-bit
     CPU engine), not only two pieces of hardware. The cleanest same-implementation hardware flip is the port itself:
     at S=2, 1.92x [1.49, 2.43] on MPS against 0.81x [0.67, 0.95] on CPU1.
   - The engine numbers are a cost model from AR-style C(k) timings. A bidirectional block forward was never run in
     the engine.
   - The speed ratios compare decoders of very different accuracy (64 rows: AR 0.688, S1 0.344, S2 0.469).
   - The task-F arms (k=8, appear, open+rr4, S3) were chosen after seeing the test set.

**Cross-device / best-device table (64 rows, decode ms/row, `r5g_review.py` → `r5g_review.json`, paired bootstrap
over rows, seed 0):**

| | AR copy_range | diff S1 | diff S2_rr4 |
|---|---|---|---|
| MPS | 528.7 | 107.0 | 275.7 |
| CPU 1 thread (repeat, load 14.6) | 133.3 | 41.3 | 164.9 |
| CPU-repeat time / MPS time, same arm | 0.25x [0.22, 0.29] | 0.39x [0.33, 0.46] | 0.60x [0.50, 0.73] |
| AR on CPU1 / diffusion on MPS | – | 1.25x [0.96, 1.59] | 0.48x [0.37, 0.64] |
| AR on CPU1 / diffusion on CPU1 (each arm's fastest device here) | – | 3.23x [2.62, 3.85] | 0.81x [0.67, 0.95] |
| MPS ratio with quiet-CPU1 grammar time substituted (estimate) | – | 6.6x [5.4, 7.9] | 2.6x [2.2, 3.2] |


## Appendix: generated tables (`r5f_tables.md`)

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

