# Official engine cost ratio (round 3, task B)

Engine: cactus-needle 3.2.4 python package, libneedle 3.3.1 (`data_dl/needle3_engine/libneedle.dylib`), base `needle3.cact` (20 layers, d=768, 2-bit weights, 8-bit KV/activations). Env `data_capture`: static prefix (system+tools, cached by `needle_init`) = 583 tokens incl. BOS. Per-turn suffix = query + 5 template tokens, minimum k_s = 6.

## Summary

Primary numbers (1 compute thread, process CPU time; t1 and the independent repeat t1b agree within ~6%):
decode d = 1.87 / 1.98 ms per token at a 583-token cached prefix; prefill of extra suffix tokens 1.2–1.3 ms/token;
a k-token forward costs C(18) = 20–22 ms = 10.3–11.5 decode steps, C(56) = 66–71 ms = 34–38 decode steps.
Prefill is only ~1.5x more efficient per token than decode on one core (2-bit weights: decode is unpack/compute
bound, not bandwidth bound), so a block forward costs nearly as much as decoding its tokens one by one.

Engine-calibrated speedup of diffusion (S x C(L_b)) over constrained AR with fused jump-forward
(sum of C(chunk) over the 5.43 decode forwards/row that r2e actually ran, 19.8–19.9 ms/row at 1 thread):
L_b=18 S=1 0.93–1.00x, S=2 0.46–0.50x; L_b=24 S=1 0.69–0.74x; L_b=32 S=1 0.49–0.52x; L_b=56 S=1 0.28–0.30x.
With more threads prefill parallelises better than decode and the ratio improves for diffusion:
2 threads (wall p10 / median) L_b=18 S=1 1.05x, S=2 0.52x; native 4 threads 1.45–1.54x at S=1, 0.72–0.77x at S=2
(multi-thread runs were taken at load average 39–213 on 16 cores; treat them as indicative).
No configuration reaches 1x at S=2, and at S=1 only the L_b=18 block (which holds 50% of gold targets) reaches ~1x
(1–2 threads) to ~1.5x (4 threads). The round-2 roofline (1.55x at L_b=18 S=1) is therefore only reached at the
engine's default 4 threads; at 1–2 threads it is ~1.0x. Against the task formula (decisions x d + forced runs at
C(run)) diffusion looks 10–17% better; against free AR 1.4–3.3x better at L_b=18 S=1.

## Method (exact)

- API: only `needle_load/init/reset/complete/embed` are exported (no lower-level prefill call; the macos-arm64
  platform folder with needle.h was not downloaded, nothing under ~/.cache beyond the dylib + .cact).
  `needle_init(system, tools)` caches the static prefix; each call = `needle_reset()` + `needle_complete(query,
  max_new)`. `max_new=0` costs the same as 1 (prefill happens, the first token comes from the prefill logits);
  the return value is the number of generated tokens (checked == max_new for every decode-sweep call).
- Threads: the engine sizes its pool from `std::thread::hardware_concurrency()`. `engine_threads_interpose.c`
  (DYLD `__interpose`, built to `cache/libneedle_threads.dylib`, env `NEEDLE_FAKE_NCPU`) returns N. Verified with
  `ps -M`: N=1 -> only the main thread accumulates CPU; N=2 -> main + 1 worker; native (16) -> main + 3 workers.
  At N>=2 process CPU time includes worker spin/sync, so it measures work, not latency.
- Decode: fixed 8-token query (suffix 13), max_new in {1,2,3,4,6,8,10,12,16}; per round OLS slope of time vs
  tokens; median and IQR over rounds. A natural-stop sweep (max_new 16..64, the engine stops at 42 tokens) is a check.
- k-suffix: 3 paragraphs cut at SentencePiece token prefixes so the suffix (query + 5 template tokens) is exactly
  k_s in {6,...,77} tokens (27 sizes, verified by re-tokenising the full prompt), max_new=1. C(k) = d + median over
  (paragraph, round) of the paired difference T(6+k-1) - T(6). Every round runs all 95 conditions in a fresh random
  order (seeded), 3 warm-up rounds discarded, 60 rounds (30 for native).
- The machine was shared (other users' jobs, load average 39-213 on 16 cores). 1-thread CPU time is the primary clock;
  `wall_p10` (10th percentile per condition, unpaired) is a low-contention wall-clock view.
- Model: the official 20-layer engine. Our student is 8 layers; per-layer costs scale together, so the ratios
  C(k)/d carry over, except that the fixed per-forward parts (embedding, engram, LM head) weigh more at 8L.


## Runs

| run | compute threads | rounds (after warm-up) | conditions/round | load avg start -> end | start | end |
|---|---|---|---|---|---|---|
| t1 | 1 | 60 | 95 | 127 -> 130 | 2026-10-16 23:54:11 | 2026-10-17 00:03:06 |
| t1b | 1 | 60 | 95 | 213 -> 67 | 2026-10-17 00:11:11 | 2026-10-17 00:18:11 |
| t2 | 2 | 60 | 95 | 130 -> 213 | 2026-10-17 00:03:08 | 2026-10-17 00:11:09 |
| t4native | native (hw_concurrency 16 -> 4) | 30 | 95 | 67 -> 76 | 2026-10-17 00:18:12 | 2026-10-17 00:22:15 |

## (1) Decode cost per generated token (cached prefix 583 + suffix 13 tokens, budget-bound max_new 1..16, generated tokens = max_new in every call)

| run | clock | d = median per-round OLS slope (ms/token) | IQR | slope of per-m medians | long sweep (max_new 16..64, natural stop) slope |
|---|---|---|---|---|---|
| t1 | cpu | **1.87** | 1.70–2.02 | 1.88 | 2.04 |
| t1 | wall | **3.81** | 2.34–5.42 | 4.42 | 4.97 |
| t1 | wall_p10 | **1.62** | (p10 of each max_new, then OLS) | 1.62 | – |
| t1b | cpu | **1.98** | 1.61–2.29 | 1.91 | 2.17 |
| t1b | wall | **2.08** | 1.65–4.61 | 2.07 | 2.54 |
| t1b | wall_p10 | **1.61** | (p10 of each max_new, then OLS) | 1.61 | – |
| t2 | cpu | **3.66** | 3.16–4.32 | 3.77 | 3.92 |
| t2 | wall | **4.41** | 2.28–6.16 | 5.04 | 5.29 |
| t2 | wall_p10 | **1.38** | (p10 of each max_new, then OLS) | 1.38 | – |
| t4native | cpu | **8.24** | 6.45–12.52 | 9.26 | 9.76 |
| t4native | wall | **4.98** | 2.58–7.99 | 5.49 | 5.13 |
| t4native | wall_p10 | **2.62** | (p10 of each max_new, then OLS) | 2.62 | – |

## (2) Cost of k new tokens after the cached prefix

C(k) = d + [T(k_s0 + k − 1) − T(k_s0)]: decode cost plus the measured marginal cost of k−1 extra suffix tokens (paired within round and paragraph, median over 3 paragraphs × rounds). This is the cost of one block-diffusion forward over L_b = k positions and of a jump-forward chunk of k tokens. 'raw call' = median wall/CPU of a whole `needle_complete` whose suffix is exactly k tokens (max_new 1): includes per-call overhead and is an upper bound.

**C(k) in ms**

| run | clock | k=1 | k=2 | k=4 | k=8 | k=16 | k=18 | k=24 | k=32 | k=56 |
|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 1.9 | 2.4 | 5.1 | 9.8 | 18.9 | 21.5 | 28.8 | 40.6 | 70.7 |
| t1 | wall | 3.8 | 4.2 | 7.7 | 17.6 | 32.4 | 38.3 | 50.9 | 81.3 | 142.0 |
| t1 | wall_p10 | 1.6 | 1.9 | 4.7 | 9.0 | 17.6 | 19.6 | 26.6 | 36.3 | 63.5 |
| t1b | cpu | 2.0 | 2.3 | 4.9 | 9.4 | 18.3 | 20.3 | 27.0 | 38.0 | 66.2 |
| t1b | wall | 2.1 | 2.4 | 5.1 | 9.7 | 18.8 | 20.8 | 28.2 | 40.2 | 70.1 |
| t1b | wall_p10 | 1.6 | 2.0 | 4.5 | 8.8 | 17.4 | 19.1 | 26.0 | 35.8 | 61.9 |
| t2 | cpu | 3.7 | 3.3 | 6.9 | 14.1 | 25.5 | 28.1 | 38.2 | 57.1 | 94.6 |
| t2 | wall | 4.4 | 4.1 | 7.0 | 16.2 | 33.4 | 35.3 | 46.2 | 71.7 | 118.6 |
| t2 | wall_p10 | 1.4 | 1.2 | 2.7 | 5.2 | 10.6 | 11.8 | 15.0 | 21.5 | 37.0 |
| t4native | cpu | 8.2 | 8.0 | 17.3 | 27.8 | 40.5 | 44.9 | 65.0 | 92.0 | 146.5 |
| t4native | wall | 5.0 | 5.7 | 8.6 | 13.5 | 21.0 | 26.3 | 39.6 | 51.7 | 85.4 |
| t4native | wall_p10 | 2.6 | 2.4 | 4.6 | 7.7 | 11.0 | 13.9 | 21.3 | 25.8 | 49.7 |

**C(k) / d (cost of a k-token forward in decode-step units)**

| run | clock | k=1 | k=2 | k=4 | k=8 | k=16 | k=18 | k=24 | k=32 | k=56 |
|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 1.00 | 1.26 | 2.70 | 5.25 | 10.08 | 11.48 | 15.37 | 21.67 | 37.76 |
| t1 | wall | 1.00 | 1.10 | 2.03 | 4.62 | 8.51 | 10.04 | 13.36 | 21.33 | 37.24 |
| t1 | wall_p10 | 1.00 | 1.17 | 2.90 | 5.53 | 10.89 | 12.07 | 16.41 | 22.43 | 39.20 |
| t1b | cpu | 1.00 | 1.17 | 2.49 | 4.75 | 9.25 | 10.27 | 13.69 | 19.26 | 33.51 |
| t1b | wall | 1.00 | 1.17 | 2.44 | 4.65 | 9.04 | 10.02 | 13.57 | 19.37 | 33.74 |
| t1b | wall_p10 | 1.00 | 1.22 | 2.80 | 5.49 | 10.78 | 11.88 | 16.16 | 22.25 | 38.48 |
| t2 | cpu | 1.00 | 0.91 | 1.89 | 3.87 | 6.98 | 7.69 | 10.46 | 15.60 | 25.86 |
| t2 | wall | 1.00 | 0.94 | 1.58 | 3.67 | 7.58 | 8.00 | 10.48 | 16.24 | 26.89 |
| t2 | wall_p10 | 1.00 | 0.90 | 1.96 | 3.77 | 7.71 | 8.52 | 10.89 | 15.60 | 26.82 |
| t4native | cpu | 1.00 | 0.97 | 2.10 | 3.37 | 4.92 | 5.45 | 7.89 | 11.17 | 17.79 |
| t4native | wall | 1.00 | 1.14 | 1.72 | 2.71 | 4.22 | 5.29 | 7.94 | 10.38 | 17.14 |
| t4native | wall_p10 | 1.00 | 0.90 | 1.74 | 2.92 | 4.21 | 5.30 | 8.13 | 9.84 | 18.95 |

**IQR of the marginal term T(k_s0+k−1) − T(k_s0) (ms)**

| run | clock | k=1 | k=2 | k=4 | k=8 | k=16 | k=18 | k=24 | k=32 | k=56 |
|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 0 | -0.4–1.6 | 2.1–4.9 | 6.9–10.1 | 15.7–20.1 | 17.8–22.2 | 24.8–29.9 | 34.9–41.6 | 64.1–72.9 |
| t1 | wall | 0 | -9.3–9.4 | -1.2–21.8 | 6.6–31.0 | 15.7–52.8 | 18.5–61.2 | 25.4–76.0 | 41.1–104.3 | 72.6–176.7 |
| t1b | cpu | 0 | -0.2–1.1 | 2.4–3.7 | 6.9–9.2 | 15.6–18.2 | 17.4–21.2 | 24.2–28.1 | 34.4–41.8 | 60.8–76.2 |
| t1b | wall | 0 | -0.4–1.6 | 2.1–4.5 | 6.9–15.0 | 15.6–36.7 | 17.5–39.9 | 24.3–49.5 | 34.7–89.7 | 61.4–160.3 |
| t2 | cpu | 0 | -4.0–2.9 | 0.4–8.5 | 6.3–16.2 | 16.3–30.1 | 18.2–33.1 | 27.9–43.2 | 42.8–61.6 | 79.5–103.1 |
| t2 | wall | 0 | -11.0–12.9 | -6.7–16.0 | 1.7–33.2 | 8.1–52.4 | 9.3–53.3 | 14.8–71.3 | 32.3–94.4 | 82.5–147.7 |
| t4native | cpu | 0 | -10.1–9.9 | -0.4–20.1 | 1.4–34.7 | 21.2–45.9 | 24.6–51.3 | 44.3–72.9 | 59.5–110.2 | 119.3–179.8 |
| t4native | wall | 0 | -7.2–9.3 | -3.4–12.4 | -5.1–23.5 | 6.3–39.1 | 10.6–43.5 | 19.8–57.5 | 26.7–79.0 | 55.0–154.7 |

**Raw `needle_complete` time with a k_s-token suffix, max_new 1: median [IQR] (p10), ms**

| run | clock | k_s=6 | k_s=8 | k_s=16 | k_s=18 | k_s=24 | k_s=32 | k_s=56 | k_s=77 | fit ms/token | fit intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 12.3 [11.4–13.8] (11.2) | 14.1 [13.2–15.5] (12.9) | 23.7 [22.0–25.9] (21.5) | 27.0 [24.8–29.6] (24.0) | 34.3 [31.5–36.2] (30.1) | 43.7 [40.6–47.3] (39.3) | 76.1 [71.7–79.6] (66.8) | 104.6 [99.5–110.3] (91.2) | 1.295 | 3.4 |
| t1 | wall | 20.4 [11.7–33.6] (11.2) | 24.2 [13.3–39.4] (12.9) | 41.0 [23.1–62.6] (21.6) | 54.2 [26.2–70.2] (24.1) | 67.7 [37.9–89.9] (30.2) | 90.1 [48.9–110.6] (39.5) | 167.5 [90.6–191.9] (67.0) | 225.4 [125.9–262.0] (91.5) | 2.868 | 0.4 |
| t1b | cpu | 11.8 [11.3–13.2] (11.1) | 13.8 [13.0–15.5] (12.7) | 22.9 [21.6–26.9] (21.3) | 25.8 [24.2–28.6] (23.9) | 32.2 [30.2–36.5] (29.9) | 41.6 [39.4–45.8] (38.8) | 71.1 [66.7–80.6] (65.8) | 97.6 [91.6–110.7] (90.4) | 1.203 | 3.7 |
| t1b | wall | 12.2 [11.3–16.6] (11.1) | 14.3 [13.1–26.8] (12.8) | 23.3 [21.8–52.1] (21.3) | 26.6 [24.3–52.4] (23.9) | 33.0 [30.3–71.1] (29.9) | 43.6 [39.8–90.7] (38.9) | 76.2 [68.8–175.5] (65.9) | 106.5 [94.7–246.7] (90.6) | 1.295 | 2.9 |
| t2 | cpu | 20.1 [16.0–24.7] (14.3) | 23.8 [19.3–28.6] (16.3) | 36.2 [30.6–43.3] (25.6) | 39.3 [34.8–44.8] (28.0) | 48.0 [42.3–57.4] (35.8) | 61.6 [53.8–71.4] (45.8) | 105.2 [93.8–116.9] (77.0) | 143.7 [130.4–158.5] (101.4) | 1.752 | 7.7 |
| t2 | wall | 15.8 [8.7–34.8] (7.4) | 27.6 [12.3–43.2] (8.3) | 43.2 [20.5–59.6] (13.4) | 50.0 [27.7–68.0] (14.5) | 61.4 [39.3–85.1] (18.4) | 77.2 [51.1–100.9] (23.7) | 131.2 [90.6–159.2] (39.5) | 184.4 [128.3–215.6] (51.8) | 2.297 | 5.6 |
| t4native | cpu | 35.0 [28.5–46.3] (24.3) | 40.9 [33.0–52.4] (27.6) | 64.6 [54.9–83.2] (38.8) | 64.2 [51.9–84.6] (41.1) | 78.2 [60.0–98.5] (51.0) | 101.7 [82.9–121.0] (73.4) | 170.6 [140.3–202.3] (119.0) | 230.3 [191.2–265.5] (160.2) | 2.777 | 15.6 |
| t4native | wall | 15.1 [11.0–29.6] (8.5) | 19.0 [12.9–38.7] (9.8) | 34.6 [23.1–63.4] (12.6) | 34.8 [21.5–70.5] (15.4) | 40.1 [23.1–69.2] (16.8) | 54.0 [34.9–83.6] (29.0) | 99.8 [63.0–150.9] (44.3) | 131.1 [84.9–201.4] (66.7) | 1.630 | 5.4 |

## (3) Engine-calibrated decode cost per gold_env_suite row and speedup

Round-2 per-row statistics (`eval_r2e_car_r2_ar8_gold_SNone.json`, r2_ar8 + grammar, 192 rows; `r2e_decisions_gold.json`): constrained AR makes 5.43 decode forwards/row feeding 14.50 tokens; 2.48 forced runs/row (mean length 3.66, median 2); free AR 17.42 decode forwards/row. Gold target length mean 17.1, median 18 tokens; rows that fit a block: L_b=18: 50%, L_b=24: 76%, L_b=32: 92%, L_b=56: 100%.

- free AR = (decode forwards) × d
- constrained AR, jump-forward fused (what r2e ran) = Σ_rows-chunks C(chunk): each forward feeds the pending forced run plus the decided token
- constrained AR, task formula = (#decode forwards) × d + Σ_forced-runs C(run length) (forced run appended as its own chunk; an upper bound on jump-forward)
- diffusion = S × C(L_b) (first forward not fused with the prompt; prompt prefill shared and excluded on both sides; grammar mask cost assumed native ≈ 0 on both sides)

| run | clock | d (ms) | free AR (ms/row) | constrained AR fused JF (ms/row) | constrained AR task formula (ms/row) |
|---|---|---|---|---|---|
| t1 | cpu | 1.87 | 32.6 | 19.9 | 21.9 |
| t1 | wall | 3.81 | 66.4 | 36.5 | 42.4 |
| t1 | wall_p10 | 1.62 | 28.2 | 17.6 | 19.1 |
| t1b | cpu | 1.98 | 34.4 | 19.8 | 22.1 |
| t1b | wall | 2.08 | 36.2 | 20.9 | 23.3 |
| t1b | wall_p10 | 1.61 | 28.0 | 17.5 | 19.0 |
| t2 | cpu | 3.66 | 63.7 | 32.4 | 37.2 |
| t2 | wall | 4.41 | 76.8 | 37.2 | 44.3 |
| t2 | wall_p10 | 1.38 | 24.0 | 12.3 | 14.1 |
| t4native | cpu | 8.24 | 143.5 | 69.0 | 80.4 |
| t4native | wall | 4.98 | 86.8 | 40.2 | 48.7 |
| t4native | wall_p10 | 2.62 | 45.7 | 20.1 | 24.5 |

**Speedup of diffusion vs constrained AR (fused jump-forward, primary): AR ms / (S × C(L_b)); > 1 means diffusion is faster**

| run | clock | L_b=18 S=1 | L_b=18 S=2 | L_b=18 S=4 | L_b=24 S=1 | L_b=24 S=2 | L_b=24 S=4 | L_b=32 S=1 | L_b=32 S=2 | L_b=32 S=4 | L_b=56 S=1 | L_b=56 S=2 | L_b=56 S=4 | bucket S=1 | bucket S=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 0.93 | 0.46 | 0.23 | 0.69 | 0.35 | 0.17 | 0.49 | 0.25 | 0.12 | 0.28 | 0.14 | 0.07 | 0.65 | 0.33 |
| t1 | wall | 0.95 | 0.48 | 0.24 | 0.72 | 0.36 | 0.18 | 0.45 | 0.22 | 0.11 | 0.26 | 0.13 | 0.06 | 0.64 | 0.32 |
| t1 | wall_p10 | 0.90 | 0.45 | 0.23 | 0.66 | 0.33 | 0.17 | 0.49 | 0.24 | 0.12 | 0.28 | 0.14 | 0.07 | 0.64 | 0.32 |
| t1b | cpu | 0.98 | 0.49 | 0.24 | 0.73 | 0.37 | 0.18 | 0.52 | 0.26 | 0.13 | 0.30 | 0.15 | 0.07 | 0.69 | 0.35 |
| t1b | wall | 1.00 | 0.50 | 0.25 | 0.74 | 0.37 | 0.18 | 0.52 | 0.26 | 0.13 | 0.30 | 0.15 | 0.07 | 0.70 | 0.35 |
| t1b | wall_p10 | 0.91 | 0.46 | 0.23 | 0.67 | 0.34 | 0.17 | 0.49 | 0.24 | 0.12 | 0.28 | 0.14 | 0.07 | 0.65 | 0.32 |
| t2 | cpu | 1.15 | 0.58 | 0.29 | 0.85 | 0.42 | 0.21 | 0.57 | 0.28 | 0.14 | 0.34 | 0.17 | 0.09 | 0.79 | 0.40 |
| t2 | wall | 1.05 | 0.53 | 0.26 | 0.80 | 0.40 | 0.20 | 0.52 | 0.26 | 0.13 | 0.31 | 0.16 | 0.08 | 0.73 | 0.37 |
| t2 | wall_p10 | 1.05 | 0.52 | 0.26 | 0.82 | 0.41 | 0.21 | 0.57 | 0.29 | 0.14 | 0.33 | 0.17 | 0.08 | 0.76 | 0.38 |
| t4native | cpu | 1.54 | 0.77 | 0.38 | 1.06 | 0.53 | 0.27 | 0.75 | 0.37 | 0.19 | 0.47 | 0.24 | 0.12 | 1.05 | 0.52 |
| t4native | wall | 1.53 | 0.76 | 0.38 | 1.02 | 0.51 | 0.25 | 0.78 | 0.39 | 0.19 | 0.47 | 0.24 | 0.12 | 1.04 | 0.52 |
| t4native | wall_p10 | 1.45 | 0.72 | 0.36 | 0.94 | 0.47 | 0.24 | 0.78 | 0.39 | 0.19 | 0.40 | 0.20 | 0.10 | 0.97 | 0.49 |

**Speedup of diffusion vs constrained AR (task formula): AR ms / (S × C(L_b)); > 1 means diffusion is faster**

| run | clock | L_b=18 S=1 | L_b=18 S=2 | L_b=18 S=4 | L_b=24 S=1 | L_b=24 S=2 | L_b=24 S=4 | L_b=32 S=1 | L_b=32 S=2 | L_b=32 S=4 | L_b=56 S=1 | L_b=56 S=2 | L_b=56 S=4 | bucket S=1 | bucket S=2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 1.02 | 0.51 | 0.25 | 0.76 | 0.38 | 0.19 | 0.54 | 0.27 | 0.13 | 0.31 | 0.15 | 0.08 | 0.72 | 0.36 |
| t1 | wall | 1.11 | 0.55 | 0.28 | 0.83 | 0.42 | 0.21 | 0.52 | 0.26 | 0.13 | 0.30 | 0.15 | 0.07 | 0.74 | 0.37 |
| t1 | wall_p10 | 0.98 | 0.49 | 0.24 | 0.72 | 0.36 | 0.18 | 0.53 | 0.26 | 0.13 | 0.30 | 0.15 | 0.08 | 0.69 | 0.34 |
| t1b | cpu | 1.09 | 0.55 | 0.27 | 0.82 | 0.41 | 0.20 | 0.58 | 0.29 | 0.15 | 0.33 | 0.17 | 0.08 | 0.77 | 0.39 |
| t1b | wall | 1.12 | 0.56 | 0.28 | 0.83 | 0.41 | 0.21 | 0.58 | 0.29 | 0.14 | 0.33 | 0.17 | 0.08 | 0.78 | 0.39 |
| t1b | wall_p10 | 0.99 | 0.50 | 0.25 | 0.73 | 0.36 | 0.18 | 0.53 | 0.26 | 0.13 | 0.31 | 0.15 | 0.08 | 0.70 | 0.35 |
| t2 | cpu | 1.32 | 0.66 | 0.33 | 0.97 | 0.49 | 0.24 | 0.65 | 0.33 | 0.16 | 0.39 | 0.20 | 0.10 | 0.91 | 0.46 |
| t2 | wall | 1.25 | 0.63 | 0.31 | 0.96 | 0.48 | 0.24 | 0.62 | 0.31 | 0.15 | 0.37 | 0.19 | 0.09 | 0.87 | 0.44 |
| t2 | wall_p10 | 1.20 | 0.60 | 0.30 | 0.94 | 0.47 | 0.23 | 0.66 | 0.33 | 0.16 | 0.38 | 0.19 | 0.10 | 0.87 | 0.43 |
| t4native | cpu | 1.79 | 0.90 | 0.45 | 1.24 | 0.62 | 0.31 | 0.87 | 0.44 | 0.22 | 0.55 | 0.27 | 0.14 | 1.22 | 0.61 |
| t4native | wall | 1.85 | 0.92 | 0.46 | 1.23 | 0.62 | 0.31 | 0.94 | 0.47 | 0.24 | 0.57 | 0.29 | 0.14 | 1.26 | 0.63 |
| t4native | wall_p10 | 1.76 | 0.88 | 0.44 | 1.15 | 0.57 | 0.29 | 0.95 | 0.47 | 0.24 | 0.49 | 0.25 | 0.12 | 1.18 | 0.59 |

**Speedup vs free (unconstrained) AR, for reference**

| run | clock | L_b=18 S=1 | L_b=18 S=2 | L_b=18 S=4 | L_b=24 S=1 | L_b=24 S=2 | L_b=24 S=4 | L_b=32 S=1 | L_b=32 S=2 | L_b=32 S=4 | L_b=56 S=1 | L_b=56 S=2 | L_b=56 S=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 | cpu | 1.52 | 0.76 | 0.38 | 1.13 | 0.57 | 0.28 | 0.80 | 0.40 | 0.20 | 0.46 | 0.23 | 0.12 |
| t1 | wall | 1.73 | 0.87 | 0.43 | 1.30 | 0.65 | 0.33 | 0.82 | 0.41 | 0.20 | 0.47 | 0.23 | 0.12 |
| t1 | wall_p10 | 1.44 | 0.72 | 0.36 | 1.06 | 0.53 | 0.27 | 0.78 | 0.39 | 0.19 | 0.44 | 0.22 | 0.11 |
| t1b | cpu | 1.70 | 0.85 | 0.42 | 1.27 | 0.64 | 0.32 | 0.90 | 0.45 | 0.23 | 0.52 | 0.26 | 0.13 |
| t1b | wall | 1.74 | 0.87 | 0.43 | 1.28 | 0.64 | 0.32 | 0.90 | 0.45 | 0.22 | 0.52 | 0.26 | 0.13 |
| t1b | wall_p10 | 1.47 | 0.73 | 0.37 | 1.08 | 0.54 | 0.27 | 0.78 | 0.39 | 0.20 | 0.45 | 0.23 | 0.11 |
| t2 | cpu | 2.27 | 1.13 | 0.57 | 1.67 | 0.83 | 0.42 | 1.12 | 0.56 | 0.28 | 0.67 | 0.34 | 0.17 |
| t2 | wall | 2.18 | 1.09 | 0.54 | 1.66 | 0.83 | 0.42 | 1.07 | 0.54 | 0.27 | 0.65 | 0.32 | 0.16 |
| t2 | wall_p10 | 2.04 | 1.02 | 0.51 | 1.60 | 0.80 | 0.40 | 1.12 | 0.56 | 0.28 | 0.65 | 0.32 | 0.16 |
| t4native | cpu | 3.20 | 1.60 | 0.80 | 2.21 | 1.10 | 0.55 | 1.56 | 0.78 | 0.39 | 0.98 | 0.49 | 0.24 |
| t4native | wall | 3.29 | 1.65 | 0.82 | 2.19 | 1.10 | 0.55 | 1.68 | 0.84 | 0.42 | 1.02 | 0.51 | 0.25 |
| t4native | wall_p10 | 3.28 | 1.64 | 0.82 | 2.14 | 1.07 | 0.54 | 1.77 | 0.88 | 0.44 | 0.92 | 0.46 | 0.23 |

LM-head sensitivity: the engine's prefill presumably computes logits only at the last position (max_new 0 and 1 cost the same), while a diffusion forward needs logits at every block position (or at least at the non-forced ones). Adding (L_b−1) × 0.069 × (prefill ms/token) (tied 768×8192 head ≈ 6.9% of the 20L body MACs per token) gives, for t1/cpu, S=1 speedup vs fused constrained AR: L_b=18: 0.86, L_b=24: 0.65, L_b=32: 0.46, L_b=56: 0.26. For the 8-layer student the head is ≈ 2.5× larger relative to the body, so this correction is larger there.

