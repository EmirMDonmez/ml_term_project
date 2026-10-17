# Diffusion SAN for on-device tool calling: results (rounds 1 and 2)

Hypothesis: on a small device, AR decoding is memory-bandwidth-bound. Block diffusion decodes a whole
response block per forward, which is compute-bound. Tool-call JSON is mostly forced: on DroidCall gold,
69% of call tokens are fixed by the JSON structure or the tool schema. So a few denoising steps S might
keep accuracy and still be faster.

**Answer after round 2: no.** No diffusion setting reaches 90% of the AR control's exact-match accuracy.
The AR control scores 0.766 on gold_env_suite, so the 90% bar is 0.689.

- **Best diffusion result: 0.427.** That is 56% of the control. It uses the grammar-constrained decoder
  without EOS/PAD deferral, with a budget of S=32 and 11.85 forwards per row. This is above the
  requested S range.
- **Best result within S≤16: 0.396.** That is 52% of the control, at S=16 with 7.51 forwards per row.
- **At 1 forward: 0.255.**

The speed side is also weaker than hoped. The official engine's prefill is only 2.7–3.4× faster per
token than its decode. As a result, the roofline speedup is at most 2.7/S when the block length equals
the response length. With the trained block of 56 tokens and a median call of 18 tokens, the roofline
gives at most 0.87× at S=1, so diffusion is never faster there. Our PyTorch port shows larger speedups,
4.8–7.1× at S=1, but the port's decode step is dominated by fixed overhead (see the speed section).

All round-2 numbers below were measured in this session (task D, 2026-10-16 20:54–23:07). Log lines are
tagged `[r2:taskD]` and `[r2:r2d_*]` in `progress.log`. Every eval record is in `results.jsonl`, and the
consolidated records are in `results_r2.jsonl`.

---

## 1. Setup (what was measured)

- **Eval sets:**
  - gold_env_suite: 192 rows. 108 positive, 12 parallel (2 calls), 72 refusal-type
    (missing 24, irrelevant 18, negation 18, invalid 12; gold `[]`).
  - gold_droidcall: 200 rows. 154 single-call, 46 with 2–4 calls; there are no refusals in gold.
- **Same scorer for every arm:** `evaluate.score` → `data.parse_call` + `data.calls_match` (exact
  function-call match), the same parser for all arms.
- **Models:**
  - All 8-layer ladder rung (layers 0,4,6,9,11,14,16,19), engram `zero_masked`, call-only targets.
  - Round 2 checkpoints (task C, 2000 steps; s1000 = the 1000-step snapshot):
    - AR control: `r2_ar8.pt` and `r2_ar8_s1000.pt`
    - Diffusion: `r2_diff8.pt` and `r2_diff8_s1000.pt`
  - Round 1 checkpoints (500 steps): `ar8.pt` and `diff8_zero_masked.pt`.
- **AR control decoding:** greedy with KV cache (`kvcache.generate_ar_cached`, batch 1, CPU, new script
  `r2d_eval_ar.py`), max 56 new tokens.
  - Check: cached greedy on round-1 `ar8.pt` gives exactly the round-1 uncached result
    (0.615 / 0.708 / 0.000).
- **Diffusion decoding:** block L=56 (the trained block), MPS, `evaluate.py`.
  - `none`: round-1 top-k confidence unmasking, S forwards. Its tokens equal the prefix-cached decoder's
    up to fp32 noise (task B).
  - `skeleton`: 1 plan forward plus up to S' fill forwards. I ran S' ∈ {0,1,3,7,15}, so the forward
    **budget** 1+S' ∈ {1,2,4,8,16}.
  - `grammar`: forward budget S.
  - Both constrained modes come from `constrained.py` (task A). Forwards actually used are reported as
    fwd/row; a forced position costs no forward.
- **DroidCall caveats:**
  - Out of domain: training used only the six needle environments.
  - 51/200 gold targets do not fit the 56-token block. The "fits56" column restricts to the 149 that do.
  - For constrained decoding on droidcall I used `--max-calls 4`. Calls must still use distinct tools,
    which rules out 5 gold rows.
  - array/object arguments are free strings in the grammar, so they can never match exactly.
- **Teacher reference:** the official 20L engine (2-bit, emits `<think>` + call, with its own
  confidence/grounding gate). Totals are from `stats.json`; groups are recomputed from
  `teacher_gold_*.jsonl`.

---

## 2. Round 1 (500 steps; from round-1 files, and the round-1 checkpoint re-decoded in round 2)

| decoder (gold_env_suite, 192) | S / budget | exact | names | parse_fail |
|---|---|---|---|---|
| AR ar8 (round-1 uncached batched = round-2 KV-cached, identical) | – | **0.615** | 0.708 | 0.000 |
| diffusion diff8_zero_masked, unconstrained | 1, 2, 4, 8, 16 | 0.000 | 0.000 | 1.000 |
| same | 32 | 0.120 | 0.172 | 0.750 |
| same + low-confidence remasking | 2, 4, 8 | 0.000 | 0.000 | 1.000 |
| same checkpoint, skeleton (round 2 decoder) | 1 / 2 / 4 / 8 / 16 | 0.047 / 0.078 / 0.078 / 0.083 / 0.083 | 0.271 | 0.000 |
| same checkpoint, grammar (round 2 decoder) | 1 / 2 / 4 / 8 / 16 | 0.047 / 0.047 / 0.047 / 0.052 / 0.083 | 0.27–0.28 | 0.000 |

**Round-1 speed is superseded.**
- Round 1 measured on MPS against AR *without* a KV cache (78 ms per full re-forward). It reported
  6.05× at L=20, S=4 and 66× at L=56, S=1.
- Those ratios compared S full forwards against L full forwards, so they are invalid. Round 2 replaces
  them with cached AR against prefix-cached diffusion (Section 4).

---

## 3. Round 2 accuracy

### 3a. gold_env_suite (192 rows). Exact match; group columns are exact match within the group.

| arm | ckpt | budget S | fwd/row | exact | names | parse_fail | positive (108) | parallel (12) | refusal (72) |
|---|---|---|---|---|---|---|---|---|---|
| teacher 20L engine (gated) | needle3 official | – | – | 0.839 (pre-gate 0.651) | 0.844 | – | 0.981 | 0.833 | 0.625 |
| **AR cached (control)** | **r2_ar8 (2000 st)** | – | 18.42 | **0.766** | 0.849 | 0.000 | 0.852 | 0.750 | 0.639 |
| AR cached | r2_ar8_s1000 | – | 19.35 | 0.724 | 0.802 | 0.000 | 0.861 | 0.750 | 0.514 |
| AR cached | ar8 (r1, 500 st) | – | 20.82 | 0.615 | 0.708 | 0.000 | 0.843 | 0.750 | 0.250 |
| diffusion none | r2_diff8 | 1 | 1 | 0.052 | 0.057 | 0.938 | 0.000 | 0.000 | 0.139 |
| diffusion none | r2_diff8 | 2 | 2 | 0.130 | 0.135 | 0.750 | 0.000 | 0.000 | 0.347 |
| diffusion none | r2_diff8 | 4 | 4 | 0.146 | 0.156 | 0.724 | 0.046 | 0.000 | 0.319 |
| diffusion none | r2_diff8 | 8 | 8 | 0.219 | 0.255 | 0.609 | 0.102 | 0.000 | 0.431 |
| diffusion none | r2_diff8 | 16 | 16 | 0.214 | 0.266 | 0.531 | 0.130 | 0.000 | 0.375 |
| diffusion skeleton | r2_diff8 | 1 | 1.00 | 0.234 | 0.615 | 0.000 | 0.370 | 0.167 | 0.042 |
| diffusion skeleton | r2_diff8 | 2 | 1.82 | 0.255 | 0.615 | 0.000 | 0.407 | 0.167 | 0.042 |
| diffusion skeleton | r2_diff8 | 4 | 2.82 | 0.266 | 0.615 | 0.000 | 0.426 | 0.167 | 0.042 |
| diffusion skeleton | r2_diff8 | 8 | 4.16 | 0.271 | 0.615 | 0.000 | 0.435 | 0.167 | 0.042 |
| diffusion skeleton | r2_diff8 | 16 | 5.78 | 0.276 | 0.615 | 0.000 | 0.444 | 0.167 | 0.042 |
| diffusion grammar | r2_diff8 | 1 | 1.00 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| diffusion grammar | r2_diff8 | 2 | 1.05 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| diffusion grammar | r2_diff8 | 4 | 1.56 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| diffusion grammar | r2_diff8 | 8 | 2.81 | 0.245 | 0.609 | 0.000 | 0.380 | 0.250 | 0.042 |
| diffusion grammar | r2_diff8 | 16 | 4.42 | 0.260 | 0.599 | 0.000 | 0.407 | 0.250 | 0.042 |
| **diffusion grammar, no EOS/PAD deferral** | r2_diff8 | 1 | 1.00 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| same | r2_diff8 | 2 | 1.04 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| same | r2_diff8 | 4 | 2.14 | 0.271 | 0.635 | 0.000 | 0.361 | 0.333 | 0.125 |
| same | r2_diff8 | 8 | 4.27 | 0.333 | 0.651 | 0.000 | 0.417 | 0.333 | 0.208 |
| same | r2_diff8 | 16 | 7.51 | **0.396** | 0.641 | 0.000 | 0.500 | 0.250 | 0.264 |
| same (beyond the requested range) | r2_diff8 | 32 | 11.85 | 0.427 | 0.641 | 0.000 | 0.500 | 0.417 | 0.319 |
| same (beyond the requested range) | r2_diff8 | 56 | 14.24 | 0.417 | 0.635 | 0.000 | 0.491 | 0.333 | 0.319 |
| skeleton, plan=local | r2_diff8 | 1 / 2 / 4 / 8 / 16 | 1.00–4.54 | 0.255 / 0.255 / 0.266 / 0.266 / 0.271 | 0.615 | 0.000 | 0.36–0.39 | 0.083 | 0.125 |
| skeleton, plan=joint | r2_diff8 | 1 / 2 / 4 / 8 / 16 | 1.00–5.09 | 0.250 / 0.250 / 0.260 / 0.260 / 0.266 | 0.599 | 0.000 | 0.39–0.42 | 0.000 | 0.083 |
| diffusion none | r2_diff8_s1000 | 1 / 2 / 4 / 8 / 16 | = S | 0.057 / 0.078 / 0.099 / 0.130 / 0.141 | ≤0.203 | 0.94→0.65 | ≤0.111 | 0 | ≤0.236 |
| diffusion skeleton | r2_diff8_s1000 | 1 / 2 / 4 / 8 / 16 | 1.00–5.46 | 0.161 / 0.167 / 0.177 / 0.177 / 0.177 | 0.484 | 0.000 | 0.29–0.32 | 0 | 0 |
| diffusion grammar | r2_diff8_s1000 | 1 / 2 / 4 / 8 / 16 | 1.00–4.99 | 0.167 / 0.167 / 0.167 / 0.177 / 0.177 | 0.47–0.50 | 0.000 | 0.29–0.31 | 0–0.25 | 0 |

**Reproducibility check:** r2_diff8 with no constraints at S=16 gives 0.214 here, the same value as
task C's quick check.

### 3b. gold_droidcall (200 rows, out of domain for every finetuned model)

| arm | ckpt | budget S | fwd/row | exact | names | parse_fail | 1 call (154) | 2–4 calls (46) | fits L=56 (149) |
|---|---|---|---|---|---|---|---|---|---|
| teacher 20L engine (gated) | needle3 official | – | – | 0.465 (pre-gate 0.500) | 0.635 | – | 0.565 | 0.130 | 0.597 |
| AR cached | r2_ar8 (2000 st) | – | 35.81 | 0.190 | 0.465 | 0.280 | 0.240 | 0.022 | 0.255 |
| AR cached, max_new 192 | r2_ar8 | – | 45.19 | 0.190 | 0.565 | 0.085 | 0.240 | 0.022 | 0.255 |
| AR cached | r2_ar8_s1000 | – | 37.69 | 0.235 | 0.550 | 0.260 | 0.299 | 0.022 | 0.309 |
| AR cached | ar8 (r1, 500 st) | – | 39.37 | 0.290 | 0.585 | 0.280 | 0.370 | 0.022 | 0.389 |
| diffusion none | r2_diff8 / r2_diff8_s1000 / r1 | 1–16 | = S | 0.000 at every S | ≤0.025 | 0.76–1.00 | 0 | 0 | 0 |
| diffusion skeleton (max_calls 4) | r2_diff8 | 1 / 2 / 4 / 8 / 16 | 1.00 / 1.80 / 3.33 / 6.04 / 10.34 | 0.115 at every S | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| diffusion grammar (max_calls 4) | r2_diff8 | 1 / 2 / 4 / 8 / 16 | 1.00 / 1.14 / 2.65 / 5.16 / 8.34 | 0.115 at every S | 0.74–0.745 | 0.000 | 0.130 | 0.065 | 0.154 |

- **AR gets worse on droidcall with more in-domain training:** 0.290 at 500 steps, 0.235 at 1000,
  0.190 at 2000. It is overfitting to the env-suite domain.
- **The constrained diffusion decoder chooses tool names better than any finetuned AR checkpoint:**
  0.74 against 0.47–0.59. But its argument values are almost never exact; value token accuracy is
  about 0.1.

### 3c. Accuracy findings

1. **Constraints help most at low S.** The skeleton decoder at budget 1 scores 0.234, against 0.052 for
   the unconstrained decoder. It is also better than unconstrained S=16 (0.214), and parse_fail is 0
   everywhere.
   - Extra fill steps barely help: 0.234 at 1 forward, 0.276 at a budget of 16 (5.8 forwards used).
     Values improve (value token accuracy 0.39 → 0.55), but the structure was already fixed by the
     plan forward.
2. **Refusals are the main loss for the constrained decoders.** With the default EOS/PAD deferral
   (task A's rule), skeleton and grammar mode predict `[]` on only 3 of 192 rows. Refusal-type accuracy
   is 0.042, against 0.639 for AR.
   - Without the deferral, refusal accuracy reaches 0.26–0.32 and positives reach 0.50. This variant is
     the only one whose accuracy keeps rising with S (0.255 → 0.396 → 0.427).
   - The unconstrained decoder does refuse (refusal-type 0.38 at S=16), because it commits the PAD tail
     first.
3. **On positive rows, the best diffusion setting (0.50) is still far below AR (0.85),** even though
   tool names are right on most rows (names 0.64 overall, about 0.9 name-token accuracy). Argument
   values are the bottleneck. The best value token accuracy is 0.57; AR's teacher-forced accuracy is
   about 1.0.
4. **Training longer helped diffusion a lot but not enough.** From 1000 to 2000 steps, skeleton-1 went
   from 0.161 to 0.234 and unconstrained S=16 from 0.141 to 0.214. Task C's loss curve was still falling
   at 2000 steps. AR gained less over the same interval (0.724 → 0.766).

---

## 4. Round 2 speed

### 4a. Measured (bench_speed.py, batch 1, CPU; prompt = median-length gold prompt, P=584 tokens incl. BOS)

- **Block lengths:** L = 18 (median env-suite call-only target, including `<|im_end|>`), 37 (p95) and
  56 (the trained block).
- **Decoders:** AR is greedy with KV cache, forced to emit exactly L tokens (1 token from the prefill
  logits plus L−1 decode forwards). Diffusion runs S prefix-cached denoising forwards over the L block
  positions.
- `--check` confirmed that the timed loops reproduce the generators token for token.
- **The machine was heavily shared during every run.** Other users' jobs pushed load average to
  56–213 on 16 cores (`meta.loadavg_at_start` in each JSON).
  - Wall-clock medians are not trustworthy here. For example, they are not monotone in S.
  - I therefore added process CPU time to `bench_speed.timeit`. With 1 thread, CPU time is the cost
    the process would have on an idle core, and it is the primary clock below.
  - A repeat of the 1-thread 8L run reproduced the CPU-time speedups within about 10% for matched L.
    Absolute ms moved by up to about 25%, probably from P-core/E-core placement.
  - With 2 threads, CPU time sums both threads, so it measures work, not latency.

**CPU-time, 1 thread (`bench_r2d_cpu_t1_8L.json`, `bench_r2d_cpu_t1_20L.json`), matched block = response length:**

| depth | L | AR decode L tok (ms) | AR ms/fwd | diff ms/step | speedup S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|---|---|---|---|
| 8L | 18 | 235 | 13.8 | 32.1 | 7.32 | 3.65 | 1.91 | 0.91 | 0.44 |
| 8L | 37 | 543 | 15.1 | 41.3 | 13.61 | 6.58 | 3.32 | 1.59 | 0.81 |
| 8L | 56 | 870 | 15.8 | 48.2 | 17.87 | 8.96 | 4.53 | 2.24 | 1.15 |
| 8L (repeat) | 18 | 300 | 17.7 | 39.7 | 7.90 | 4.16 | 1.88 | 0.93 | 0.43 |
| 20L | 18 | 589 | 34.7 | 81.0 | 7.61 | 3.63 | 1.73 | 0.90 | 0.47 |
| 20L | 37 | 1469 | 40.8 | 100.0 | 13.37 | 8.13 | 3.78 | 1.84 | 0.89 |
| 20L | 56 | 2288 | 41.6 | 128.5 | 21.19 | 10.50 | 4.67 | 1.90 | 0.93 |

**As deployed (AR emits the median 18 tokens; diffusion always decodes the trained 56-token block), CPU time, 1 thread:**

| | S=1 | S=2 | S=4 | S=8 | S=16 |
|---|---|---|---|---|---|
| 8L | 4.83× | 2.42× | 1.23× | 0.60× | 0.31× |
| 8L (repeat) | 7.10× | 3.70× | 1.67× | 0.87× | 0.41× |
| 20L | 5.46× | 2.70× | 1.20× | 0.49× | 0.24× |

- **2 threads:** the full tables are in the appendix. CPU-time ratios are similar to 1 thread (8L, L=18:
  6.55 / 3.34 / 1.74 / 0.87 / 0.46). Wall-clock ratios are noise-dominated.
- **Prefill** (P=584, shared by both decoders): 355 ms (8L) and 829 ms (20L) of CPU time at 1 thread.
- **Uncached reference** (8L, 2 threads, wall, loaded): one full forward over P+L costs about 1.1–1.4 s.

**Interpretation.**
- In our port, an AR decode step (1 position) costs 13.8 ms. A prefill costs 0.61 ms per token
  (355 ms / 584).
- So the port's effective prefill-to-decode throughput ratio is about 23. Fixed per-forward overhead
  (Python, many small kernels, 8192-way unembedding) dominates a 1-token step.
- The official 2-bit C++ engine has a ratio of only 2.7–3.4 on this Mac. The port's measured speedups
  therefore overstate what the engine would see. The roofline below uses the engine's numbers.

### 4b. Roofline from the official engine's throughput

**Notation (batch 1, prompt already cached):**
- R_p: prefill throughput (tok/s).
- R_d: decode throughput (tok/s).
- L: response tokens AR must emit.
- L_b: diffusion block length.
- S: denoising forwards.
- f: share of response tokens forced by the grammar.
- n_free: free (non-forced) positions filled.
- t_g: grammar bookkeeping per filled position.
- P: prompt length.

**Formulas:**
```
T_AR      = L / R_d                              each token = one bandwidth-bound decode forward
T_AR+JF   = (1-f)·L / R_d + f·L / R_p            AR with jump-forward over forced tokens (forced runs prefilled)
T_diff    = S · L_b / R_p  +  c_ovh              each denoising forward = a prefill of L_b positions against the cache
c_ovh     = n_free · t_g                          forced-token / grammar bookkeeping (0 for an ideal native mask)
speedup_decode = T_AR / T_diff = (R_p / R_d) · (L / L_b) / S        (c_ovh = 0)
speedup_e2e    = (P/R_p + T_AR) / (P/R_p + T_diff)
```
- **Why this is a roofline (an upper bound for diffusion):** it assumes a forward over only L_b ≤ 56
  positions runs at the long-prompt prefill rate R_p. R_p was measured on prompts of 70–680 tokens.
- **Forced tokens give diffusion no saving per forward:** they still occupy block positions. They only
  reduce the number of forwards needed. AR can exploit them with jump-forward.

**Throughputs used:**
- env-suite medians: R_p = 740.5, R_d = 272.65, so R_p/R_d = 2.72 (`stats.json`).
- droidcall medians: 1148 / 336, ratio 3.42.
- smart-home 32-case means: 1443.6 / 482.5, ratio 2.99.
- f = 0.637 (env-suite forced share of tokens).

| R_p/R_d | L | L_b | S=1 | S=2 | S=4 | S=8 | S=16 | vs AR+JF S=1 | S=2 |
|---|---|---|---|---|---|---|---|---|---|
| 2.72 (env suite) | 18 | 18 | 2.72 | 1.36 | 0.68 | 0.34 | 0.17 | 1.62 | 0.81 |
| 2.72 | 18 | 56 | 0.87 | 0.44 | 0.22 | 0.11 | 0.05 | 0.52 | 0.26 |
| 2.72 | 37 | 56 | 1.79 | 0.90 | 0.45 | 0.22 | 0.11 | 1.07 | 0.54 |
| 3.42 (droidcall) | 18 | 18 | 3.42 | 1.71 | 0.85 | 0.43 | 0.21 | 1.88 | 0.94 |
| 2.99 (smart-home) | 18 | 18 | 2.99 | 1.50 | 0.75 | 0.37 | 0.19 | 1.72 | 0.86 |

**End to end with full prefill** (P=584, env-suite rates): prefill takes 789 ms, so even S=1 with
L_b=L=18 only reaches 1.05×. With the trained block (L_b=56) it is 0.99×. If the engine's prefix cache
already holds the tool-list prompt, the decode-only numbers are the relevant ones.

### 4c. Constrained-decoder overhead (measured)

`r2d_grammar_overhead.py`: CPU, 1 thread, 24 gold rows, grammars precompiled. CPU time outside the
model forwards:

| mode | bookkeeping per row |
|---|---|
| skeleton S'=0 | 86 ms |
| skeleton S'=3 | 127 ms |
| grammar S=1 | 78 ms |
| grammar S=4 | 84 ms |

- These costs are larger than a whole 56-position diffusion forward in the port (48 ms). They are also
  larger than the engine's entire AR decode of 18 tokens (64 ms at R_d = 272.65).
- The Python implementation is not deployable as is. Every speedup below assumes a native mask with
  c_ovh ≈ 0 unless stated otherwise.

---

## 5. Accuracy vs cost (Pareto)

![pareto](pareto_r2.png)

`pareto_r2.png` plots exact match on gold_env_suite against decode latency in two panels:
- **Left:** our port, CPU time at 1 thread, 8L. AR: (fwd/row − 1) × 13.8 ms. Diffusion: fwd/row × 48.2 ms
  for a 56-position block.
- **Right:** the engine roofline. AR: (fwd/row − 1) / R_d. Diffusion: fwd/row × 56 / R_p.

The dashed line marks 90% of the AR control.

Selected operating points on gold_env_suite. All speedups are against the AR control: r2_ar8, 18.42
forwards per row, 241 ms (port) or 63.9 ms (roofline).

| arm | budget S | fwd/row | exact | % of AR | port decode ms (speedup) | roofline decode ms (speedup) |
|---|---|---|---|---|---|---|
| AR control r2_ar8 | – | 18.42 | 0.766 | 100% | 241 (1.00×) | 63.9 (1.00×) |
| diffusion none | 1 | 1 | 0.052 | 7% | 48 (4.99×) | 75.6 (0.84×) |
| diffusion none | 16 | 16 | 0.214 | 28% | 771 (0.31×) | 1210 (0.05×) |
| skeleton | 1 | 1.00 | 0.234 | 31% | 48 (4.99×) | 75.6 (0.84×) |
| skeleton | 16 | 5.78 | 0.276 | 36% | 279 (0.86×) | 437 (0.15×) |
| grammar, no EOS/PAD deferral | 1 | 1.00 | 0.255 | 33% | 48 (4.99×) | 75.6 (0.84×) |
| grammar, no EOS/PAD deferral | 8 | 4.27 | 0.333 | 44% | 206 (1.17×) | 323 (0.20×) |
| grammar, no EOS/PAD deferral | 16 | 7.51 | 0.396 | 52% | 362 (0.66×) | 568 (0.11×) |
| grammar, no EOS/PAD deferral | 32 | 11.85 | 0.427 | 56% | 571 (0.42×) | 896 (0.07×) |

- The constrained rows exclude the 78–127 ms per row of Python bookkeeping from 4c.
- **Smallest S with ≥90% of AR: none.** The best observed result is 56% of AR.
- **Speedup at the cheapest point that still gives the best low-cost diffusion accuracy** (budget 1,
  exact 0.255, 33% of AR):

  | estimate | speedup | notes |
  |---|---|---|
  | port, measured | 4.8–7.1× | decode only, CPU time, 1 thread, AR 18 tokens vs one 56-position block |
  | port, cost model | 5.0× | |
  | port, with today's Python grammar overhead added | 1.9× | |
  | engine roofline, trained block L_b=56 | 0.84× | |
  | engine roofline, oracle block L_b=L=18 | 2.7× | |

---

## 6. Conclusions

1. The accuracy premise fails with this training budget. The best diffusion decoder reaches 0.43 against
   AR's 0.77 on gold_env_suite, and parse_fail is 0 only because of the grammar. The gap is in argument
   values and in refusals, not in tool choice.
2. Diffusion training is far from converged (the task C curve was still rising), and constrained
   decoding adds a lot at low S. Even so, accuracy saturates around S≈32 (0.427 at S=32, 0.417 at S=56).
3. The speed premise is weaker than assumed for this engine. On this Mac its prefill/decode throughput
   ratio is only about 3. A diffusion forward over L_b positions costs about L_b/R_p, so diffusion can
   beat AR only when S·L_b < (R_p/R_d)·L.
   - Matched block: S ≤ 2.
   - Trained 56-token block with median 18-token calls: never.
   - AR with jump-forward over forced tokens (64% of tokens in env-suite gold): diffusion needs S = 1
     even with a matched block (1.62×).
4. The large speedups in our PyTorch port (5–7× at S=1) are real for the port, but they come from its
   per-forward fixed overhead. They would not carry over to the 2-bit C++ engine.
5. Things that could change this, all untested:
   - variable-length or shorter blocks matched to the call length;
   - copying string values verbatim from the query (task A's suggestion);
   - a refusal decision made before the structure;
   - much longer diffusion training;
   - a device whose prefill/decode ratio is far larger than 3. The hypothesis needs R_p/R_d ≫ S·L_b/L.

---

## 7. Files (all in this directory)

- **Scripts:**
  - `r2d_eval_ar.py`: KV-cached greedy AR eval.
  - `run_r2d_ar.sh`: AR evals.
  - `run_r2d_queue.sh`, `run_r2d_queue2.sh`, `run_r2d_queue3.sh`: diffusion evals, run one MPS process at
    a time.
  - `run_r2d_diff.sh`, `run_r2d_con.sh`: first attempt, killed at 21:12 after 4 concurrent MPS jobs
    swap-thrashed. Their completed outputs are kept.
  - `run_r2d_bench.sh`: CPU speed runs.
  - `r2d_grammar_overhead.py`
  - `r2d_roofline.py`
  - `r2d_report.py`: builds `r2d_tables.md`, `results_r2.jsonl` and `pareto_r2.png`.
- **Changes to existing files:**
  - `evaluate.py`: `torch.mps.empty_cache()` after each batch on MPS. Memory only; outputs unchanged.
  - `bench_speed.py`: `timeit` also records process CPU time under `"cpu"`. Wall fields are unchanged.
- **Data:**
  - `eval_r2d_*_S*.json`: per-row outputs.
  - `bench_r2d_cpu_{t1,t2}_{8L,20L}.json` and `bench_r2d_cpu_t1_8L_rep.json`
  - `r2d_grammar_overhead.json`
  - `results_r2.jsonl`
  - `r2d_tables.md`: every table, including all checkpoints and the 2-thread runs.
- **Logs to ignore:** `[r2:taskD_smoke]` / `r2d_smoke_*` (smoke tests).

---

## Appendix: generated tables (`r2d_tables.md`)

## Accuracy

### gold_env_suite (192 rows)

| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | positive (108) | parallel (12) | refusal-type (72) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | teacher 20L engine (2-bit, think+call, gated) | needle3 official | – | – | 0.839 (pre-gate 0.651) | 0.844 | – | 0.981 | 0.833 | 0.625 |
| 2 | AR cached | ar8 (r1, 500 st) | – | 20.82 | 0.615 | 0.708 | 0.000 | 0.843 | 0.750 | 0.250 |
| 2 | AR cached | r2_ar8 (2000 st) | – | 18.42 | 0.766 | 0.849 | 0.000 | 0.852 | 0.750 | 0.639 |
| 2 | AR cached | r2_ar8_s1000 (1000 st) | – | 19.35 | 0.724 | 0.802 | 0.000 | 0.861 | 0.750 | 0.514 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 2 | 1.08 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 4 | 1.77 | 0.047 | 0.276 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 8 | 3.22 | 0.052 | 0.266 | 0.000 | 0.093 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 16 | 4.12 | 0.083 | 0.281 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 2 | 1.05 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 4 | 1.56 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 8 | 2.81 | 0.245 | 0.609 | 0.000 | 0.380 | 0.250 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 16 | 4.42 | 0.260 | 0.599 | 0.000 | 0.407 | 0.250 | 0.042 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 2 | 1.03 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 4 | 1.54 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 8 | 2.91 | 0.177 | 0.484 | 0.000 | 0.306 | 0.083 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 16 | 4.99 | 0.177 | 0.474 | 0.000 | 0.287 | 0.250 | 0.000 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 2 | 1.04 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 4 | 2.14 | 0.271 | 0.635 | 0.000 | 0.361 | 0.333 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 8 | 4.27 | 0.333 | 0.651 | 0.000 | 0.417 | 0.333 | 0.208 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 16 | 7.51 | 0.396 | 0.641 | 0.000 | 0.500 | 0.250 | 0.264 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 32 | 11.85 | 0.427 | 0.641 | 0.000 | 0.500 | 0.417 | 0.319 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 56 | 14.24 | 0.417 | 0.635 | 0.000 | 0.491 | 0.333 | 0.319 |
| 2 | diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.052 | 0.057 | 0.938 | 0.000 | 0.000 | 0.139 |
| 2 | diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.130 | 0.135 | 0.750 | 0.000 | 0.000 | 0.347 |
| 2 | diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.146 | 0.156 | 0.724 | 0.046 | 0.000 | 0.319 |
| 2 | diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.219 | 0.255 | 0.609 | 0.102 | 0.000 | 0.431 |
| 2 | diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.214 | 0.266 | 0.531 | 0.130 | 0.000 | 0.375 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.057 | 0.062 | 0.938 | 0.000 | 0.000 | 0.153 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.078 | 0.078 | 0.891 | 0.009 | 0.000 | 0.194 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.099 | 0.104 | 0.818 | 0.019 | 0.000 | 0.236 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.130 | 0.161 | 0.740 | 0.074 | 0.000 | 0.236 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.141 | 0.203 | 0.651 | 0.111 | 0.000 | 0.208 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 2 | 1.95 | 0.078 | 0.271 | 0.000 | 0.139 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 4 | 3.10 | 0.078 | 0.271 | 0.000 | 0.139 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 8 | 4.48 | 0.083 | 0.271 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 16 | 6.76 | 0.083 | 0.271 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.234 | 0.615 | 0.000 | 0.370 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.82 | 0.255 | 0.615 | 0.000 | 0.407 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 4 | 2.82 | 0.266 | 0.615 | 0.000 | 0.426 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 8 | 4.16 | 0.271 | 0.615 | 0.000 | 0.435 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 16 | 5.78 | 0.276 | 0.615 | 0.000 | 0.444 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.161 | 0.484 | 0.000 | 0.287 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 2 | 1.86 | 0.167 | 0.484 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 4 | 2.86 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 8 | 4.15 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 16 | 5.46 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 1 | 1.00 | 0.250 | 0.599 | 0.000 | 0.389 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 2 | 1.78 | 0.250 | 0.599 | 0.000 | 0.389 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 4 | 2.79 | 0.260 | 0.599 | 0.000 | 0.407 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 8 | 3.97 | 0.260 | 0.599 | 0.000 | 0.407 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 16 | 5.09 | 0.266 | 0.599 | 0.000 | 0.417 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | 0.615 | 0.000 | 0.361 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 2 | 1.79 | 0.255 | 0.615 | 0.000 | 0.361 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 4 | 2.71 | 0.266 | 0.615 | 0.000 | 0.380 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 8 | 3.65 | 0.266 | 0.615 | 0.000 | 0.380 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 16 | 4.54 | 0.271 | 0.615 | 0.000 | 0.389 | 0.083 | 0.125 |
| 1 | AR (uncached batched) | ar8 (r1, 500 st) | – | – | 0.615 | 0.708 | 0.000 | 0.843 | 0.750 | 0.250 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 1 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 2 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 4 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 8 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 16 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 32 | – | 0.120 | 0.172 | 0.750 | 0.213 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 2 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 4 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 8 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |

### gold_droidcall (200 rows)

| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | 1 call (154) | 2-4 calls (46) | target fits L=56 (149) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | teacher 20L engine (2-bit, think+call, gated) | needle3 official | – | – | 0.465 (pre-gate 0.500) | 0.635 | – | 0.565 | 0.130 | 0.597 |
| 2 | AR cached | ar8 (r1, 500 st) | – | 39.37 | 0.290 | 0.585 | 0.280 | 0.370 | 0.022 | 0.389 |
| 2 | AR cached | r2_ar8 (2000 st) | – | 35.81 | 0.190 | 0.465 | 0.280 | 0.240 | 0.022 | 0.255 |
| 2 | AR cached | r2_ar8_s1000 (1000 st) | – | 37.69 | 0.235 | 0.550 | 0.260 | 0.299 | 0.022 | 0.309 |
| 2 | AR cached (max_new 192) | r2_ar8 (2000 st) | – | 45.19 | 0.190 | 0.565 | 0.085 | 0.240 | 0.022 | 0.255 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 2 | 1.14 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 4 | 2.65 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 8 | 5.16 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 16 | 8.34 | 0.115 | 0.745 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 2 | 2.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 4 | 4.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 8 | 8.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 16 | 16.00 | 0.000 | 0.000 | 0.995 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.000 | 0.000 | 0.950 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.000 | 0.000 | 0.930 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.000 | 0.000 | 0.865 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.000 | 0.015 | 0.755 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.000 | 0.000 | 0.995 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.000 | 0.000 | 0.980 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.000 | 0.010 | 0.930 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.000 | 0.025 | 0.870 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.80 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 4 | 3.33 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 8 | 6.04 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 16 | 10.34 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |

## Speed (bench_speed.py, batch 1)

#### r2d_cpu_t1_8L: CPU, 1 thread(s), depth 8, P=584 prompt tokens, load avg at start [153, 124, 98]

prefill: CPU-time 355 ms, wall 1765 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 235 | 13.8 | 32 | 64 | 123 | 257 | 530 | 32.1 | 7.32 | 3.65 | 1.91 | 0.91 | 0.44 |
| 18 | wall | 1253 | 73.7 | 145 | 282 | 525 | 1125 | 2254 | 139.7 | 8.66 | 4.45 | 2.39 | 1.11 | 0.56 |
| 37 | cpu | 543 | 15.1 | 40 | 83 | 164 | 342 | 668 | 41.3 | 13.61 | 6.58 | 3.32 | 1.59 | 0.81 |
| 37 | wall | 1983 | 55.1 | 95 | 316 | 616 | 1245 | 2429 | 142.8 | 20.91 | 6.28 | 3.22 | 1.59 | 0.82 |
| 56 | cpu | 870 | 15.8 | 49 | 97 | 192 | 389 | 758 | 48.2 | 17.87 | 8.96 | 4.53 | 2.24 | 1.15 |
| 56 | wall | 2903 | 52.8 | 213 | 455 | 974 | 1744 | 3064 | 218.7 | 13.62 | 6.37 | 2.98 | 1.66 | 0.95 |

r2d_cpu_t1_8L as deployed (cpu): AR 18 tokens 235 ms vs diffusion block L_b=56: S=1 4.83x, S=2 2.42x, S=4 1.23x, S=8 0.60x, S=16 0.31x

r2d_cpu_t1_8L as deployed (wall): AR 18 tokens 1253 ms vs diffusion block L_b=56: S=1 5.88x, S=2 2.75x, S=4 1.29x, S=8 0.72x, S=16 0.41x

#### r2d_cpu_t2_8L: CPU, 2 thread(s), depth 8, P=584 prompt tokens, load avg at start [199, 213, 173]

prefill: CPU-time 598 ms, wall 1882 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 369 | 21.7 | 56 | 110 | 212 | 422 | 803 | 53.5 | 6.55 | 3.34 | 1.74 | 0.87 | 0.46 |
| 18 | wall | 1236 | 72.7 | 191 | 344 | 421 | 749 | 1593 | 132.3 | 6.46 | 3.60 | 2.93 | 1.65 | 0.78 |
| 37 | cpu | 826 | 22.9 | 73 | 144 | 306 | 622 | 1143 | 74.2 | 11.27 | 5.72 | 2.70 | 1.33 | 0.72 |
| 37 | wall | 1718 | 47.7 | 135 | 416 | 1400 | 2978 | 2894 | 249.2 | 12.71 | 4.13 | 1.23 | 0.58 | 0.59 |
| 56 | cpu | 1486 | 27.0 | 104 | 213 | 267 | 563 | 1000 | 82.1 | 14.27 | 6.96 | 5.57 | 2.64 | 1.49 |
| 56 | wall | 3426 | 62.3 | 347 | 526 | 241 | 606 | 872 | 160.0 | 9.88 | 6.52 | 14.24 | 5.65 | 3.93 |

r2d_cpu_t2_8L as deployed (cpu): AR 18 tokens 369 ms vs diffusion block L_b=56: S=1 3.54x, S=2 1.73x, S=4 1.38x, S=8 0.65x, S=16 0.37x

r2d_cpu_t2_8L as deployed (wall): AR 18 tokens 1236 ms vs diffusion block L_b=56: S=1 3.57x, S=2 2.35x, S=4 5.14x, S=8 2.04x, S=16 1.42x

#### r2d_cpu_t1_20L: CPU, 1 thread(s), depth 20, P=584 prompt tokens, load avg at start [83, 127, 145]

prefill: CPU-time 829 ms, wall 1781 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 589 | 34.7 | 77 | 162 | 340 | 658 | 1263 | 81.0 | 7.61 | 3.63 | 1.73 | 0.90 | 0.47 |
| 18 | wall | 948 | 55.8 | 242 | 408 | 916 | 1065 | 1829 | 184.4 | 3.92 | 2.32 | 1.03 | 0.89 | 0.52 |
| 37 | cpu | 1469 | 40.8 | 110 | 181 | 389 | 797 | 1643 | 100.0 | 13.37 | 8.13 | 3.78 | 1.84 | 0.89 |
| 37 | wall | 4019 | 111.6 | 273 | 375 | 1231 | 2229 | 3597 | 254.4 | 14.69 | 10.71 | 3.27 | 1.80 | 1.12 |
| 56 | cpu | 2288 | 41.6 | 108 | 218 | 490 | 1202 | 2449 | 128.5 | 21.19 | 10.50 | 4.67 | 1.90 | 0.93 |
| 56 | wall | 2386 | 43.4 | 107 | 221 | 494 | 2730 | 5510 | 205.4 | 22.20 | 10.80 | 4.83 | 0.87 | 0.43 |

r2d_cpu_t1_20L as deployed (cpu): AR 18 tokens 589 ms vs diffusion block L_b=56: S=1 5.46x, S=2 2.70x, S=4 1.20x, S=8 0.49x, S=16 0.24x

r2d_cpu_t1_20L as deployed (wall): AR 18 tokens 948 ms vs diffusion block L_b=56: S=1 8.82x, S=2 4.29x, S=4 1.92x, S=8 0.35x, S=16 0.17x

#### r2d_cpu_t2_20L: CPU, 2 thread(s), depth 20, P=584 prompt tokens, load avg at start [114, 87, 101]

prefill: CPU-time 1760 ms, wall 4665 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 914 | 53.7 | 127 | 253 | 503 | 1033 | 1874 | 125.2 | 7.17 | 3.61 | 1.82 | 0.88 | 0.49 |
| 18 | wall | 2408 | 141.7 | 273 | 673 | 1590 | 2845 | 3035 | 310.4 | 8.84 | 3.58 | 1.51 | 0.85 | 0.79 |
| 37 | cpu | 1900 | 52.8 | 139 | 300 | 663 | 1312 | 2500 | 155.0 | 13.65 | 6.34 | 2.87 | 1.45 | 0.76 |
| 37 | wall | 3075 | 85.4 | 235 | 455 | 1835 | 3477 | 6221 | 348.9 | 13.10 | 6.76 | 1.68 | 0.88 | 0.49 |
| 56 | cpu | 2298 | 41.8 | 132 | 288 | 809 | 1127 | 2499 | 155.1 | 17.41 | 7.98 | 2.84 | 2.04 | 0.92 |
| 56 | wall | 4287 | 77.9 | 415 | 753 | 1850 | 2101 | 8474 | 409.2 | 10.34 | 5.69 | 2.32 | 2.04 | 0.51 |

r2d_cpu_t2_20L as deployed (cpu): AR 18 tokens 914 ms vs diffusion block L_b=56: S=1 6.92x, S=2 3.17x, S=4 1.13x, S=8 0.81x, S=16 0.37x

r2d_cpu_t2_20L as deployed (wall): AR 18 tokens 2408 ms vs diffusion block L_b=56: S=1 5.81x, S=2 3.20x, S=4 1.30x, S=8 1.15x, S=16 0.28x

#### r2d_cpu_t1_8L_rep: CPU, 1 thread(s), depth 8, P=584 prompt tokens, load avg at start [77, 64, 70]

prefill: CPU-time 406 ms, wall 1382 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 300 | 17.7 | 38 | 72 | 160 | 324 | 701 | 39.7 | 7.90 | 4.16 | 1.88 | 0.93 | 0.43 |
| 18 | wall | 1131 | 66.6 | 116 | 179 | 455 | 811 | 1028 | 97.0 | 9.71 | 6.33 | 2.49 | 1.40 | 1.10 |
| 37 | cpu | 619 | 17.2 | 54 | 97 | 183 | 399 | 903 | 50.9 | 11.50 | 6.36 | 3.38 | 1.55 | 0.68 |
| 37 | wall | 1659 | 46.1 | 118 | 214 | 479 | 966 | 2053 | 118.8 | 14.06 | 7.74 | 3.47 | 1.72 | 0.81 |
| 56 | cpu | 806 | 14.7 | 42 | 81 | 180 | 344 | 731 | 43.3 | 19.05 | 9.93 | 4.48 | 2.35 | 1.10 |
| 56 | wall | 985 | 17.9 | 48 | 84 | 197 | 372 | 860 | 47.9 | 20.69 | 11.71 | 5.00 | 2.65 | 1.15 |

r2d_cpu_t1_8L_rep as deployed (cpu): AR 18 tokens 300 ms vs diffusion block L_b=56: S=1 7.10x, S=2 3.70x, S=4 1.67x, S=8 0.87x, S=16 0.41x

r2d_cpu_t1_8L_rep as deployed (wall): AR 18 tokens 1131 ms vs diffusion block L_b=56: S=1 23.76x, S=2 13.45x, S=4 5.74x, S=8 3.04x, S=16 1.32x

## Roofline (engine tps)

| tps source | R_p | R_d | R_p/R_d | L | L_b | S=1 | S=2 | S=4 | S=8 | S=16 | vs AR+jump-forward S=1 | S=2 | S=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| env_suite_median | 740 | 273 | 2.72 | 18 | 18 | 2.72 | 1.36 | 0.68 | 0.34 | 0.17 | 1.62 | 0.81 | 0.41 |
| env_suite_median | 740 | 273 | 2.72 | 37 | 37 | 2.72 | 1.36 | 0.68 | 0.34 | 0.17 | 1.62 | 0.81 | 0.41 |
| env_suite_median | 740 | 273 | 2.72 | 18 | 56 | 0.87 | 0.44 | 0.22 | 0.11 | 0.05 | 0.52 | 0.26 | 0.13 |
| env_suite_median | 740 | 273 | 2.72 | 37 | 56 | 1.79 | 0.90 | 0.45 | 0.22 | 0.11 | 1.07 | 0.54 | 0.27 |
| droidcall_median | 1148 | 336 | 3.42 | 18 | 18 | 3.42 | 1.71 | 0.85 | 0.43 | 0.21 | 1.88 | 0.94 | 0.47 |
| droidcall_median | 1148 | 336 | 3.42 | 37 | 37 | 3.42 | 1.71 | 0.85 | 0.43 | 0.21 | 1.88 | 0.94 | 0.47 |
| droidcall_median | 1148 | 336 | 3.42 | 18 | 56 | 1.10 | 0.55 | 0.27 | 0.14 | 0.07 | 0.60 | 0.30 | 0.15 |
| droidcall_median | 1148 | 336 | 3.42 | 37 | 56 | 2.26 | 1.13 | 0.56 | 0.28 | 0.14 | 1.24 | 0.62 | 0.31 |
| smart_home32_mean | 1444 | 482 | 2.99 | 18 | 18 | 2.99 | 1.50 | 0.75 | 0.37 | 0.19 | 1.72 | 0.86 | 0.43 |
| smart_home32_mean | 1444 | 482 | 2.99 | 37 | 37 | 2.99 | 1.50 | 0.75 | 0.37 | 0.19 | 1.72 | 0.86 | 0.43 |
| smart_home32_mean | 1444 | 482 | 2.99 | 18 | 56 | 0.96 | 0.48 | 0.24 | 0.12 | 0.06 | 0.55 | 0.28 | 0.14 |
| smart_home32_mean | 1444 | 482 | 2.99 | 37 | 56 | 1.98 | 0.99 | 0.49 | 0.25 | 0.12 | 1.14 | 0.57 | 0.28 |

## Operating points on gold_env_suite (AR control r2_ar8 cached: exact 0.766; 90% threshold 0.689)

| arm | ckpt | budget S | fwd/row | exact | >= 90% AR? | decode ms (port, 1 thr CPU-time model) | speedup vs AR control (port) | decode ms (roofline) | speedup vs AR control (roofline) |
|---|---|---|---|---|---|---|---|---|---|
| AR cached | ar8 (r1, 500 st) | – | 20.82 | 0.615 | no | 274 | 0.88 | 72.7 | 0.88 |
| AR cached | r2_ar8 (2000 st) | – | 18.42 | 0.766 | yes | 241 | 1.00 | 63.9 | 1.00 |
| AR cached | r2_ar8_s1000 (1000 st) | – | 19.35 | 0.724 | yes | 254 | 0.95 | 67.3 | 0.95 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 2 | 1.08 | 0.047 | no | 52 | 4.63 | 81.5 | 0.78 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 4 | 1.77 | 0.047 | no | 85 | 2.83 | 133.5 | 0.48 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 8 | 3.22 | 0.052 | no | 155 | 1.55 | 243.4 | 0.26 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 16 | 4.12 | 0.083 | no | 199 | 1.21 | 311.6 | 0.21 |
| diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.229 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | r2_diff8 (2000 st) | 2 | 1.05 | 0.229 | no | 50 | 4.77 | 79.2 | 0.81 |
| diffusion grammar | r2_diff8 (2000 st) | 4 | 1.56 | 0.229 | no | 75 | 3.21 | 117.8 | 0.54 |
| diffusion grammar | r2_diff8 (2000 st) | 8 | 2.81 | 0.245 | no | 135 | 1.78 | 212.3 | 0.30 |
| diffusion grammar | r2_diff8 (2000 st) | 16 | 4.42 | 0.260 | no | 213 | 1.13 | 334.0 | 0.19 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.167 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 2 | 1.03 | 0.167 | no | 49 | 4.87 | 77.6 | 0.82 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 4 | 1.54 | 0.167 | no | 74 | 3.25 | 116.2 | 0.55 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 8 | 2.91 | 0.177 | no | 140 | 1.72 | 220.2 | 0.29 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 16 | 4.99 | 0.177 | no | 241 | 1.00 | 377.3 | 0.17 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 2 | 1.04 | 0.255 | no | 50 | 4.82 | 78.4 | 0.81 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 4 | 2.14 | 0.271 | no | 103 | 2.34 | 161.5 | 0.40 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 8 | 4.27 | 0.333 | no | 206 | 1.17 | 323.0 | 0.20 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 16 | 7.51 | 0.396 | no | 362 | 0.66 | 568.0 | 0.11 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 32 | 11.85 | 0.427 | no | 571 | 0.42 | 896.1 | 0.07 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 56 | 14.24 | 0.417 | no | 687 | 0.35 | 1077.3 | 0.06 |
| diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.052 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.130 | no | 96 | 2.50 | 151.2 | 0.42 |
| diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.146 | no | 193 | 1.25 | 302.5 | 0.21 |
| diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.219 | no | 386 | 0.62 | 605.0 | 0.11 |
| diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.214 | no | 771 | 0.31 | 1210.0 | 0.05 |
| diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.057 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.078 | no | 96 | 2.50 | 151.2 | 0.42 |
| diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.099 | no | 193 | 1.25 | 302.5 | 0.21 |
| diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.130 | no | 386 | 0.62 | 605.0 | 0.11 |
| diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.141 | no | 771 | 0.31 | 1210.0 | 0.05 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 2 | 1.95 | 0.078 | no | 94 | 2.56 | 147.3 | 0.43 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 4 | 3.10 | 0.078 | no | 149 | 1.61 | 234.4 | 0.27 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 8 | 4.48 | 0.083 | no | 216 | 1.11 | 339.1 | 0.19 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 16 | 6.76 | 0.083 | no | 326 | 0.74 | 511.3 | 0.12 |
| diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.234 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.82 | 0.255 | no | 88 | 2.74 | 137.9 | 0.46 |
| diffusion skeleton | r2_diff8 (2000 st) | 4 | 2.82 | 0.266 | no | 136 | 1.77 | 213.5 | 0.30 |
| diffusion skeleton | r2_diff8 (2000 st) | 8 | 4.16 | 0.271 | no | 201 | 1.20 | 314.7 | 0.20 |
| diffusion skeleton | r2_diff8 (2000 st) | 16 | 5.78 | 0.276 | no | 279 | 0.86 | 437.2 | 0.15 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.161 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 2 | 1.86 | 0.167 | no | 90 | 2.68 | 141.0 | 0.45 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 4 | 2.86 | 0.177 | no | 138 | 1.75 | 216.2 | 0.30 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 8 | 4.15 | 0.177 | no | 200 | 1.20 | 313.9 | 0.20 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 16 | 5.46 | 0.177 | no | 263 | 0.91 | 413.2 | 0.15 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 1 | 1.00 | 0.250 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 2 | 1.78 | 0.250 | no | 86 | 2.80 | 134.7 | 0.47 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 4 | 2.79 | 0.260 | no | 134 | 1.79 | 210.7 | 0.30 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 8 | 3.97 | 0.260 | no | 192 | 1.26 | 300.5 | 0.21 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 16 | 5.09 | 0.266 | no | 245 | 0.98 | 384.8 | 0.17 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 2 | 1.79 | 0.255 | no | 86 | 2.80 | 135.1 | 0.47 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 4 | 2.71 | 0.266 | no | 131 | 1.84 | 205.2 | 0.31 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 8 | 3.65 | 0.266 | no | 176 | 1.37 | 276.1 | 0.23 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 16 | 4.54 | 0.271 | no | 219 | 1.10 | 343.5 | 0.19 |

verdict: {"kind": "r2d_verdict", "ar_control_exact": 0.765625, "threshold": 0.6890625, "smallest_S_meeting_threshold": null, "best_diffusion": {"arm": "diffusion grammar (no EOS/PAD deferral)", "ckpt": "r2_diff8 (2000 st)", "budget": 32, "forwards_row_mean": 11.848958333333334, "exact": 0.4270833333333333, "decode_ms_measured_model": 571.3100415038987, "decode_ms_roofline": 896.0724735539051}, "best_diffusion_fraction_of_ar": 0.5578231292517006, "c_ar_ms_per_fwd_port": 13.824411764705815, "c_diff_ms_per_step_port": {"18": 32.07114375000022, "37": 41.30068124999884, "56": 48.21605624999936}}

## Constrained-decoder bookkeeping (Python, CPU 1 thread)

```
{
 "skeleton_S0": {
  "rows": 24,
  "total_cpu_s": 12.267123999999999,
  "forward_cpu_s": 10.198263000000004,
  "forwards": 24,
  "bookkeeping_cpu_s": 2.0688609999999947,
  "bookkeeping_ms_per_row": 86.20254166666645,
  "forward_ms_per_forward_uncached": 424.9276250000002
 },
 "skeleton_S3": {
  "rows": 24,
  "total_cpu_s": 32.390576,
  "forward_cpu_s": 29.348578000000007,
  "forwards": 68,
  "bookkeeping_cpu_s": 3.041997999999996,
  "bookkeeping_ms_per_row": 126.7499166666665,
  "forward_ms_per_forward_uncached": 431.59673529411776
 },
 "grammar_S1": {
  "rows": 24,
  "total_cpu_s": 11.968898000000003,
  "forward_cpu_s": 10.091564999999974,
  "forwards": 24,
  "bookkeeping_cpu_s": 1.8773330000000286,
  "bookkeeping_ms_per_row": 78.22220833333452,
  "forward_ms_per_forward_uncached": 420.481874999999
 },
 "grammar_S4": {
  "rows": 24,
  "total_cpu_s": 17.381766999999996,
  "forward_cpu_s": 15.36349400000001,
  "forwards": 34,
  "bookkeeping_cpu_s": 2.0182729999999864,
  "bookkeeping_ms_per_row": 84.09470833333278,
  "forward_ms_per_forward_uncached": 451.86747058823556
 }
}
```

## 8. Round 2 task E: adversarial review (added 2026-10-16 23:35)

Scripts: `r2e_constrained_ar.py` (new arm), `r2e_overlap.py` (contamination audit), `r2e_decisions.py`
(grammar decision count on gold targets), `r2e_report.py` -> `r2e_tables.md` (all corrected tables, paired
bootstrap CIs, clean subset). Runs: `run_r2e_car.sh`, `run_r2e_timing.sh`; log lines `[r2:taskE]`
(the `r2e_smoke_gram` line, 6 rows, is a smoke test to ignore).

### 8.1 Checks
| check | result |
|---|---|
| skeleton/grammar leak gold info? | **No leak found.** Automaton built from `r["tools"]` = the prompt's full 5-tool list; key order = schema `properties` order; optional keys chosen by likelihood; enums only from schema `enum`/`const`; `segment_tokens(calls)` (gold) is used only by `skeleton_target` and tests, never by `generate_constrained`; plan_cache keyed by prompt+canvas. Dataset-level priors only: max_calls=2 / distinct tools (true for train too), m_str=16 chosen so all 192 gold rows are in the language, and the reported "best" variant (no EOS/PAD deferral) was picked on gold (5 decoder variants tried on 192 rows: mild test-set selection). |
| forward counting | Complete and consistent: AR counts prefill (which yields token 1) + 1 per fed token; diffusion counts every block forward incl. the skeleton plan forward (uncached full forward = 1). Prompt prefill is not counted separately on either side (both can fuse it with the first forward). |
| same prompt / parser / normalisation | Yes: both use `common.build_examples` prompt ids, BOS+prompt, `evaluate.score` (`D.parse_call`, `D.calls_match`). |
| device / threads | Accuracy: AR on CPU, diffusion on MPS. Re-ran diffusion grammar (no deferral) S=1 and S=16 on CPU for 24 rows: **24/24 identical texts** to MPS. Timing: both CPU, same thread count, warm-up excluded (bench `--warmup 2`; task E first 2 rows untimed). |
| KV-cache equivalence | Holds: fp64 max abs logit diff <= 9.1e-13 for AR and prefix-cached diffusion (progress.log `[r2:kvcache]`, 18:34-19:50); the task E chunked AR loop (`--mode free`) reproduces the r2d AR control exactly (192/192 texts, 0.766, 18.42 fwd/row). |
| equal data / steps | Yes: r2_ar8 and r2_diff8 both 2000 steps, same data order, batch, lr (taskC log); s1000 checkpoints paired. Caveat: equal steps is not equal convergence (diffusion masked acc 0.72 vs AR teacher-forced 1.000). |
| gold vs train disjoint? | **Not held out.** Same 6 tool lists and the same 6 system prompts in train and gold; 14.1% of gold queries have their value-masked template in train (13.0% template + call structure); 11.5% have a train query with difflib ratio >= 0.9 (38.5% >= 0.8); 85/142 gold string argument values occur verbatim in some train query. Only exact query matches had been removed. Clean subset (template not in train and ratio < 0.8): 111/192 rows; the ranking does not change on it (AR 0.703, best diffusion 0.351). |
| **AR given the same forced-token skipping?** | **It had not been evaluated; now it is, and it changes the conclusion.** See 8.2. |

### 8.2 Constrained AR (same automaton as the diffusion grammar mode, merges=True, max_calls 2, m_str 16; forced tokens appended without a forward and fed to the KV cache with the next decision; CPU 1 thread)
| arm (gold_env_suite, 192) | fwd/row (incl. prefill) | exact | names | positive | parallel | refusal | exact on clean 111 |
|---|---|---|---|---|---|---|---|
| AR cached free (control) | 18.42 | 0.766 | 0.849 | 0.852 | 0.750 | 0.639 | 0.703 |
| **AR cached + grammar, forced skipped** | **6.43** | **0.766** | 0.849 | 0.852 | 0.750 | 0.639 | 0.703 |
| AR s1000 + grammar, forced skipped | 6.78 | 0.724 | 0.802 | 0.861 | 0.750 | 0.514 | 0.640 |
| diffusion grammar no-deferral, S=16 | 7.51 | 0.396 | 0.641 | 0.500 | 0.250 | 0.264 | 0.297 |
| diffusion grammar no-deferral, S=1 | 1.00 | 0.255 | 0.635 | 0.352 | 0.167 | 0.125 | 0.171 |
| diffusion skeleton, budget 1 | 1.00 | 0.234 | 0.615 | 0.370 | 0.167 | 0.042 | 0.144 |

Constrained AR emits 18.52 tokens/row of which 13.09 (71%) are forced; on the gold targets the grammar
leaves 5.48 decisions/row (2.46 value, 3.02 literal: refusal/call, tool-name, optional key, close vs 2nd call;
median 4). Paired diff of the best diffusion point (S=32, 11.85 fwd) vs constrained AR: -0.339 [95% CI -0.411, -0.266].
droidcall (OOD, max_calls 4): free AR 0.190 (35.81 fwd/row, parse_fail 0.28), constrained AR 0.230 (9.62 fwd, pf 0.195,
truncation at 56 tokens / m_str 16: only 149/200 gold targets are in the language), diffusion grammar S=16 0.115 (8.34 fwd).

### 8.3 Speed vs constrained AR (port, CPU process time, 1 thread, 64 gold rows, same process, warm-up excluded)
| decoder | decode forwards/row | ms per decode forward | decode ms/row | exact (192) |
|---|---|---|---|---|
| AR free | 18.17 | 15.3 (1 token) | 278 | 0.766 |
| AR + grammar, forced skipped | 6.05 | 20.6 (chunk 2.5 tokens) | **124** (2.2x faster than free) | 0.766 |
| diffusion, 1 block forward (L=56, prefix cached) | 1 | 47.0 | 47 (2.65x vs constrained AR) | 0.255 |
| diffusion grammar S=4 / 8 / 16 (2.14 / 4.27 / 7.51 fwd) | | 47.0 | 100 / 201 / 353 (1.24x / 0.62x / 0.35x) | 0.271 / 0.333 / 0.396 |

(prefill ~306-312 ms/row is the same for all and excluded; grammar bookkeeping: constrained AR 2 ms/row, diffusion 78-127 ms/row.)
Engine roofline (R_p 740.5, R_d 272.65 tok/s): constrained AR decode = 5.43/R_d + 13.09 forced tokens at R_p..R_d = 37.6 ms
(optimistic for diffusion) ; diffusion S=1 with the trained 56-token block = 75.6 ms -> **0.50x** (diffusion slower);
block matched to the call (18) = 24.3 ms -> 1.55x, at 33% of the accuracy.
