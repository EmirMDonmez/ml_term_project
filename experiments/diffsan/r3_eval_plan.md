# Round 3 evaluation plan: length-matched skeleton diffusion SAN (task C)

Goal: does a diffusion SAN trained for this layout reach **at least 90% of constrained-AR exact match at S ∈ {1, 2}
forwards, with a block matched to the call length, on the CLEAN held-out set**?

- Pre-registered primary comparison: final checkpoint, `--decoder skel`, `--len-mode head --len-q 0.9`, S=1 and S=2,
  split `heldout_clean`.
- Baseline: constrained AR with r2_ar8 on the same 300 rows. Task A measured exact **0.703** at 6.72 fwd/row
  (`[r3a_car_r2_ar8_heldout]`, `eval_r3a_car_r2_ar8_heldout_SNone.json`).
- Bar: **0.633** (= 0.9 × 0.703).
- Everything else is secondary or diagnostic. The checkpoint is NOT selected on heldout_clean: the primary result uses the
  final checkpoint, and the learning curve is reported as is.

## 0. Preconditions

1. `ckpt/r3_train.DONE` exists (JSON).
   - `"status": "ok"` → use `final_ckpt`.
   - `"status": "failed"` → use `last_ckpt` and say so.
2. No other MPS job is running (`pgrep -fl "r3_train|r2_train|evaluate.py|r3_eval"`). MPS jobs run strictly one at a time.
3. The CPU timing stage needs a quiet machine. Record `uptime` before and after; the script prints it.

## 1. Commands (all from `experiments/diffsan`; `r3_eval_all.sh` runs them in order)

```sh
STAGE=main      sh r3_eval_all.sh     # primary + secondary grid, final ckpt (MPS)       ~30-60 min
STAGE=curve     sh r3_eval_all.sh     # every ckpt/r3_diff8_s*.pt, skel S=1,2, head q.9 (MPS)
STAGE=sens      sh r3_eval_all.sh     # length quantile q in {0.5,0.8,0.95,0.99} (MPS)
STAGE=ablate    sh r3_eval_all.sh     # round-2 r2_diff8 with the r3 decoder (oracle / fixed 56) (MPS)
STAGE=baselines sh r3_eval_all.sh     # constrained AR heldout_clean if missing (CPU 1 thr)
STAGE=timing    sh r3_eval_all.sh     # port speed, CPU 1 thread, batch 1, prefix KV cache, quiet machine
STAGE=cost      sh r3_eval_all.sh     # engine-calibrated ms/row via task B C(k) -> r3_cost_s<step>.md
```

`CK=ckpt/r3_diff8_sNNNN.pt STAGE=... sh r3_eval_all.sh` overrides the checkpoint.

The individual commands, written out (FS = final step):

| # | what | command |
|---|---|---|
| main-1 | primary + S up to 4, both decoders, 3 splits | `python r3_eval.py --ckpt $CK --split {heldout_clean,gold,gold_droidcall} --decoder {skel,gram} --steps 1,2,3,4 --len-mode head --len-q 0.9 --tag s${FS}_${SPLIT}_${DEC}_head90` |
| main-2 | oracle block length (upper bound on the length head) | `... --decoder skel --steps 1,2,4 --len-mode oracle --tag s${FS}_${SPLIT}_skel_oracle` |
| main-3 | round-2 style fixed 56 block | `... --decoder skel --steps 1,2,4 --len-mode fixed --L-fixed 56 --tag s${FS}_${SPLIT}_skel_L56` |
| curve | learning curve | `python r3_eval.py --ckpt ckpt/r3_diff8_s{2000,4000,...}.pt --split {heldout_clean,gold} --decoder skel --steps 1,2 --len-mode head --len-q 0.9 --tag curve_s${S}_${SPLIT}` |
| sens | L_b quantile trade-off | `... --split {heldout_clean,gold} --decoder skel --steps 1,2 --len-mode head --len-q {0.5,0.8,0.95,0.99}` |
| ablate | decoder vs training | `python r3_eval.py --ckpt ckpt/r2_diff8.pt --split {heldout_clean,gold} --decoder skel --steps 1,2,4 --len-mode {oracle, fixed --L-fixed 56}` (r2_diff8 has no length head) |
| base | constrained AR | `python r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode grammar --threads 1 --tag r3e_car_r2_ar8_heldout` (skip if `[r3a_car_r2_ar8_heldout]` exists). Gold (0.766 @ 6.43) and droidcall (0.230 @ 9.62, max_calls 4) are `eval_r2e_car_r2_ar8_{gold,dc}_SNone.json` from round 2. |
| timing | port CPU speed | `python r3_eval.py --ckpt $CK --split heldout_clean --decoder skel --steps {1,2} --len-mode head --len-q 0.9 --timing --device cpu --threads 1 --tag s${FS}_heldout_clean_skel_head90_cpu1`; then `python r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --mode {grammar,free} --threads 1 --tag r3e_{car,far}_timing_heldout` |
| cost | engine roofline from measured C(k) | `python3 r3_cost.py --run {t1b cpu, t2 wall_p10, t4native wall} --ar <constrained-AR json of that split> eval_r3_s${FS}_<split>_*_S*.json` |

Outputs:
- `results.jsonl` records with kind `r3_eval`.
- `eval_r3_<tag>_S<S>.json`: per-row text, exact, forwards, positions, L_b, true_len, plan_text, plan_ok, gram_ms.
- `progress.log` lines tagged `[r3:eval]`.

`max_calls` is 4 on gold_droidcall automatically and 2 elsewhere. The grammar is m_str 16, m_num 6, distinct tools,
merges=False (the skeleton grammar). Training used segment-wise tokens, which this grammar produces.

## 2. What to report (exactness rules)

1. **Accuracy.** For each split and arm report:
   - exact, names, parse_fail (must be 0.000), and the category breakdown;
   - fwd/row and positions/row (sum of L_b over forwards);
   - zero-forward rows: the length head chose an L_b that only fits `[]`, so the refusal was decided by the length
     head with no block forward. Report it as such;
   - `len_coverage` (L_b ≥ true length);
   - plan-decision accuracy of the first forward: refusal, names, ncalls, struct (names + key sets);
   - grammar ms/row (Python).
2. **90% test.** Compute it only on heldout_clean, at S=1 and S=2 with `--len-mode head`, against 0.703.
   - Add a paired bootstrap CI of (diffusion − constrained AR) on the 300 common ids. The r2e_report.py code can be
     reused.
   - The **oracle** length rows are NOT eligible: the oracle leaks the refusal decision (a 5-token block only fits
     `[]`) and the call length. Label them "upper bound".
3. **Forward and cost accounting.**
   - Report forwards as counted: a skel row with no value slot stops after the plan forward, and grammar-forced rows
     cost 0 forwards.
   - Engine-calibrated cost = Σ_forwards C(L_b) from `engine_timing.json` (task B). Constrained AR =
     Σ_chunks C(chunk) (fused jump-forward), via `r3_cost.py`.
   - State which run and clock is used. Primary: t1b/cpu, 1 compute thread. Also give t2/wall_p10 and t4native/wall.
   - Prefill is excluded on both sides; grammar is assumed native.
   - Also give the measured Python grammar ms/row next to it: 5–19 ms/row in the pilots, against 78–127 ms/row in
     round 2.
4. **Port timing** (STAGE=timing).
   - Report `forward_cpu_ms_row_mean` and `grammar_ms_row_mean` from the `--timing` runs, and `cpu fwd ms/row` from
     r2e_constrained_ar. All on CPU, 1 thread, same 300 rows, prefill excluded on the diffusion side.
   - r2e's `cpu_forward_ms_row_mean` *includes* the prefill chunk. Subtract the prefill by re-running with
     `--limit`, or report both clearly labelled.
   - Record the load average; round 2's wall clocks were unusable under load, so use process CPU time.
5. **Contamination note.**
   - gold_env_suite shares templates with train (r2e). heldout_clean does not (task A: 0/300 masked templates in train,
     max difflib 0.784).
   - The 256-row `dev` split (cache/r3_dev_ids.json) is train-distribution data that r2_ar8 saw. It is used for health
     checks only.

## 3. Training design (what the checkpoints are)

`r3_train.py`. Full rationale is in its docstring.

- **Init:** `ckpt/r2_ar8.pt` (AR fine-tune), with `--mask-init norm`: the MASK row (id 22) went from norm 1504.5 to
  665.9.
- **Shift:** kept (DiffuLLaMA/Dream convention, same as round 2). The token at block position r is predicted from the
  hidden state at r−1, which is exactly the AR head semantics of the init.
- **Attention annealing:** in-block attention goes from causal to bidirectional over the first 500 steps, because the AR
  init is causal.
- **Targets:** segment-wise tokens of the gold call, i.e. what the skeleton grammar emits. Text is identical to the
  canonical form; 13% of train rows differ in tokens.
- **Block:** call + EOS + slack PADs, so there is no 56-token canvas. Slack is U{0..4} with p=0.5, else U{0..24}.
  - The length head's quantile overshoots the true length.
  - Refusals must stay decidable on a canvas sized for a call.
- **Noise mixture** (exactly one type per example):
  - 40% **plan**: whole block MASK except `<tool_call>`. This is the plan canvas: t=1 for every structural decision.
  - 40% **skel**: literals visible, values masked; t=1 with p=0.5, else t~U(0,1). Rows with no value fall back to plan.
  - 20% **std**: LLaDA masking, t~U(0,1).
- **Loss:** per-example mean CE over masked positions (PAD targets weighted 0.5), averaged over examples, plus
  0.25 × the length CE.
- **Length head:** new, about 230k parameters. LayerNorm → Linear(768,256) → GELU → Linear(256,128), reading the final
  hidden state at the last prompt position. That state is computed by the prefill, so the head costs no extra forward.
  - The output bias is initialised to the log length marginal of the training targets.
  - lr is 10× the trunk lr.
  - The LayerNorm is needed because that hidden state has norm 0.14. Pilot 1 used a bare linear head and it did not
    learn; that run was killed.
- **Optimiser:** AdamW(0.9, 0.95), lr 2e-4, warmup 300, cosine to 10% over 12000 steps, batch 8, clip 1.0, seed 0.
  - 6 h wall cap: the step count is fixed after a 60-step time probe, with a hard stop.
  - Batch 16 drove swap from 12 to 31 GB, and the batch 12 probe was killed by the swap watchdog, so batch 8 was used.
- **Data:**
  - train = cache/train.pt minus the 256 dev rows: 8728 rows, 6 env tool lists.
  - 15% refusals and 25% two-call rows; the targets are generator calls.
  - One train row has a 17–21-token string that exceeds m_str=16, so the decoder grammar cannot emit it. This does not
    occur in gold or heldout_clean.

## 4. Decoders (`r3_decode.py`)

- **Block length:**
  - L_b = smallest l with CDF_head(l) ≥ q, clamped to [5, 127];
  - or `oracle` = the true segment length + EOS;
  - or `fixed`.
- **Canvas:** `<tool_call>` + MASK × (L_b − 1).
- **Commits:** every commit takes tokens of the exact joint-MAP (Viterbi) path of the current forward under the
  automaton of length L_b. Committed subsets of an accepted path stay extendable, so parse_fail is 0 by construction.
  Rows are checked by test_r3.py: 0 unsafe outputs on random and noisy logits.
- **skel:**
  - S=1: the plan path is the output.
  - S≥2: the plan path fixes the structure (refusal, #calls, tools, optional keys, value lengths). The skeleton keeps
    literals visible. S−1 fill forwards follow with the automaton pinned to the skeleton; each commits
    ceil(masked/left) of the most confident masked tokens, and the last commits all.
- **gram:** S forwards on the full automaton, with the same commit rule.
- **Forced positions** are committed for free after every commit.
- **Confidence** = log-prob of the path token.
- **Oracle check** (test_r3.py, one-hot logits on the gold block at L_b = true + slack): every decoder at every S
  reproduces all 192 gold rows and all train rows except the m_str > 16 row.
- **Grammar cost:** one Viterbi pass and one reachability pass per forward. Emissions use precomputed token-index
  lists per class.
  - Oracle runs: 3.7–4.3 ms/row at S=1, about 7 ms/row at S=2, about 11–14 ms/row at S=4 (CPU, 1 thread).
  - Pilot runs on real logits (longer L_b): 5–10 ms/row at S=1, 10–19 ms/row at S=2.
  - Round 2: 78–127 ms/row.

## 5. Pilot results (300 steps, warmup 30, anneal 100; batch 8, MPS)

These are health checks only. 300 steps is 2.5% of the long run.

| ckpt | split | decoder | len | S | exact | fwd/row | pos/row | L_b vs true | plan: refusal / names / struct |
|---|---|---|---|---|---|---|---|---|---|
| pilot2 (slack ≤ 8) | dev64 | skel | head .9 | 1 / 2 | 0.078 / 0.078 | 1.00 / 1.95 | 37.6 / 73.8 | 37.6 vs 25.9 | 0.922 / 0.438 / 0.328 |
| pilot2 | dev64 | skel | oracle | 1 / 2 | 0.219 / 0.250 | 0.92 / 1.70 | 25.5 / 48.4 | = | 1.000 / 0.672 / 0.625 |
| pilot2 | gold48 | skel | head .9 | 1 / 2 | 0.083 / 0.083 | 1.00 / 1.94 | 33.3 / 64.7 | 33.3 vs 15.9 | 0.625 / 0.312 / 0.312 |
| pilot2 | gold48 | skel | oracle | 1 / 2 | 0.521 / 0.542 | 0.62 / 1.17 | 14.0 / 26.6 | = | 0.979 / 0.812 / 0.750 |
| **pilot3 (= long-run config)** | dev64 | skel | head .9 | 1 / 2 | 0.094 / 0.109 | 1.00 / 1.94 | 35.6 / 69.4 | 35.6 vs 25.9 | 0.953 / 0.500 / 0.422 |
| pilot3 | gold48 | skel | head .9 | 1 / 2 | 0.125 / 0.125 | 1.00 / 1.92 | 30.8 / 59.2 | 30.8 vs 15.9 | 0.646 / 0.375 / 0.375 |
| pilot3 | gold48 | skel | oracle | 1 / 2 | 0.604 / 0.646 | 0.62 / 1.15 | 14.0 / 26.2 | = | 0.979 / 0.812 / 0.792 |
| pilot3 | gold48 | gram | head .9 | 1 / 2 | 0.125 / 0.125 | 1.00 / 1.71 | 30.8 / 52.4 | 30.8 vs 15.9 | 0.646 / 0.375 / 0.375 |

pilot3 dev64 teacher-forced metrics at step 300, against step 0:

| metric | step 0 | step 300 |
|---|---|---|
| plan acc | 0.044 | 0.214 (literal 0.258, value 0.000) |
| skel value acc | 0.293 | 0.554 |
| length acc | 0.078 | 0.078 |
| length CE | 3.48 | 3.03 |
| coverage at q=.9 | | 0.953 |
| mean overshoot | | 9.9 tokens |

Readout:
- Healthy: loss falls, value accuracy rises, and parse_fail is 0.
- At 300 steps the length head is still weak. On gold it over-allocates (30.8 against 15.9 tokens). The plan forward on
  a long canvas refuses too rarely: the gold48 refusal decision is 0.646 with the head, against 0.979 with the oracle.
- With oracle length, gold48 already reaches 0.60 at 1 forward, against round 2's 0.234 at 2000 steps. That number is
  inflated by the oracle (18/48 rows are refusals forced at 0 forwards).
- The round-3 question therefore depends on how well the length head and the plan's refusal decision train in the long
  run. **Report the head and oracle numbers side by side.**

## 6. Speed caveat to state with any accuracy result

Task B measured C(k) for the official engine at 1 thread (`engine_timing.md`):
- C(18) is about 20.3 ms, about 10.3 decode steps (t1b/cpu).
- Constrained AR (fused jump-forward) costs about 19.8 ms/row on gold and 22.0 ms/row on heldout_clean (r3_cost.py,
  t1b/cpu).

So even a perfectly matched L_b=18 at S=1 is only about 0.98–1.0× at 1 thread. Natively (t4native/wall) it is about
1.5×, and S=2 is about 0.5–0.77×.

The accuracy question and the speed question must both be reported. Reaching 90% at S=2 would still be slower than
constrained AR on this engine unless the native-thread numbers hold.
