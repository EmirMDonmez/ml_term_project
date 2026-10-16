# Discrete-bottleneck benchmark: results

Encoder (2-layer bidirectional transformer, d=64) -> per-position **hard argmax** over K codes -> decoder (2-layer, d=64) that sees ONLY the code embeddings (+ the query token for recall). The decoder is trained by backprop in every arm; the arms differ only in the estimator that reaches the encoder. Held-out set: 512 sequences, evaluated every 25 steps with hard argmax in every arm; early stop at 100% held-out exact accuracy. Batch 64, AdamW (no weight decay), code logits bounded as 6*cos(h, w_k) in every arm (see "Design notes"). "dec fwd/step" = decoder forward passes per step; every arm also does 1 encoder forward + 1 backward. dust adds P decoder-only forwards per step (the jitter sits on the encoder output, so the encoder is not re-run); "+pd8" adds 8 decoder forward+backward on perturbed codes. reinforce_loo = compute-matched REINFORCE: P categorical samples per position per step with a leave-one-out baseline (same P extra decoder forwards as dust). Main-grid runs are on MPS with 4 concurrent worker processes; the reinforce_loo and oracle rows were run on CPU (3 concurrent processes) while the GPU was busy, so ms/step and wall s are only comparable within a device (the "dec fwd to 99%" column is the device-independent cost). "seeds (solved)" = number of seeds that reached 99% token accuracy; "steps to 99%" is the median over seeds, "never" if the median seed did not get there.

## Findings

**Status.** copy K=32 (96 runs), sort, recall and compress (108 runs) and the compute-matched REINFORCE / corrected oracle
controls (CPU) are complete. The copy K=V=16 phase (45 MPS runs + 9 CPU runs) was still running when this file was
written, so its two tables are partial (1-2 seeds per row); `sweep.py` keeps appending to results.jsonl and
`python3 report.py` regenerates this file from whatever has landed (`python3 merge.py` folds results_extra.jsonl
into results.jsonl once the sweep has exited).

1. **Bug fixed in this pass: the oracle control was scored with the wrong codes.** `run.py::evaluate()` used
   `model.predict()` (encoder argmax) for every arm, including `oracle`, whose decoder is trained on the *true*
   codes. The three original copy oracle rows therefore read 0.03-0.09 token accuracy (below chance: the decoder
   confidently maps random codes to wrong tokens). Fixed (`evaluate` takes the method and uses `oracle_codes` for
   the oracle arm), the three rows were re-run (100% exact in 25 steps) and the broken rows dropped by `merge.py`.
   The sweep re-spawns its worker pool per phase, so the sort/recall/compress/copy16 oracle rows already used the fix.
   `test_bottleneck.py` passes (bottleneck is real, every estimator's signal reaches the encoder, dust's error
   vector has cos 0.80-0.85 with the soft-relaxation gradient).

2. **copy, K=32 > V=16 (3 seeds x lr {1e-3, 3e-3}).** STE is the only estimator that solves copy on every seed at
   every setting (12/12 runs; best lr 3e-3, tau 0.5: 50/50/75 steps to 99%, 1 decoder forward per step).
   Everything else is bimodal (solve in <= 300 steps or never): Gumbel-ST tau 1.0 2/3 at lr 1e-3 (250, 325) and 0/6
   at tau 0.5; soft relaxation 2/3 at lr 3e-3 (50, 75) but its hard-eval accuracy plateaus at 0.93-0.94 otherwise
   (train/test mismatch); annealing tau 1->0.1 only helps late (solves at ~2000 steps at lr 1e-3). Single-sample
   REINFORCE never reaches 99% in 2000 steps (0/12 runs, per-position and per-sequence rewards alike).
   dust solves copy only with a large jitter or a stochastic decoder: sigma=4 clean-decoder 1-2/3 seeds per
   setting (P=16: 225/475; P=256 lr 3e-3: 75/375); sigma=2 with the decoder also trained on 8 perturbed draws (+pd8)
   2/3 at P=16/64 (P=64 lr 3e-3: 75, 100) and **3/3 only at P=256, lr 1e-3 (150/250/275 steps)**. Per solved seed
   dust needs about the same number of *steps* as Gumbel-ST but 25-265 decoder forwards per step, i.e.
   5,000-70,000 decoder forwards to 99% versus 50-100 for STE.
   The compute-matched REINFORCE (reinforce_loo: P=64 categorical samples + leave-one-out baseline, same 65 decoder
   forwards/step as dust P=64) is clearly worse than dust at the same budget: 1/12 runs solve (lr 3e-3, 1650 steps),
   the rest plateau at 0.63-0.94. So in this setting Gaussian jitter on the logits with a/sigma weighting is a
   better P-sample estimator than categorical sampling with the score function - but both lose to the
   one-forward straight-through estimators.

3. **The failure mode is a code collision, not slow learning.** The plateaus sit at exactly 1 - c/16: a probe
   (`probes/`-style, CPU, 700 steps) of stuck runs finds c = 2 colliding token pairs per position for Gumbel
   (0.881 = 1 - 1.9/16, 14/32 codes used, token->code map 100% deterministic), c = 3 for REINFORCE (0.808, 13/32
   codes), c = 1 for soft (plus a 2.4% non-deterministic residue from the relaxation). Once two input tokens share a
   code and the decoder has fitted that merged code, no estimator here receives a signal that flipping one token to
   an unused (never-decoded) code would help: STE's surrogate gradient is the only one that keeps moving the logits
   of the losing tokens, which is why it is the only arm that unlocks every seed. For dust this is the "dead code"
   problem: a jitter that lands on an unused code is punished (the decoder has never seen it), hence the need for
   +pd (train the decoder on perturbed draws) or a very large sigma.

4. **sort (K=32, all-ones credit).** Oracle 6/6 (150-300 steps). Gumbel-ST 2/3 (1400, 2425), STE 2/3 (1800, 1825),
   soft 1/3, soft-anneal 1/3 - sort is far harder than copy because every code must be a global function of the
   sequence. REINFORCE 0.51-0.63, reinforce_loo 0.58-0.61. dust +pd8 reaches 0.71-0.81 (P=64) and 0.84-0.92
   (P=256) but never 99%; **the Dust-faithful clean-decoder variant (sigma=4) ends at 0.22-0.26 token accuracy,
   below the frozen random encoder (0.38-0.44)**. With an all-ones credit matrix every code position is rewarded
   by the whole sequence's loss change, so dust's per-position advantage is gone and the sigma=4 jitter (flipping
   several of the 8 codes per draw) is pure noise that drives the encoder to collapse its codebook.

5. **recall (8 key/value pairs, 1 query) is uninformative as configured: the oracle decoder does not learn it.**
   With true identity codes the 2-layer decoder stays at 0.16-0.21 after 3000 steps (chance 0.06, "guess one of the
   8 values" 0.125). CPU probes with L=4 pairs, lr 1e-2, 3 decoder layers or batch 256 all plateau at the
   1/L prior (0.28-0.32 for L=4). Every estimator arm lands at or below the oracle (0.07-0.19), so recall measures
   decoder optimization (two-hop induction with untied query/code embeddings), not the estimator. Not used for any
   conclusion; fix for a follow-up: feed the query to the encoder (one-hop for the decoder) or give the decoder
   >= 10k steps.

6. **compress (capacity-limited: V=16 tokens, K=8 codes, two codes per token).** Oracle 5/5 (25-50 steps). STE 3/3
   (150, 525, 600 steps), Gumbel-ST 1/3 (1400; others 0.81-0.88). Every zeroth-order arm fails: REINFORCE 0.62-0.75,
   reinforce_loo 0.48-0.75, and **dust at or below the frozen encoder (0.38-0.58 vs frozen 0.57-0.58)** in all four
   variants. Compress needs the two codes of a pair to agree on a joint (high digit, low digit) encoding; a
   per-position jitter reward cannot see which of the two codes should change, so dust gets no usable signal.

7. **copy, K=V=16 (no slack) - partial, 1-2 seeds so far.** With no spare codes every arm collapses into a code
   collision without a diversity term: STE 0.88 (= 2 collisions), soft 0.81, Gumbel 0.75, REINFORCE 0.57,
   reinforce_loo 0.61-0.78 (0/8 runs solve; oracle 2/2 in 25 steps). With wav2vec-style diversity loss 0.3 the one
   finished Gumbel-ST seed solves it (550 steps) while STE still sits at 0.88 and reinforce_loo at 0.70. Consistent
   with finding 3 (collisions are the failure mode) and with probe 02 (K=16 + diversity 1.0: Gumbel 75 steps). The
   dust +pd8 rows for this regime had not finished at the time of writing.

8. **Bottom line for the project.** On a hard discrete bottleneck, dust-style per-position activation jitter is a
   valid but expensive estimator: it works where the credit structure is per-position (copy) and only when the
   decoder is also trained on perturbed codes, costs 50-700x the decoder forwards of STE to reach the same
   accuracy, beats a compute-matched score-function REINFORCE, and fails (sometimes below a frozen encoder) when
   codes must coordinate (sort, compress). The straight-through estimator - which dust cannot use by construction,
   since it needs the derivative below the argmax - is the clear winner on every informative task.

**Caveats.** 3 seeds and outcomes that are bimodal, so medians over seeds are coarse (the "seeds (solved)" column
is the more reliable number); lr grid {1e-3, 3e-3}, tau {0.5, 1}, dust sigma {2 (+pd8), 4} and P {16, 64, 256} only;
2000 (copy) / 3000 (other tasks) step cap; reinforce_loo and the oracle re-runs were on CPU (ms/step not comparable
to the MPS rows; "dec fwd to 99%" is the device-independent cost). The task-phase settings were each method's best
copy setting, not re-tuned per task.

## copy, K=32 > V=16 (slack regime)  (L=8, V=16, K=32, max 2000 steps, 3 seeds)

### best setting per method

| method | lr | tau | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 1.0 | 3 (3) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 22 | 1 |
| ste tau=0.5 | 3e-03 | 0.5 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 31 | 2 |
| ste tau=1.0 | 3e-03 | 1.0 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 30 | 23 |
| soft tau=1.0 | 3e-03 | 1.0 | 3 (2) | 75 | 75 | 0.979 +/- 0.037 | 0.863 +/- 0.237 | 1 | 75 | 32 | 26 |
| soft anneal tau 1.0->0.1 | 3e-03 | 1.0 | 3 (2) | 75 | 750 | 0.958 +/- 0.072 | 0.773 +/- 0.392 | 1 | 75 | 34 | 32 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | 100 | 0.959 +/- 0.071 | 0.782 +/- 0.378 | 73 | 7,300 | 54 | 42 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | never | 0.936 +/- 0.061 | 0.637 +/- 0.334 | 265 | 26,500 | 82 | 90 |
| dust P=16 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 275 | 350 | 0.980 +/- 0.034 | 0.868 +/- 0.229 | 25 | 6,875 | 32 | 32 |
| gumbel tau=1.0 | 1e-03 | 1.0 | 3 (2) | 325 | 325 | 0.959 +/- 0.070 | 0.788 +/- 0.367 | 1 | 325 | 18 | 15 |
| dust P=256 sigma=4.0 | 3e-03 | 1.0 | 3 (2) | 375 | 375 | 0.977 +/- 0.040 | 0.855 +/- 0.250 | 257 | 96,375 | 91 | 57 |
| dust P=16 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 475 | 475 | 0.957 +/- 0.075 | 0.781 +/- 0.379 | 17 | 8,075 | 22 | 22 |
| dust P=64 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 1900 | 1900 | 0.978 +/- 0.037 | 0.863 +/- 0.238 | 65 | 123,500 | 40 | 68 |
| soft tau=0.5 | 3e-03 | 0.5 | 3 (1) | never | never | 0.956 +/- 0.038 | 0.719 +/- 0.244 | 1 | never | 35 | 43 |
| reinforce_loo P=64 | 1e-03 | 1.0 | 3 (0) | never | never | 0.876 +/- 0.062 | 0.385 +/- 0.224 | 65 | never | 121 | 241 |
| gumbel tau=0.5 | 1e-03 | 0.5 | 3 (0) | never | never | 0.815 +/- 0.064 | 0.214 +/- 0.123 | 1 | never | 19 | 39 |
| reinforce_loo P=64 +pd8 | 3e-03 | 1.0 | 3 (0) | never | never | 0.798 +/- 0.093 | 0.193 +/- 0.151 | 73 | never | 193 | 387 |
| reinforce | 1e-03 | 1.0 | 3 (0) | never | never | 0.772 +/- 0.188 | 0.255 +/- 0.284 | 1 | never | 20 | 40 |
| reinforce_seq | 1e-03 | 1.0 | 3 (0) | never | never | 0.770 +/- 0.088 | 0.148 +/- 0.145 | 1 | never | 24 | 48 |
| frozen | 3e-03 | 1.0 | 3 (0) | never | never | 0.437 +/- 0.041 | 0.000 +/- 0.000 | 1 | never | 19 | 38 |

### all settings

| method | lr | tau | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 1.0 | 3 (3) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 22 | 1 |
| ste tau=0.5 | 3e-03 | 0.5 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 31 | 2 |
| ste tau=1.0 | 3e-03 | 1.0 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 30 | 23 |
| soft tau=1.0 | 3e-03 | 1.0 | 3 (2) | 75 | 75 | 0.979 +/- 0.037 | 0.863 +/- 0.237 | 1 | 75 | 32 | 26 |
| soft anneal tau 1.0->0.1 | 3e-03 | 1.0 | 3 (2) | 75 | 750 | 0.958 +/- 0.072 | 0.773 +/- 0.392 | 1 | 75 | 34 | 32 |
| ste tau=0.5 | 1e-03 | 0.5 | 3 (3) | 100 | 100 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 100 | 26 | 3 |
| ste tau=1.0 | 1e-03 | 1.0 | 3 (3) | 100 | 100 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 100 | 18 | 3 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | 100 | 0.959 +/- 0.071 | 0.782 +/- 0.378 | 73 | 7,300 | 54 | 42 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | never | 0.936 +/- 0.061 | 0.637 +/- 0.334 | 265 | 26,500 | 82 | 90 |
| dust P=256 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (3) | 250 | 250 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 265 | 66,250 | 103 | 25 |
| dust P=64 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 250 | 250 | 0.979 +/- 0.037 | 0.858 +/- 0.246 | 73 | 18,250 | 58 | 43 |
| dust P=16 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 275 | 350 | 0.980 +/- 0.034 | 0.868 +/- 0.229 | 25 | 6,875 | 32 | 32 |
| gumbel tau=1.0 | 1e-03 | 1.0 | 3 (2) | 325 | 325 | 0.959 +/- 0.070 | 0.788 +/- 0.367 | 1 | 325 | 18 | 15 |
| dust P=256 sigma=4.0 | 3e-03 | 1.0 | 3 (2) | 375 | 375 | 0.977 +/- 0.040 | 0.855 +/- 0.250 | 257 | 96,375 | 91 | 57 |
| dust P=16 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 475 | 475 | 0.957 +/- 0.075 | 0.781 +/- 0.379 | 17 | 8,075 | 22 | 22 |
| dust P=16 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 475 | never | 0.938 +/- 0.061 | 0.642 +/- 0.335 | 25 | 11,875 | 48 | 65 |
| dust P=256 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 550 | 1725 | 0.960 +/- 0.070 | 0.794 +/- 0.356 | 257 | 141,350 | 79 | 119 |
| dust P=64 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 1900 | 1900 | 0.978 +/- 0.037 | 0.863 +/- 0.238 | 65 | 123,500 | 40 | 68 |
| soft anneal tau 1.0->0.1 | 1e-03 | 1.0 | 3 (2) | 2000 | never | 0.987 +/- 0.022 | 0.907 +/- 0.158 | 1 | 2,000 | 17 | 33 |
| soft tau=0.5 | 3e-03 | 0.5 | 3 (1) | never | never | 0.956 +/- 0.038 | 0.719 +/- 0.244 | 1 | never | 35 | 43 |
| soft tau=0.5 | 1e-03 | 0.5 | 3 (1) | never | never | 0.955 +/- 0.039 | 0.719 +/- 0.244 | 1 | never | 23 | 37 |
| soft tau=1.0 | 1e-03 | 1.0 | 3 (0) | never | never | 0.941 +/- 0.003 | 0.607 +/- 0.022 | 1 | never | 17 | 35 |
| gumbel tau=1.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.940 +/- 0.061 | 0.658 +/- 0.325 | 1 | never | 33 | 42 |
| dust P=64 sigma=4.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.897 +/- 0.131 | 0.568 +/- 0.450 | 65 | never | 49 | 72 |
| reinforce_loo P=64 | 1e-03 | 1.0 | 3 (0) | never | never | 0.876 +/- 0.062 | 0.385 +/- 0.224 | 65 | never | 121 | 241 |
| dust P=16 sigma=4.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.875 +/- 0.067 | 0.378 +/- 0.216 | 17 | never | 36 | 73 |
| reinforce_loo P=64 | 3e-03 | 1.0 | 3 (1) | never | never | 0.854 +/- 0.131 | 0.436 +/- 0.492 | 65 | never | 131 | 244 |
| gumbel tau=0.5 | 1e-03 | 0.5 | 3 (0) | never | never | 0.815 +/- 0.064 | 0.214 +/- 0.123 | 1 | never | 19 | 39 |
| reinforce_loo P=64 +pd8 | 3e-03 | 1.0 | 3 (0) | never | never | 0.798 +/- 0.093 | 0.193 +/- 0.151 | 73 | never | 193 | 387 |
| gumbel tau=0.5 | 3e-03 | 0.5 | 3 (0) | never | never | 0.793 +/- 0.103 | 0.204 +/- 0.169 | 1 | never | 33 | 67 |
| reinforce_loo P=64 +pd8 | 1e-03 | 1.0 | 3 (0) | never | never | 0.774 +/- 0.132 | 0.204 +/- 0.168 | 73 | never | 185 | 370 |
| reinforce | 1e-03 | 1.0 | 3 (0) | never | never | 0.772 +/- 0.188 | 0.255 +/- 0.284 | 1 | never | 20 | 40 |
| reinforce_seq | 1e-03 | 1.0 | 3 (0) | never | never | 0.770 +/- 0.088 | 0.148 +/- 0.145 | 1 | never | 24 | 48 |
| reinforce | 3e-03 | 1.0 | 3 (0) | never | never | 0.751 +/- 0.108 | 0.135 +/- 0.095 | 1 | never | 34 | 69 |
| reinforce_seq | 3e-03 | 1.0 | 3 (0) | never | never | 0.726 +/- 0.205 | 0.181 +/- 0.168 | 1 | never | 34 | 68 |
| frozen | 3e-03 | 1.0 | 3 (0) | never | never | 0.437 +/- 0.041 | 0.000 +/- 0.000 | 1 | never | 19 | 38 |

## sort, K=32  (L=8, V=16, K=32, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (3) | 200 | 850 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 200 | 26 | 26 |
| ste tau=0.5 | 3e-03 | 3 (2) | 1825 | never | 0.975 +/- 0.016 | 0.822 +/- 0.100 | 1 | 1,825 | 31 | 94 |
| gumbel tau=1.0 | 1e-03 | 3 (2) | 2425 | never | 0.978 +/- 0.025 | 0.831 +/- 0.189 | 1 | 2,425 | 30 | 89 |
| soft tau=1.0 | 3e-03 | 3 (1) | never | never | 0.969 +/- 0.027 | 0.796 +/- 0.164 | 1 | never | 30 | 89 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (1) | never | never | 0.954 +/- 0.037 | 0.717 +/- 0.205 | 1 | never | 32 | 95 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.878 +/- 0.041 | 0.367 +/- 0.149 | 265 | never | 85 | 256 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.752 +/- 0.055 | 0.094 +/- 0.064 | 73 | never | 67 | 200 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.599 +/- 0.014 | 0.013 +/- 0.004 | 65 | never | 160 | 480 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.586 +/- 0.041 | 0.014 +/- 0.010 | 1 | never | 42 | 126 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.545 +/- 0.028 | 0.005 +/- 0.001 | 1 | never | 39 | 118 |
| frozen | 3e-03 | 3 (0) | never | never | 0.410 +/- 0.030 | 0.000 +/- 0.000 | 1 | never | 27 | 80 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.245 +/- 0.022 | 0.000 +/- 0.000 | 65 | never | 60 | 181 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.221 +/- 0.010 | 0.000 +/- 0.000 | 257 | never | 75 | 225 |

## recall (8 key/value pairs, one query), K=32  (L=8, V=16, K=32, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (0) | never | never | 0.193 +/- 0.026 | 0.193 +/- 0.026 | 1 | never | 42 | 127 |
| frozen | 3e-03 | 3 (0) | never | never | 0.182 +/- 0.017 | 0.182 +/- 0.017 | 1 | never | 28 | 85 |
| ste tau=0.5 | 3e-03 | 3 (0) | never | never | 0.177 +/- 0.022 | 0.177 +/- 0.022 | 1 | never | 36 | 108 |
| gumbel tau=1.0 | 1e-03 | 3 (0) | never | never | 0.175 +/- 0.016 | 0.175 +/- 0.016 | 1 | never | 34 | 103 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.169 +/- 0.020 | 0.169 +/- 0.020 | 65 | never | 305 | 914 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.163 +/- 0.011 | 0.163 +/- 0.011 | 1 | never | 32 | 97 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.149 +/- 0.006 | 0.149 +/- 0.006 | 265 | never | 98 | 295 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.144 +/- 0.037 | 0.144 +/- 0.037 | 1 | never | 34 | 102 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.133 +/- 0.023 | 0.133 +/- 0.023 | 73 | never | 82 | 246 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.105 +/- 0.030 | 0.105 +/- 0.030 | 1 | never | 48 | 144 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.104 +/- 0.005 | 0.104 +/- 0.005 | 1 | never | 45 | 136 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.102 +/- 0.020 | 0.102 +/- 0.020 | 257 | never | 88 | 263 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.076 +/- 0.004 | 0.076 +/- 0.004 | 65 | never | 76 | 229 |

## compress (capacity-limited: V=16 tokens, K=8 codes, each token written twice)  (L=8, V=16, K=8, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (3) | 25 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 36 | 2 |
| ste tau=0.5 | 3e-03 | 3 (3) | 525 | 550 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 525 | 47 | 20 |
| gumbel tau=1.0 | 1e-03 | 3 (1) | never | never | 0.896 +/- 0.098 | 0.637 +/- 0.324 | 1 | never | 40 | 99 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.664 +/- 0.074 | 0.198 +/- 0.093 | 1 | never | 42 | 127 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.634 +/- 0.089 | 0.170 +/- 0.102 | 1 | never | 42 | 127 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.614 +/- 0.071 | 0.141 +/- 0.068 | 1 | never | 41 | 122 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.587 +/- 0.034 | 0.124 +/- 0.029 | 265 | never | 93 | 280 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.584 +/- 0.136 | 0.146 +/- 0.130 | 73 | never | 82 | 245 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.580 +/- 0.147 | 0.142 +/- 0.138 | 65 | never | 159 | 476 |
| frozen | 3e-03 | 3 (0) | never | never | 0.553 +/- 0.042 | 0.094 +/- 0.031 | 1 | never | 36 | 109 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.529 +/- 0.159 | 0.094 +/- 0.100 | 257 | never | 84 | 252 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.498 +/- 0.021 | 0.062 +/- 0.004 | 1 | never | 40 | 120 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.473 +/- 0.056 | 0.048 +/- 0.018 | 65 | never | 68 | 205 |

## copy, K=V=16 (no slack: codebook-collapse regime), no diversity loss  (L=8, V=16, K=16, max 2000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 2 (2) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 48 | 1 |
| ste tau=0.5 | 3e-03 | 1 (0) | never | never | 0.876 | 0.344 | 1 | never | 73 | 146 |
| soft tau=1.0 | 3e-03 | 1 (0) | never | never | 0.811 | 0.185 | 1 | never | 72 | 145 |
| gumbel tau=1.0 | 1e-03 | 1 (0) | never | never | 0.751 | 0.121 | 1 | never | 76 | 152 |
| dust P=64 sigma=4.0 | 1e-03 | 1 (0) | never | never | 0.694 | 0.053 | 65 | never | 109 | 219 |
| reinforce_loo P=64 | 1e-03 | 2 (0) | never | never | 0.690 +/- 0.084 | 0.065 +/- 0.046 | 65 | never | 187 | 375 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 1 (0) | never | never | 0.688 | 0.055 | 73 | never | 124 | 247 |
| soft anneal tau 1.0->0.1 | 3e-03 | 1 (0) | never | never | 0.686 | 0.055 | 1 | never | 56 | 111 |
| reinforce | 1e-03 | 1 (0) | never | never | 0.568 | 0.006 | 1 | never | 86 | 171 |

## copy, K=V=16, diversity loss 0.3  (L=8, V=16, K=16, max 2000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=1.0 | 1e-03 | 1 (1) | 550 | 550 | 1.000 | 1.000 | 1 | 550 | 66 | 36 |
| ste tau=0.5 | 3e-03 | 1 (0) | never | never | 0.881 | 0.385 | 1 | never | 95 | 191 |
| reinforce_loo P=64 | 1e-03 | 1 (0) | never | never | 0.696 | 0.062 | 65 | never | 217 | 434 |

## Probes (single seed, copy L=8 V=16, lr 3e-3): how the design was fixed

Chronological. 00: unbounded linear head, K=16 (everything freezes at the collisions of its random init). 01: bounded logits 6*cos, K=16 (still collapses). 02: diversity loss / decoder-on-draws / K=32 / lr 1e-3 (K=32 slack lets STE and Gumbel solve it; dust still needs a larger sigma). 03: dust variants at K=32 (sigma=4, or sigma=2 with the decoder trained on perturbed draws, solve it).

### 00_unbounded_logits_probe.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.936 | 0.574 | 1 | never | 21 | 42 |
| ste tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.876 | 0.344 | 1 | never | 18 | 36 |
| gumbel tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.872 | 0.324 | 1 | never | 21 | 43 |
| ste tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.871 | 0.342 | 1 | never | 21 | 42 |
| soft tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.822 | 0.190 | 1 | never | 21 | 42 |
| dust P=64 sigma=3.0 | 16 | None | None | probe | 1 (0) | never | never | 0.820 | 0.223 | 65 | never | 26 | 51 |
| soft tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.804 | 0.158 | 1 | never | 22 | 44 |
| ste tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.769 | 0.133 | 1 | never | 18 | 36 |
| gumbel tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.753 | 0.076 | 1 | never | 18 | 37 |
| soft tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.671 | 0.047 | 1 | never | 17 | 35 |
| dust P=64 sigma=0.3 | 16 | None | None | probe | 1 (0) | never | never | 0.513 | 0.002 | 65 | never | 26 | 51 |
| dust P=64 sigma=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.509 | 0.004 | 65 | never | 26 | 51 |

### 01_logit_scale.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ste tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.875 | 0.328 | 1 | never | 19 | 15 |
| gumbel tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.818 | 0.201 | 1 | never | 24 | 20 |
| soft tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.817 | 0.199 | 1 | never | 18 | 14 |
| soft tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.811 | 0.185 | 1 | never | 18 | 15 |
| dust P=64 sigma=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.808 | 0.191 | 65 | never | 23 | 18 |
| ste tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.770 | 0.139 | 1 | never | 18 | 15 |
| gumbel tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.755 | 0.121 | 1 | never | 19 | 15 |
| reinforce | 16 | 6.0 | None |  | 1 (0) | never | never | 0.748 | 0.096 | 1 | never | 20 | 16 |
| soft tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.747 | 0.103 | 1 | never | 18 | 15 |
| dust P=64 sigma=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.742 | 0.105 | 65 | never | 23 | 18 |
| ste tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.722 | 0.066 | 1 | never | 19 | 15 |
| reinforce | 16 | 12.0 | None |  | 1 (0) | never | never | 0.694 | 0.053 | 1 | never | 19 | 15 |
| gumbel tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.690 | 0.035 | 1 | never | 19 | 15 |
| reinforce | 16 | 3.0 | None |  | 1 (0) | never | never | 0.566 | 0.006 | 1 | never | 20 | 16 |
| dust P=64 sigma=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.564 | 0.008 | 65 | never | 23 | 18 |

### 02_diversity_decdraws_K32_lr.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (1) | 25 | 25 | 1.000 | 1.000 | 1 | 25 | 29 | 1 |
| ste tau=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (1) | 50 | 50 | 1.000 | 1.000 | 1 | 50 | 26 | 1 |
| gumbel tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (1) | 75 | 75 | 1.000 | 1.000 | 1 | 75 | 22 | 2 |
| ste tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (1) | 300 | 575 | 1.000 | 1.000 | 1 | 300 | 21 | 12 |
| gumbel tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (1) | 775 | 775 | 1.000 | 1.000 | 1 | 775 | 21 | 16 |
| reinforce | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.874 | 0.330 | 1 | never | 21 | 17 |
| dust P=64 sigma=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (0) | never | never | 0.873 | 0.350 | 65 | never | 23 | 18 |
| soft tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.872 | 0.326 | 1 | never | 25 | 20 |
| soft tau=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.819 | 0.188 | 1 | never | 19 | 15 |
| ste tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.817 | 0.219 | 1 | never | 20 | 16 |
| reinforce | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.815 | 0.164 | 1 | never | 21 | 17 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.746 | 0.109 | 65 | never | 28 | 22 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.745 | 0.107 | 65 | never | 30 | 24 |
| soft tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.690 | 0.035 | 1 | never | 19 | 15 |
| dust P=64 sigma=1.0 +pd4 | 16 | 6.0 | 0e+00 | decdraws | 1 (0) | never | never | 0.686 | 0.049 | 69 | never | 32 | 25 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.681 | 0.051 | 65 | never | 23 | 18 |
| ste tau=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.661 | 0.043 | 1 | never | 19 | 15 |
| dust P=64 sigma=1.0 +pd4 | 16 | 6.0 | 0.3 | decdraws+div | 1 (0) | never | never | 0.627 | 0.023 | 69 | never | 34 | 27 |

### 03_dust_variants_K32.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dust P=64 sigma=2.0 +pd8 | 32 | 6.0 | 0e+00 | dec8s2 | 1 (1) | 75 | 75 | 1.000 | 1.000 | 73 | 5,475 | 79 | 6 |
| dust P=64 sigma=4.0 | 32 | 6.0 | 0e+00 | s4 | 1 (1) | 350 | 550 | 1.000 | 1.000 | 65 | 22,750 | 78 | 43 |
| dust P=64 sigma=1.0 +pd8 | 32 | 6.0 | 0e+00 | dec8 | 1 (0) | never | never | 0.936 | 0.590 | 73 | never | 76 | 61 |
| dust P=64 sigma=2.0 | 32 | 6.0 | 0e+00 | s2 | 1 (0) | never | never | 0.873 | 0.350 | 65 | never | 71 | 57 |
| dust P=256 sigma=1.0 | 32 | 6.0 | 0e+00 | P256 | 1 (0) | never | never | 0.873 | 0.350 | 257 | never | 103 | 82 |
| dust P=64 sigma=1.0 | 32 | 6.0 | 0e+00 | anti | 1 (0) | never | never | 0.812 | 0.227 | 65 | never | 71 | 57 |
| dust P=64 sigma=0.5 | 32 | 6.0 | 0e+00 | s0.5 | 1 (0) | never | never | 0.750 | 0.096 | 65 | never | 66 | 53 |
| dust P=1024 sigma=1.0 | 32 | 6.0 | 0e+00 | P1024 | 1 (0) | never | never | 0.748 | 0.098 | 1025 | never | 202 | 162 |
