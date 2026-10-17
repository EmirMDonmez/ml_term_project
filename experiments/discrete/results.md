# Discrete-bottleneck benchmark: results

Encoder (2-layer bidirectional transformer, d=64) -> per-position **hard argmax** over K codes -> decoder (2-layer, d=64) that sees ONLY the code embeddings (+ the query token for recall). The decoder is trained by backprop in every arm; the arms differ only in the estimator that reaches the encoder. Held-out set: 512 sequences, evaluated every 25 steps with hard argmax in every arm; early stop at 100% held-out exact accuracy. Batch 64, AdamW (no weight decay), code logits bounded as 6*cos(h, w_k) in every arm (see "Design notes"). "dec fwd/step" = decoder forward passes per step; every arm also does 1 encoder forward + 1 backward. dust adds P decoder-only forwards per step (the jitter sits on the encoder output, so the encoder is not re-run); "+pd8" adds 8 decoder forward+backward on perturbed codes. reinforce_loo = compute-matched REINFORCE: P categorical samples per position per step with a leave-one-out baseline (same P extra decoder forwards as dust). Main-grid runs are on MPS with 4 concurrent worker processes; the reinforce_loo and oracle rows were run on CPU (3 concurrent processes) while the GPU was busy, so ms/step and wall s are only comparable within a device (the "dec fwd to 99%" column is the device-independent cost). "dec fwd-equiv" counts a decoder backward as 2 forwards (every arm: 3 for its forward+backward on the training codes; dust/reinforce_loo: + P forward-only draws + 3 per +pd draw), i.e. the fairer compute ratio, about 2-3x more favourable to dust than raw forward counts. "seeds (solved)" = number of seeds that reached 99% token accuracy; "steps to 99%" is the median over seeds, "never" if the median seed did not get there.

## Findings

**Status.** All phases are complete: copy K=32 (96 runs + 6 Gumbel tau=2 + 3 reinforce_loo lr 1e-2), sort, recall and
compress (108 runs), copy K=V=16 with and without diversity (45 MPS + 9 CPU runs, 9 of them re-run after the scale fix
below), plus the CPU reinforce_loo / corrected oracle controls. `merge.py` and `fix.py --apply` have been run, so
results.jsonl holds everything (invalidated rows are kept in results_invalidated.jsonl); `python3 report.py`
regenerates results.md.

0. **Adversarial review pass (estimator correctness, leakage, compute).**
   - *Leakage:* none found. The decoder's only inputs are the K code embeddings (+ the query token in recall), its own
     position table and its own blocks; the encoder and decoder share no parameters (separate token, position and code
     tables); no batch-coupled layers (LayerNorm is per token, attention is within a sequence, dust's n draws are
     stacked along the batch axis). Held-out set uses a disjoint generator seed. Evaluation is the hard argmax for
     every arm (oracle: its fixed oracle codes).
   - *dust sign / centering / scale* (`probes/gradcheck.py`, through the real `train_step` code path). 1-position toy
     with K=6 codes and a fixed loss table, where F(l) = sum_k c_k P(argmax(l + sigma a) = k) is computed by
     quadrature and differentiated by central finite differences: cos(dust, FD) = 0.999-1.000 at sigma 0.5 and 2;
     norm ratio = 0.50 / 0.98 / 1.00 at chunk n = 2 / 64 / 4096, exactly the (1 - 1/n) shrink expected from Dust's
     self-inclusive chunk-mean centering (harmless under Adam; ~6% at P=16). So the estimator is the unbiased
     perturbed-argmax gradient (Berthet et al. 2020) up to that factor. Real model, one copy batch: vs. a P=16k
     ground-truth estimate of the smoothed gradient, single-step dust has cos 0.24-0.39 (P=16), 0.45-0.65 (P=64),
     0.70-0.86 (P=256) - i.e. it is mostly variance-limited; the per-position (identity) credit introduces only a small
     bias (cos 0.94-0.98 between identity-credit and all-credit ground truths). The exact soft-model gradient (tau = sigma)
     has cos 0.92 with the smoothed gradient at init but only 0.32-0.76 on a mid-training decoder; the STE surrogate
     has cos 0.68-0.87 at init and ~0 (-0.17..-0.06) mid-training - STE does NOT follow the smoothed objective, which is
     consistent with its different behaviour on collisions (finding 3).
   - **Bug fixed: dust / reinforce_loo error on the wrong scale.** Their encoder error estimated the gradient of the
     *summed* loss (B*T_out = 512x the mean-loss gradient every backprop arm uses; measured 670-3170x). Adam is scale
     invariant, so every diversity = 0 row is unaffected, but with diversity 0.3 the diversity term was effectively
     0.3/512 (old div 0 and div 0.3 dust/reinforce_loo rows were near-identical, some bit-identical). Fixed
     (`err /= P * B * T_out`), the 9 affected K=V=16 runs re-run on CPU (`fix.py`): dust now benefits from diversity
     (0.75-0.77 -> 0.85-0.87 token acc) but still solves 0/6.
   - **Bug fixed: merge/report dropped valid recall oracle rows.** The broken-oracle filter (`tok acc < 0.5`) also
     matched the (legitimately low, post-fix) recall oracle rows; restricted to the pre-fix copy K=32 rows.
   - *Baselines tuned further:* Gumbel-ST at tau = 2.0 (outside the original grid) solves copy K=32 on **6/6** runs
     (lr 3e-3: 75/50/100 steps; lr 1e-3: 75/125/225), i.e. Gumbel-ST was under-tuned and is as good as STE here.
     reinforce_loo at lr 1e-2: 0/3 (0.76-0.88), so its lr grid was not the limiting factor. The single-sample REINFORCE
     arms are textbook (per-position credit, EMA baseline, Gumbel-max sampling); reinforce_loo (RLOO, P=64) is the
     strong, compute-matched form.
   - *Compute accounting:* "dec fwd/step" counts forwards only, which flatters the one-sample arms (they also do a
     decoder backward). report.py now also prints "dec fwd-equiv" (backward = 2 forwards): STE/Gumbel 3/step, dust
     P=64+pd8 91/step, so dust's real overhead is ~30x per step, not 73x. Seeds differ in init, data, held-out set and
     noise streams (all derived from the seed); arms with the same seed share init and data (paired comparison).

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

7. **copy, K=V=16 (no slack), 3 seeds, complete.** With no spare codes every arm collapses into a code collision
   without a diversity term (0/3 for every estimator; oracle 3/3 in 25 steps): soft 0.83, Gumbel 0.81, dust 0.75-0.77,
   STE 0.73, reinforce_loo 0.69, REINFORCE 0.60. With wav2vec-style diversity 0.3 (scale bug fixed): Gumbel-ST 1/3
   (0.96 mean), STE 1/3 (0.93), dust +pd8 0/3 (0.87), dust sigma=4 0/3 (0.85), reinforce_loo 0/3 (0.83), REINFORCE
   0/3 (0.83). Diversity helps every arm, but only the straight-through arms ever unlock a seed.

8. **Bottom line for the project.** On a hard discrete bottleneck, dust-style per-position activation jitter is a
   valid but expensive estimator: it works where the credit structure is per-position (copy) and only when the
   decoder is also trained on perturbed codes, costs 40-650x the decoder compute of STE (forward-equivalents, backward = 2 forwards) to reach the same
   accuracy, beats a compute-matched score-function REINFORCE, and fails (sometimes below a frozen encoder) when
   codes must coordinate (sort, compress). The straight-through estimators (STE, and Gumbel-ST once tau is tuned to 2) - which dust
   cannot use by construction, since they need the derivative below the argmax - are the clear winners on every
   informative task.

**Caveats.** 3 seeds and outcomes that are bimodal, so medians over seeds are coarse (the "seeds (solved)" column
is the more reliable number); lr grid {1e-3, 3e-3}, tau {0.5, 1}, dust sigma {2 (+pd8), 4} and P {16, 64, 256} only;
2000 (copy) / 3000 (other tasks) step cap; reinforce_loo and the oracle re-runs were on CPU (ms/step not comparable
to the MPS rows; "dec fwd to 99%" is the device-independent cost). The task-phase settings were each method's best
copy setting, not re-tuned per task; Gumbel-ST's task rows use tau=1 (tau=2 was found after the task phase), so they
under-state Gumbel. The copy K=V=16 dust/reinforce_loo diversity rows and all fix.py rows ran on CPU.

## copy, K=32 > V=16 (slack regime)  (L=8, V=16, K=32, max 2000 steps, 3 seeds)

### best setting per method

| method | lr | tau | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 1.0 | 3 (3) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 3 | 75 | 22 | 1 |
| ste tau=0.5 | 3e-03 | 0.5 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 3 | 150 | 31 | 2 |
| ste tau=1.0 | 3e-03 | 1.0 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 3 | 150 | 30 | 23 |
| gumbel tau=2.0 | 3e-03 | 2.0 | 3 (3) | 75 | 75 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 75 | 3 | 225 | 64 | 5 |
| soft tau=1.0 | 3e-03 | 1.0 | 3 (2) | 75 | 75 | 0.979 +/- 0.037 | 0.863 +/- 0.237 | 1 | 75 | 3 | 225 | 32 | 26 |
| soft anneal tau 1.0->0.1 | 3e-03 | 1.0 | 3 (2) | 75 | 750 | 0.958 +/- 0.072 | 0.773 +/- 0.392 | 1 | 75 | 3 | 225 | 34 | 32 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | 100 | 0.959 +/- 0.071 | 0.782 +/- 0.378 | 73 | 7,300 | 91 | 9,100 | 54 | 42 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | never | 0.936 +/- 0.061 | 0.637 +/- 0.334 | 265 | 26,500 | 283 | 28,300 | 82 | 90 |
| dust P=16 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 275 | 350 | 0.980 +/- 0.034 | 0.868 +/- 0.229 | 25 | 6,875 | 43 | 11,825 | 32 | 32 |
| gumbel tau=1.0 | 1e-03 | 1.0 | 3 (2) | 325 | 325 | 0.959 +/- 0.070 | 0.788 +/- 0.367 | 1 | 325 | 3 | 975 | 18 | 15 |
| dust P=256 sigma=4.0 | 3e-03 | 1.0 | 3 (2) | 375 | 375 | 0.977 +/- 0.040 | 0.855 +/- 0.250 | 257 | 96,375 | 259 | 97,125 | 91 | 57 |
| dust P=16 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 475 | 475 | 0.957 +/- 0.075 | 0.781 +/- 0.379 | 17 | 8,075 | 19 | 9,025 | 22 | 22 |
| dust P=64 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 1900 | 1900 | 0.978 +/- 0.037 | 0.863 +/- 0.238 | 65 | 123,500 | 67 | 127,300 | 40 | 68 |
| soft tau=0.5 | 3e-03 | 0.5 | 3 (1) | never | never | 0.956 +/- 0.038 | 0.719 +/- 0.244 | 1 | never | 3 | never | 35 | 43 |
| reinforce_loo P=64 | 1e-03 | 1.0 | 3 (0) | never | never | 0.876 +/- 0.062 | 0.385 +/- 0.224 | 65 | never | 67 | never | 121 | 241 |
| gumbel tau=0.5 | 1e-03 | 0.5 | 3 (0) | never | never | 0.815 +/- 0.064 | 0.214 +/- 0.123 | 1 | never | 3 | never | 19 | 39 |
| reinforce_loo P=64 +pd8 | 3e-03 | 1.0 | 3 (0) | never | never | 0.798 +/- 0.093 | 0.193 +/- 0.151 | 73 | never | 91 | never | 193 | 387 |
| reinforce | 1e-03 | 1.0 | 3 (0) | never | never | 0.772 +/- 0.188 | 0.255 +/- 0.284 | 1 | never | 3 | never | 20 | 40 |
| reinforce_seq | 1e-03 | 1.0 | 3 (0) | never | never | 0.770 +/- 0.088 | 0.148 +/- 0.145 | 1 | never | 3 | never | 24 | 48 |
| frozen | 3e-03 | 1.0 | 3 (0) | never | never | 0.437 +/- 0.041 | 0.000 +/- 0.000 | 1 | never | 3 | never | 19 | 38 |

### all settings

| method | lr | tau | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 1.0 | 3 (3) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 3 | 75 | 22 | 1 |
| ste tau=0.5 | 3e-03 | 0.5 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 3 | 150 | 31 | 2 |
| ste tau=1.0 | 3e-03 | 1.0 | 3 (3) | 50 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 50 | 3 | 150 | 30 | 23 |
| gumbel tau=2.0 | 3e-03 | 2.0 | 3 (3) | 75 | 75 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 75 | 3 | 225 | 64 | 5 |
| soft tau=1.0 | 3e-03 | 1.0 | 3 (2) | 75 | 75 | 0.979 +/- 0.037 | 0.863 +/- 0.237 | 1 | 75 | 3 | 225 | 32 | 26 |
| soft anneal tau 1.0->0.1 | 3e-03 | 1.0 | 3 (2) | 75 | 750 | 0.958 +/- 0.072 | 0.773 +/- 0.392 | 1 | 75 | 3 | 225 | 34 | 32 |
| ste tau=0.5 | 1e-03 | 0.5 | 3 (3) | 100 | 100 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 100 | 3 | 300 | 26 | 3 |
| ste tau=1.0 | 1e-03 | 1.0 | 3 (3) | 100 | 100 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 100 | 3 | 300 | 18 | 3 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | 100 | 0.959 +/- 0.071 | 0.782 +/- 0.378 | 73 | 7,300 | 91 | 9,100 | 54 | 42 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 100 | never | 0.936 +/- 0.061 | 0.637 +/- 0.334 | 265 | 26,500 | 283 | 28,300 | 82 | 90 |
| gumbel tau=2.0 | 1e-03 | 2.0 | 3 (3) | 125 | 125 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 125 | 3 | 375 | 65 | 9 |
| dust P=256 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (3) | 250 | 250 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 265 | 66,250 | 283 | 70,750 | 103 | 25 |
| dust P=64 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 250 | 250 | 0.979 +/- 0.037 | 0.858 +/- 0.246 | 73 | 18,250 | 91 | 22,750 | 58 | 43 |
| dust P=16 sigma=2.0 +pd8 | 1e-03 | 1.0 | 3 (2) | 275 | 350 | 0.980 +/- 0.034 | 0.868 +/- 0.229 | 25 | 6,875 | 43 | 11,825 | 32 | 32 |
| gumbel tau=1.0 | 1e-03 | 1.0 | 3 (2) | 325 | 325 | 0.959 +/- 0.070 | 0.788 +/- 0.367 | 1 | 325 | 3 | 975 | 18 | 15 |
| dust P=256 sigma=4.0 | 3e-03 | 1.0 | 3 (2) | 375 | 375 | 0.977 +/- 0.040 | 0.855 +/- 0.250 | 257 | 96,375 | 259 | 97,125 | 91 | 57 |
| dust P=16 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 475 | 475 | 0.957 +/- 0.075 | 0.781 +/- 0.379 | 17 | 8,075 | 19 | 9,025 | 22 | 22 |
| dust P=16 sigma=2.0 +pd8 | 3e-03 | 1.0 | 3 (2) | 475 | never | 0.938 +/- 0.061 | 0.642 +/- 0.335 | 25 | 11,875 | 43 | 20,425 | 48 | 65 |
| dust P=256 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 550 | 1725 | 0.960 +/- 0.070 | 0.794 +/- 0.356 | 257 | 141,350 | 259 | 142,450 | 79 | 119 |
| dust P=64 sigma=4.0 | 1e-03 | 1.0 | 3 (2) | 1900 | 1900 | 0.978 +/- 0.037 | 0.863 +/- 0.238 | 65 | 123,500 | 67 | 127,300 | 40 | 68 |
| soft anneal tau 1.0->0.1 | 1e-03 | 1.0 | 3 (2) | 2000 | never | 0.987 +/- 0.022 | 0.907 +/- 0.158 | 1 | 2,000 | 3 | 6,000 | 17 | 33 |
| soft tau=0.5 | 3e-03 | 0.5 | 3 (1) | never | never | 0.956 +/- 0.038 | 0.719 +/- 0.244 | 1 | never | 3 | never | 35 | 43 |
| soft tau=0.5 | 1e-03 | 0.5 | 3 (1) | never | never | 0.955 +/- 0.039 | 0.719 +/- 0.244 | 1 | never | 3 | never | 23 | 37 |
| soft tau=1.0 | 1e-03 | 1.0 | 3 (0) | never | never | 0.941 +/- 0.003 | 0.607 +/- 0.022 | 1 | never | 3 | never | 17 | 35 |
| gumbel tau=1.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.940 +/- 0.061 | 0.658 +/- 0.325 | 1 | never | 3 | never | 33 | 42 |
| dust P=64 sigma=4.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.897 +/- 0.131 | 0.568 +/- 0.450 | 65 | never | 67 | never | 49 | 72 |
| reinforce_loo P=64 | 1e-03 | 1.0 | 3 (0) | never | never | 0.876 +/- 0.062 | 0.385 +/- 0.224 | 65 | never | 67 | never | 121 | 241 |
| dust P=16 sigma=4.0 | 3e-03 | 1.0 | 3 (1) | never | never | 0.875 +/- 0.067 | 0.378 +/- 0.216 | 17 | never | 19 | never | 36 | 73 |
| reinforce_loo P=64 | 3e-03 | 1.0 | 3 (1) | never | never | 0.854 +/- 0.131 | 0.436 +/- 0.492 | 65 | never | 67 | never | 131 | 244 |
| reinforce_loo P=64 | 0.01 | 1.0 | 3 (0) | never | never | 0.819 +/- 0.060 | 0.223 +/- 0.129 | 65 | never | 67 | never | 245 | 490 |
| gumbel tau=0.5 | 1e-03 | 0.5 | 3 (0) | never | never | 0.815 +/- 0.064 | 0.214 +/- 0.123 | 1 | never | 3 | never | 19 | 39 |
| reinforce_loo P=64 +pd8 | 3e-03 | 1.0 | 3 (0) | never | never | 0.798 +/- 0.093 | 0.193 +/- 0.151 | 73 | never | 91 | never | 193 | 387 |
| gumbel tau=0.5 | 3e-03 | 0.5 | 3 (0) | never | never | 0.793 +/- 0.103 | 0.204 +/- 0.169 | 1 | never | 3 | never | 33 | 67 |
| reinforce_loo P=64 +pd8 | 1e-03 | 1.0 | 3 (0) | never | never | 0.774 +/- 0.132 | 0.204 +/- 0.168 | 73 | never | 91 | never | 185 | 370 |
| reinforce | 1e-03 | 1.0 | 3 (0) | never | never | 0.772 +/- 0.188 | 0.255 +/- 0.284 | 1 | never | 3 | never | 20 | 40 |
| reinforce_seq | 1e-03 | 1.0 | 3 (0) | never | never | 0.770 +/- 0.088 | 0.148 +/- 0.145 | 1 | never | 3 | never | 24 | 48 |
| reinforce | 3e-03 | 1.0 | 3 (0) | never | never | 0.751 +/- 0.108 | 0.135 +/- 0.095 | 1 | never | 3 | never | 34 | 69 |
| reinforce_seq | 3e-03 | 1.0 | 3 (0) | never | never | 0.726 +/- 0.205 | 0.181 +/- 0.168 | 1 | never | 3 | never | 34 | 68 |
| frozen | 3e-03 | 1.0 | 3 (0) | never | never | 0.437 +/- 0.041 | 0.000 +/- 0.000 | 1 | never | 3 | never | 19 | 38 |

## sort, K=32  (L=8, V=16, K=32, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (3) | 200 | 850 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 200 | 3 | 600 | 26 | 26 |
| ste tau=0.5 | 3e-03 | 3 (2) | 1825 | never | 0.975 +/- 0.016 | 0.822 +/- 0.100 | 1 | 1,825 | 3 | 5,475 | 31 | 94 |
| gumbel tau=1.0 | 1e-03 | 3 (2) | 2425 | never | 0.978 +/- 0.025 | 0.831 +/- 0.189 | 1 | 2,425 | 3 | 7,275 | 30 | 89 |
| soft tau=1.0 | 3e-03 | 3 (1) | never | never | 0.969 +/- 0.027 | 0.796 +/- 0.164 | 1 | never | 3 | never | 30 | 89 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (1) | never | never | 0.954 +/- 0.037 | 0.717 +/- 0.205 | 1 | never | 3 | never | 32 | 95 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.878 +/- 0.041 | 0.367 +/- 0.149 | 265 | never | 283 | never | 85 | 256 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.752 +/- 0.055 | 0.094 +/- 0.064 | 73 | never | 91 | never | 67 | 200 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.599 +/- 0.014 | 0.013 +/- 0.004 | 65 | never | 67 | never | 160 | 480 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.586 +/- 0.041 | 0.014 +/- 0.010 | 1 | never | 3 | never | 42 | 126 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.545 +/- 0.028 | 0.005 +/- 0.001 | 1 | never | 3 | never | 39 | 118 |
| frozen | 3e-03 | 3 (0) | never | never | 0.410 +/- 0.030 | 0.000 +/- 0.000 | 1 | never | 3 | never | 27 | 80 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.245 +/- 0.022 | 0.000 +/- 0.000 | 65 | never | 67 | never | 60 | 181 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.221 +/- 0.010 | 0.000 +/- 0.000 | 257 | never | 259 | never | 75 | 225 |

## recall (8 key/value pairs, one query), K=32  (L=8, V=16, K=32, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (0) | never | never | 0.218 +/- 0.020 | 0.218 +/- 0.020 | 1 | never | 3 | never | 33 | 99 |
| frozen | 3e-03 | 3 (0) | never | never | 0.182 +/- 0.017 | 0.182 +/- 0.017 | 1 | never | 3 | never | 28 | 85 |
| ste tau=0.5 | 3e-03 | 3 (0) | never | never | 0.177 +/- 0.022 | 0.177 +/- 0.022 | 1 | never | 3 | never | 36 | 108 |
| gumbel tau=1.0 | 1e-03 | 3 (0) | never | never | 0.175 +/- 0.016 | 0.175 +/- 0.016 | 1 | never | 3 | never | 34 | 103 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.169 +/- 0.020 | 0.169 +/- 0.020 | 65 | never | 67 | never | 305 | 914 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.163 +/- 0.011 | 0.163 +/- 0.011 | 1 | never | 3 | never | 32 | 97 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.149 +/- 0.006 | 0.149 +/- 0.006 | 265 | never | 283 | never | 98 | 295 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.144 +/- 0.037 | 0.144 +/- 0.037 | 1 | never | 3 | never | 34 | 102 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.133 +/- 0.023 | 0.133 +/- 0.023 | 73 | never | 91 | never | 82 | 246 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.105 +/- 0.030 | 0.105 +/- 0.030 | 1 | never | 3 | never | 48 | 144 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.104 +/- 0.005 | 0.104 +/- 0.005 | 1 | never | 3 | never | 45 | 136 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.102 +/- 0.020 | 0.102 +/- 0.020 | 257 | never | 259 | never | 88 | 263 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.076 +/- 0.004 | 0.076 +/- 0.004 | 65 | never | 67 | never | 76 | 229 |

## compress (capacity-limited: V=16 tokens, K=8 codes, each token written twice)  (L=8, V=16, K=8, max 3000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (3) | 25 | 50 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 3 | 75 | 36 | 2 |
| ste tau=0.5 | 3e-03 | 3 (3) | 525 | 550 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 525 | 3 | 1,575 | 47 | 20 |
| gumbel tau=1.0 | 1e-03 | 3 (1) | never | never | 0.896 +/- 0.098 | 0.637 +/- 0.324 | 1 | never | 3 | never | 40 | 99 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.664 +/- 0.074 | 0.198 +/- 0.093 | 1 | never | 3 | never | 42 | 127 |
| reinforce_seq | 1e-03 | 3 (0) | never | never | 0.634 +/- 0.089 | 0.170 +/- 0.102 | 1 | never | 3 | never | 42 | 127 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.614 +/- 0.071 | 0.141 +/- 0.068 | 1 | never | 3 | never | 41 | 122 |
| dust P=256 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.587 +/- 0.034 | 0.124 +/- 0.029 | 265 | never | 283 | never | 93 | 280 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.584 +/- 0.136 | 0.146 +/- 0.130 | 73 | never | 91 | never | 82 | 245 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.580 +/- 0.147 | 0.142 +/- 0.138 | 65 | never | 67 | never | 159 | 476 |
| frozen | 3e-03 | 3 (0) | never | never | 0.553 +/- 0.042 | 0.094 +/- 0.031 | 1 | never | 3 | never | 36 | 109 |
| dust P=256 sigma=4.0 | 3e-03 | 3 (0) | never | never | 0.529 +/- 0.159 | 0.094 +/- 0.100 | 257 | never | 259 | never | 84 | 252 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.498 +/- 0.021 | 0.062 +/- 0.004 | 1 | never | 3 | never | 40 | 120 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.473 +/- 0.056 | 0.048 +/- 0.018 | 65 | never | 67 | never | 68 | 205 |

## copy, K=V=16 (no slack: codebook-collapse regime), no diversity loss  (L=8, V=16, K=16, max 2000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | 3e-03 | 3 (3) | 25 | 25 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1 | 25 | 3 | 75 | 18 | 0 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.829 +/- 0.034 | 0.234 +/- 0.090 | 1 | never | 3 | never | 46 | 92 |
| gumbel tau=1.0 | 1e-03 | 3 (0) | never | never | 0.814 +/- 0.113 | 0.279 +/- 0.306 | 1 | never | 3 | never | 48 | 97 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.771 +/- 0.094 | 0.157 +/- 0.154 | 65 | never | 67 | never | 68 | 137 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.749 +/- 0.109 | 0.145 +/- 0.169 | 73 | never | 91 | never | 80 | 160 |
| ste tau=0.5 | 3e-03 | 3 (0) | never | never | 0.732 +/- 0.131 | 0.164 +/- 0.158 | 1 | never | 3 | never | 47 | 95 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.719 +/- 0.033 | 0.076 +/- 0.021 | 1 | never | 3 | never | 40 | 80 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.690 +/- 0.060 | 0.059 +/- 0.034 | 65 | never | 67 | never | 221 | 442 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.604 +/- 0.065 | 0.025 +/- 0.023 | 1 | never | 3 | never | 53 | 106 |

## copy, K=V=16, diversity loss 0.3  (L=8, V=16, K=16, max 2000 steps, 3 seeds)

| method | lr | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=1.0 | 1e-03 | 3 (1) | never | never | 0.959 +/- 0.035 | 0.740 +/- 0.225 | 1 | never | 3 | never | 47 | 63 |
| ste tau=0.5 | 3e-03 | 3 (1) | never | never | 0.927 +/- 0.064 | 0.651 +/- 0.316 | 1 | never | 3 | never | 56 | 88 |
| dust P=64 sigma=2.0 +pd8 | 3e-03 | 3 (0) | never | never | 0.871 +/- 0.060 | 0.369 +/- 0.202 | 73 | never | 91 | never | 286 | 573 |
| dust P=64 sigma=4.0 | 1e-03 | 3 (0) | never | never | 0.854 +/- 0.039 | 0.290 +/- 0.094 | 65 | never | 67 | never | 208 | 416 |
| reinforce_loo P=64 | 1e-03 | 3 (0) | never | never | 0.831 +/- 0.037 | 0.235 +/- 0.096 | 65 | never | 67 | never | 248 | 496 |
| reinforce | 1e-03 | 3 (0) | never | never | 0.828 +/- 0.074 | 0.248 +/- 0.123 | 1 | never | 3 | never | 38 | 76 |
| soft tau=1.0 | 3e-03 | 3 (0) | never | never | 0.708 +/- 0.157 | 0.144 +/- 0.178 | 1 | never | 3 | never | 36 | 72 |
| soft anneal tau 1.0->0.1 | 3e-03 | 3 (0) | never | never | 0.392 +/- 0.371 | 0.064 +/- 0.112 | 1 | never | 3 | never | 36 | 72 |

## Probes (single seed, copy L=8 V=16, lr 3e-3): how the design was fixed

Chronological. 00: unbounded linear head, K=16 (everything freezes at the collisions of its random init). 01: bounded logits 6*cos, K=16 (still collapses). 02: diversity loss / decoder-on-draws / K=32 / lr 1e-3 (K=32 slack lets STE and Gumbel solve it; dust still needs a larger sigma). 03: dust variants at K=32 (sigma=4, or sigma=2 with the decoder trained on perturbed draws, solve it).

### 00_unbounded_logits_probe.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.936 | 0.574 | 1 | never | 3 | never | 21 | 42 |
| ste tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.876 | 0.344 | 1 | never | 3 | never | 18 | 36 |
| gumbel tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.872 | 0.324 | 1 | never | 3 | never | 21 | 43 |
| ste tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.871 | 0.342 | 1 | never | 3 | never | 21 | 42 |
| soft tau=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.822 | 0.190 | 1 | never | 3 | never | 21 | 42 |
| dust P=64 sigma=3.0 | 16 | None | None | probe | 1 (0) | never | never | 0.820 | 0.223 | 65 | never | 67 | never | 26 | 51 |
| soft tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.804 | 0.158 | 1 | never | 3 | never | 22 | 44 |
| ste tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.769 | 0.133 | 1 | never | 3 | never | 18 | 36 |
| gumbel tau=0.5 | 16 | None | None | probe | 1 (0) | never | never | 0.753 | 0.076 | 1 | never | 3 | never | 18 | 37 |
| soft tau=2.0 | 16 | None | None | probe | 1 (0) | never | never | 0.671 | 0.047 | 1 | never | 3 | never | 17 | 35 |
| dust P=64 sigma=0.3 | 16 | None | None | probe | 1 (0) | never | never | 0.513 | 0.002 | 65 | never | 67 | never | 26 | 51 |
| dust P=64 sigma=1.0 | 16 | None | None | probe | 1 (0) | never | never | 0.509 | 0.004 | 65 | never | 67 | never | 26 | 51 |

### 01_logit_scale.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ste tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.875 | 0.328 | 1 | never | 3 | never | 19 | 15 |
| gumbel tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.818 | 0.201 | 1 | never | 3 | never | 24 | 20 |
| soft tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.817 | 0.199 | 1 | never | 3 | never | 18 | 14 |
| soft tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.811 | 0.185 | 1 | never | 3 | never | 18 | 15 |
| dust P=64 sigma=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.808 | 0.191 | 65 | never | 67 | never | 23 | 18 |
| ste tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.770 | 0.139 | 1 | never | 3 | never | 18 | 15 |
| gumbel tau=1.0 | 16 | 6.0 | None |  | 1 (0) | never | never | 0.755 | 0.121 | 1 | never | 3 | never | 19 | 15 |
| reinforce | 16 | 6.0 | None |  | 1 (0) | never | never | 0.748 | 0.096 | 1 | never | 3 | never | 20 | 16 |
| soft tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.747 | 0.103 | 1 | never | 3 | never | 18 | 15 |
| dust P=64 sigma=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.742 | 0.105 | 65 | never | 67 | never | 23 | 18 |
| ste tau=1.0 | 16 | 3.0 | None |  | 1 (0) | never | never | 0.722 | 0.066 | 1 | never | 3 | never | 19 | 15 |
| reinforce | 16 | 12.0 | None |  | 1 (0) | never | never | 0.694 | 0.053 | 1 | never | 3 | never | 19 | 15 |
| gumbel tau=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.690 | 0.035 | 1 | never | 3 | never | 19 | 15 |
| reinforce | 16 | 3.0 | None |  | 1 (0) | never | never | 0.566 | 0.006 | 1 | never | 3 | never | 20 | 16 |
| dust P=64 sigma=1.0 | 16 | 12.0 | None |  | 1 (0) | never | never | 0.564 | 0.008 | 65 | never | 67 | never | 23 | 18 |

### 02_diversity_decdraws_K32_lr.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gumbel tau=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (1) | 25 | 25 | 1.000 | 1.000 | 1 | 25 | 3 | 75 | 29 | 1 |
| ste tau=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (1) | 50 | 50 | 1.000 | 1.000 | 1 | 50 | 3 | 150 | 26 | 1 |
| gumbel tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (1) | 75 | 75 | 1.000 | 1.000 | 1 | 75 | 3 | 225 | 22 | 2 |
| ste tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (1) | 300 | 575 | 1.000 | 1.000 | 1 | 300 | 3 | 900 | 21 | 12 |
| gumbel tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (1) | 775 | 775 | 1.000 | 1.000 | 1 | 775 | 3 | 2,325 | 21 | 16 |
| reinforce | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.874 | 0.330 | 1 | never | 3 | never | 21 | 17 |
| dust P=64 sigma=1.0 | 32 | 6.0 | 0e+00 | K32 | 1 (0) | never | never | 0.873 | 0.350 | 65 | never | 67 | never | 23 | 18 |
| soft tau=1.0 | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.872 | 0.326 | 1 | never | 3 | never | 25 | 20 |
| soft tau=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.819 | 0.188 | 1 | never | 3 | never | 19 | 15 |
| ste tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.817 | 0.219 | 1 | never | 3 | never | 20 | 16 |
| reinforce | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.815 | 0.164 | 1 | never | 3 | never | 21 | 17 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.746 | 0.109 | 65 | never | 67 | never | 28 | 22 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 0.3 | divA | 1 (0) | never | never | 0.745 | 0.107 | 65 | never | 67 | never | 30 | 24 |
| soft tau=1.0 | 16 | 6.0 | 1.0 | divB | 1 (0) | never | never | 0.690 | 0.035 | 1 | never | 3 | never | 19 | 15 |
| dust P=64 sigma=1.0 +pd4 | 16 | 6.0 | 0e+00 | decdraws | 1 (0) | never | never | 0.686 | 0.049 | 69 | never | 79 | never | 32 | 25 |
| dust P=64 sigma=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.681 | 0.051 | 65 | never | 67 | never | 23 | 18 |
| ste tau=1.0 | 16 | 6.0 | 0e+00 | lr1e-3 | 1 (0) | never | never | 0.661 | 0.043 | 1 | never | 3 | never | 19 | 15 |
| dust P=64 sigma=1.0 +pd4 | 16 | 6.0 | 0.3 | decdraws+div | 1 (0) | never | never | 0.627 | 0.023 | 69 | never | 79 | never | 34 | 27 |

### 03_dust_variants_K32.jsonl

| method | K | logit_scale | diversity | tag | seeds (solved) | steps to 99% tok (median) | steps to 100% exact (median) | final tok acc | final exact acc | dec fwd/step | dec fwd to 99% | dec fwd-equiv/step | fwd-equiv to 99% | ms/step | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dust P=64 sigma=2.0 +pd8 | 32 | 6.0 | 0e+00 | dec8s2 | 1 (1) | 75 | 75 | 1.000 | 1.000 | 73 | 5,475 | 91 | 6,825 | 79 | 6 |
| dust P=64 sigma=4.0 | 32 | 6.0 | 0e+00 | s4 | 1 (1) | 350 | 550 | 1.000 | 1.000 | 65 | 22,750 | 67 | 23,450 | 78 | 43 |
| dust P=64 sigma=1.0 +pd8 | 32 | 6.0 | 0e+00 | dec8 | 1 (0) | never | never | 0.936 | 0.590 | 73 | never | 91 | never | 76 | 61 |
| dust P=64 sigma=2.0 | 32 | 6.0 | 0e+00 | s2 | 1 (0) | never | never | 0.873 | 0.350 | 65 | never | 67 | never | 71 | 57 |
| dust P=256 sigma=1.0 | 32 | 6.0 | 0e+00 | P256 | 1 (0) | never | never | 0.873 | 0.350 | 257 | never | 259 | never | 103 | 82 |
| dust P=64 sigma=1.0 | 32 | 6.0 | 0e+00 | anti | 1 (0) | never | never | 0.812 | 0.227 | 65 | never | 67 | never | 71 | 57 |
| dust P=64 sigma=0.5 | 32 | 6.0 | 0e+00 | s0.5 | 1 (0) | never | never | 0.750 | 0.096 | 65 | never | 67 | never | 66 | 53 |
| dust P=1024 sigma=1.0 | 32 | 6.0 | 0e+00 | P1024 | 1 (0) | never | never | 0.748 | 0.098 | 1025 | never | 1027 | never | 202 | 162 |
