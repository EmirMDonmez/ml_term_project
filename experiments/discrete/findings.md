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
