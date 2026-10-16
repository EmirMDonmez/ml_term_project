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
