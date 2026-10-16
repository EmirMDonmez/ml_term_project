# Feasibility verdict: Dust as an STE-free estimator for 2-4-bit activation pretraining

All numbers below were re-checked against `/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/` on 2026-10-16 00:22 EDT. Live state: two Dust 2-bit AdamW arms (lr 3e-3 and 1e-3, P=256) are at step 40/200 and `probe_descent.py` has finished estimating its six Dust directions and is in the line search; three jobs share the GPU (~17 s per Dust step right now). Nothing was launched.

## 1. Verdict: PIVOT (headline claim is a no-go; one cheap experiment confirms it and seeds the pivot)

**The headline "Dust beats STE at pretraining transformers with 2-4-bit activations / train what you ship" is not feasible on this hardware and is unlikely to be true at any budget.** Three independent reasons, each sufficient:

1. **Theory (blocker, theory angle):** with jitter before the quantizer, Dust's estimate is the gradient of the Gaussian-smoothed quantized loss (Stein's lemma; correct). But for sigma >= 0.5 x bin width the jitter is a valid dither: E[q(y+sigma a)] = y to within 1.4%, so Dust's *expectation* equals STE's identity backward on a noise-injected network. The staircase is only visible for sigma < 0.5 s, where (a) the expectation is a closed-form edge-aware STE computable in one backprop, and (b) Dust's variance inflates by 1 + 1/(6 r^2) (x3.7 at r = 0.25). The data agree: in `probe_sigma.json`, STE vs the P=4096 oracle on the 2-bit net is 0.73-0.78 at ratio 1 (~0.8+ after correcting for oracle noise), while fp32-backprop vs oracle is 0.30-0.36. Dust's expectation sits next to STE, not next to the "true" gradient.
2. **Budget (blocker, theory + critic):** fp32 Dust at P=256 under AdamW reaches 6.432 val at step 200 (`train_adam.jsonl`) vs 5.789 for backprop (`scan_ste_adam.jsonl`): +0.64 nats of pure estimator-variance cost, i.e. 2.3x the *entire* 2-bit STE penalty at 200 steps (+0.277) and 6x the penalty at 600 steps (+0.104). Only the surrogate-bias slice of that penalty (<= ~0.05 nat by the dither argument and by the LSQ/QuEST/soft-staircase literature) is recoverable by any estimator; closing it needs P ~ 2-3k, i.e. ~6-17 h per run on the M3 Max (2060 s for 200 steps at P=256 under contention).
3. **Story (major, results critic, verified):** Needle 3 ships 2-bit *weights* with 8-bit activations (`needle/needle/model/quantize.py:61-63`: `WEIGHT_BITS = 4`, `ACT_BITS = 8`, `KV_BITS = 0`; README: "2.125 bits per weight"). For weight quantization Dust's update g x^T is identical to STE. The only axis where Dust could differ (activations) is the axis Needle does not quantize.

Plus a design flaw that makes any from-scratch comparison uninformative at P=256 (critic, blocker): the Dust blocks have barely learned when the penalty is measured, so quantizing them is nearly free (train_rms: Dust 2-bit 6.430 = Dust 4-bit 6.420). Caveat on the critic's "identical at step 10" evidence: at step 40 the 2-bit lr 3e-3 arm is 7.224 vs fp32 7.010, so the quantizer is not fully invisible, but Dust's eval-to-eval noise is ~0.1, so this is inconclusive; let the arms finish as an optimizer sanity check only.

**Why pivot rather than no-go:** the code is sound (audit: no bug invalidates the AdamW STE scans or the probe_sigma cosines), the theory results are themselves publishable and already match the measurements to three decimals (crossing rates 0.162/0.304/0.469/0.584 predicted vs 0.168/0.305/0.468/0.584 measured), and the same infrastructure answers a better question: *what does a zeroth-order estimator see on a quantized network, and does the "no STE" property buy anything?* The combination (per-token activation-space ZO through activation quantizers in transformer pretraining) is unpublished, so the narrowed contribution survives.

**Disagreements resolved:**
- Code-audit ("go after fixes") vs theory ("pivot"): theory wins for the headline; the audit's fixes are prerequisites for every remaining arm.
- Literature ("proceed; win in the low-token regime") vs theory/critic: the low-token window is exactly where Dust's own variance gap (+0.64) is largest, so that window is closed by the data. The literature's *framing* (activation-space ZO, relative gap, FOGZO as the real competitor) is kept for the pivot.
- Bin-aware sigma 0.60 -> 0.90: all four angles agree it is variance reduction against a target that moves with sigma (oracle rotation 0.83-0.94 per doubling), and it is confounded by grid coarsening (x2.23 step at 2-bit ratio 2). It is a legitimate variance-reduction contribution only after the scale-freeze fix.
- "STE gap shrinks 0.28 -> 0.10 with steps": observation is real but the 200- and 600-step scans use different val rows (`rows[8*steps:]`), so report it from per-checkpoint logging inside one 600-step run, as an "early optimization gap", with no causal claim.

## 2. Blockers and majors to fix (deduplicated), each with its fix

| # | Issue (angle) | Fix |
|---|---|---|
| B1 | Dust's expected gradient ~ STE for sigma >= 0.5 s; prize <= 0.05 nat (theory) | Reframe the question (section 4); use the jitter-before vs jitter-after ablation to measure the actual difference instead of assuming it. |
| B2 | Variance cost +0.64 nat at P=256 dwarfs the quantization penalty; no affordable P (theory, critic) | Stop from-scratch Dust-vs-STE arms; use matched-start recovery (section 3) where the quantizer must matter, at P=256 only. |
| B3 | From-scratch penalty test has a floor effect (dead blocks) (critic) | Matched-start design with a no-block control and gates (section 3). |
| M1 | Needle ships W2/A8, not low-bit activations; "train what you ship" is false for the anchor (critic) | Re-anchor on A4/A2 literature (QuEST W4A4, BitNet a4.8, QAT scaling law "FC2-input is the W4A4 bottleneck") or drop Needle to one sentence of motivation. |
| M2 | Quantizer sits on Linear *outputs* (residual writes, MLP pre-activation), which no inference kernel consumes; 2-bit on `mlp.c_fc` before `relu^2` makes the MLP hidden binary; grid is asymmetric midtread {-2..+1} with midrise ALPHA (audit, critic) | Move fake-quant to matmul inputs: `norm(x)` into c_fc/c_q/c_k/c_v, the post-relu^2 hidden into mlp.c_proj (unsigned grid), the attention output into attn.c_proj. Symmetric or unsigned grid with midtread-correct ALPHA. Dust's no-STE argument is unchanged (`DUST.inputs` caches whatever actually fed the Linear). Re-run the 200/600-step STE scan on the new quantizer (minutes). |
| M3 | During Dust draws the per-token RMS step is recomputed from the perturbed output: ratio sweeps also coarsen the grid (x1.41 at r=1, x2.23 at r=2); bin-aware "oracle" is the loss of a different network (audit, theory) | Freeze the per-token step to the clean-pass value while `est.jitter` is non-empty (capture in clean pass, reuse in draws; ~5 lines in `common.py`). Then re-run `probe_sigma.py`. |
| M4 | Dust+AdamW gives full-lr random-walk steps to noise-only groups (P=256 cosines to oracle: c_k 0.008, value_embeds 0.010, ve_gate 0.013, c_q 0.036); fp32 Dust 6.43 is confounded; also 4x fewer tokens/step than the paper (audit, theory, critic) | For any further Dust run use Dust's own SGD groups (`make_optimizer`), or freeze/zero those four groups under Adam, or gate per-group lr by split-half cosine. State the 4k vs 16k tokens/step caveat. |
| M5 | `probe_descent` normalizes by the global norm: 84-98% of the mass is lm_head, so it tests the unquantized head (audit) | Normalize per parameter group, or restrict directions to attn.c_proj/mlp.c_fc/mlp.c_proj weights; also its best-eta is selected on the reported held rows. Treat the running output as preliminary. |
| M6 | Single seed everywhere; val = 64 rows x 512 (SE ~0.02-0.03); min over lr x checkpoints selected on the reported val; val rows differ across step counts (critic, audit) | Add `--seed`; use >= 3 seeds for any reported number; fix val to a step-independent slice of >= 256 rows; report SE. |
| m | Latent: `--sites all` with Dust quantizes c_q/c_k/c_v outputs but `DUST.local_errors` recomputes attention from the pre-quant cache (audit) | Do not run Dust with `--sites all` until the local-error path reads the quantized tensors. |
| m | SGD results (`scan_ste.jsonl`: every cell picks lr=0.4 at the top of the grid, all gaps within +/-0.01; `train_rms.jsonl`) and `old_absmax/` must not be cited; the "blocks-zeroed ablation" exists only as prose, not in any results file | Quarantine; re-run the ablation and log it. |

## 3. The single minimal decisive experiment: matched-start recovery with a within-Dust ablation

Purpose: remove the floor effect (B3), force the quantizer to matter, and test B1 directly (jitter-before vs jitter-after is "smooth the quantizer" vs "STE in expectation" with identical K, sigma and noise structure). Everything backprop first (minutes); Dust only if the gates pass.

**Required script changes (small, all in the experiments folder):** `--seed` on `scan_ste.py`/`train_compare.py`; `--warm N` on `train_compare.py` (train N fp32 backprop steps with AdamW 3e-3 before switching method/quantizer, as `probe_descent.py` already does in-process; avoids checkpoint I/O); `--jitter-after` (register `ActQuant` before `DUST`); `--freeze-scale` (M3); a `--noblock` arm (zero and freeze both `c_proj` weights); per-checkpoint val logging in `scan_ste.py`. Apply M2 (input-site quantizer) first, since the result must be about a deployable quantizer.

**Setup:** small model (4L/d256/T512), same data rows, fixed val slice of 256 rows, quantizer active at eval, eval every 10 steps.

- **Gate 1 (backprop, ~5 min):** fp32 600 steps vs no-block control, seeds 0/1/2.
  `python3 train_compare.py --model small --optimizer adam --lr 3e-3 --steps 600 --methods backprop --bits 0 --seed {0,1,2} --out recov.jsonl` and the same with `--noblock`. Require fp32 - noblock >= 0.20 nats (mean of 3); otherwise warm to 1200 steps. Record seed spread s.
- **Gate 2 (backprop, ~3 min):** from the warm point, 2-bit STE recovery, AdamW lr {3e-4, 1e-3}, K <= 200, seeds 0/1/2:
  `python3 train_compare.py --model small --optimizer adam --warm 600 --steps 200 --methods backprop --bits 2 --lr 1e-3 --seed {0,1,2} --out recov.jsonl`. Penalty P = val(PTQ at warm point) - val(fp32). K = first step where best STE recovers 70% of P (cap 200). Require > 30% recovery at 200, else the quantizer/sites are still degenerate; fix and repeat.
- **Recovery arms (all 2-bit, K steps from the same warm point):**
  A. STE + AdamW best lr, 3 seeds (free)
  B. STE + SGD mom 0.9, lr {0.1, 0.4}, wte lr 1000, 3 seeds (free; Dust's optimizer family)
  G. No-estimator control: only wte + lm_head train by backprop, blocks frozen, 3 seeds (free)
  F. fp32 continued for K steps, 3 seeds (free; the "more data" gain to subtract)
  C1. Dust jitter-before, bin-aware ratio 1.0, P=256, SGD recipe via `make_optimizer`, `--freeze-scale`, noise seeds 0/1:
  `python3 train_compare.py --model small --optimizer sgd --lr 0.2 --warm 600 --steps 200 --population 256 --sites blocks --methods dust --bits 2 --ratio 1.0 --freeze-scale --seed {0,1} --out recov.jsonl`
  C2. Same with `--jitter-after` (STE-in-expectation control), noise seeds 0/1.
  C3 (optional, 1 seed): C1 at `--ratio 0.25` (the only regime where the smoothed gradient differs from STE).
- **Wall-clock on the M3 Max with the GPU idle:** backprop arms ~20 runs x <= 800 steps x ~0.1 s/step + evals = ~15-20 min. Dust: 4 runs x 200 steps x ~7-10 s = ~1.5-2.2 h (10.3 s/step was measured under 2-3 concurrent jobs). Total <= 3 h; C3 adds ~35 min.
- **Pre-registered decision rule.** Primary metric: held-out 2-bit val at step K, mean over seeds; threshold t = max(0.05, s).
  - **GO (revive the headline):** mean(C1) <= mean(best of A/B) - t AND mean(C1) <= mean(C2) - t AND mean(C1) <= mean(G) - t AND each Dust arm's seed spread < t. Only then does "no STE needed" buy something on a model whose blocks matter.
  - **PIVOT confirmed:** mean(C1) >= mean(best STE) + t, OR |C1 - C2| < t (Dust's quantizer-smoothing is indistinguishable from STE-in-expectation, as the theory predicts), OR C1 does not beat G by t.
  - **Inconclusive:** add 2 noise seeds to C1 and C2 once (~1 h); if still inconclusive, treat as PIVOT.

## 4. If negative (expected): the pivot that keeps the most work

**"What does a zeroth-order estimator see on a quantized network?"** (mechanism paper; keeps common.py, probe_sigma, probe_descent, the STE scans, and all derivations):
1. Stein-lemma derivation of Dust's estimand on a staircase network; the exact crossing-probability formula (matches measurements to 3 decimals); the dither/ripple result (Dust = STE in expectation for sigma >= 0.5 s); the c(1 + 1/(6 r^2)) variance law (predicted x2.7 vs measured x2.5 inflation from ratio 1 to 0.25).
2. **Jitter-before vs jitter-after ablation** (C1 vs C2 above) as the empirical test of (1): same K, sigma, noise; differs only in whether the local quantizer is smoothed or bypassed.
3. **Bin-aware sigma as a variance-reduction contribution**, reported honestly after the scale freeze (M3): P=1024 vs its own oracle 0.60 -> 0.90, oracle rotation shown alongside, and the price in bias measured by the line search.
4. **Edge-aware STE** derived from the smoothed staircase (backward gain s * sum_k phi_sigma(y - e_k)): one backprop pass, 30 s per run at 2-bit; compare with plain STE, LSQ-style step learning, and use a P=4096 Dust estimate only as a referee direction in `probe_descent` (after M5).
5. Dust-vs-backprop line searches on the 2-bit net as ground truth for "which direction actually descends the quantized loss".

Second-best pivot if the team prefers a training-outcome paper: drop activation quantization and do **Dust on a non-differentiable SAN component** (DESIGN.md already plans the ablation ladder), where "no differentiability needed" is a real structural advantage rather than a dither-equivalent one. Weakest option: "within-Dust jitter-before vs after" alone, which is a subsection of the first pivot, not a paper.

## 5. What the term paper can claim under each outcome

- **GO (unlikely):** "Per-token activation-space ZO (Dust) trains 2-bit-activation transformers from a matched start with a smaller quantization-induced gap than STE at equal steps, at ~90x FLOPs/token; the advantage comes from smoothing the quantizer (before > after), not from the optimizer." Must be stated relative (gap under Dust vs gap under STE), at matched tokens *and* with FLOPs/wall-clock reported, with >= 3 seeds, on an input-site quantizer; and must cite FOGZO as the cheaper way to get a smoothed-loss gradient.
- **PIVOT confirmed (expected):** "A zeroth-order activation-perturbation estimator on an activation-quantized transformer estimates the gradient of the Gaussian-smoothed quantized loss exactly, but for sigma >= 0.5 bin widths this coincides with STE on a dithered network; the quantizer-specific content is available as a one-backprop edge-aware STE; the crossing probability and variance inflation follow closed forms that match measurements; bin-aware sigma reduces small-population variance by X at a measured bias cost." Plus the honest negative: at P=256 Dust's variance cost (+0.64 nats fp32 at 200 steps) exceeds the whole 2-bit STE penalty, and a cost-matched win is out of reach. Side-finding, carefully worded: the 2-bit STE gap is an early-optimization gap (+0.28 at 200 steps -> +0.10 at 600 on the same model), shown as a curve within one run.
- **Inconclusive:** the mechanism paper as above with the ablation reported as "no detectable difference at t = 0.05 with 4 seeds", which is itself consistent with the theory.
- **Under every outcome:** do not claim "train what you ship" with the Needle anchor; do not cite `scan_ste.jsonl`, `train_rms.jsonl`, or `old_absmax/` quantized rows (the fp32 rows in `old_absmax/train_compare.jsonl`, backprop 6.299 vs Dust 6.389 at 150 steps, remain valid as an SGD sanity check).

## 6. Novelty summary and must-cite list

**Novelty:** "Dust-style per-token activation-perturbation ZO as an STE-free estimator for pretraining transformers with 2-4-bit activation quantizers" has no published instance; the Dust paper never mentions quantization and has no follow-ups (~10 days old). It is *not* the first backprop-free training of a quantized model (EGGROLL/EGG int8 pretraining; QuZO, QES, Poor Man's MCU training) and *not* the first use of the Gaussian-smoothed-loss gradient against STE bias (FOGZO does it in weight space for W2A2 LLaMA pretraining; LOTION and ANA do it analytically). Frame as: activation-space, token-parallel, zero-backward-pass ZO through activation quantizers, evaluated as a *relative* gap; the theory results (dither equivalence, crossing law, variance law) are the defensible new content either way. Critiques already levelled at Dust (val loss ~5-6 "not meaningful pretraining", token-based x-axis, tiny models) apply verbatim here; pre-empt them with FLOPs/wall-clock and relative claims.

**Must cite (10):**
1. Dust (Dahal, Mandal, Gulbahar, Vegesna; Q Labs 2026) -- the method; no quantization.
2. EGGROLL / EGG (Sarkar et al. 2025, arXiv 2511.16652) -- backprop-free pretraining of a pure-int8 LM; Dust's own baseline; the existing "train the integer model you ship" precedent.
3. FOGZO (Yang & Aamodt, NeurIPS 2025, arXiv 2510.23926) -- ZO Gaussian-smoothed gradient to de-bias STE in W2A2 LLaMA pretraining at ~1.5x STE cost; the baseline any Dust claim must be measured against.
4. QuZO (Zhou et al., EMNLP 2025, arXiv 2502.12346) -- STE-free quantized ZO fine-tuning (W4A8); establishes "ZO sidesteps STE bias" as prior motivation. Optional: QES (arXiv 2602.03120).
5. Poor Man's Training on MCUs (Zhao et al. 2024, arXiv 2411.05873) -- quantized ZO with node perturbation, STE-free.
6. QuEST (Panferov et al. 2025, arXiv 2502.05003) -- trust estimator, stable W1A1-W4A4 from scratch; the quantizer/estimator the STE arm should use.
7. CAGE (Tabesh et al., MLSys 2026, arXiv 2510.18784) -- curvature-aware STE correction.
8. LOTION (Kwun et al. 2025, arXiv 2510.08757) -- expectation-smoothed quantized loss, first-order; the analytic cousin of Dust's estimand. With Spallanzani et al. CVPR 2022 (ANA: STE is a special case of a noisy-quantizer expectation) and NIPQ (arXiv 2206.00820).
9. Yin et al. ICLR 2019 (arXiv 1903.05662) -- coarse-gradient theory for activation-quantized nets; Schoenbauer et al. 2024 (arXiv 2405.05171).
10. Scaling Law for QAT (Chen et al. 2025, arXiv 2505.14302) + ParetoQ (arXiv 2502.02631) -- activation quantization is the W4A4 bottleneck; low-bit needs more tokens; frames the early-gap side-finding. Optional: BitNet a4.8 / v2 (arXiv 2411.04965, 2504.18415) for the low-bit-activation on-device motivation; WinQ (arXiv 2605.17471).

Also cite classical dither/Max-Lloyd quantization theory for the ripple and ALPHA derivations, and the Dust-criticism thread (Malladi et al.) when discussing the evaluation regime.