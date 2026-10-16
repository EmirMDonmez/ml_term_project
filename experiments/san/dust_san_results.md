# dust_san results
torch 2.12.1; tests 0-3 on CPU at a tiny config; test 4 on MPS at SAN-dev.

tiny config: SANConfig(vocab_size=512, d_model=64, num_heads=4, num_kv_heads=2, num_layers=3, qk_head_dim=16, v_head_dim=24, max_seq_len=64, pad_token_id=0, rope_theta=100000.0, engram_orders=(2, 3), engram_heads=0, engram_slots=256, engram_seed_heads=0, engram_layers=(1,), global_layers=(2,), sliding_window=12, ladder_widths=(), mhc_lanes=4, qkv_conv_taps=3, out_vocab=0, attn_impl='explicit')
warm-up: 30 Adam steps (lr 3e-3, batch 8x32 of val tokens mod 512), final loss 5.895

## 0. Parity and resume (fp32)
- functional forward vs model forward: max |Δ per-token loss| = 4.77e-07
- zero-jitter resume from R0/R1 at every layer: max |Δ| = 0.00e+00

## 1. R-exactness, float64, d=64 (n=64, no MLP padding)
| group | max rel err over layers |
|---|---|
| a_post | 0.00e+00 |
| a_pre | 0.00e+00 |
| a_res | 0.00e+00 |
| attn_gate | 1.14e-16 |
| b_post | 0.00e+00 |
| b_pre | 0.00e+00 |
| b_res | 0.00e+00 |
| embedding (input role) | 0.00e+00 |
| embedding (output role) | 0.00e+00 |
| engram.key_proj | 0.00e+00 |
| engram.tables | 1.61e-16 |
| engram.taps | 0.00e+00 |
| engram.value_proj | 1.68e-16 |
| final_norm.scale | 0.00e+00 |
| gate_proj | 0.00e+00 |
| k_norm.scale | 0.00e+00 |
| k_proj | 1.71e-16 |
| k_taps | 0.00e+00 |
| mlp.b2 | 0.00e+00 |
| mlp.cond_u | 3.48e-16 |
| mlp.cond_v | 0.00e+00 |
| mlp.d1 | 5.48e-16 |
| mlp.d2 | 3.08e-16 |
| mlp.d3 | 6.27e-16 |
| mlp.d4 | 0.00e+00 |
| mlp.w1a | 1.86e-15 |
| mlp.w1b | 1.56e-15 |
| mlp.w2a | 1.85e-15 |
| mlp.w2b | 1.73e-15 |
| mlp.w3a | 1.81e-15 |
| mlp.w3b | 1.34e-15 |
| norm0.scale | 2.57e-16 |
| out_proj | 0.00e+00 |
| phi_post | 7.45e-16 |
| phi_pre | 7.51e-16 |
| phi_res | 6.35e-16 |
| post_attn_norm.scale | 3.05e-16 |
| pre_hada_norm.scale | 4.01e-16 |
| q_norm.scale | 0.00e+00 |
| q_proj | 1.64e-16 |
| q_taps | 0.00e+00 |
| v_proj | 1.63e-16 |
| v_taps | 0.00e+00 |
- Sinkhorn null space of the true res-logit error: |row sums|/|g| = 1.9e-16, |col sums|/|g| = 1.1e+00 (the projected noise drops exactly these components)
- projection bias ceiling cosine(P g, g) on the true res-logit error: L0: row 1.000 / double 0.826, L1: row 1.000 / double 1.000, L2: row 1.000 / double 0.970
- reference gradients with zero norm (would pass trivially): 0 of 116
- worst relative error: 1.86e-15  -> PASS

## 1. R-exactness, float64, d=96 (n=128, MLP padded by 32; engram sub_dim 48)
| group | max rel err over layers |
|---|---|
| a_post | 0.00e+00 |
| a_pre | 0.00e+00 |
| a_res | 0.00e+00 |
| attn_gate | 2.20e-16 |
| b_post | 0.00e+00 |
| b_pre | 0.00e+00 |
| b_res | 0.00e+00 |
| embedding (input role) | 0.00e+00 |
| embedding (output role) | 0.00e+00 |
| engram.key_proj | 0.00e+00 |
| engram.tables | 1.08e-16 |
| engram.taps | 0.00e+00 |
| engram.value_proj | 1.44e-16 |
| final_norm.scale | 0.00e+00 |
| gate_proj | 0.00e+00 |
| k_norm.scale | 0.00e+00 |
| k_proj | 1.64e-16 |
| k_taps | 0.00e+00 |
| mlp.b2 | 0.00e+00 |
| mlp.cond_u | 2.06e-16 |
| mlp.cond_v | 0.00e+00 |
| mlp.d1 | 3.82e-16 |
| mlp.d2 | 2.05e-16 |
| mlp.d3 | 2.54e-16 |
| mlp.d4 | 0.00e+00 |
| mlp.w1a | 2.27e-15 |
| mlp.w1b | 1.47e-15 |
| mlp.w2a | 2.57e-15 |
| mlp.w2b | 1.51e-15 |
| mlp.w3a | 2.45e-15 |
| mlp.w3b | 1.34e-15 |
| norm0.scale | 2.53e-16 |
| out_proj | 0.00e+00 |
| phi_post | 6.77e-16 |
| phi_pre | 7.21e-16 |
| phi_res | 7.55e-16 |
| post_attn_norm.scale | 2.54e-16 |
| pre_hada_norm.scale | 4.48e-16 |
| q_norm.scale | 0.00e+00 |
| q_proj | 1.58e-16 |
| q_taps | 0.00e+00 |
| v_proj | 1.37e-16 |
| v_taps | 0.00e+00 |
- Sinkhorn null space of the true res-logit error: |row sums|/|g| = 4.1e-16, |col sums|/|g| = 1.6e+00 (the projected noise drops exactly these components)
- projection bias ceiling cosine(P g, g) on the true res-logit error: L0: row 1.000 / double 0.579, L1: row 1.000 / double 1.000, L2: row 1.000 / double 0.972
- reference gradients with zero norm (would pass trivially): 0 of 116
- worst relative error: 2.57e-15  -> PASS

## 2. Local oracle (true downstream error as target), float64, cosine to autograd site gradient
| kind | K=64 | K=256 | K=1024 |
|---|---|---|---|
| q (γ n/a) | 0.889 | 0.969 | 0.992 |
| k γ=0.98 | 0.609 | 0.841 | 0.950 |
| k γ=1 | 0.620 | 0.826 | 0.949 |
| v γ=0.98 | 0.752 | 0.925 | 0.977 |
| v γ=1 | 0.766 | 0.921 | 0.979 |
| qn (QK-norm gain site) | 0.874 | 0.970 | 0.991 |
| kn γ=1 | 0.600 | 0.825 | 0.948 |
| gate (per-channel, antithetic) | 0.985 | 0.995 | 0.999 |
| op (out_proj -> sandwich norm) | 0.705 | 0.896 | 0.970 |
| h (pre-SiLU hidden) | 0.708 | 0.890 | 0.969 |
| lc (cond_v logits) | 0.935 | 0.984 | 0.995 |
| ek (engram key gate) | 0.722 | 0.897 | 0.970 |

## 3. Cosine ladder (fp32, after 30 Adam warm-up steps): cosine(Dust estimate, backprop) per group
- P=64: recipe writers=[30, 6, 2] hubs=[8, 2, 2] routers=[6, 2, 2] emb=4 head=32 local={'q': 2, 'k': 6, 'v': 10, 'gate': 8, 'op': 8, 'h': 16, 'lc': 4, 'ek': 8, 'qn': 2, 'kn': 6} nrep=2; 2.0s on CPU
- P=256: recipe writers=[120, 26, 4] hubs=[30, 10, 10] routers=[24, 10, 4] emb=16 head=128 local={'q': 4, 'k': 24, 'v': 40, 'gate': 32, 'op': 32, 'h': 64, 'lc': 16, 'ek': 32, 'qn': 8, 'kn': 24} nrep=2; 8.2s on CPU
- P=1024: recipe writers=[480, 100, 20] hubs=[120, 40, 40] routers=[100, 40, 20] emb=64 head=512 local={'q': 16, 'k': 96, 'v': 160, 'gate': 128, 'op': 128, 'h': 256, 'lc': 64, 'ek': 128, 'qn': 32, 'kn': 96} nrep=4; 32.2s on CPU

| group | cos P=64 | cos P=256 | cos P=1024 | ‖ĝ‖/‖∇‖ P=64 | ‖ĝ‖/‖∇‖ P=256 | ‖ĝ‖/‖∇‖ P=1024 |
|---|---|---|---|---|---|---|
| a_post | 0.905 | 1.000 | 0.978 | 1.40 | 0.74 | 1.36 |
| a_pre | -0.099 | 0.628 | 0.992 | 4.82 | 1.39 | 1.81 |
| a_res | 0.938 | 0.998 | 0.819 | 1.01 | 0.65 | 0.79 |
| attn_gate | 0.526 | 0.664 | 0.958 | 4.01 | 1.61 | 0.90 |
| b_post | 0.730 | 0.897 | 0.941 | 1.67 | 1.05 | 1.27 |
| b_pre | 0.016 | 0.397 | 0.809 | 8.75 | 4.32 | 2.55 |
| b_res | 0.093 | 0.254 | 0.386 | 9.17 | 4.54 | 2.44 |
| embedding | 0.172 | 0.367 | 0.625 | 5.30 | 2.79 | 1.49 |
| engram.key_proj | -0.036 | 0.146 | 0.339 | 22.12 | 6.60 | 2.19 |
| engram.tables | 0.000 | 0.245 | 0.515 | 10.79 | 4.01 | 1.77 |
| engram.taps | 0.117 | 0.166 | 0.580 | 8.91 | 3.44 | 1.76 |
| engram.value_proj | 0.136 | 0.216 | 0.540 | 8.00 | 3.41 | 1.78 |
| final_norm.scale | 0.094 | 0.258 | 0.621 | 4.56 | 2.27 | 1.75 |
| gate_proj | 0.116 | 0.231 | 0.486 | 10.83 | 3.99 | 1.94 |
| k_norm.scale | 0.031 | -0.011 | 0.594 | 20.59 | 5.27 | 2.11 |
| k_proj | 0.037 | 0.170 | 0.500 | 21.53 | 5.42 | 1.83 |
| k_taps | 0.071 | 0.074 | 0.463 | 31.32 | 6.37 | 2.13 |
| mlp.b2 | 0.104 | 0.218 | 0.439 | 20.06 | 7.97 | 3.21 |
| mlp.cond_u | 0.087 | 0.361 | 0.375 | 18.59 | 7.18 | 3.80 |
| mlp.cond_v | -0.013 | 0.222 | 0.277 | 17.10 | 7.26 | 2.58 |
| mlp.d1 | 0.083 | 0.232 | 0.492 | 17.47 | 6.95 | 3.06 |
| mlp.d2 | 0.028 | 0.369 | 0.379 | 15.39 | 6.63 | 3.40 |
| mlp.d3 | 0.064 | 0.177 | 0.571 | 11.31 | 6.52 | 2.67 |
| mlp.d4 | 0.152 | 0.204 | 0.374 | 8.62 | 5.04 | 2.55 |
| mlp.w1a | 0.114 | 0.267 | 0.413 | 17.83 | 7.01 | 2.96 |
| mlp.w1b | 0.138 | 0.187 | 0.506 | 16.00 | 7.78 | 3.08 |
| mlp.w2a | -0.003 | 0.225 | 0.473 | 9.38 | 6.09 | 2.49 |
| mlp.w2b | 0.133 | 0.283 | 0.447 | 8.50 | 5.45 | 2.71 |
| mlp.w3a | 0.136 | 0.274 | 0.435 | 8.76 | 5.05 | 2.67 |
| mlp.w3b | 0.087 | 0.310 | 0.490 | 8.32 | 5.36 | 2.35 |
| norm0.scale | 0.213 | 0.425 | 0.840 | 6.41 | 2.39 | 1.10 |
| out_proj | 0.062 | 0.078 | 0.320 | 49.87 | 13.41 | 3.47 |
| phi_post | 0.772 | 0.866 | 0.957 | 1.56 | 1.01 | 1.28 |
| phi_pre | 0.069 | 0.405 | 0.652 | 5.99 | 4.27 | 2.27 |
| phi_res | 0.086 | 0.208 | 0.367 | 7.96 | 4.14 | 2.48 |
| post_attn_norm.scale | 0.172 | 0.228 | 0.454 | 8.44 | 5.68 | 2.30 |
| pre_hada_norm.scale | 0.083 | 0.232 | 0.492 | 17.48 | 6.95 | 3.06 |
| q_norm.scale | -0.019 | -0.099 | 0.533 | 17.08 | 4.22 | 1.93 |
| q_proj | -0.042 | 0.137 | 0.478 | 14.38 | 6.35 | 2.09 |
| q_taps | 0.027 | 0.110 | 0.493 | 15.18 | 7.20 | 2.26 |
| v_proj | 0.132 | 0.184 | 0.564 | 13.89 | 4.58 | 1.74 |
| v_taps | 0.063 | 0.097 | 0.589 | 15.90 | 5.53 | 1.82 |

## 4. MPS smoke: SAN-dev, P=256, batch 8, seq 512, 20 steps, SGD lr=0.1 momentum=0.9, nrep=4
- recipe: writers=[80, 44, 16, 8] hubs=[16, 16, 8, 8] routers=[16, 12, 8, 8] emb=16 head=1024 local={'q': 4, 'k': 24, 'v': 40, 'gate': 32, 'op': 32, 'h': 64, 'lc': 16, 'ek': 32, 'qn': 8, 'kn': 24} gains frozen=True
- loss trajectory: 8.392, 8.356, 8.276, 8.196, 8.078, 7.914, 7.785, 7.698, 7.566, 7.669, 7.523, 7.425, 7.383, 7.396, 7.358, 7.435, 7.222, 7.223, 7.275, 7.326
- s/step: mean 14.4 (first 13.0, last 19.9); peak MPS driver memory 4.51 GB
- backprop SGD, same lr/data (context): 8.392, 8.322, 8.163, 7.985, 7.826, 7.668, 7.632, 7.581, 7.400, 7.527, 7.379, 7.252, 7.246, 7.298, 7.249, 7.381, 7.110, 7.090, 7.134, 7.233
- cost per step (mean over steps 2..20): Dust 14.5 s, backprop fwd+bwd+SGD 0.33 s, plain forward 0.17 s -> Dust / backprop = 44x, Dust / forward = 86x (64 draw forwards of batch 8x4 plus 1024 head slabs and the local kinds)

## Adversarial review of dust_san.py (what was checked, what changed)

**Autograd scope.** `dust_san.py` contains no `torch.autograd.grad`, `.backward()` or `enable_grad`; `estimate`/`step` run under `@torch.no_grad()`, and the only `.grad` use is the assignment of the finished estimate in `step`. Autograd appears only in `test_dust_san.py::autograd_reference`, which produces the reference. Every path through a nonlinearity (SiLU, sigmoid, softmax, RMS-norm, Sinkhorn), through attention or across a block boundary is credited by D or L draws; the exact algebra in `reassemble` is confined to (a) bilinear weight reassembly from a site error and its cached input, and (b) transposes through maps linear in the activation inside one sub-module: conv taps, Kronecker mixers, permutations, padding, the engram W_k/W_v, the four projections of xa (for the norm0 gain) and the tied head matrix (for the final_norm gain). Each of these is verified bit-for-bit against autograd in test 1 (116 parameter tensors, worst rel err 2.6e-15), and the test now asserts that none of the 116 reference gradients is zero, so no entry passes trivially.

**Conventions checked by hand and by test.** GQA grouping `view(n,B,T,KV,H//KV).sum(-1)` matches `repeat_interleave` (head h -> kv head h // (H/KV)); conv taps: forward `y[t] = Σ_j τ_j x[t-j] 1[t>=j]`, R `∇τ_j = Σ g[t] x[t-j]`, T `g_x[t] = Σ_j τ_j g[t+j]` with the same per-layer `tap_ok` masks as the model (local-mask layers included); engram dilation 3 with `tap_ok[j] = 1[t >= 3j]`; Kronecker `z' = AᵀZB` row-major with `∇A = Σ Z B Gᵀ`, `∇B = Σ Zᵀ A G`, `g_Z = A G Bᵀ`; `b_res` reshaped row-major as in the forward; lane offsets taken from the model buffers; per-table engram indices with the `ngram_ok` mask on the scatter. Reward sign and scale: D `-(1/Kσ) Σ r a` with r = clean − perturbed, centered over the nrep draws and rescaled by nrep/(nrep−1); head centered over the batch and rescaled by B/(B−1); L `(1/Kσ) Σ s a` or `(1/2Kσ)` antithetic, uncentered, as in dust.py. The Sinkhorn 'double' projection keeps zero row sums after the column step (checked algebraically). Recomputes use the cached pre-nonlinearity tensors where the jitter is applied (q/k at the post-conv, pre-norm site, qn/kn post-norm pre-RoPE, h pre-SiLU, lc pre-softmax, op pre-norm, zg pre-sigmoid, ek pre-rms_unit) and the cached post-nonlinearity tensors elsewhere (kr, vh, A, sg, u_unit, ev, z1p); the zero-jitter resume test (max |Δ| = 0) and the local oracle (every kind -> 0.95-0.999 at K=1024) confirm no pre/post mismatch.

**Head estimator in isolation** (tiny config, float64, exact logits gradient as reference; not in the test file): cos(ĝ_logits, g) = 0.40 / 0.66 / 0.87 / 0.96 at 32 / 128 / 512 / 2048 draws per slab, ‖ĝ‖/‖g‖ -> 1.04, and the reassembled untied head matrix tracks it (0.37 / 0.67 / 0.87 / 0.97). Unbiased; its weakness in the test-3 `embedding` group is draw count (P=256 gives 32 draws per slab on the tiny vocab, 64 at SAN-dev). A zero-row-sum projection of the estimate (the softmax-CE gradient sums to zero per token) was tried and changes nothing (that component is ~4% of the norm), so it was not added.

**Bugs fixed in this pass.** None in the estimator: no error was found in `dust_san.py`, and it is unchanged. Test-side: (1) `test_r_exactness` now fails if any reference gradient is zero and reports the projection bias ceiling; (2) `test_mps_smoke` now times the backprop step and a plain forward on the same device/data so the cost ratio is measured; (3) `merge_sections` keyed unnumbered headings (`## Deviations ...`) into the preceding numbered section, so a `--only 4` rerun dropped them (this is how the earlier results file was lost); unnumbered sections now keep their own key and order.

**Remaining risks.**
1. The 'double' Sinkhorn projection is biased (ceiling 0.58-0.83 at layer 0); it is kept only because variance dominates at P <= 1024. Switch to `res_projection='row'` before scaling P.
2. The router groups are noise at P=256 on a 128-token batch (b_res/phi_res |cos| < 0.3 for every projection); at SAN-dev the 4096-token batch helps, but σ_router = 0.5 is uncalibrated (DESIGN §3.5 sweep not run).
3. All ‖ĝ‖/‖∇‖ ratios are > 1 at P <= 256 (variance inflates the norm), so SGD lr does not transfer between P or from Dust; the smoke lr 0.1 is untuned and the Dust arm trails backprop by 0.09 nats after 20 steps.
4. Per-step RMS σ references (not running RMS), tied embedding with a single lr, frozen gains in the smoke: documented deviations, not tested at scale.
5. Second-stage L kinds (out_proj via rattn, MLP via rmlp/h, QK-norm gains) inherit the hub/writer target noise; their ladder cosines at P=1024 (0.3-0.5) are the lowest. Variance, not bias: the oracle with the true target gives 0.97.
6. The σ for `v` draws is relative to RMS(v_c) while the recompute is exactly linear in v, so σ_v only sets numerical scale; harmless, but a σ sweep for v is pointless and should be skipped.

## Deviations from DESIGN.md §3-4 (as implemented in dust_san.py)

1. **Local draw allocation raised (§4.5).** DESIGN: q2 k12 v20 gate32 op8 h16 lc4 ek8 per block at P=256 (qn/kn 2). Code `LOCAL_256`: q4 k24 v40 gate32 op32 h64 lc16 ek32 qn8 kn24. Reason: the test-3 cosine diagnostic showed the kinds reached through a second L stage (out_proj, the h-derived MLP groups, QK-norm gains) gain 0.1-0.3 in cosine from x2-x4 local draws at a few percent of the step cost (locals need no model forward). gate stays at 32.
2. **nrep rounding of the direct profiles.** DESIGN SAN-dev profile WRITER [80,44,16,10], HUB [16,14,10,10], ROUTER [14,12,8,6]. Every count is rounded to a multiple of nrep; at nrep=4 (MPS) this gives WRITER [80,44,16,8], HUB [16,16,8,8], ROUTER [16,12,8,8]. nrep=4 at P=256 (DESIGN's table assumes nrep=2) was chosen for MPS throughput; at P<=256 on CPU nrep=2 is used.
3. **Sinkhorn noise projection (§3.4.4).** DESIGN prescribes double centering (row and column offsets) and assumes the dropped column component is only truncation error. Measured on the exact res-logit error (test 1): the 20-sweep Sinkhorn is exactly row-invariant (|row sums|/|g| ~ 1e-16) but not column-invariant from b_res = 4I; the bias ceiling cosine(P_double g, g) is 0.83 / 1.00 / 0.97 per layer at d=64 and 0.58 / 1.00 / 0.97 at d=96 (layer 0, where the lanes are still identical copies, is the worst). `res_projection='double'` stays the default because at P <= 1024 its 7/16 variance reduction still wins over three seeds (P=1024, tiny config: b_res 0.65 vs 0.57, phi_res 0.61 vs 0.54, a_res 0.99 vs 0.96 for double vs row; at P=256 all three are noise, |cos| < 0.3, either way). `res_projection='row'` is the unbiased option and should take over once P is large enough for the bias to dominate (the ladder in §3 has not reached that point).
4. **Writer / embedding σ reference (§3.5).** DESIGN: σ = ρ × running RMS of the residual stream at that point. Code: σ(rattn, rmlp, inject) = 0.2 × RMS(u_ℓ) (the block input, per step, no running average); σ(hub) = 0.2/0.4 × RMS(O); σ(x0) = 0.2 × RMS(x0); router logits absolute 0.5 (middle of DESIGN's {0.2, 0.5, 1.0} sweep, not yet calibrated); L sites 0.05 × RMS(site); head absolute 0.05. No σ calibration sweep (§3.5) has been run yet.
5. **Tied embedding in the smoke run (§3.4.6).** DESIGN plans untied embeddings for M2-M3c and tying at M3d. Test 4 trains the tied model (as ported: `lm_head.weight is embedding.weight`) with the summed input+output credit, and a single SGD lr for all groups (no separate embedding lr sweep). Test 1 unties only to check both credit sources separately.
6. **Gains.** ZC-RMSNorm gains (norm0, post_attn_norm, pre_hada_norm, q_norm, k_norm, final_norm) are frozen in the smoke run (`train_gains=False`, DESIGN M3e), but trained/estimated in tests 1-3 (`train_gains=True`) so that their R/T formulas and cosines are checked now.
7. **Head.** Slab width is 128 in the CPU tests (vocab 512 -> 4 slabs) instead of 256; SAN-dev uses 256 (16 slabs). The head draw count is ceil(4P·V/4096) rounded up to a multiple of nrep·slabs (1024 at SAN-dev P=256 nrep=4, DESIGN: 4P = 1024).
8. **Unbias factors (§3.1)** are applied: nrep/(nrep-1) on D estimates and B/(B-1) on the head. Dust's lrs therefore do not transfer; the smoke uses lr 0.1 / momentum 0.9 for every parameter (not tuned).
9. **Depth interpolation.** For L not in {4, 8} the §4.5 profiles are interpolated from the L=8 profile (`_profile`); the tiny test config (L=3) uses this.
10. **No ES cross-check / A-strict / A-hidden / A-γ ablations** are implemented yet (DESIGN lists them as ablations, not as the base estimator).

### Reference: test 4 before the local-draw raise (deviation 1), same seed/data/lr
- recipe: writers=[80, 44, 16, 8] hubs=[16, 16, 8, 8] routers=[16, 12, 8, 8] emb=16 head=1024 local={'q': 4, 'k': 12, 'v': 20, 'gate': 32, 'op': 8, 'h': 16, 'lc': 4, 'ek': 8, 'qn': 4, 'kn': 4}
- loss trajectory: 8.392, 8.360, 8.302, 8.233, 8.124, 7.994, 7.881, 7.762, 7.607, 7.716, 7.576, 7.474, 7.413, 7.419, 7.384, 7.476, 7.266, 7.249, 7.316, 7.364
- s/step: mean 12.2 (first 23.0, last 9.4); peak MPS driver memory 4.51 GB
