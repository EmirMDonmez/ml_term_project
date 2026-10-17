# dust_san results
torch 2.12.1; tests 0-3 on CPU at a tiny config; test 4 on MPS at SAN-dev.

tiny config: SANConfig(vocab_size=512, d_model=64, num_heads=4, num_kv_heads=2, num_layers=3, qk_head_dim=16, v_head_dim=24, max_seq_len=64, pad_token_id=0, rope_theta=100000.0, engram_orders=(2, 3), engram_heads=0, engram_slots=256, engram_seed_heads=0, engram_layers=(1,), global_layers=(2,), sliding_window=12, ladder_widths=(), mhc_lanes=4, qkv_conv_taps=3, out_vocab=0, attn_impl='explicit')
warm-up: 30 Adam steps (lr 3e-3, batch 8x32 of val tokens mod 512), final loss 5.895

## 0. Parity and resume (fp32)
- functional forward vs model forward: max |Δ per-token loss| = 4.77e-07
- zero-jitter resume from R0/R1 at every layer: max |Δ| = 0.00e+00
- jittered resume (same jitter, full vs resumed forward, every D group): max |Δ| = 0.00e+00 (the jitter moves the loss by >= 3.29e-02)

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

## 2. Local oracle (true downstream error as target), float64: cosine / β to autograd site gradient
β = <ĝ, g>/|g|² (-> 1 iff unbiased in scale; cosine alone cannot see a wrong σ divisor or factor)
| kind | K=64 | K=256 | K=1024 |
|---|---|---|---|
| q (γ n/a) | 0.889 / 1.00 | 0.969 / 0.97 | 0.992 / 0.98 |
| k γ=0.98 | 0.609 / 0.90 | 0.841 / 0.96 | 0.950 / 0.93 |
| k γ=1 | 0.620 / 1.07 | 0.826 / 0.98 | 0.949 / 1.02 |
| v γ=0.98 | 0.752 / 0.98 | 0.925 / 1.01 | 0.977 / 0.98 |
| v γ=1 | 0.766 / 1.03 | 0.921 / 1.02 | 0.979 / 1.00 |
| qn (QK-norm gain site) | 0.874 / 1.01 | 0.970 / 1.01 | 0.991 / 0.99 |
| kn γ=1 | 0.600 / 1.03 | 0.825 / 1.02 | 0.948 / 1.00 |
| gate (per-channel, antithetic) | 0.985 / 0.98 | 0.995 / 0.99 | 0.999 / 1.00 |
| op (out_proj -> sandwich norm) | 0.705 / 1.03 | 0.896 / 1.00 | 0.970 / 0.99 |
| h (pre-SiLU hidden) | 0.708 / 1.01 | 0.890 / 0.99 | 0.969 / 1.02 |
| lc (cond_v logits) | 0.935 / 1.02 | 0.984 / 1.00 | 0.995 / 1.00 |
| ek (engram key gate) | 0.722 / 1.06 | 0.897 / 1.02 | 0.970 / 1.00 |

## 3. Cosine ladder (fp32, after 30 Adam warm-up steps): cosine(Dust estimate, backprop) per group
- P=64: recipe writers=[30, 6, 2] hubs=[8, 2, 2] routers=[6, 2, 2] emb=4 head=32 local={'q': 2, 'k': 6, 'v': 10, 'gate': 8, 'op': 8, 'h': 16, 'lc': 4, 'ek': 8, 'qn': 2, 'kn': 6} nrep=2; 0.7s on CPU
- P=256: recipe writers=[120, 26, 4] hubs=[30, 10, 10] routers=[24, 10, 4] emb=16 head=128 local={'q': 4, 'k': 24, 'v': 40, 'gate': 32, 'op': 32, 'h': 64, 'lc': 16, 'ek': 32, 'qn': 8, 'kn': 24} nrep=2; 3.1s on CPU
- P=1024: recipe writers=[480, 100, 20] hubs=[120, 40, 40] routers=[100, 40, 20] emb=64 head=512 local={'q': 16, 'k': 96, 'v': 160, 'gate': 128, 'op': 128, 'h': 256, 'lc': 64, 'ek': 128, 'qn': 32, 'kn': 96} nrep=4; 11.8s on CPU

β = <ĝ, ∇>/|∇|² (scale bias; noisy at small P), ‖ĝ‖/‖∇‖ (inflated by variance).
| group | cos (β) P=64 | cos (β) P=256 | cos (β) P=1024 | ‖ĝ‖/‖∇‖ P=64 | ‖ĝ‖/‖∇‖ P=256 | ‖ĝ‖/‖∇‖ P=1024 |
|---|---|---|---|---|---|---|
| a_post | 0.904 (1.13) | 0.866 (0.70) | 0.982 (1.23) | 1.25 | 0.81 | 1.25 |
| a_pre | -0.065 (-0.25) | 0.692 (1.13) | 0.985 (1.84) | 3.82 | 1.64 | 1.86 |
| a_res | 0.992 (0.98) | 0.999 (0.60) | 0.857 (0.59) | 0.99 | 0.60 | 0.69 |
| attn_gate | 0.526 (2.11) | 0.664 (1.07) | 0.958 (0.86) | 4.01 | 1.61 | 0.90 |
| b_post | 0.692 (1.09) | 0.713 (0.92) | 0.959 (1.11) | 1.58 | 1.29 | 1.15 |
| b_pre | 0.041 (0.30) | 0.352 (2.22) | 0.693 (1.70) | 7.32 | 6.31 | 2.45 |
| b_res | 0.121 (0.90) | 0.285 (1.11) | 0.479 (0.91) | 7.41 | 3.89 | 1.89 |
| embedding | 0.183 (0.93) | 0.376 (1.03) | 0.620 (0.92) | 5.08 | 2.75 | 1.48 |
| engram.key_proj | -0.065 (-1.64) | 0.147 (0.97) | 0.343 (0.75) | 25.39 | 6.59 | 2.20 |
| engram.tables | -0.025 (-0.28) | 0.242 (0.97) | 0.513 (0.91) | 11.10 | 4.01 | 1.77 |
| engram.taps | 0.117 (1.05) | 0.166 (0.57) | 0.580 (1.02) | 8.91 | 3.44 | 1.76 |
| engram.value_proj | 0.136 (1.09) | 0.216 (0.74) | 0.540 (0.96) | 8.00 | 3.41 | 1.78 |
| final_norm.scale | 0.094 (0.43) | 0.258 (0.58) | 0.621 (1.09) | 4.56 | 2.27 | 1.75 |
| gate_proj | 0.072 (0.65) | 0.212 (0.84) | 0.475 (0.92) | 9.06 | 3.96 | 1.93 |
| k_norm.scale | 0.057 (1.32) | 0.109 (0.58) | 0.638 (1.37) | 23.12 | 5.37 | 2.15 |
| k_proj | 0.053 (1.10) | 0.175 (0.95) | 0.509 (0.92) | 20.83 | 5.41 | 1.81 |
| k_taps | 0.079 (2.55) | 0.025 (0.15) | 0.488 (1.02) | 32.13 | 6.27 | 2.10 |
| mlp.b2 | 0.033 (0.68) | 0.215 (1.69) | 0.443 (1.44) | 20.48 | 7.89 | 3.24 |
| mlp.cond_u | 0.052 (1.00) | 0.354 (2.56) | 0.371 (1.43) | 19.17 | 7.24 | 3.85 |
| mlp.cond_v | 0.143 (1.86) | 0.176 (1.24) | 0.286 (0.80) | 12.95 | 7.01 | 2.78 |
| mlp.d1 | 0.080 (1.23) | 0.230 (1.60) | 0.492 (1.51) | 15.43 | 6.98 | 3.06 |
| mlp.d2 | 0.032 (0.54) | 0.367 (2.47) | 0.376 (1.30) | 16.85 | 6.72 | 3.46 |
| mlp.d3 | 0.064 (0.72) | 0.177 (1.15) | 0.571 (1.52) | 11.31 | 6.52 | 2.67 |
| mlp.d4 | 0.152 (1.31) | 0.204 (1.03) | 0.374 (0.95) | 8.62 | 5.04 | 2.55 |
| mlp.w1a | 0.147 (2.85) | 0.251 (1.76) | 0.412 (1.23) | 19.37 | 7.03 | 2.98 |
| mlp.w1b | -0.014 (-0.24) | 0.182 (1.40) | 0.506 (1.58) | 17.50 | 7.68 | 3.11 |
| mlp.w2a | -0.003 (-0.03) | 0.225 (1.37) | 0.473 (1.18) | 9.38 | 6.09 | 2.49 |
| mlp.w2b | 0.133 (1.13) | 0.283 (1.54) | 0.447 (1.21) | 8.50 | 5.45 | 2.71 |
| mlp.w3a | 0.136 (1.20) | 0.274 (1.38) | 0.435 (1.16) | 8.76 | 5.05 | 2.67 |
| mlp.w3b | 0.087 (0.72) | 0.310 (1.66) | 0.490 (1.15) | 8.32 | 5.36 | 2.35 |
| norm0.scale | 0.215 (1.55) | 0.437 (1.03) | 0.803 (0.79) | 7.23 | 2.35 | 0.98 |
| out_proj | 0.046 (1.71) | 0.067 (0.88) | 0.324 (1.13) | 37.00 | 13.09 | 3.48 |
| phi_post | 0.744 (1.07) | 0.789 (0.87) | 0.970 (1.16) | 1.44 | 1.11 | 1.19 |
| phi_pre | 0.099 (0.53) | 0.434 (2.29) | 0.710 (1.60) | 5.38 | 5.29 | 2.25 |
| phi_res | 0.111 (0.76) | 0.217 (0.83) | 0.410 (0.86) | 6.87 | 3.83 | 2.10 |
| post_attn_norm.scale | 0.172 (1.45) | 0.228 (1.29) | 0.454 (1.04) | 8.44 | 5.68 | 2.30 |
| pre_hada_norm.scale | 0.080 (1.23) | 0.230 (1.60) | 0.492 (1.51) | 15.43 | 6.98 | 3.06 |
| q_norm.scale | -0.090 (-1.15) | 0.008 (0.03) | 0.589 (1.14) | 12.76 | 4.22 | 1.94 |
| q_proj | 0.045 (0.63) | 0.150 (0.98) | 0.474 (1.03) | 14.01 | 6.54 | 2.17 |
| q_taps | -0.033 (-0.46) | 0.116 (0.91) | 0.441 (1.04) | 14.18 | 7.86 | 2.36 |
| v_proj | 0.098 (1.61) | 0.238 (1.04) | 0.535 (0.90) | 16.45 | 4.39 | 1.69 |
| v_taps | -0.097 (-1.89) | 0.143 (0.73) | 0.530 (0.97) | 19.44 | 5.13 | 1.82 |

## 4. MPS smoke: SAN-dev, P=256, batch 8, seq 512, 20 steps, SGD lr=0.1 momentum=0.9, nrep=4
- recipe: writers=[80, 44, 16, 8] hubs=[16, 16, 8, 8] routers=[16, 12, 8, 8] emb=16 head=1024 local={'q': 4, 'k': 24, 'v': 40, 'gate': 32, 'op': 32, 'h': 64, 'lc': 16, 'ek': 32, 'qn': 8, 'kn': 24} gains frozen=True
- loss trajectory: 8.392, 8.356, 8.274, 8.197, 8.076, 7.925, 7.804, 7.705, 7.587, 7.663, 7.530, 7.445, 7.399, 7.411, 7.367, 7.448, 7.242, 7.232, 7.274, 7.316
- s/step: mean 9.9 (first 11.0, last 9.1); peak MPS driver memory 4.51 GB
- backprop SGD, same lr/data/frozen gains (context): 8.392, 8.322, 8.163, 7.985, 7.826, 7.668, 7.632, 7.581, 7.400, 7.527, 7.379, 7.252, 7.246, 7.298, 7.249, 7.382, 7.111, 7.090, 7.134, 7.234
- cost per step (mean over steps 2..20): Dust 9.8 s, backprop fwd+bwd+SGD 0.19 s, plain forward 0.11 s -> Dust / backprop = 53x, Dust / forward = 93x (64 draw forwards of batch 8x4 plus 1024 head slabs and the local kinds)

## 5. D-site oracle (float64, K=1024 draws per group, nrep=8, default σ): estimate vs autograd
| site | cos (same-token) | β (same-token) | cos (full) | β (full) | ‖same-token‖/‖full‖ |
|---|---|---|---|---|---|
| x0 | 0.959 | 0.95 | 0.913 | 0.94 | 1.04 |
| rattn@0 | 0.934 | 1.00 | 0.933 | 1.00 | 0.998 |
| rmlp@0 | 0.932 | 1.03 | 0.933 | 1.03 | 0.998 |
| hub@0 | 0.950 | 1.01 | 0.950 | 1.02 | 1.01 |
| rpre@0 | -0.178 | -3.41 | -0.178 | -3.37 | 0.989 |
| rpost@0 | 0.996 | 1.01 | 0.996 | 0.99 | 0.989 |
| rres@0 | 0.387 | 10.11 | 0.396 | 10.46 | 1.01 |
| rattn@1 | 0.865 | 1.00 | 0.866 | 1.00 | 1 |
| rmlp@1 | 0.852 | 0.97 | 0.851 | 0.97 | 1 |
| hub@1 | 0.953 | 1.03 | 0.953 | 1.03 | 0.995 |
| rpre@1 | 0.987 | 1.19 | 0.983 | 1.12 | 0.937 |
| rpost@1 | 0.997 | 1.04 | 0.996 | 1.05 | 1.01 |
| rres@1 | 0.975 | 1.12 | 0.974 | 1.10 | 0.987 |
| rattn@2 | 0.935 | 0.99 | 0.935 | 0.99 | 1 |
| rmlp@2 | 0.936 | 0.99 | 0.936 | 0.99 | 1 |
| hub@2 | 0.954 | 1.02 | 0.954 | 1.02 | 1 |
| rpre@2 | 0.992 | 1.03 | 0.991 | 1.03 | 1.01 |
| rpost@2 | 0.994 | 1.01 | 0.994 | 1.01 | 1 |
| inject@1 | 0.934 | 0.99 | 0.920 | 0.94 | 0.969 |
| logits | 0.926 | 1.00 | 0.926 | 1.00 | 1 |
- rres@2 (last layer): |autograd error| = 1.1e-18 (exactly 0 up to round-off: the final Sinkhorn step makes columns sum to 1 and the head reads the lane mean), so `estimate` no longer draws it.
- rpre@0 jittered alone (no co-jitter): cos 0.999, β 0.96; |∇ rpre@0| / |∇ rpost@0| = 2.4e-03.
- rres@0 jittered alone (no co-jitter): cos 0.992, β 0.90; |∇ rres@0| / |∇ rpost@0| = 6.2e-03.
  At layer 0 the lanes are identical copies of x0, so the pre/res logits barely matter; in the joint router group they are swamped by rpost interference (variance, not bias).

## Adversarial review of dust_san.py (what was checked, what changed)

**Autograd scope.** `dust_san.py` has no `torch.autograd.grad`, `.backward()` or `enable_grad`. `estimate`/`step` run under `@torch.no_grad()`; `site()` calls `retain_grad()` only when a test captures under autograd, and `step` only assigns finished estimates to `.grad`. Every `autograd.grad`/`.backward` is in `test_dust_san.py` and only builds references: `autograd_reference` (tests 1-3, full loss -> every site and parameter), `warm_up` (Adam), test 4's backprop arm, and test 5 (full loss, plus one backward per position for the same-token target). In the estimator, credit crosses SiLU, sigmoid, softmax, RMS-norm, Sinkhorn, attention and every block/module boundary only through D or L draws. Exact algebra in `reassemble` is limited to (a) bilinear weight reassembly from a site error and its cached input, and (b) transposes through maps that are linear in the activation inside one sub-module: conv taps, Kronecker mixers, permutations, pad/crop, the bilinear swaps d2⊙cond⊙z1p and α⊙ev with the other factor cached, engram W_k/W_v, the four projections of xa (norm0 gain) and the tied head (final_norm gain). Test 1 checks every one of them against autograd (116 tensors, worst rel err 2.6e-15, no zero references).

**Conventions** (checked by hand, then by tests 1, 2 and 5):
- GQA: `view(KV, H//KV).sum` matches `repeat_interleave`.
- Conv taps: forward `x[t-j]`, R `Σ g[t] x[t-j]`, T `Σ τ_j g[t+j]`, with the per-layer `tap_ok`; engram dilation 3.
- Kronecker: `AᵀZB` row-major.
- `b_res` row-major; lane offsets read from the model buffers; per-table engram indices with `ngram_ok` on the scatter.
- Recomputes perturb the cached pre-nonlinearity tensor and reuse the cached post-nonlinearity ones (kr, vh, A, sg, u_unit, ev, z1p).

**What the earlier tests could not see, now covered:**
1. *Scale.* Cosine ignores scale, so a wrong σ divisor, a missing antithetic factor 2 or a wrong nrep/(nrep−1) would still give cos -> 1 in test 2. Tests 2, 3 and 5 now also report β = ⟨ĝ,g⟩/|g|², and E[β] = 1 iff the estimate is unbiased.
   - Every L kind: β = 0.98-1.02 at K=1024 (k at γ=0.98 gives 0.93, the expected γ shrink).
   - Every writer, hub, x0, inject and head site: β = 0.94-1.03 (test 5).
   - Mean β over 8 seeds at P=1024 per parameter group (scratch run): MLP 0.94-1.11, embedding 0.98 ± 0.01, phi/b_post 1.01; hub/inject-fed groups 0.83-0.93. The last is the documented bias of the γ=0 same-token target plus γ=0.98, not a code error.
2. *Resume applies the jitter.* The zero-jitter resume test would also pass if a resume dropped the jitter. Test 0 now applies the same random jitter to every D group in a full forward and in a resumed one: max |Δ| = 0.
3. *Each D site against its actual target* (test 5, new). The target is the same-token error, from one backward per position. This test found both estimator issues below.

**Changes to `dust_san.py`** (three):
1. **Router σ 0.5 -> 0.2** (calibration, within DESIGN §3.5's sweep set). At 0.5 the router estimates were biased upward by Sinkhorn/sigmoid curvature. β against autograd at K=2048, three σ values, same draws:

   | site | σ=0.5 | σ=0.25 | σ=0.125 |
   |---|---|---|---|
   | rres@1 | 1.48 | 1.16 | 1.03 |
   | rpost@0 | 1.10 | 1.07 | 1.06 |
   | rpre@2 | 1.24 | 0.98 | 0.93 |

   At σ=0.2 (test 5) every router site with a readable gradient is at β = 1.01-1.12.
2. **Last-layer res logits are no longer drawn.** The 20-sweep Sinkhorn ends on a column normalisation, so its columns sum to exactly 1, and `final_norm` reads the lane mean. The last layer's `rres` therefore has an exactly zero gradient (autograd |g| = 1.1e-18). Dust was writing pure noise into that layer's `phi_res`/`b_res`/`a_res` (D-site probe before the fix: cos 0.005). `estimate` now sets that error to 0.
3. **`step` raises on a trainable parameter with no estimate.** It used to set `grad=None` silently, which would freeze a parameter without warning if a site were ever missed.

**Changes to `test_dust_san.py`:**
- test 0: jittered-resume check.
- tests 2 and 3: β column.
- test 4: the backprop arm now freezes the same gain groups as the Dust arm, as DESIGN §3.3's freezing rule requires. Before, it trained them, an unfair comparison; the loss effect over 20 steps is ≤ 1e-3.
- test 5: new.

**Measured cost per step at SAN-dev** (MPS, fp32, batch 8 × 512, P=256, nrep=4, steps 2-20):

| | s/step | ratio |
|---|---|---|
| Dust | 9.8 | |
| backprop fwd+bwd+SGD | 0.19 | Dust = 53× |
| plain forward | 0.11 | Dust = 93× |

- Peak MPS driver memory: 4.51 GB.
- The work per step is 64 draw forwards of 32 rows, 1024 head slabs and the local kinds.
- The GPU was shared, and an earlier run on a busier GPU measured 14.5 s vs 0.33 s (44×). Treat the ratio as about 45-55×.

**Remaining risks.**
1. *Layer-0 router interference.* At layer 0 the lanes are identical copies of x0, so |∇rpre@0| and |∇rres@0| are 2.4e-3 and 6.2e-3 of |∇rpost@0|. In the joint router group, rpost's reward swamps them: cos -0.18 and 0.39 at K=1024. Jittered alone, each is clean (cos 0.999 / 0.992, β 0.96 / 0.90). So phi_pre/b_pre/a_pre and the res parameters of layer 0 get mostly noise; their 8-seed group β is 0.47 ± 0.2 and cos 0.25. The fix is DESIGN's A-router-split: separate pre/res draws from post, where post can resume after the block. Not done here, because it changes the draw allocation.
2. *'double' Sinkhorn projection is biased.* The bias ceiling cos(P g, g) is 0.58 at layer 0 for d=96 (deviation 3). Switch to `res_projection='row'` once P is large enough that bias dominates.
3. *γ=0 same-token D targets and γ=0.98 k/v credit.* Hub- and inject-fed groups are shrunk by about 10% (β 0.83-0.93). This is Dust's design, not a code error; ablation A-γ is not implemented.
4. *Variance.* At P ≤ 1024 on a 128-token batch, most non-router groups have cos 0.3-0.6, and the second-stage L kinds (out_proj, MLP via h, QK-norm gains) are lowest. With the true target their oracle gives 0.97, so the limit is the D-target noise.
5. *Uncalibrated σ.* Writer, hub and local σ are uncalibrated (no §3.5 sweep), except router σ, which was set from test 5's bias measurement.
6. *Smoke settings.* The smoke lr 0.1 is untuned, the embedding is tied with one lr, and the gains are frozen. Dust trails backprop by 0.08 nats after 20 steps (7.316 vs 7.234).
7. *Layer-0 rres reference is truncation-only.* The true gradient there exists only through Sinkhorn truncation (row sums ≠ 1). Its estimate is noise-dominated: |∇rres@0| is 6.2e-3 of |∇rpost@0|.

## Deviations from DESIGN.md §3-4 (as implemented in dust_san.py)

1. **Local draw allocation raised (§4.5).** DESIGN: q2 k12 v20 gate32 op8 h16 lc4 ek8 per block at P=256 (qn/kn 2). Code `LOCAL_256`: q4 k24 v40 gate32 op32 h64 lc16 ek32 qn8 kn24. Reason: the test-3 cosine diagnostic showed the kinds reached through a second L stage (out_proj, the h-derived MLP groups, QK-norm gains) gain 0.1-0.3 in cosine from x2-x4 local draws at a few percent of the step cost (locals need no model forward). gate stays at 32.
2. **nrep rounding of the direct profiles.** DESIGN SAN-dev profile WRITER [80,44,16,10], HUB [16,14,10,10], ROUTER [14,12,8,6]. Every count is rounded to a multiple of nrep; at nrep=4 (MPS) this gives WRITER [80,44,16,8], HUB [16,16,8,8], ROUTER [16,12,8,8]. nrep=4 at P=256 (DESIGN's table assumes nrep=2) was chosen for MPS throughput; at P<=256 on CPU nrep=2 is used.
3. **Sinkhorn noise projection (§3.4.4).** DESIGN prescribes double centering (row and column offsets) and assumes the dropped column component is only truncation error. Measured on the exact res-logit error (test 1): the 20-sweep Sinkhorn is exactly row-invariant (|row sums|/|g| ~ 1e-16) but not column-invariant from b_res = 4I; the bias ceiling cosine(P_double g, g) is 0.83 / 1.00 / 0.97 per layer at d=64 and 0.58 / 1.00 / 0.97 at d=96 (layer 0, where the lanes are still identical copies, is the worst). `res_projection='double'` stays the default because at P <= 1024 its 7/16 variance reduction still wins over three seeds (P=1024, tiny config: b_res 0.65 vs 0.57, phi_res 0.61 vs 0.54, a_res 0.99 vs 0.96 for double vs row; at P=256 all three are noise, |cos| < 0.3, either way). `res_projection='row'` is the unbiased option and should take over once P is large enough for the bias to dominate (the ladder in §3 has not reached that point).
4. **Writer / embedding σ reference (§3.5).** DESIGN: σ = ρ × running RMS of the residual stream at that point. Code: σ(rattn, rmlp, inject) = 0.2 × RMS(u_ℓ) (the block input, per step, no running average); σ(hub) = 0.2/0.4 × RMS(O); σ(x0) = 0.2 × RMS(x0); router logits absolute 0.2 (DESIGN's {0.2, 0.5, 1.0} sweep set; chosen from the test-5 bias measurement, β 1.48 at 0.5 vs ≤ 1.12 at 0.2; not cosine-calibrated); L sites 0.05 × RMS(site); head absolute 0.05. No σ calibration sweep (§3.5) has been run yet.
5. **Tied embedding in the smoke run (§3.4.6).** DESIGN plans untied embeddings for M2-M3c and tying at M3d. Test 4 trains the tied model (as ported: `lm_head.weight is embedding.weight`) with the summed input+output credit, and a single SGD lr for all groups (no separate embedding lr sweep). Test 1 unties only to check both credit sources separately.
6. **Gains.** ZC-RMSNorm gains (norm0, post_attn_norm, pre_hada_norm, q_norm, k_norm, final_norm) are frozen in the smoke run (`train_gains=False`, DESIGN M3e), but trained/estimated in tests 1-3 (`train_gains=True`) so that their R/T formulas and cosines are checked now.
7. **Head.** Slab width is 128 in the CPU tests (vocab 512 -> 4 slabs) instead of 256; SAN-dev uses 256 (16 slabs). The head draw count is ceil(4P·V/4096) rounded up to a multiple of nrep·slabs (1024 at SAN-dev P=256 nrep=4, DESIGN: 4P = 1024).
8. **Unbias factors (§3.1)** are applied: nrep/(nrep-1) on D estimates and B/(B-1) on the head. Dust's lrs therefore do not transfer; the smoke uses lr 0.1 / momentum 0.9 for every parameter (not tuned).
9. **Depth interpolation.** For L not in {4, 8} the §4.5 profiles are interpolated from the L=8 profile (`_profile`); the tiny test config (L=3) uses this.
10. **No ES cross-check / A-strict / A-hidden / A-γ / A-router-split ablations** are implemented yet (DESIGN lists them as ablations, not as the base estimator).
11. **Last-layer res logits not drawn.** The router group of layer L-1 jitters only the 8 pre/post logits; its res-logit error is exactly zero (column-stochastic Sinkhorn read through the lane mean), so phi_res/b_res/a_res of the last layer receive a zero gradient, as in backprop (~1e-15).

### Reference: test 4 before the local-draw raise (deviation 1) and before the router-σ / last-layer-rres changes (router σ 0.5), same seed/data/lr
- recipe: writers=[80, 44, 16, 8] hubs=[16, 16, 8, 8] routers=[16, 12, 8, 8] emb=16 head=1024 local={'q': 4, 'k': 12, 'v': 20, 'gate': 32, 'op': 8, 'h': 16, 'lc': 4, 'ek': 8, 'qn': 4, 'kn': 4}
- loss trajectory: 8.392, 8.360, 8.302, 8.233, 8.124, 7.994, 7.881, 7.762, 7.607, 7.716, 7.576, 7.474, 7.413, 7.419, 7.384, 7.476, 7.266, 7.249, 7.316, 7.364
- s/step: mean 12.2 (first 23.0, last 9.4); peak MPS driver memory 4.51 GB
