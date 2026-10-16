# Dust × Needle 3 SAN: Design Document for Backprop-Free Pretraining of a Simple Attention Network

**Project:** ML term project. Pretrain a Needle 3 "Simple Attention Network" (SAN) with Dust and compare it with backprop on the same architecture.

**Repos:**
- `dust/` (Q Labs, PyTorch).
- `needle/` (Cactus Compute, JAX/Flax, plus an MLX port).

**Hardware:** Apple M3 Max with 48 GB unified memory (51,539,607,552 bytes), torch 2.12.1 with MPS available, no CUDA. MLX 0.32.0 is installed. JAX and Flax are not installed.

Measured during review, on Dust's GPT in fp32 on MPS with no-grad forwards at T=2048:

| Rows | Time per forward | MPS driver memory |
|---|---|---|
| 8 | 0.515 s | 6.6 GB |
| 16 | 1.03 s | 12.5 GB |
| 32 | 2.17 s | 26.2 GB |

Throughput is linear in the number of rows, so packing more draws into one forward gives no speedup.

**Citation conventions:**

| Prefix | File |
|---|---|
| `D:` | `dust/dust.py` |
| `DM:` | `dust/model.py` |
| `DB:` | `dust/baselines/backprop.py` |
| `DP:` | `dust/prepare_data.py` |
| `A:` | `needle/needle/model/architecture.py` |
| `AM:` | `needle/needle/model/architecture_mlx.py` |
| `FT:` | `needle/needle/model/finetune.py` |

---

## 0. Summary of decisions

| Decision | Choice |
|---|---|
| Research question | Token efficiency of Dust vs backprop **on the SAN architecture**. Both arms use the same data, tokenizer, batch, optimizer family and token budget (100k–10M tokens). This is not a comparison against Cactus's own pretraining run. |
| Framework | **Port SAN to PyTorch next to the Dust code**, as a new package `sandust/`. Apply a small device patch to `dust/`. Port from the functional MLX forward (`AM:`). Check parity against Flax on CPU. |
| Credit-assignment scheme | Dust's three primitives: **D** (direct node perturbation), **L** (local reward against a D-estimated target) and **R** (exact reassembly of a weight gradient from an output error). Two restricted helpers: **T** (exact transpose through a *linear* map inside one sub-module) and **ES** (weight-space ES, used only to cross-check scalars). Credit across a nonlinearity, across tokens through attention, or across modules or blocks always comes from forward perturbation. |
| Tokenizer and data | Dust's BPE-4096 FineWeb pipeline (`DP:`) for every arm. Needle's SentencePiece-8192 is an optional secondary experiment. |
| Main model | **SAN-S8**: 8 layers, d=512, 8 q-heads / 2 kv-heads, qk 48 / v 64, 4 mHC lanes, sliding window 1024 with `global_layers=(3,7)` (this mirrors the full-attention layers of Dust's GPT, `DM:176-182`), `engram_layers=(3,7)`. About 29.25M parameters, of which about 10.37M are not engram tables. The optional compute-matched variant **SAN-M8** (d=768, about 84 MFLOP/token) is close to Dust's GPT (about 89). |
| Development model | **SAN-dev**: 4 layers, d=256, T=1024, sliding window 512, `global_layers=(3,)`, `engram_layers=(1,)`. The window must be below T, or every layer is effectively global. |
| Local budget (M3 Max) | Dust P≤256 at 10M tokens and P≤1024 at 1M tokens (SAN-S8). Larger populations run on one rented A100 or H100. |
| Unit test of correctness | (i) Exact-error reassembly tests against autograd. (ii) Oracle-target tests for local rewards. (iii) The per-layer-type cosine-to-backprop diagnostic, run at every rung of the ablation ladder. |

---

## 1. Framing the goal honestly

### 1.1 What the evidence does and does not allow

**Facts from the brief and the repos:**
- **Cactus's pretraining is not in the repo.** The repo has no pretraining code, data, recipe or curves. It contains only LoRA fine-tuning (`FT:387-509`). The pretraining token count (~360B) is not stated anywhere in the repo and is treated as **unverified**.
- **Cactus's objective probably differed.** Two things point to auxiliary objectives that are absent here:
  - `run.py:39` strips `mtp_*` parameters from checkpoints, which suggests an MTP head was used. That is an inference, not documentation.
  - The config fields `ladder_depths` and `ladder_sample` (`A:68-71`) are never sampled anywhere. The only other use is `FT:297`, which resets them.
- **Dust's evidence for beating backprop per token** is at **100k–1M tokens**: an 8L d512 GPT, BPE-4096 FineWeb, SGD+momentum, at **populations from a few hundred to about 1k or more**. At 10M–20M tokens the gap shrinks, depending on population. These numbers come from the brief; the repo contains no result values.
- **Cost per step of `dust.py`:**
  - 1 capture forward, plus P direct-draw full forwards, plus 16 ES forwards (8 two-sided draws, `D:386`). That is **P + 17** full forwards.
  - Local attention recomputes and head draws add about 0.07P forward-equivalents more on Dust's GPT.
  - A backprop step costs about **3**.
  - At P=256, Dust therefore uses about **90× more FLOPs per token** than backprop; at P=1024 about **350×**.
  - Any per-token advantage is a **sample-efficiency** result, not a compute-efficiency result.
- **Dust's GPT baseline is weak on update count.** `DB:` is plain SGD+momentum with a fixed 16,384-token batch: 61 steps for 1M tokens (999,424 tokens). Only the token embedding gets a special lr (1000, `DB:22-28`). In this regime backprop is limited by its **number of updates**. A stronger backprop setup (AdamW, smaller batches) may close part of the gap. That has to be tested, not assumed.

"Train SAN better than Cactus with fewer tokens" is therefore **not falsifiable with these resources**:
- the comparison would change data, tokenizer, objective (MTP, ladders), optimizer and scale (20 layers, very large token count) all at once;
- no Cactus loss curve exists to compare against.

### 1.2 Reformulated research questions

- **RQ1 (primary, falsifiable).**
  - *Setup:* SAN-S8 on Dust's BPE-4096 FineWeb splits. Identical init, data order and batch size (16,384 tokens per step, one epoch).
  - *Question:* does Dust at population P ∈ {256, 1024} reach a **lower test cross-entropy** (at the checkpoint selected by best validation loss) than **tuned SGD+momentum backprop**, at matched training-token budgets of 100k, 300k and 1M tokens?
    - Intermediate budgets use evaluations at steps ≤ N from the 1M runs (step 6 ≈ 98k tokens, step 18 ≈ 295k tokens). The lr is tuned at 1M.
  - *Protocol:*
    - Hyperparameters are tuned on seed 0 only.
    - The decision uses three fresh seeds {1, 2, 3}.
  - *Decision rule (pre-registered):* Dust "wins" at a budget if all three conditions hold:
    - the paired difference (backprop − Dust) is positive for all 3 evaluation seeds;
    - a one-sided paired t-test rejects at α = 0.05 (df = 2, t_crit = 2.92);
    - the mean difference is ≥ 0.02 nats/token.

    Otherwise the answer is "no" (if the mean difference is ≤ 0) or "inconclusive". With n = 3 the test has low power; the report must say so.
- **RQ2 (scaling).** How does the gap change from 1M to 10M tokens, and as a function of P? Does the curve have the same shape for SAN as for Dust's GPT on the same data?
  - **Confound:** SAN uses an adapted estimator (different sites and rules). To separate "architecture" from "estimator adaptation", Dust's GPT is run both through `dust.py` and through the `sandust` estimator (GPT adapter, §5.4).
- **RQ3 (mechanism).** Which SAN components are hardest to credit-assign without backprop?
  - *Measure:* the per-parameter-group cosine between the Dust estimate and the autograd gradient on the same batch, as a function of P.
  - *Components:* engram tables, mHC routers, the Monarch MLP, GQA attention, the tied embedding.
- **RQ4 (cost, reported but not "won").** Validation loss against FLOPs and against wall-clock time, for both methods. Backprop is expected to dominate.

### 1.3 Claims table

| Claim | Supported if the experiments succeed? |
|---|---|
| "On SAN-S8 at ≤1M tokens, Dust at P=X reaches lower test CE than SGD-momentum backprop at the same token count." | **Yes** (RQ1). |
| "…and lower than AdamW backprop / small-batch backprop at the same token count." | Only if baselines B2 and B3 (§7) are run and lose. |
| "Dust's per-token advantage is larger or smaller on SAN than on GPT." | Yes, as "SAN + our estimator adaptation vs GPT". It isolates the architecture effect only if GPT through `sandust` matches GPT through `dust.py` (RQ2). |
| "Component X of SAN is (in)compatible with Dust." | Yes, via the RQ3 cosine diagnostics plus the ablation ladder. |
| "Dust trains Needle better than Cactus did" / "with fewer tokens than Cactus." | **No.** Different data, tokenizer, objective and scale, and no Cactus curves. |
| "Dust is more efficient than backprop." | **No.** It uses about 90–350× more FLOPs per token. |
| Anything about 20L/127M scale, Cactus's token count, tool-calling accuracy, or 2-bit `.cact` deployment. | **No.** Not tested. |

---

## 2. The two codebases: what matters for the port

### 2.1 Structural differences that break `dust.py`'s assumptions

| Dust GPT (`DM:`) | SAN (`A:`) | Consequence for the estimator |
|---|---|---|
| MHA: n_kv_head = n_head = 8 (`DM:29-30`). `local_errors` assumes it (`D:254,274`). | GQA: 12 q / 2 kv heads by default (6 q per kv); SAN-S8 has 8/2 (4 q per kv). qk_hd 48 ≠ v_hd 64 (`A:44-48`, `A:483-485`). | k/v local scores must be **summed over the q-heads in each kv group**. Hub width is H·v_hd. |
| RoPE, then parameter-free RMS-norm (`DM:83-84`, `D:265-266`). | Causal 3-tap depthwise conv on q/k/v (`A:487-506`), then **learned** ZC-RMSNorm over head_dim, shared across heads (`A:512-513`), then half-split RoPE with θ=1e5 (`A:515-518`, `A:358-365`). | The local recompute must follow SAN's order. Conv taps break Dust's "q_t affects only o_t" unless the perturbation is placed *after* the conv. |
| No gating after attention. | Per-channel output gate `attn ⊙ σ(xa W_g)` with width H·v_hd (`A:560-562`), sandwich `post_attn_norm` (`A:671`), scalar `attn_gate` (`A:672`). | The writer site moves to after the sandwich norm (§3.4.8). The gate becomes a token-local L kind with no attention recompute. |
| relu² MLP 512→2048→512 (`DM:93-97`). | Monarch/Kronecker "Hadamard MLP" with no expansion: three Kron mixers, diagonals, rank-8 conditioner (`A:606-637`). | New R formulas (§3.4.1). The "hidden" site moves to the pre-SiLU activation. |
| Residual `x = λ_r x + λ_0 x0` with 2L scalars (`DM:190`). | 4-lane mHC stream with per-token sigmoid read/write gates and a 20-iteration log-domain Sinkhorn mixer (`A:712-730`, `A:424-429`). | A new "router" D group on 24 logits per layer (§3.4.4). The lane stream is 4× wider to cache. |
| Value embeddings on odd layers (`DM:40-42`). | Engram hashed n-gram tables at selected layers, with a sigmoid relevance gate (`A:436-461`, `A:657-662`). | Scatter-add R on hashed rows, plus a key-gate L kind. Engram K/V depend only on tokens, so they are cached once per step. |
| Untied `lm_head`, softcap 15·tanh (`DM:195`, repeated at `D:212,225`). | **Tied** head `x @ Eᵀ`, **no softcap** (`A:1030-1040`). | `head_error` must drop the softcap and use max-subtracted log-sum-exp. The embedding receives two credit sources (§3.4.6). |
| Parameter-free norms, no biases. | ZC-RMSNorm gains everywhere (`A:28-36`), bias `b2`, diagonals. | `D:392` would raise KeyError. Every group needs a rule (§3.3) or must be explicitly frozen in **both** arms. |
| Hardcoded 8-layer recipe lists and module names (`D:85-88`, `D:132`, `D:255-258`). | Parameters stacked on an L axis by `nn.scan` (`A:822-843`). | A new estimator with an explicit site API, not forward hooks on `nn.Linear`. |

### 2.2 What carries over unchanged
- The direct-draw machinery (`D:175-199`): chunked `nrep` tiling, per-token centered reward, `-(1/Kσ) Σ r a`.
- The head slab trick (`D:201-243`), modulo the softcap. Note that the head reward is centered over the **batch** dimension (`D:237-238`), not over draws.
- The local attention scoring pattern (`D:245-323`).
- `reassemble` (`D:325-331`).
- ES for scalars (`D:333-351`).
- The SGD step and normalization by valid tokens (`D:388-396`).
- The data pipeline and evaluation (`D:400-434`, `DP:`).

---

## 3. Credit-assignment design

### 3.1 Notation and the five operations

- **Shapes and sites.** All activations are per token, `[B, T, w]`. A *site* is an activation where noise can be injected.
- **Losses.** c_t^clean is the clean per-token loss; c_t^pert is the loss under jitter.

**D, direct node perturbation** (Dust's `direct_errors`, `D:175-199`):
- Inject `y_t ← y_t + σ a_t` independently at every token, with `a ~ N(0, I_w)`.
- Reward `r_t = c_t^clean − c_t^pert` at the **same token only**. This is γ=0: the repo never discounts future losses for direct sites, so the estimate targets the diagonal term ∂L_t/∂y_t.
- Center the reward over the `nrep` draws of each chunk.
- Estimate `ĝ_y = −(1/(Kσ)) Σ_i r^(i) a^(i)`.
- **Centering shrinks the estimate.** Dust does not rescale (`D:549` records this), so the estimate shrinks by (1−1/nrep). The head estimate shrinks by (1−1/B), because it is centered over the batch.
  - In `sandust` we multiply by `nrep/(nrep−1)` (flag `unbias=True`). MPS memory forces a different `nrep` from the paper's (§6.4), and without this correction a change of `nrep` silently changes the effective learning rate.
  - **Caveat:** Dust's tuned learning rates already absorb the shrink (0.5 at P=256 with nrep=2; 0.875 at P≥1024 with nrep=8). With `unbias=True`, starting lrs taken from Dust must be multiplied by that factor. The lr grid (§7.2) is tuned anyway.

**L, local reward** (Dust's `local_errors`, `D:245-323`):
- Jitter an interior site u by σa.
- Recompute **only** the sub-module from u to a downstream site y whose error ĝ_y was estimated by D.
- Score `s = ⟨ĝ_y, Δy⟩`. The score is per token, or credited back over later tokens with weight γ^lag when the sub-module mixes tokens.
- Estimate `ĝ_u = (1/(Kσ)) Σ_i s^(i) a^(i)`, or with divisor 2σ when antithetic. There is no centering (as in `D:317-321`).
- In expectation this equals J_{y←u}ᵀ ĝ_y to first order in σ. For a nonlinear sub-module the bias is O(σ²).

**R, reassembly:** the exact weight gradient of an op that is *bilinear in (parameter, input)*, given the op's output error and its cached input.
- Covers Linear `Σ_t x_t g_tᵀ` (Flax kernel layout (in,out)), Embedding scatter-add, diagonal scale, bias, depthwise conv taps, Kronecker factors and scalar multipliers.
- This is `D:325-331` generalized.
- The **bilinear swap** belongs here too: in `y = p ⊙ x`, the error at x is `p ⊙ g`. It is the same formula with the roles of parameter and input swapped.

**T, local linear transpose:** an exact transpose `Mᵀ g` through a map M that is **linear in the activation** and lies inside one sub-module.
- Examples: a depthwise conv with fixed shifts, a Kronecker mixer, a permutation, padding, the engram W_k and W_v.
- In expectation T equals what L would estimate through the same map, with no added variance.
- **Policy:** T is never applied across a nonlinearity (SiLU, softmax, sigmoid gates, RMS-norm, attention, Sinkhorn), across tokens through attention, or across a module or block boundary. Those always use D or L.
- **Ablation A-strict** replaces every T by an L draw, to measure what this choice costs (§7).

**ES, weight-space ES:** two-sided, as in `D:333-351`. Used only to cross-check the R formulas for per-layer scalars.

**Claim that survives this policy.** "No backward pass through the network. Every dependency through a nonlinearity, through attention, or between modules and blocks is credit-assigned by forward perturbation. Exact local algebra is used only for weight-gradient reassembly and for linear maps inside one sub-module."

### 3.2 Sites in one SAN block

Shapes are for SAN-S8 (d=512, H=8, KV=2, qk 48, v 64, n_lanes=4, MLP n=512). `*` marks a site credited by D.

```
X_ℓ  (B,T,4,d) lane stream ── cached at layer input (resume point R0)
 nx = rms_unit(flatten X_ℓ)                         (A:715)
 ℓ_pre*  = a_pre·(nx Φ_pre) + b_pre + off_pre  [4]   ─┐ router group (D)
 u = Σ_n σ(ℓ_pre)_n X_ℓ,n                            │
 ┌── Block(u) ───────────────────────────────────────┐│
 │ α = σ(⟨rms_unit(u), rms_unit(ek)⟩/√d)             ││
 │ ι* = α · ev        (engram layers only, A:657-662) ││ writer group (D)
 │ x = u + ι                                          ││
 │ xa = ZCRMSNorm_0(x)                                ││
 │ q_raw,k_raw,v_raw = xa W_{q,k,v};  z_g = xa W_g    ││
 │ q_c,k_c,v_c = conv3(·)        (L sites)            ││
 │ q_n,k_n = ZCRMS_head(·); q_r,k_r = RoPE(·)         ││
 │ A = SDPA_GQA(q_r,k_r,v_c)                          ││
 │ O* = A ⊙ σ(z_g)     hub (D) ── resume point R1     ││
 │ o_p = O W_out       (L site)                       ││
 │ r_attn* = σ(θ)·(1+s_pa)⊙rms_unit(o_p)  writer (D)  ││
 │ x_mid = x + r_attn                                 ││
 │ x_n = ZCRMSNorm_pre_hada(x_mid)                    ││
 │ ℓ_c = x_n cond_v (L site, 8); cond = 1+softmax(ℓ_c)cond_u
 │ s1=d1⊙pad(x_n); z1'=Kron1(s1); z1p=z1'[p1]         ││
 │ h = d2⊙cond⊙z1p + b2   (L site; "hidden")          ││
 │ z2'=Kron2(silu h); s3=d3⊙z2'[p2]; z3'=Kron3(s3)    ││
 │ r_mlp* = (d4⊙z3')[:d]  writer (D)                  ││
 └── y = ι + r_attn + r_mlp  (= Block(u) − u) ────────┘│
 ℓ_post*, ℓ_res* [4+16] ──────────────────────────────┘ router group (D)
 X_{ℓ+1} = Sinkhorn(ℓ_res) X_ℓ + 2σ(ℓ_post) ⊗ y        (A:722-730)
```

Global sites:
- x0* = E[tok]·√d, before the lane broadcast (`A:1009-1010`, `A:800`).
- The cached logits, for the head.

### 3.3 Parameter-by-parameter mapping

This covers **every** parameter group in the SAN inventory. "Phase" refers to the ablation ladder in §5.6.

| # | Parameter group (ref) | Credit rule | Noise site / what is cached | Gradient given the errors | Phase |
|---|---|---|---|---|---|
| 1 | `embedding/embedding`, **input** role (`A:978,1009-1010`) | **D** (group EMB) | x0 = E[tok]·√d, before lane broadcast; cache token ids | `√d · index_add(rows=tok, ĝ_x0)` | M2 |
| 2 | `embedding/embedding`, **output** role, tied (`A:1030-1040`) | **D on cached logits**: head slab jitter without softcap (§3.4.6) | cache logits, per-slab log-sum-exp, final hidden h | `Σ_t ĝ_logit,t h_tᵀ` (V×d), added to row 1 | M2 untied → M3d tied |
| 3 | `block/ZCRMSNorm_0/scale` (`A:665`) | Frozen at 0 until M3e, in both arms. Then **T+R** | cache rms_unit(x) | `g_xa = Σ_P g_P W_Pᵀ` over P ∈ {q_raw, k_raw, v_raw, z_g}; `∇s = Σ_t g_xa ⊙ rms_unit(x)` | M3e |
| 4 | `self_attn/q_proj/kernel` (`A:483`) | **L** (attention recompute) at **q_c** (post-conv, pre-norm), token-exact; then **T** through the conv and **R** | cache xa, q_raw, q_c, k_r, v_c, A, σ(z_g) | `ĝ_qraw[t] = Σ_j τ_j ⊙ ĝ_qc[t+j]·1[t+j<T]`; `∇W_q = Σ_t xa_t ĝ_qraw,tᵀ` | M2 |
| 5 | `self_attn/k_proj/kernel` (`A:484`) | **L** at k_c, GQA group-sum score, γ-credit over the attention window (§3.4.5); T+R | same as #4 | as #4 | M2 |
| 6 | `self_attn/v_proj/kernel` (`A:485`) | **L** at v_c using linearity in V (`ΔA = SDPA(q,k,σa)`, no baseline), GQA group-sum, γ-credit; T+R | same as #4 | as #4 | M2 |
| 7 | `self_attn/{q,k,v}_taps` (`A:487-506`) | **R** (depthwise shifted products) | cache raw projections | `∇τ[j,c] = Σ_{b,t} ĝ_c[t,c]·raw[t−j,c]·1[t≥j]` | M2 |
| 8 | `self_attn/{q,k}_norm/scale` (`A:512-513`) | Frozen at 0 until M3e. Then **L** at q_n/k_n (post-norm, pre-RoPE) with attention recompute, then **R** | cache rms_unit(q_c) per head | `∇s_q = Σ_{t,h} ĝ_qn ⊙ rms_unit(q_c)` (shape (qk_hd,), shared across heads) | M3e |
| 9 | `self_attn/gate_proj/kernel` (`A:560-562`) | **L**, antithetic, **token-local, no attention recompute**: `ΔO = A ⊙ (σ(z+σa) − σ(z−σa))`, divisor 2σ, scored against ĝ_O. Width is H·v_hd = 512 per token (Dust's gate is per head, width 8), so it needs many more draws. They are elementwise, so cheap. | cache A, z_g | `∇W_g = Σ_t xa_t ĝ_zg,tᵀ` | M2 |
| 10 | `self_attn/out_proj/kernel` (`A:564`) | **L**: jitter o_p (σ relative to RMS(o_p)), recompute sandwich norm and scalar gate, score against ĝ_rattn, token-local | cache O, o_p, rms(o_p) | `∇W_out = Σ_t O_t ĝ_op,tᵀ` | M2 |
| 11 | `post_attn_norm/scale` (`A:671`) | **R** against ĝ_rattn (frozen until M3e) | n = rms_unit(o_p) | `σ(θ) Σ_t ĝ_r ⊙ n` | M3e |
| 12 | `attn_gate` scalar (`A:652-653,672`) | **R** (bilinear swap); ES cross-check | as #11 | `σ′(θ) Σ_t ⟨ĝ_r, (1+s_pa)⊙n⟩` | M2 |
| 13 | `pre_hada_norm/scale` (`A:675`) | Frozen until M3e, then swap/**T**+**R** | rms_unit(x_mid) | `g_xn = crop(d1 ⊙ g_s1) + ĝ_ℓc cond_vᵀ`; `∇s = Σ_t g_xn ⊙ rms_unit(x_mid)` | M3e |
| 14 | `hadamard_mlp/w{1,2,3}{a,b}` (`A:616-620,594-598`) | **R** with the Kronecker formula (§3.4.1). Errors at the Kron outputs come from swap/T inside the MLP, starting from ĝ_rmlp (D) and ĝ_h (L) | cache s1, z1′, silu(h), z2′, s3, z3′ | `∇A = Σ_t Z_t B G_tᵀ`, `∇B = Σ_t Z_tᵀ A G_t` | M3a |
| 15 | `hadamard_mlp/d1..d4` (`A:621-625`) | **R** (elementwise) | as #14 | d4: `Σ ĝ_r ⊙ z3′[:d]`; d3: `Σ g_s3 ⊙ z2′[p2]`; d2: `Σ ĝ_h ⊙ cond ⊙ z1p`; d1: `Σ g_s1 ⊙ pad(x_n)` | M3a |
| 16 | `hadamard_mlp/b2` (`A:623`) | **R** | — | `Σ_t ĝ_h` | M3a |
| 17 | `hadamard_mlp/cond_u` (`A:628-631`) | **R** (linear in cond_u given p) | cache p = softmax(ℓ_c) | `Σ_t p_t (ĝ_h ⊙ d2 ⊙ z1p)_tᵀ` | M3a |
| 18 | `hadamard_mlp/cond_v` (`A:626-627`) | **L** on the 8 logits ℓ_c, recompute the MLP tail to r_mlp, token-local | cache ℓ_c | `Σ_t x_n,t ĝ_ℓc,tᵀ` | M3a |
| — | (site h, "hidden") | **L** at h, recompute silu→Kron2→…→r_mlp, token-local. Ablation A-hidden: a Dust-faithful D group | — | supplies ĝ_h | M3a |
| 19 | `stack/mhc_phi_{pre,post,res}` (`A:788-790`) | **D**, router group on the 24 logits per layer. Res noise is projected off the Sinkhorn null space (§3.4.4) | cache X_ℓ, nx, logits | `∇Φ = a · Σ_t nx_t ĝ_tᵀ` | M3b |
| 20 | `stack/mhc_b_{pre,post,res}` (`A:791-793`) | **R** | — | `Σ_t ĝ_t` (res reshaped 4×4 row-major, as in `A:725-727`) | M3b |
| 21 | `stack/mhc_a_{pre,post,res}` (`A:794-796`) | **R** (swap); ES cross-check | cache nx Φ | `Σ_t ⟨ĝ_t, nx_t Φ⟩` | M3b |
| 22 | `stack/final_norm/scale` (`A:849-857`) | Frozen until M3e, then **T+R** | rms_unit(mean_lanes X_L) | `g_h = ĝ_logits E` (or W_head when untied); `∇s = Σ_t g_h ⊙ rms_unit(·)` | M3e |
| 23 | `engrams_s/embedding` tables (`A:447-451`) | **R**: scatter-add per table. g_e = g_ek W_kᵀ + g_ve W_vᵀ (T) | cache indices, ngram_ok, e | table i: `index_add(rows=idx[...,i], g_e[..., i·sub:(i+1)·sub] ⊙ ok_i)` | M3c |
| 24 | `engrams_s/key_proj` (`A:453-454`) | **L** at ek: recompute α only (token-local), score `Δα·⟨ĝ_ι, ev⟩` | cache e, ek, rms_unit(u) | `Σ_t e_t ĝ_ek,tᵀ` | M3c |
| 25 | `engrams_s/value_proj` (`A:455-456`) | Swap (`g_ev = α ĝ_ι`), then **T** through the dilated conv, then **R** | cache v_e, ev, α | `g_ve[t] = Σ_j τ_j ⊙ g_ev[t+3j]·1[t+3j<T]`; `Σ_t e_t g_ve,tᵀ` | M3c |
| 26 | `engrams_s/taps` (`A:457-460`) | **R** (dilated shifted products, δ = max(orders) = 3, 4 taps) | cache v_e | `Σ_t g_ev[t,c]·v_e[t−3j,c]·1[t≥3j]` | M3c |
| 27 | `embedding_head`, `confidence_head`, `router_head` (`A:860-970`) | **Excluded** from both arms. Not used by `__call__`; their trunk input is stop-gradient (`A:1061`). With lazy `setup` they are not even created by `model.init(…, tokens)` | — | — | never |
| 28 | `mtp_*` | **Absent** from the repo (stripped at `run.py:39`). Excluded | — | — | never |
| 29 | `ab_scales/*` (`quantize.py:154-187`) | Not applicable: `quant=False` throughout | — | — | never |

**Freezing rule.** Every group marked "frozen" is frozen in the backprop arm as well, so the architectures stay identical. ZC-RMSNorm gains frozen at 0 equal the parameter-free `norm()` of Dust's GPT (`DM:36-37`), up to ε.

### 3.4 Derivations for the cases that are not a plain linear outer product

#### 3.4.1 Monarch/Kronecker mixers (`A:594-598`, `A:631-637`)

**The forward.**
- `_kron_apply` reshapes z ∈ ℝⁿ **row-major** into Z ∈ ℝ^{b_a×b_b}, so Z_ij = z_{i·b_b+j}. Here n = b_a·b_b, from `_hada_blocks`, `A:578-580`.
- It computes `einsum("...ij,ik,jl->...kl", Z, A, B)`, i.e. **Z′ = Aᵀ Z B**, and flattens row-major.
- With vec_r(MXN) = (M ⊗ Nᵀ) vec_r(X), this gives `z′ = (Aᵀ ⊗ Bᵀ) z`.
- In Flax's row-vector convention this is `z′ᵀ = zᵀ (A ⊗ B)`: a Dense layer with kernel W = A ⊗ B, where W[(i,j),(k,l)] = A_ik B_jl. (It is *not* "Y = A X Bᵀ".)

**The gradients.** Given the output error G = reshape(g_{z′}) and the cached input Z:
```
∂L/∂A_ik = Σ_{j,l} Z_ij B_jl G_kl      ⇒ ∇A = Σ_t Z_t B G_tᵀ      einsum('tij,jl,tkl->ik')
∂L/∂B_jl = Σ_{i,k} Z_ij A_ik G_kl      ⇒ ∇B = Σ_t Z_tᵀ A G_t      einsum('tij,ik,tkl->jl')
input error (T):  g_Z = A G Bᵀ                                      einsum('ik,tkl,jl->tij')
```

**Consistency check.** Contracting the dense outer product Σ_t z_t g_tᵀ (n×n) with the other factor gives the same formulas: ∇A_ik = Σ_jl (Σ_t z gᵀ)_{(ij),(kl)} B_jl. So this is Dust's reassembly projected onto the Kronecker manifold. It is linear in ĝ, so an unbiased ĝ gives an unbiased gradient.

**Permutations.** `y = z′[..., p]` (`A:634-635`) gives `g_{z′} = g_y[argsort(p)]`, i.e. a scatter. The permutations come from numpy `RandomState(11)` and `RandomState(13)`, with the `+977` second half when `split_perms` (`A:583-591`). Copy them bit-exactly.

**Padding and cropping.** n is the next power of two ≥ d (`A:613`):
- d=256 gives n=256 with blocks (16,16), and d=512 gives n=512 with blocks (16,32). There is no padding in either case.
- **SAN-M8 (d=768) pads to n=1024** with blocks (32,32) (`A:632-633,637`). Then `g_{z3′} = concat(d4[:d] ⊙ ĝ_r, 0)`. d4[d:] and d1[d:] get zero gradient in both arms, because pad(x)[d:] = 0. The other diagonals and the factors are trained over all n.

**Full error chain inside the MLP** (one D site, one L site; everything else is swap, T or R):
```
ĝ_r (D) → g_z3′ = pad(d4[:d]⊙ĝ_r) (swap) → g_s3 = Kron3ᵀ g_z3′ (T) → g_z2′ = unperm_p2(d3⊙g_s3) (swap+reindex)
ĝ_h (L vs ĝ_r through silu→Kron2→p2→d3→Kron3→d4) → g_z1p = ĝ_h⊙d2⊙cond (swap) → g_z1′ = unperm_p1(g_z1p)
→ g_s1 = Kron1ᵀ g_z1′ (T) → d1, pre_hada_norm (R/T)
```
Under A-strict, both Kronᵀ steps become L draws: jitter s3 or s1 and recompute the tail. Each draw costs only a few small matmuls per token.

#### 3.4.2 Diagonal scales, bias, scalars
- For `y = p ⊙ x`: `∇p = Σ_t g_y ⊙ x_t`.
- For `y = x + b`: `∇b = Σ_t g_y`.
- For `y = σ(θ)·v`: `∇θ = σ′(θ) Σ_t ⟨g_y, v_t⟩`.

These are all R. The output error must come from a site directly downstream (D) or via a swap.

#### 3.4.3 Causal depthwise conv taps (`A:487-506`, engram `A:457-460`)

For `y[t,c] = Σ_j τ[j,c]·x[t−jδ,c]·m_j[t]`, with δ=1 for q/k/v and δ=3 for engram:
- m_j[t] = 1[t ≥ jδ] under the causal mask (`_mask_diag`, `A:389-397`).
- **Taps (R):** `∇τ[j,c] = Σ_{b,t} g[t,c] x[t−jδ,c] m_j[t]`.
- **Input error (T):** `g_x[t,c] = Σ_j τ[j,c] g[t+jδ,c]·1[t+jδ<T]`. This crosses tokens, but only through a fixed linear shift, not through attention.

**Why the attention local site is post-conv.**
- q_raw,t feeds q_c at t, t+1 and t+2, and therefore o at three positions. Jittering q_raw would lose Dust's "q is token-exact" property and need a 3-lag credit window.
- Jittering q_c keeps q token-exact, and the conv is handled by R+T.
- Under A-strict, the jitter sits at the raw projections instead:
  - q_raw uses the exact credit window {0,1,2} at γ=1;
  - k_raw and v_raw use s−t ∈ {0,…,W_ℓ+1}, with γ beyond the conv lags.

#### 3.4.4 mHC lanes and Sinkhorn (`A:712-730`, `A:785-799`)

**Logits** per layer and token:
- ℓ_pre = a_pre·(nx Φ_pre) + b_pre + off_pre ∈ ℝ⁴
- ℓ_post = a_post·(nx Φ_post) + b_post + off_post ∈ ℝ⁴
- ℓ_res = a_res·reshape(nx Φ_res) + b_res ∈ ℝ^{4×4}

The offsets `off` are fixed arrays (`A:797-798`), not parameters. Layer ℓ owns lane ℓ mod 4.

**Rule:** a D router group that jitters all 24 logits, with independent noise and a same-token reward. The forward pass then applies σ, 2σ and Sinkhorn, so **no derivative of Sinkhorn is ever needed**. This is the main advantage of perturbation here.

**R formulas:**
- `∇Φ = a Σ_t nx_t ĝ_tᵀ`
- `∇b = Σ_t ĝ_t`
- `∇a = Σ_t ⟨ĝ_t, nx_t Φ⟩`

**Sinkhorn null space.**
- The Sinkhorn *limit* of exp(M) is invariant under M ← M + r1ᵀ + 1cᵀ, a 7-dimensional subspace of ℝ^{16}.
- The 20-iteration implementation starts with a row normalization. It is therefore *exactly* invariant to row offsets r1ᵀ, and invariant to column offsets only up to truncation. From b_res = 4I (`A:432-433`) it converges quickly.
- Jitter in those directions only adds variance. Project each token's 4×4 noise as `a ← a − rowmean − colmean + mean` (double centering).
- The estimator is then unbiased for the projection of the gradient onto the 9-dimensional complement. That projection is the true gradient up to truncation error. This removes 7/16 of the noise power.
- Unit test: compare against autograd through the unrolled Sinkhorn.

**Saturation.**
- At init, off_pre = ±4 gives hpre ≈ 0.982 / 0.018, with σ′(±4) ≈ 0.018.
- hpost is 1 on the own lane and 2σ(−4) ≈ 0.036 on the other lanes.
- A pre-logit jitter of σ=0.2 moves the read weights by about 0.0035, i.e. about 0.4% of a lane, so the reward is weak. Use a larger, calibrated σ for router logits (§3.5).
- At layer 0 all lanes are identical copies of x0, so pre-logit jitter has almost no effect there until the lanes diverge.

**Lanes and caching.**
- Writer sites are defined on y-level branch outputs, *before* the lane write. The 4d-wide stream is never jittered directly.
- The cached lane stream X_ℓ (B,T,4,d) is the resume point for every per-layer group.

#### 3.4.5 Attention local scoring with GQA, QK-norm and gating (`A:476-564`)

- **Hub.** O = A ⊙ σ(z_g), the input of `out_proj`. This is exactly like Dust's `o@ℓ` pre-hook (`D:131-133`). ĝ_O comes from D draws, with σ 0.2 in the shallow half and 0.4 in the deep half, as in `D:379`.
- **Effective target on the attention output.** `ĝ_A = ĝ_O ⊙ σ(z_g)` (swap). This folds the gate in, so q/k/v draws never recompute the gate.
- **Recompute ("processed").**
  - `q_n = rms_unit_head(q_c)·(1+s_q)` with ε=1e-6 inside the square root, then `q_r = RoPE_halfsplit(q_n, θ=1e5)` (`A:351-365`). The same applies to k.
  - Then SDPA with scale 1/√48. The flash path's pre-scale by √(64/48) under the default 1/√64 (`A:524-527`) is equivalent.
  - Masks: the sliding band `(pos_q − pos_k) < W` on local layers (`A:776-783`) and full causal on `global_layers`.
  - Dust's "rotary, then norm" order (`D:265-266`) must **not** be reused.
- **Score.**
  - q kind: `s[n,b,t,h] = ⟨ĝ_A[b,t,h,:], ΔA[n,b,t,h,:]⟩`.
  - k and v kinds use kv-head g(h) = h // (H/KV). This consecutive grouping matches `jnp.repeat` at `A:544-547` and `jax.nn.dot_product_attention`. The score is `s[n,b,s,g] = Σ_{h: g(h)=g} ⟨ĝ_A[b,s,h], ΔA[n,b,s,h]⟩`.
  - Credit back to the jitter position: `s_t = Σ_s credit[t,s] s_s`, with `credit[t,s] = 1[0 ≤ s−t < W_ℓ]·γ^{s−t}`. W_ℓ = 1024 on local layers and T on global ones. Note the strict `<`, versus `≤` in Dust's mask (`DM:17`, `D:284`).
- **Gate.** Antithetic and token-local, with no SDPA recompute. In Dust the gate sits before attention (`D:304-307`); in SAN it sits after, which makes it much cheaper.

#### 3.4.6 Tied embedding and a head without softcap

**Head without softcap.** Keep Dust's per-slab design (`D:201-243`), but make the log-sum-exp stable. Without the ±15 cap there is no bound on the logits.
- For each slab k, cache M_k = logsumexp(ℓ_slab_k). Also cache R_k = logsumexp_{j≠k} M_j, computed with prefix/suffix LSE over the 16 slabs (V=4096).
- For the jittered slab: `logZ′ = logaddexp(R_k, logsumexp(ℓ_slab + σa))`.
- The target logit comes from the jittered slab or from the cache.
- Keep head draws per slab at Dust's ratio: head = 4P·(V/4096).

**Two credit sources.** `∇E = √d · index_add(tok, ĝ_x0) + Σ_t ĝ_logit,t h_tᵀ`.
- Dust's GPT untied these and gave `wte` an SGD lr of 1000 (`D:457-458`, `DB:26`). There `wte` has init std 1 and is RMS-normalized before use (`DM:142,187`), and each row receives sparse gradient divided by 16,384 tokens.
- SAN's E has init std 0.02 and enters as E·√d **without** a norm. The relative update per unit lr is therefore roughly (√d/0.02) ≈ 1100× larger than in Dust. **Dust's lr 1000 does not transfer.** The input-role lr must be swept on a log grid from about the base lr upward (§7.2).
- A tied parameter cannot take two learning rates. **Plan:**
  - M2 to M3c run **untied** in both arms. The extra head matrix is initialized N(0, 0.02), the same distribution as E.
  - M3d ties them. The sum above is the true gradient.
  - Optional preconditioned variant: `g_out + λ·g_in`, with λ on a log grid selected as for the untied lr ratio. It is applied **identically in the backprop arm** through a gradient-scaling hook on the gather output, so fairness is preserved.

#### 3.4.7 Engram gate (`A:657-662`)
- α_t = σ(⟨rms_unit(u_t), rms_unit(ek_t)⟩/√d) and ι_t = α_t ev_t.
  - Every block computes α for every site; `site_flags` keeps only its own site.
- Swaps: g_ev = α ĝ_ι and g_α = ⟨ĝ_ι, ev⟩.
- key_proj uses L at ek. Each draw recomputes one dot product per token, giving `Δι = Δα·ev`, so `⟨ĝ_ι, Δι⟩ = Δα·g_α`.
- The tables use T through W_kᵀ and W_vᵀ to get g_e, then scatter-add masked by `ngram_ok`. Rows hashed from positions before the sequence start get no gradient.
- **Geometry** (`A:374-378`): for d=512 there are 2 heads × 2 orders = 4 tables of 18,432 × 128; for d=256, 2 tables; for d=768, 6 tables.
- **Caching:** e, ek, v_e and ev depend only on tokens and engram parameters (`A:997-1007`). They are computed **once per step** and are constant in every rerun; only α is recomputed.
- **Hashing:** compute the hash indices on CPU in int64 with `& 0xFFFFFFFF` after every multiply. Products stay below 2^57, and torch's uint32 support is limited.

#### 3.4.8 The sandwich norm moves the writer site
- `out_proj` is initialized N(0, 0.02/√(2L)) (`A:22-23`, `A:564`), so o_p is small (RMS of order 1e-2).
- `post_attn_norm` rescales o_p to unit RMS, and `attn_gate` = σ(0) = 0.5 then gives r_attn an RMS of about 0.5 at init.
- A fixed-σ jitter at o_p, like Dust's writer at `c_proj`, would be large relative to o_p, and the norm would make the response strongly nonlinear.
- The writer site is therefore **r_attn**, after the norm and the gate, in the units of the residual stream. o_p is reached by L through the norm, with σ relative to RMS(o_p).
- The MLP is similar: r_mlp = d4⊙…, with d4 = 0.02 at init, so the MLP branch is tiny at init.

### 3.5 Choosing σ
- Dust's absolute σ values were tuned for a stream with roughly unit RMS (Dust normalizes the embedding, `DM:187`):
  - 0.2 for writers, hidden and embedding (`D:366,370`);
  - 0.2/0.4 for hubs (`D:379`);
  - 0.05 for locals and head (`D:201,245`);
  - 0.03 for scalars (`D:333`).
- SAN streams are not unit RMS: x0 has RMS ≈ 0.02·√d ≈ 0.45 at d=512.
- **Convention:**
  - writer, embedding and hub sites: σ = ρ × (running RMS of the residual stream at that point), with ρ initialized to Dust's values;
  - interior L sites: σ = ρ × RMS(site);
  - router logits: an absolute σ, swept over {0.2, 0.5, 1.0}.
- **Calibration:**
  - one sweep per site type, maximizing cosine to backprop at P=256;
  - on 4 fixed batches, at init and at a backprop checkpoint after 300k tokens;
  - then freeze the values for all runs.

---

## 4. Pass schedule, interference and caching

### 4.1 Order of operations in one step
All estimates use the clean parameters, and nothing is applied until the end. The order is free apart from data dependencies: local kinds need their D targets.

1. **Clean capture forward.** Cache everything in §4.3, including the per-token clean loss c^clean.
2. **Head.** Slab jitter on the cached logits gives ĝ_logits. Then R for E (output role) and, from M3e, T+R for final_norm.
3. **Per layer ℓ:** three D groups, each resuming from a cached point instead of the embedding.
   - **WRITER(ℓ):** jitter {r_attn, r_mlp, ι (engram layers)} jointly, with independent noise. Resume at R0, because ι changes attention's input.
   - **HUB(ℓ):** jitter O. Resume at R1 (the input of `out_proj` in block ℓ). Block ℓ's attention is reused from the cache.
   - **ROUTER(ℓ):** jitter the 24 mHC logits. Resume at R0.
   - [Ablation A-hidden: HIDDEN(ℓ), jitter h, resume inside the MLP of block ℓ.]
4. **EMB:** jitter x0 and run a full forward.
5. **Local families** (no model forward):
   - attention q_c, k_c and v_c against ĝ_O (SDPA recompute);
   - gate against ĝ_O (token-local);
   - o_p against ĝ_rattn;
   - h and ℓ_c against ĝ_rmlp;
   - ek against ĝ_ι.
6. **R/T reassembly** for every parameter. Then divide by the number of valid tokens (`D:389`), apply the unbias factors, check finiteness and take an SGD step.

### 4.2 Why these groups (interference)
Inside a group, the estimate for site i picks up variance from every other site's jitter acting on the reward. The cross terms have mean zero, but they add variance. Dust co-jitters the two residual writers (`D:361-363`), which have similar width and effect size, and isolates `c_fc` (width 2048) and the hubs. SAN follows the same principle:
- **Writers together:** r_attn, r_mlp and ι are all width-d additions to the same stream.
- **Hub alone**, as in `D:376-380`. Its estimate is the target for 4 local kinds, so it must be clean.
- **Router alone:** low-dimensional (24 logits) but high-leverage, because ℓ_pre changes which lane the block reads. Mixed with the writers, it would dominate the reward.
  - Ablation A-router-split separates the pre logits from the post/res logits.
  - Post/res logits only affect the lane write, so they can resume *after* the block from the cached y_ℓ, which is cheaper.
- **Embedding alone:** it is the only site shared by all lanes.

### 4.3 What is cached

Estimates are for SAN-S8, B=8, T=2048, fp32. One (B,T,512) tensor is 33.5 MB.

| Item | Size per layer | Used by |
|---|---|---|
| Lane stream X_ℓ (B,T,4,d) | 134 MB | resume point R0 for WRITER/ROUTER |
| nx (B,T,4d), logits ℓ_pre/post/res, σ(ℓ_pre), Sinkhorn output, u, y | ~200 MB (nx can be recomputed from X_ℓ) | router R formulas, resume |
| xa, q_raw, q_c, k_raw, k_c, v_raw, v_c, q_r, k_r, z_g, A, O, o_p, rms(o_p), r_attn | ~310 MB | local attention, gate and o_p kinds; R |
| x_mid, x_n, ℓ_c, p, s1, z1′, z1p, cond, h, silu h, z2′, s3, z3′, r_mlp | ~400 MB | MLP chain |
| Engram e, ek, v_e, ev, α, ι, indices, ngram_ok (per site) | ~170 MB | engram kinds; constant across reruns |
| Logits (B,T,V) + slab LSEs | 270 MB | head |

Total: roughly **9 GB**. With the measured forward workspace (§6.4), nrep=4 needs about 26 GB for the draw forwards plus 9 GB of caches, which fits in 48 GB. Measure SAN's own peak before fixing `nrep`.

**Resume correctness test.** Resuming from R0 or R1 with zero jitter must reproduce c^clean to within 1e-6 in fp32.

Per-block resume is our own execution optimization. The Dust README says only that "execution optimizations used in the full experiments" were omitted, without listing them. `D:186` always runs a full forward.

### 4.4 γ choices per type

| Site type | Credit horizon | γ |
|---|---|---|
| D sites (writers, hub, router, embedding, hidden) | same token (repo behaviour) | 0. Ablation A-γ uses the paper's discounted r_t = Σ_{s≥t} γ^{s−t} c_s. |
| L: q_c, gate, o_p, h, ℓ_c, ek | token-local, exact | n/a |
| L: k_c, v_c | `0 ≤ s−t < W_ℓ` (1024 local, T global) | 0.98 (Dust default, `D:44`). Dust uses 0.99 only in its P=16384 / 10M override (`D:69-71`); treat 0.99 as a tuning option at large P. |
| A-strict: q_raw / k_raw / v_raw | {0,1,2} / {0,…,W_ℓ+1} | 1 for the conv lags, then γ |
| A-strict: engram v_e | {0,3,6,9} | 1 |
| Head | — | — |

### 4.5 Initial draw allocation (P counts direct draws, as in Dust)

Shown for SAN-S8 at P=256 (nrep=2, so every count is even). Multiply by P/256 for other populations.

- **Direct groups** (the four together sum to P = 256):

  | Group | Draws per layer, ℓ = 0..7 | Total | Basis |
  |---|---|---|---|
  | WRITER | `[52,44,22,14,8,6,2,2]` | 150 | Dust's front-loaded writer profile `[38,32,16,10,6,4,2,2]` (`D:85`) scaled ×1.36, using the budget freed because the MLP "hidden" site is now local |
  | HUB | `[12,10,8,4,4,4,4,4]` | 50 | Dust's default is `[6,6,4,2,2,2,2,2]` = 26 (`D:87`). The 50-draw profile is Dust's P=16384 / 10M override (`D:69-71`), adopted here as a starting point because the hub feeds more local kinds. |
  | ROUTER | `[10,8,6,4,4,4,2,2]` | 40 | — |
  | EMB | 16 | 16 | Dust uses 10 per 256 (`D:88`) |

- **Local draws per block** (× P/256):

  | Kind | Draws | Basis |
  |---|---|---|
  | q, k, v | 2, 12, 20 | Dust's values (`D:88`) |
  | gate | 32 | Dust uses 6 for a width-8 gate; SAN's gate is width 512 and its draws are elementwise |
  | o_p | 8 | — |
  | h | 16 | — |
  | ℓ_c | 4 | — |
  | ek | 8 | engram layers only |

- **Head:** 4P·V/4096.
- **ES:** 0 in training; 8 two-sided draws in diagnostic mode.
- **SAN-dev (L=4):** WRITER [80,44,16,10], HUB [16,14,10,10], ROUTER [14,12,8,6], EMB 16.

`recipe()` generalizes `D:79-94` to any L; the current code raises IndexError for L>8 at `D:362`. The allocations above are starting points, retuned with the cosine diagnostic at M3.

---

## 5. Implementation strategy

### 5.1 Options

| Criterion | (A) SAN → PyTorch, next to Dust | (B) Dust → JAX/Flax in needle | (C) Dust → MLX on `AM:` |
|---|---|---|---|
| Runs on the M3 Max today | **Yes.** torch 2.12.1 + MPS. `DUST.step` runs on MPS in fp32 (re-verified in review with a reduced recipe; step-1 loss 8.318) | JAX is not installed. jax-metal is experimental; the needed version is unverified. Needle sets `ENABLE_PJRT_COMPATIBILITY` for it (`FT:10-14`), and on Metal it disables flash and remat and fully unrolls the scan (`FT:410-413`) | Partly. MLX 0.32.0 is installed, but `AM:` imports helpers from `architecture.py` (`AM:7-10`), which imports jax and flax. `import needle.model.architecture_mlx` currently fails with ModuleNotFoundError: jax |
| Same code on cloud CUDA | **Yes** | Yes | No in practice (MLX is Apple-first) |
| Reuse of Dust's estimator | **High.** `direct_errors`, `head_error`, `local_errors`, `reassemble` and `scalar_gradients` adapt directly | Full rewrite. The hook model does not exist, and `nn.scan` stacks parameters (`A:822-843`), hiding per-layer sites unless unrolled | Full rewrite |
| Injecting perturbations | Explicit site API in a functional forward | Functional, but jitter must be threaded through the scan's `xs` | Easy: `AM:` is already functional (`_dense` `AM:65`, `_advance` `AM:212`) |
| Fidelity to Cactus's model | Needs a port plus a parity test | Exact | Parity-tested by needle (`tests/test_mlx.py`, atol 5e-5 for float paths) |
| Risk | Port bugs, caught by the parity test | Toolchain fragility on Metal | No path to scale up; still needs jax installed |

### 5.2 Decision: (A)
- Port SAN to PyTorch, using `AM:` as the structural template. It is a 308-line functional forward, closer to PyTorch than Flax `scan` is.
- Ground truth is the Flax model, run **on CPU** in a separate test-only virtualenv with `jax[cpu]`, `flax>=0.10.2` and `optax` (from needle's `requirements-train.txt`). The same environment makes `AM:` importable, for MLX parity.
- Training uses PyTorch only: MPS locally and CUDA in the cloud, with one codebase.
- **Porting notes:**
  - Flax `Dense` kernels are (in,out). Use `y = x @ W` with W stored as (in,out), or transpose when loading.
  - Copy exactly:
    - the numpy `RandomState(11)` and `RandomState(13)` permutations;
    - the normalized Walsh init;
    - the 20-iteration log-domain Sinkhorn (row normalization first, then column);
    - b_res = 4I;
    - the lane offsets (`A:786, 797-798`).
  - RoPE is half-split with θ=1e5 (`A:351-365`).
  - Do **not** add a padding mask on token 0. Dust's tokenizer uses id 0 as `<|endoftext|>`, and SAN's `__call__` uses only the causal mask (`A:1014-1015`).
  - GQA on MPS: use `repeat_interleave` (consecutive grouping) unless `enable_gqa=True` is verified there.
  - SDPA with qk_hd 48 ≠ v_hd 64 is supported by torch's SDPA (value dim E_v may differ). Verify on MPS, and fall back to explicit softmax as in `A:543-558`.

### 5.3 Making `dust/` run on MPS (for the GPT reproduction)
Only `main()` blocks MPS (`D:494-498`, and `DB:59-66` in the baseline).

```python
# dust.py:494-498 (same pattern at baselines/backprop.py:59-66)
if torch.cuda.is_available():
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0))); torch.cuda.set_device(device)
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    raise SystemExit('Training requires CUDA or MPS.')
```

Everything else is already guarded:
- NCCL and `all_reduce` only run when distributed is initialized (`D:97-101`, `D:500-501`).
- Autocast is CUDA-only (`D:135-136`, `D:427`), so MPS runs in fp32 (`D:116`). `DB:33` passes `enabled=x.is_cuda`.
- bf16 embedding storage is CUDA-only (`DM:163-166`).
- `torch.Generator('mps')` works.

Two further limits:
- **Populations.** The CLI accepts only P ∈ {256, 1024, 4096, 16384} (`D:76`, `D:481-483`). P=64 needs new `DEFAULT_CONFIGS` and `DRAW_CHUNK_SIZES` entries.
- **Memory.** Measured on MPS: 12.5 GB driver memory at 16 rows (nrep=2) and 26.2 GB at 32 rows (nrep=4). nrep=8 (64 rows, about 52 GB) does not fit. So P=1024 locally needs `DRAW_CHUNK_SIZES[1024]=4`, which changes the centering shrink from 0.875 to 0.75. Either scale the lr by 0.875/0.75 or use the unbias factor, and document which.

### 5.4 File layout
```
TermProject/
  dust/      upstream; only the device patch above (keep a .patch file)
  needle/    upstream, read-only reference
  sandust/
    requirements.txt            torch>=2.4, numpy, tokenizers   (+ tests: jax[cpu], flax, optax, mlx)
    sandust/
      config.py                 SANConfig mirroring A:40-121, plus feature flags:
                                residual={plain,mhc}, mlp={dense_relu2,hadamard}, engram_layers,
                                global_layers, sliding_window, tie_embeddings, freeze_gains, qkv_conv_taps
      layers/{attention,hadamard,mhc,engram,norms,rope}.py
      model.py                  functional forward: forward(params, tokens, ctx) and
                                resume(ctx, layer, point∈{R0,R1}, jitter)
      sites.py                  SiteContext: capture dict, jitter dict, resume points
      gpt_adapter.py            dust/model.py GPT behind the same Site API (M1/M2 cross-check, RQ2)
      estimator/
        direct.py               generalized D: groups, resume, centering, unbias
        local.py                L kinds: attn_q/k/v (GQA, conv, norm→rope), gate, o_p, mlp_h,
                                mlp_cond, engram_k; credit matrices
        head.py                 slab head without softcap, tied/untied
        reassemble.py           R and T: linear, embedding, diag, bias, scalar, kron, dwconv
        es.py                   ES cross-check (from D:333-351)
        recipe.py               allocation(L, P), sigmas, gammas, lrs
        step.py                 the schedule of §4.1
      train.py                  --method {dust,backprop} --optimizer {sgd,adamw} --budget {1M,10M}
      evaluate.py               val/test CE as in D:421-434 (+ fast val subset)
      data.py                   loads dust/data/*.pt; precomputes engram indices on CPU
      diagnostics/{cosine.py,bias_ceiling.py,snr.py}
    tests/                      see §5.5
    configs/{gpt_dust.yaml,san_dev.yaml,san_lite.yaml,san_s8.yaml,san_m8.yaml}
    scripts/{bench_mps.py,run_grid.sh,plot.py}
```

**Sketch of the site API:**
```python
def site(ctx, name, y):              # called inside forward at every site of §3.2
    if ctx.capturing: ctx.out[name] = y
    j = ctx.jitter.get(name)
    return y if j is None else y + j
```
The estimator computes D, L and R from `ctx.out`. `resume(ctx, ℓ, point, jitter)` restarts the forward from the cached X_ℓ (R0) or O_ℓ (R1, together with the cached x, X_ℓ and lane gates).

### 5.5 Test pyramid (each level must pass before the next)
1. **T1, parity.** Compare the torch SAN with Flax (CPU) and MLX logits. Use the `perturbed_model` fixture configs (`tests/conftest.py:155-181`: every parameter moved off its init, `out_vocab` < `vocab_size`, sliding and global layers) plus SAN-dev. Tolerance 1e-4 in fp32.
2. **T2, resume.** Resuming from R0 or R1 with zero jitter equals the clean loss.
3. **T3, exact-error reassembly.**
   - Feed autograd's exact site errors (`retain_grad`) into the R/T formulas.
   - Compare with autograd's parameter gradients in fp64 (≤1e-8 relative).
   - Covers Kron, convs, mHC, engram scatter, the tied embedding and the Sinkhorn projection.
   - This isolates the algebra from estimator noise.
4. **T4, local oracle.** Replace ĝ_O, ĝ_r and ĝ_ι by exact autograd errors and let K_local → large.
   - The token-local kinds (q_c, gate, o_p, h, ℓ_c, ek) must reach cosine → 1, up to O(σ²) bias.
   - k and v with γ=1 and the exact window must also reach cosine → 1.
   - Run per layer type and per mask type.
5. **T5, direct diagonal.**
   - On a tiny model with T=8, compute the exact diagonal target ∂L_t/∂y_t with one backward pass per t.
   - Check that D with many draws converges to it. This verifies that the same-token estimator is unbiased for *its* target.
6. **T6, ES against R** for attn_gate and mhc_a_*: agreement within ES noise.
7. **Integration: per-layer-type cosine diagnostic** (in the spirit of the paper's diagnostic; section numbers not verified). Measure cos(ĝ_param, ∇_param) per parameter group as a function of P, on 4 fixed batches, at init and at a checkpoint.

### 5.6 Milestones: the ablation ladder

| Milestone | Content | Acceptance criterion |
|---|---|---|
| **M0** Dust GPT on MPS | Apply the patch. Run `prepare_data.py`: it needs network and the `datasets` package, skips 200k documents, then tokenizes about 23M FineWeb tokens (20.5M training pool + 2×1.15M held out, `DP:61-77`). Benchmark. Run `DB` backprop at 1M (about 1.5 min of training + about 18 min of evaluation) and Dust P=256 at 1M (about 2.5–3 h). | Loss curves go in the direction the paper reports (the repo has no reference numbers). If Dust is far worse than expected, stop and investigate before touching SAN. |
| **M1** SAN port | `sandust` model with T1 and T2 passing. Backprop SAN-dev and SAN-S8 at 1M and 10M | T1 passes; backprop loss falls smoothly |
| **M2** SAN-lite Dust | Plain residual (no mHC, no lambdas). Dense relu² MLP, where Dust's `c_fc` "hidden" D rule applies unchanged. SAN attention: GQA, conv taps, QK-norm with frozen gains, output gate, sandwich norm, attn_gate. Untied head without softcap. No engram. The GPT adapter runs the same estimator as a cross-check against `dust.py` | T3–T6 pass. On the GPT adapter, per-type cosines match `dust.py`. SAN-lite cosines are within the range of the GPT's at the same P. 1M run at P=64/256 |
| **M3a** + Hadamard MLP | Replace the dense MLP | Cosines for the d*, Kron and cond groups. 1M run |
| **M3b** + mHC | 4 lanes, ROUTER group, Sinkhorn projection | Router cosines; T3 through Sinkhorn |
| **M3c** + engram | Engram sites at layers (3,7) for 8L | Table and gate cosines; engram usage statistics |
| **M3d** tie embeddings | Tied head | Compare tied vs untied in both arms |
| **M3e** unfreeze gains | All ZC-RMSNorm gains learnable (both arms) | Gain cosines. Keep gains learnable only if the cosine is acceptable and the loss does not regress |
| **M4** Main local runs | SAN-S8 at 1M, P=256: lr tuning on seed 0, then seeds 1–3, plus baselines B1–B3 | RQ1 at 1M (P=256) |
| **M5** Cloud | P ∈ {1024, 4096} at 1M; P ∈ {256, 1024, 4096} at 10M; Dust GPT at the same cells; optional SAN-M8 | RQ1 (P=1024), RQ2 |
| **M6** Optional | A-strict, A-γ, A-hidden, A-router-split, Needle SentencePiece-8192, ladder-rung objective | Ablation table |

**Go/no-go rule at each M3 rung.** If a new component's cosine at P=1024 is far below the GPT reference for comparable groups, and the 1M loss regresses, freeze or simplify that component **in both arms**, document it, and continue.

---

## 6. Compute budget

### 6.1 Model configurations

Counts were re-derived during review from the shapes in `A:`. Attention FLOPs are dense masked attention at the stated T. Engram K/V are excluded per draw, because they are cached once per step. Prediction heads are excluded.

| Config | L, d, H/KV, qk/v | V, T×B | Params (non-table) | MFLOP/token/forward | TFLOP per 16,384-token forward |
|---|---|---|---|---|---|
| SAN-dev | 4, 256, 4/2, 48/64, 1 engram site (2 tables) | 4096, 1024×16 | 6.98M (2.27M) | 8.1 | 0.13 |
| SAN-S4 | 4, 512, 8/2, 48/64, 1 site | 4096, 2048×8 | 15.67M (6.24M) | 26.7 | 0.44 |
| **SAN-S8** | 8, 512, 8/2, 48/64, 2 sites | 4096, 2048×8 | 29.25M (10.37M) | 49.2 | 0.81 |
| SAN-M8 | 8, 768, 12/2, 48/64, 2 sites (MLP padded to n=1024) | 4096, 2048×8 | 49.01M (20.70M) | 83.8 | 1.37 |
| Dust GPT | 8, 512, 8/8 | 4096, 2048×8 | 37.75M | ~88 | 1.45 |
| SAN default (reference) | 20, 768, 12/2, 5 sites | 16384, T=2048 | 127.24M (56.46M) | 218.9 | 3.59 |

**FLOPs per forward ≈ 2·N_active·tokens + attention.** For SAN-S8:
- per-layer matmul weights ≈ 0.836M (attention) plus about 0.13M MAC-equivalents for Kron, cond and mHC;
- dense masked attention ≈ 2·T·H·(qk+v) = 2·2048·8·112 ≈ 3.7 MFLOP per token per layer. The math SDPA path computes the full T×T matrix whatever the mask;
- head ≈ 2·512·4096 ≈ 4.2 MFLOP per token.

### 6.2 Throughput assumption
- **Measured (review rerun):** Dust GPT forward, B=8, T=2048, fp32 on MPS takes 0.515 s, so 1.45 TFLOP / 0.515 s ≈ **2.8 TFLOP/s effective**. An earlier measurement gave 0.49 s. bf16 autocast gave no speedup (earlier measurement, not re-checked).
- SAN has many small ops (40 log-sum-exps per layer for Sinkhorn, Kron einsums, convs), so add a ×1.3 overhead factor.
- Resulting t_fwd: SAN-dev ≈ 0.08 s (overhead-bound), SAN-S8 ≈ 0.38 s, SAN-M8 ≈ 0.64 s.
- **Day-1 task:** run `scripts/bench_mps.py` and replace these numbers with measurements.

### 6.3 Cost per step

**Forward-equivalents per Dust step:** F_eq ≈ 1 (capture) + ρ·P (direct draws) + λ·P (locals and head) + ES.
- **SAN with per-block resume:**
  - ρ ≈ 0.77 for the §4.5 allocation:
    - writers resume at R0: 982/1200 ≈ 0.82;
    - hubs resume at R1: ≈ 0.62;
    - routers: ≈ 0.71;
    - EMB: 1.
  - λ ≈ 0.1, dominated by local SDPA recomputes: 34 q/k/v draws per layer at P=256, each costing one layer's attention.
  - ES is 0, so F_eq ≈ 1 + 0.87P.
  - Planning number: **F_eq ≈ P + 17**, which is conservative.
- **Dust GPT through `dust.py`** (no resume, ES on): F_eq ≈ 1 + P + 16 + about 0.07P ≈ **1.07P + 17**.
- **Backprop:** about 3 forward-equivalents per step.

**FLOPs per step, SAN-S8:**

| Method | Forward-equivalents | TFLOP per step | Ratio to backprop |
|---|---|---|---|
| Dust, P=256 | 273 | 273 × 0.81 ≈ **221** | about 91× |
| Dust, P=1024 | 1041 | ≈ **843** | about 350× |
| Backprop | 3 | ≈ **2.4** | 1× |

### 6.4 Wall-clock on the M3 Max
1M tokens = 61 steps; 10M tokens = 610 steps. Training time only.

| Model (t_fwd) | P=64: 1M / 10M | P=256: 1M / 10M | P=1024: 1M / 10M | Backprop: 1M / 10M |
|---|---|---|---|---|
| SAN-dev (0.08 s) | 7 min / 66 min | 22 min / 3.7 h | 85 min / 14 h | <1 min / ~2.5 min |
| **SAN-S8 (0.38 s)** | 31 min / 5.2 h | **1.8 h / 17.6 h** | **6.7 h** / 67 h | ~1.2 min / ~12 min |
| SAN-M8 (0.64 s) | 53 min / 8.8 h | 3.0 h / 30 h | 11.3 h / 113 h | ~2 min / ~20 min |
| Dust GPT (0.515 s, F_eq ≈ 1.07P+17) | 45 min / 7.5 h (needs a P=64 recipe) | 2.5 h / 25 h | 9.7 h / 97 h | ~1.6 min / ~16 min |

**Evaluation cost.**
- Full validation is 544×2048 tokens ≈ 68 forward-equivalents ≈ 26 s for SAN-S8 and about 35 s for GPT.
- Dust's eval schedule (`eval_interval` 2 at 1M, 10 at 10M; `D:50,60`) adds about 31 and 61 full evaluations. That is about 13–18 min at 1M and 25–36 min at 10M, which **dominates backprop wall-clock time**.
- Use a 136-sequence subset for intermediate evaluations, and the full set at budget checkpoints and for best-val selection, identically in both arms.

**Memory.** Measured for GPT on MPS in fp32: about 12.5 GB at 16 rows and 26.2 GB at 32 rows. Add about 9 GB of SAN caches, so **nrep ≤ 4 at T=2048**; confirm with SAN's own peak. Use T=1024 for development. P=4096 and above is infeasible locally in wall-clock time.

**Local verdict.** Feasible on the laptop:
- all of M0–M4;
- SAN-S8 at 1M with P ≤ 1024;
- 10M only at P ≤ 256, as overnight runs.

A 5-point lr grid at 10M (§7.2) is **not** feasible locally (5 × 17.6 h). At 10M, tune on cloud or with a 3-point grid.

### 6.5 Cloud
- Use one rented GPU with the same PyTorch code: bf16 autocast, flash SDPA, larger `nrep` (8–16, as in `D:76`) and optionally `torch.compile`.
- **Throughput assumption:** small models get low utilization, so assume about 100 TFLOP/s effective on an H100 (range 50–200) and about half that on an A100.
- **Examples (SAN-S8, at 100 TFLOP/s, range in brackets):**

  | Run | Total FLOPs | Time on an H100 |
  |---|---|---|
  | 10M at P=1024 | 610 × 843 TFLOP ≈ 514 PFLOP | ≈ 1.4 h (0.7–2.9 h) |
  | 10M at P=4096 | 610 × 3,332 TFLOP ≈ 2.0 EFLOP | ≈ 5.6 h (2.8–11 h) |
  | 1M at P=4096 | 203 PFLOP | ≈ 0.6 h (0.3–1.1 h) |

- **Whole M5 grid** (SAN-S8 plus Dust GPT; 3 seeds on the P ≤ 1024 cells, 1 seed at P=4096):
  - about 35 GPU-hours at the central assumption (17–70);
  - with a reduced lr sweep, plan **40–100 GPU-hours**.
- **Cost:** at typical on-demand prices (roughly $1–2/h for an A100, $2–4/h for an H100; check current rates on RunPod, Lambda, vast.ai or a university cluster), that is **about $100–400**. Benchmark one step before committing.
- **Fallback without cloud:** report P ≤ 1024 at 1M and P ≤ 256 at 10M, and state that the population-scaling claims are limited.

---

## 7. Experiment plan

### 7.1 Arms and baselines
Every arm uses the same:
- SAN config;
- Cactus init (`A:18-23`, Walsh/identity inits, b_res = 4I, gains 0);
- data files and order (training rows permuted with seed+1, `D:523-524`);
- batch of 16,384 tokens per step, single epoch;
- set of frozen and unfrozen parameters.

| ID | Arm | Purpose |
|---|---|---|
| **D-P** | Dust on SAN, P ∈ {64, 256, 1024, (4096)}, SGD+momentum | Treatment |
| **B1** | Backprop SGD+momentum with the **same parameter groups and per-group lr ratios as the Dust arm**, tuned base lr. Note: Dust's own baseline `DB:22-28` gives a special lr only to the token embedding, unlike `dust.py`, which also sets value_embeds 0.3 and lambdas 0.03 (`D:453-467`). Run the `DB`-style grouping as a sensitivity check. | **Primary matched-optimizer baseline** |
| B2 | Backprop AdamW, warmup-cosine, global-norm clip 1.0 (needle fine-tune style, `FT:446-450`), tuned lr | Strong baseline |
| B3 | Backprop SGD or AdamW with a batch of 2,048 tokens (8× more steps per token) | "Best backprop per token". Tests whether Dust's edge is only an update-count effect |
| G-D / G-B | Dust and backprop on Dust's GPT, through `dust/` as is and through the `sandust` GPT adapter | Replication and the architecture contrast for RQ2 |
| Ablations | A-strict, A-hidden, A-γ, A-router-split, tied vs untied, gains frozen vs learned | Mechanism (RQ3) |

### 7.2 Hyperparameter protocol (equal tuning budget)
- **Learning rate.** A grid of 5 base lrs per (method, budget) on seed 0 (3 points at 10M if it runs locally).
  - Dust and B1: centred on the repo's tuned values. `dust.py` uses 0.175–0.25 (`D:47-66`); `DB` uses 0.175 at 1M and 0.2 at 10M (`DB:16-19`). Rescale for `unbias` (§3.1).
  - B2: a log grid.
- **Momentum:** {0.95, 0.98}.
- **Group lrs** (inherited, then a 3–4-point sweep each on SAN-dev, identical sets in both arms):
  - engram tables {0.3, 3, 30}, starting from Dust's `value_embeds` lr of 0.3;
  - untied input embedding: log grid {base, 10·base, 100·base, 1000}. Dust's 1000 does not transfer (§3.4.6);
  - scalars {0.03};
  - router Φ/b {base, 10×base}, because a = 0.01 shrinks the Φ gradient.
- **Selection:** by validation loss at the budget on seed 0. Then run seeds 1–3 and report test loss at the best-val checkpoint (`D:596-601`).
- **Estimator constants** (σ, allocations, γ) are tuned **only** with the cosine diagnostic (§3.5), never against the validation loss of final runs.

### 7.3 Metrics
1. **Validation CE** (nats/token, plus bits/token) against training tokens. Evaluated at about 100k (step 6), 300k (step 18), 1M, 3M (step 183) and 10M, with dense evaluations early.
2. **Test CE** at the best-val checkpoint. This is the RQ1 decision metric.
3. **Final test CE against population P** (log-x), at 1M and 10M, for SAN and GPT.
4. **Validation CE against FLOPs and against wall-clock** time (honest cost view).
5. **Estimator quality per parameter group:**
   - cos(ĝ, ∇) and the norm ratio ‖ĝ‖/‖∇‖, as functions of P;
   - measured at init and at checkpoints along the Dust run itself;
   - plus site-error cosines (ĝ_site vs autograd ∂L/∂site).
6. **Bias ceiling.** On SAN-dev at small T with very large P (e.g. 16k draws on one batch), the asymptotic cosine shows how far the same-token (γ=0) target is from the full gradient. This separates bias from variance.
7. **Engram and mHC usage:** fraction of engram slots touched, α distribution, lane-gate statistics. These show whether those components learned anything at 1M tokens.

### 7.4 Seeds and statistics
- **Seeds:** seed 0 for tuning; seeds {1, 2, 3} for the reported comparison. A seed controls init, data permutation and Dust noise (`D:117`, `D:438`, `D:523`).
- **Pairing:** within a seed, Dust and the baseline share the same init and data order.
- **Reporting:**
  - mean ± sd;
  - the paired difference with a 95% t-interval (df=2, so wide; say so);
  - the one-sided paired test of §1.2;
  - sign consistency across seeds.
- Cells too expensive for 3 seeds (cloud P=4096) get 1 seed and are labelled exploratory.

### 7.5 Final report contents
1. Reformulated RQs and the claims table (§1).
2. The architecture deltas and the credit-assignment table (§3.3), with the Kron, Sinkhorn and engram derivations.
3. Verification evidence: T1–T6 results and the per-type cosine figures along the ablation ladder.
4. Main figure: validation CE against tokens for D-256, D-1024, B1, B2 and B3 on SAN-S8, with the GPT counterparts.
5. Population scaling, with SAN and GPT (both estimator implementations) on one plot.
6. Cost figure: CE against FLOPs and against wall-clock time.
7. Ablation table.
8. Limitations: the §8 items that bite, especially the γ=0 bias, the update-count confound, the confound between architecture and estimator adaptation, and the fact that a scale or Cactus comparison is out of reach.

### 7.6 Indicative schedule (about 8 weeks)

| Week | Work |
|---|---|
| W1 | M0 |
| W2 | M1 |
| W3 | M2 |
| W4–5 | M3a–e |
| W5 | M4 (overnight runs) |
| W6 | M5 on cloud |
| W7 | Ablations and analysis |
| W8 | Writing |

---

## 8. Risks and open questions

| # | Risk / question | Mitigation |
|---|---|---|
| 1 | **Same-token bias.** Direct sites in the repo ignore the effect of y_t on later losses (γ=0, `D:190-197`). Global-attention layers and the 4-lane stream may increase that missing share for SAN. | Measure the bias ceiling (§7.3 item 6). Ablation A-γ with discounted rewards. |
| 2 | **Variance grows with width.** The zeroth-order variance per site is ∝ width/K. Engram tables are the majority of parameters (18,432 slots × 4 tables × 2 sites ≈ 18.9M), but each slot sees about 0.9 tokens per step. At 1M tokens they may learn almost nothing under either method. | Report slot usage. Sweep the table lr. Consider fewer slots (e.g. 4096) in both arms as an ablation, never in one arm only. |
| 3 | **Tied embedding, two credit sources.** The input-side estimate is small and noisy. Dust's lr-1000 trick for `wte` (`D:457-458`) was calibrated for a std-1, RMS-normalized embedding. It does not transfer to SAN's std-0.02, √d-scaled E, and cannot apply to a tied matrix anyway. | Untied until M3d, with a log-grid input lr. Then tied with the true sum, plus an optional λ_in preconditioner applied symmetrically in both arms. |
| 4 | **Sandwich norm and ZC-RMSNorm gains.** Scale invariance makes pre-norm jitter ill-conditioned, and gains add groups that need T through norms. | Writer site after the norm (§3.4.8). Gains frozen in both arms until M3e. |
| 5 | **mHC.** Saturated gates (σ′(4) ≈ 0.018), fixed lane offsets, identical lanes at layer 0, the Sinkhorn null space, and Φ gradients scaled by a = 0.01. | Router σ calibration, null-space projection, separate router lr, A-router-split. |
| 6 | **Attention changes.** QK-norm before RoPE, learned QK gains, GQA (4 q-heads per kv-head in SAN-S8, 6 in the default and SAN-M8), qk 48 ≠ v 64, conv taps, per-channel gating, sliding/global masks. Any mismatch in the local recompute silently biases the q/k/v estimates. | T4 local-oracle test, run per layer type and per mask type. |
| 7 | **Hyperparameter transfer.** Dust's σ, lr and allocations were tuned for GPT with Dust's own c_proj re-init (`D:443-449`) and its centering shrink. SAN's init (residual 0.02/√(2L), d4 = 0.02) makes the MLP branch tiny at init, which weakens its rewards. | σ calibration by cosine. Equal lr-tuning budget for every method. Keep the Cactus init in both arms. |
| 8 | **Optimizer and update-count confound.** Dust's reported wins are against SGD with 61 updates per 1M tokens. | Baselines B2 (AdamW) and B3 (small batch). State which baseline each claim is against. |
| 9 | **MPS specifics.** fp32 only (no autocast speedup); the math SDPA materializes T×T, so nrep ≤ 4 at T=2048; uint32 hashing; immature `torch.compile`; possible nondeterminism. | `unbias=True`; hashing on CPU in int64; T=1024 for development; correctness checks on CPU in fp64. |
| 10 | **Compute.** P ≥ 1024 at 10M tokens is infeasible locally, and so is lr tuning at 10M. | Cloud budget (§6.5), or narrow RQ2 to P ≤ 256. |
| 11 | **Ladder / random-depth training.** The ladder forward exists (`exit_depth`, `A:801-820`), but no rung sampling or rung loss exists in the repo. Under Dust, a rung objective doubles the forward (`capture_subnetwork`, `A:803-806`) and needs rung-aware rewards (c_full + λ c_rung). | Out of scope; optional M6. |
| 12 | **MTP head.** Checkpoints apparently contained `mtp_*` parameters (`run.py:39`), so Cactus's objective probably differed from ours. | Excluded from both arms. Listed as one reason the Cactus comparison is invalid. |
| 13 | **Confidence/router/embedding heads.** Separate objectives on stop-gradient trunk cells (`A:1061`). | Excluded. |
| 14 | **Quantization** (CQ W4/A8 STE, `.cact` 2-bit). | Not relevant to pretraining: `quant=False`. |
| 15 | **Strictness of "backprop-free".** The T operations are exact local transposes. | A-strict ablation on SAN-dev. Precise wording of the claim (§3.1). |
| 16 | **Unverified inputs.** Cactus's pretraining token count (~360B; not in the repo); the published needle3 vocab of 8192 (inferred from parameter counts; tokenizer and checkpoint not downloaded); the paper's section numbers and exact result values (not in the repo); jax-metal version constraints. | Label them as unverified in the report. Download the HF tokenizer and checkpoint only for the optional SentencePiece experiment and for a reference config. |
| 17 | **Scope creep.** Five non-standard components times new estimator rules. | Follow the ablation ladder strictly. Any rung may be frozen in both arms (go/no-go rule, §5.6). |

**Open questions to settle early:**
1. Does SAN-lite at P=256 already match the per-type cosines of Dust's GPT? If not, is the cause GQA, QK-norm or the gate?
2. Is the hub still worth its draws in SAN? The alternative is to score q/k/v against ĝ_rattn through `out_proj` and the norm, which frees 50 draws.
3. Should the MLP "hidden" credit be local (the default here) or a Dust-faithful D group (A-hidden), given that the SAN MLP has only about 15K (d=512) to 26K (d=768) parameters per layer?
4. Does tying help or hurt Dust at ≤1M tokens?
5. Do the engram tables learn anything at 1M–10M tokens under either method? If not, the SAN-vs-GPT comparison is effectively an attention-and-mHC comparison.

---

## Review notes

**What was verified against source and found correct:**
- **Kronecker derivations.** The convention Z′ = AᵀZB, the identity z′ = (Aᵀ⊗Bᵀ)z, and the formulas ∇A = ΣZBGᵀ, ∇B = ΣZᵀAG and g_Z = AGBᵀ.
- **Other R formulas:** permutation transposes; diagonal, bias, scalar and conv-tap gradients; mHC R formulas; the Sinkhorn null-space dimension (7) and the projection; the engram gate swaps; table slicing; the dilation δ=3 with 4 taps.
- **Coverage.** All 29 parameter groups are covered.
- **Parameter counts.** All of them, recomputed from shapes: 6.98M, 15.67M, 29.25M, 49.01M, 37.75M and 127.24M.
- **FLOP and step arithmetic.** MFLOP/token, the 221/843 TFLOP per step, the 91×/350× ratios and the ρ = 716/880 computation.
- **Dust estimator facts:** same-token reward, the (1−1/nrep) shrink with no rescaling, σ values, γ=0.98 and the D:/DM:/DB: citations.
- **MPS.** `DUST.step` runs on MPS after patching only `main()`. I re-ran a reduced-recipe step on torch 2.12.1 MPS; step-1 loss was 8.318.

**What I changed:**
1. **Memory.** The memory claim was wrong: 16 rows measured 12.5 GB, not 19.5 GB, and 32 rows measured 26.2 GB. So nrep ≤ 4, not ≤ 2. P=1024 locally uses nrep=4, with shrink 0.75 instead of 0.5.
2. **Throughput.** Re-measured the forward at 0.515 s (2.8 TFLOP/s). SAN t_fwd and the wall-clock table were updated.
3. **GPT cost model.** Changed the GPT cost model to 1.07P+17 (`dust.py` has no resume; it has ES plus locals). Added that `dust.py` does not support P=64.
4. **Evaluation overhead.** Added evaluation overhead, which dominates backprop wall-clock time.
5. **Cloud numbers.** Corrected the P=4096 cloud estimates: 10M is about 5.6 h (2.8–11 h), not 4–12 h; 1M is about 0.6 h (0.3–1.1 h), not 0.6–2 h. Revised the grid hours and cost.
6. **Option (C) is not runnable today.** `architecture_mlx.py` imports `architecture.py`, which needs jax and flax. I verified the ModuleNotFoundError.
7. **FT citations.** Metal settings are at FT:410-413 (flash and remat off, scan fully unrolled; scan is not "disabled"). FT:10-14 is only the PJRT compatibility variable. The jax-metal version claim is marked unverified.
8. **Unbias interplay.** Dust's tuned lrs already absorb the centering shrink, so lrs must be rescaled when `unbias=True`. Noted that the head is centered over the batch (shrink 1−1/B).
9. **Embedding lr.** Dust's wte lr 1000 does not transfer to SAN (std-0.02, √d-scaled, no norm). The sweep was widened to a log grid starting near the base lr.
10. **B1 grouping.** `DB` does not use Dust's value_embeds and lambdas lr ratios. B1 was redefined, with a DB-style sensitivity check.
11. **γ=0.99 and the doubled hub allocation.** Both are only Dust's P=16384 / 10M override, not "large P" in general.
12. **A-strict window.** The k/v credit window is {0,…,W+1}, not {0,…,W+2}.
13. **SAN-M8 padding.** SAN-M8 (d=768) does have MLP padding (n=1024, blocks 32×32).
14. **Gate width.** The SAN gate has width 512 vs Dust's per-head 8, so draws were raised to 32 (cheap, elementwise).
15. **GQA ratio.** SAN-S8 has 4 q-heads per kv-head, not 6.
16. **Layer schedules.** `global_layers`, `sliding_window` and engram layers were left unspecified for 8L/4L. They are now set. SAN-dev uses a window of 512 so it is below T.
17. **Wording.** "Four D groups" is now three per layer plus EMB. Cache estimates updated (attention about 310 MB, total about 9 GB).
18. **Overclaims removed:**
    - the README does not say that per-block resume was omitted;
    - the "Dust report flags" claim had no source in the repo;
    - the paper section numbers and the 360B figure are marked unverified;
    - MTP is now "apparently used", inferred from `run.py:39`.
19. **RQ1 made more honest.**
    - Tuning seed 0 is separated from evaluation seeds 1–3.
    - The decision uses test CE at the best-val checkpoint.
    - The rule is a one-sided paired t-test (df=2) plus sign consistency plus a 0.02-nat minimum effect, and low power is stated.
    - Intermediate budgets are defined.
    - RQ2 now names the confound between architecture and estimator adaptation, with GPT run through both estimators.
20. **Local lr tuning at 10M** is infeasible and is now flagged as such.
21. **Small additions:** L is unbiased only to first order in σ; Sinkhorn is exactly invariant only to row offsets at finite iterations; lanes are identical at layer 0.

**Remaining uncertainties:**
- SAN's actual MPS peak memory and t_fwd (estimated with a ×1.3 overhead factor and not measured).
- Whether MPS SDPA supports E_v ≠ E and `enable_gqa`.
- The earlier bf16 "no speedup" measurement (not re-run).
- Cloud utilization (50–200 TFLOP/s).
- The paper's exact result values and section numbers, and Cactus's pretraining recipe and token count. None of these are in the repos.
- Whether the router and engram groups reach usable cosines at P ≤ 1024. This is an empirical question for M3.