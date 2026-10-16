# SAN-dev parameters (Flax, `model.init(PRNGKey(0), tokens[2,128])`)

Config: `{"vocab_size": 4096, "d_model": 256, "num_heads": 4, "num_kv_heads": 2, "num_layers": 4, "qk_head_dim": 48, "v_head_dim": 64, "max_seq_len": 1024, "pad_token_id": 0, "rope_theta": 100000.0, "dtype": "float32", "flash": false, "engram_orders": [2, 3], "engram_heads": 0, "engram_slots": 18432, "engram_seed_heads": 0, "engram_layers": [1], "global_layers": [3], "sliding_window": 64, "ladder_depths": [], "ladder_sample": false, "ladder_widths": [], "ladder_order": [], "mhc_lanes": 4, "qkv_conv_taps": 3, "out_vocab": 0, "kv_window": 0, "kv_bits": 8, "act_bits": 8, "weight_bits": "", "remat": false, "scan_unroll": 1}`

Layout notes:
- `nn.Dense` kernels are `(in, out)`: `y = x @ kernel`. Transpose for `torch.nn.Linear.weight`.
- Everything under `stack/layers/block/` is stacked by `nn.scan` on a leading layer axis of size 4; `stack/mhc_*` are declared with an explicit leading layer axis (A:788-796). Layer `l` uses `[l]` of each.
- `stack/mhc_phi_*` have input width `mhc_lanes*d_model` = 1024, indexed lane-major (`stream.reshape(B,T,n*C)`, A:715): row `lane*d + c`.
- `stack/mhc_phi_res` maps to `n*n` logits reshaped row-major to `(n, n)` (A:727); `mhc_b_res` init is `4*I`.
- `engrams_0/embedding` is `(tables, slots, sub_dim)` = (2, 18432, 128); table `i` is order (2, 3) head 0; `taps` is the 4-tap dilated (dilation 3) causal conv on `value_proj` output (A:457-460).
- `self_attn/{q,k,v}_taps` are `(3, width)` causal depthwise conv taps, identity init (`taps[0]=1`).
- `hadamard_mlp/w{1,2,3}{a,b}` are the 16x16 Kronecker factors (normalized Walsh init); `_kron_apply(z,a,b)` computes `a.T @ Z @ b` on `Z = z.reshape(16,16)`.
- All ZC-RMSNorm `scale`s are zero-init gains used as `(1+scale)` (A:28-36).
- No prediction heads are created (`setup` is lazy and `__call__` never uses them).

| Parameter path | Shape | Component | Count |
|---|---|---|---|
| `embedding/embedding` | (4096, 256) | token embedding (tied unembed) | 1,048,576 |
| `engrams_0/embedding` | (2, 18432, 128) | engram site | 4,718,592 |
| `engrams_0/key_proj/kernel` | (256, 256) | engram site | 65,536 |
| `engrams_0/taps` | (4, 256) | engram site | 1,024 |
| `engrams_0/value_proj/kernel` | (256, 256) | engram site | 65,536 |
| `stack/final_norm/scale` | (256,) | final ZC-RMSNorm | 256 |
| `stack/layers/block/ZCRMSNorm_0/scale` | (4, 256) | block norms/gate (per layer) | 1,024 |
| `stack/layers/block/attn_gate` | (4,) | block norms/gate (per layer) | 4 |
| `stack/layers/block/hadamard_mlp/b2` | (4, 256) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/cond_u` | (4, 8, 256) | Monarch/Hadamard FFN (per layer) | 8,192 |
| `stack/layers/block/hadamard_mlp/cond_v` | (4, 256, 8) | Monarch/Hadamard FFN (per layer) | 8,192 |
| `stack/layers/block/hadamard_mlp/d1` | (4, 256) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/d2` | (4, 256) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/d3` | (4, 256) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/d4` | (4, 256) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w1a` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w1b` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w2a` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w2b` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w3a` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/hadamard_mlp/w3b` | (4, 16, 16) | Monarch/Hadamard FFN (per layer) | 1,024 |
| `stack/layers/block/post_attn_norm/scale` | (4, 256) | block norms/gate (per layer) | 1,024 |
| `stack/layers/block/pre_hada_norm/scale` | (4, 256) | block norms/gate (per layer) | 1,024 |
| `stack/layers/block/self_attn/gate_proj/kernel` | (4, 256, 256) | attention (per layer) | 262,144 |
| `stack/layers/block/self_attn/k_norm/scale` | (4, 48) | attention (per layer) | 192 |
| `stack/layers/block/self_attn/k_proj/kernel` | (4, 256, 96) | attention (per layer) | 98,304 |
| `stack/layers/block/self_attn/k_taps` | (4, 3, 96) | attention (per layer) | 1,152 |
| `stack/layers/block/self_attn/out_proj/kernel` | (4, 256, 256) | attention (per layer) | 262,144 |
| `stack/layers/block/self_attn/q_norm/scale` | (4, 48) | attention (per layer) | 192 |
| `stack/layers/block/self_attn/q_proj/kernel` | (4, 256, 192) | attention (per layer) | 196,608 |
| `stack/layers/block/self_attn/q_taps` | (4, 3, 192) | attention (per layer) | 2,304 |
| `stack/layers/block/self_attn/v_proj/kernel` | (4, 256, 128) | attention (per layer) | 131,072 |
| `stack/layers/block/self_attn/v_taps` | (4, 3, 128) | attention (per layer) | 1,536 |
| `stack/mhc_a_post` | (4,) | mHC lane router (per layer) | 4 |
| `stack/mhc_a_pre` | (4,) | mHC lane router (per layer) | 4 |
| `stack/mhc_a_res` | (4,) | mHC lane router (per layer) | 4 |
| `stack/mhc_b_post` | (4, 4) | mHC lane router (per layer) | 16 |
| `stack/mhc_b_pre` | (4, 4) | mHC lane router (per layer) | 16 |
| `stack/mhc_b_res` | (4, 4, 4) | mHC lane router (per layer) | 64 |
| `stack/mhc_phi_post` | (4, 1024, 4) | mHC lane router (per layer) | 16,384 |
| `stack/mhc_phi_pre` | (4, 1024, 4) | mHC lane router (per layer) | 16,384 |
| `stack/mhc_phi_res` | (4, 1024, 16) | mHC lane router (per layer) | 65,536 |

**Total: 6,984,304 parameters** (2,265,712 excluding the engram tables, 4,718,592 in the tables).

| Component | Count |
|---|---|
| engram site | 4,850,688 |
| token embedding (tied unembed) | 1,048,576 |
| attention (per layer) | 955,648 |
| mHC lane router (per layer) | 98,412 |
| Monarch/Hadamard FFN (per layer) | 27,648 |
| block norms/gate (per layer) | 3,076 |
| final ZC-RMSNorm | 256 |
