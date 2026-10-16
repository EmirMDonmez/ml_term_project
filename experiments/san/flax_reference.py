"""JAX/Flax reference forward of Needle 3's SimpleAttentionNetwork at the SAN-dev config.

Run with the test-only venv (CPU):
    .venv-jax/bin/python experiments/san/flax_reference.py

Writes next to this file:
    reference.npz   tokens, logits, flattened params, intermediate activations, config JSON
    config.json     the TransformerConfig fields used
    PARAMS.md       table of every parameter path / shape / component / count

Nothing under needle/ is modified. The scanned stack (nn.scan over layers) does not
propagate the 'intermediates' collection, so per-layer activations are captured by
re-running the repo's own `_ScanBody` module one layer at a time on the sliced
layer-l parameters (exactly what nn.scan does internally) with
capture_intermediates=True, and the resulting logits are checked against the
whole-model `model.apply` logits. mHC read/write quantities that are not module
outputs (nx, hpre, u, hpost, hres, alpha) are recomputed with the repo's helper
functions and verified against the captured lane stream.
"""
import json
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn

from needle.model import architecture as A
from needle.model.architecture import (
    SimpleAttentionNetwork, TransformerConfig, ZCRMSNorm, _ScanBody,
    engram_geometry, engram_indices, head_dims, ladder_layer_ranks, make_causal_mask,
    precompute_rope_freqs, _mask_diag, _rms_unit, _sinkhorn, ENGRAM_CONV_TAPS,
)
from needle.model.checkpoints import flatten

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0          # PRNG seed for model.init
TOKEN_SEED = 0    # numpy RandomState seed for the token batch
B, T = 2, 128

# ---------------------------------------------------------------- config
# "SAN-dev" (DESIGN.md §6.1): L=4, d=256, H/KV=4/2, qk/v=48/64, one engram site
# (2 tables of 18432x128), sliding window 64 < T=128, global attention at layer 3,
# engram at layer 1, 4 mHC lanes, 3-tap qkv conv, Monarch n=256 -> (16,16) blocks.
CONFIG_FIELDS = dict(
    vocab_size=4096,
    d_model=256,
    num_heads=4,
    num_kv_heads=2,
    num_layers=4,
    qk_head_dim=48,
    v_head_dim=64,
    max_seq_len=1024,
    pad_token_id=0,
    rope_theta=100000.0,
    dtype="float32",
    flash=False,            # explicit softmax path (A:543-558); flash path checked below
    engram_orders=(2, 3),
    engram_heads=0,         # -> engram_geometry: heads=1, sub_dim=128, 2 tables
    engram_slots=18432,
    engram_seed_heads=0,
    engram_layers=(1,),
    global_layers=(3,),
    sliding_window=64,
    ladder_depths=(),
    ladder_sample=False,
    ladder_widths=(),       # empty -> hada_split=False (plain RandomState(11)/(13) perms)
    ladder_order=(),
    mhc_lanes=4,
    qkv_conv_taps=3,
    out_vocab=0,
    kv_window=0,
    kv_bits=8,
    act_bits=8,
    weight_bits="",
    remat=False,            # numerics-neutral; keeps the per-layer re-run simple
    scan_unroll=1,
)


def component_of(path):
    if path.startswith("embedding/"):
        return "token embedding (tied unembed)"
    if path.startswith("engrams_"):
        return "engram site"
    if path.startswith("stack/mhc_"):
        return "mHC lane router (per layer)"
    if path == "stack/final_norm/scale":
        return "final ZC-RMSNorm"
    if "/self_attn/" in path:
        return "attention (per layer)"
    if "/hadamard_mlp/" in path:
        return "Monarch/Hadamard FFN (per layer)"
    if path.startswith("stack/layers/block/"):
        return "block norms/gate (per layer)"
    return "?"


def main(perturb=False):
    """perturb=True adds 0.05*N(0,1) (numpy default_rng(1)) to every parameter after init,
    as needle/tests/conftest.py::_perturbed_model does, so identity/zero-initialised paths
    (conv taps, cond_u, b2, norm gains, attn_gate, Sinkhorn bias) are exercised. Output
    files then get the suffix `_perturbed`."""
    suffix = "_perturbed" if perturb else ""
    cfg = TransformerConfig(**CONFIG_FIELDS)
    cfg_dict = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()}
    print("CONFIG:", cfg)
    with open(os.path.join(HERE, f"config{suffix}.json"), "w") as f:
        json.dump(cfg_dict, f, indent=2)

    orders, eheads, sub_dim = engram_geometry(cfg)
    print(f"engram geometry: orders={orders} heads={eheads} sub_dim={sub_dim} "
          f"tables={len(orders) * eheads}")
    n_hada = 1 << (cfg.d_model - 1).bit_length()
    print(f"hadamard: n={n_hada} blocks={A._hada_blocks(n_hada)} pad={n_hada - cfg.d_model}")

    tokens_np = np.random.RandomState(TOKEN_SEED).randint(
        0, cfg.vocab_size, size=(B, T)).astype(np.int32)
    tokens = jnp.asarray(tokens_np)

    model = SimpleAttentionNetwork(cfg)
    variables = model.init(jax.random.PRNGKey(SEED), tokens)
    assert list(variables.keys()) == ["params"], variables.keys()
    params = variables["params"]
    if perturb:
        from needle.model.checkpoints import unflatten
        rng = np.random.default_rng(1)
        params = unflatten({k: jnp.asarray((np.asarray(v) + 0.05 * rng.standard_normal(v.shape)).astype(np.float32))
                            for k, v in flatten(jax.device_get(params)).items()})
    flat_params = {k: np.asarray(v, np.float32) for k, v in flatten(jax.device_get(params)).items()}
    n_params = sum(v.size for v in flat_params.values())
    print("param count:", n_params)

    # ---------------------------------------------------------- reference forward
    logits = model.apply({"params": params}, tokens)
    logits = np.asarray(logits, np.float32)
    print("logits", logits.shape, "mean|.|", float(np.abs(logits).mean()))

    # Whole-model intermediates (everything outside the scan).
    _, state = model.apply({"params": params}, tokens,
                           capture_intermediates=True, mutable=["intermediates"])
    top = state["intermediates"]
    acts = {}
    acts["embed_lookup"] = top["embedding"]["__call__"][0]            # E[tok]
    acts["engram_0/k"] = top["engrams_0"]["__call__"][0][0]            # ek  (B,T,d)
    acts["engram_0/v"] = top["engrams_0"]["__call__"][0][1]            # ev after dilated conv
    acts["engram_0/key_proj"] = top["engrams_0"]["key_proj"]["__call__"][0]
    acts["engram_0/value_proj_preconv"] = top["engrams_0"]["value_proj"]["__call__"][0]
    acts["final_norm"] = top["stack"]["final_norm"]["__call__"][0]    # h before unembed
    acts["stack_out"] = top["stack"]["__call__"][0][0]

    # Explicit inputs the stack sees.
    x0 = model.apply({"params": params}, tokens, method=model._input_embeddings)
    acts["x0"] = x0                                                     # E[tok]*sqrt(d)
    np.testing.assert_allclose(np.asarray(x0), np.asarray(acts["embed_lookup"]) * math.sqrt(cfg.d_model), rtol=1e-6)
    mask = make_causal_mask(T)
    rope = model.apply({"params": params}, T, method=model._rope)
    cos, sin = rope
    acts["rope_cos"], acts["rope_sin"] = cos, sin
    acts["mask_causal"] = mask
    engram_kv = model.apply({"params": params}, tokens, mask, False, method=model._engram_kv)
    np.testing.assert_allclose(np.asarray(engram_kv[0][0]), np.asarray(acts["engram_0/k"]), rtol=1e-6)
    idx = engram_indices(tokens, orders, eheads, cfg.engram_slots, cfg.engram_seed_heads)
    acts["engram_0/indices"] = idx                                      # (B,T,tables) int32
    acts["engram_0/ngram_ok"] = jnp.stack(
        [_mask_diag(mask, o - 1) for o in orders for _ in range(eheads)], axis=-1)
    acts["engram_0/tap_ok"] = jnp.stack(
        [_mask_diag(mask, j * max(orders)) for j in range(ENGRAM_CONV_TAPS)])

    # ---------------------------------------------------------- per-layer re-run of the scan body
    n, L, d = cfg.mhc_lanes, cfg.num_layers, cfg.d_model
    dt = cfg.jax_dtype
    pos = jnp.arange(T)
    band = ((pos[:, None] - pos[None, :]) < cfg.sliding_window)[None, None]
    local_mask = mask & band
    acts["mask_local"] = local_mask
    gflags = np.asarray([1.0 if i in cfg.global_layers else 0.0 for i in range(L)], np.float32)
    flags = np.zeros((L, len(cfg.engram_layers)), np.float32)
    for s, layer in enumerate(cfg.engram_layers):
        flags[layer, s] = 1.0
    lane = np.eye(n, dtype=np.float32)[np.arange(L) % n]
    pre_off_all = jnp.asarray(8 * lane - 4)
    post_off_all = jnp.asarray(-4 * (1 - lane))
    ranks = ladder_layer_ranks(cfg)
    sp = params["stack"]
    lp_all = params["stack"]["layers"]["block"]

    body = _ScanBody(cfg.num_heads, cfg.num_kv_heads, cfg.d_model, cfg.num_layers, dt,
                     cfg.flash, True, qk_head_dim=cfg.qk_head_dim, v_head_dim=cfg.v_head_dim,
                     qkv_conv_taps=cfg.qkv_conv_taps, hada_split=False,
                     capture_subnetwork=False, subnetwork_only=False)

    stream = jnp.broadcast_to(x0.astype(dt)[:, :, None, :], (B, T, n, d))
    hidden_means = []
    for l in range(L):
        hc = {k: sp[f"mhc_{k}"][l] for k in
              ("phi_pre", "phi_post", "phi_res", "b_pre", "b_post", "b_res", "a_pre", "a_post", "a_res")}
        hc["pre_off"] = pre_off_all[l]
        hc["post_off"] = post_off_all[l]
        hc["sub_pre_off"] = hc["pre_off"]
        hc["sub_post_off"] = hc["post_off"]
        xs = (jnp.asarray(flags[l]), jnp.asarray(gflags[l]), hc, jnp.int32(ranks[l]))
        layer_params = jax.tree.map(lambda a: a[l], lp_all)
        (new_stream, hmean), st = body.apply(
            {"params": {"block": layer_params}}, stream, xs, mask, local_mask, rope, False,
            engram_kv, jnp.int32(0), capture_intermediates=True, mutable=["intermediates"])
        it = st["intermediates"]["block"]
        p = f"layer{l}/"
        # --- mHC read (recomputed with repo helpers, verified below)
        xf = stream.astype(jnp.float32)
        nx = _rms_unit(stream.reshape(B, T, n * d))
        hpre = nn.sigmoid(hc["a_pre"] * (nx @ hc["phi_pre"]) + hc["b_pre"] + hc["pre_off"])
        u = jnp.einsum("btn,btnc->btc", hpre, xf).astype(dt)
        hpost = 2 * nn.sigmoid(hc["a_post"] * (nx @ hc["phi_post"]) + hc["b_post"] + hc["post_off"])
        res_logits = hc["a_res"] * (nx @ hc["phi_res"]).reshape(B, T, n, n) + hc["b_res"]
        hres = _sinkhorn(res_logits)
        acts[p + "lane_in"] = stream
        acts[p + "nx"] = nx
        acts[p + "hpre"] = hpre
        acts[p + "u"] = u
        acts[p + "hpost"] = hpost
        acts[p + "res_logits"] = res_logits
        acts[p + "hres"] = hres
        # --- engram injection
        block_in = u
        if flags[l].any():
            s = int(np.argmax(flags[l]))
            ek, ev = engram_kv[0][s], engram_kv[1][s]
            alpha = nn.sigmoid(jnp.einsum("btd,btd->bt", _rms_unit(u), _rms_unit(ek)) / math.sqrt(d))
            block_in = u + (alpha[..., None] * ev.astype(jnp.float32)).astype(dt)
            acts[p + "engram_alpha"] = alpha
            acts[p + "engram_inject"] = block_in - u
        acts[p + "block_in"] = block_in
        # --- captured module outputs inside Block
        sa = it["self_attn"]
        acts[p + "norm0"] = it["ZCRMSNorm_0"]["__call__"][0]
        acts[p + "attn/q_proj"] = sa["q_proj"]["__call__"][0]       # raw, pre-conv  (B,T,H*qk)
        acts[p + "attn/k_proj"] = sa["k_proj"]["__call__"][0]
        acts[p + "attn/v_proj"] = sa["v_proj"]["__call__"][0]
        acts[p + "attn/q_norm"] = sa["q_norm"]["__call__"][0]       # post-conv, post-norm, pre-RoPE (B,H,T,qk)
        acts[p + "attn/k_norm"] = sa["k_norm"]["__call__"][0]
        acts[p + "attn/gate_logits"] = sa["gate_proj"]["__call__"][0]
        acts[p + "attn/out"] = sa["__call__"][0]                    # == out_proj output
        acts[p + "post_attn_norm"] = it["post_attn_norm"]["__call__"][0]
        attn_gate = nn.sigmoid(layer_params["attn_gate"]).astype(dt)
        x_mid = block_in + attn_gate * acts[p + "post_attn_norm"]
        acts[p + "x_mid"] = x_mid
        acts[p + "pre_hada_norm"] = it["pre_hada_norm"]["__call__"][0]
        acts[p + "mlp_out"] = it["hadamard_mlp"]["__call__"][0]
        acts[p + "block_out"] = it["__call__"][0]
        np.testing.assert_allclose(np.asarray(acts[p + "block_out"]),
                                   np.asarray(x_mid + acts[p + "mlp_out"]), rtol=1e-5, atol=1e-5)
        # --- mHC write
        y = acts[p + "block_out"] - u
        acts[p + "y"] = y
        recon = (jnp.einsum("btij,btjc->btic", hres, xf)
                 + hpost[..., None] * y.astype(jnp.float32)[:, :, None, :]).astype(dt)
        np.testing.assert_allclose(np.asarray(recon), np.asarray(new_stream), rtol=1e-5, atol=1e-5)
        acts[p + "lane_out"] = new_stream
        acts[p + "hidden_mean"] = hmean
        stream = new_stream
        hidden_means.append(hmean)
        print(f"layer {l}: mask={'global' if gflags[l] else 'local'} engram={bool(flags[l].any())} "
              f"|lane_out|={float(jnp.abs(new_stream).mean()):.4f}")

    # Stack tail: mean over lanes, final norm, tied unembed.
    xm = jnp.mean(stream, axis=2)
    acts["final_mean"] = xm
    h = ZCRMSNorm(dtype=dt, name="final_norm").apply({"params": sp["final_norm"]}, xm)
    np.testing.assert_allclose(np.asarray(h), np.asarray(acts["final_norm"]), rtol=1e-5, atol=1e-5)
    logits2 = np.asarray(h.astype(jnp.float32) @ params["embedding"]["embedding"].T)
    err = np.abs(logits2 - logits).max()
    print(f"per-layer re-run vs model.apply logits: max abs diff {err:.3e}")
    assert err < 1e-4, err

    # hidden_states() cross-check (mean lane stream per layer, through the scan).
    hs = model.apply({"params": params}, tokens, method=model.hidden_states)
    err_h = np.abs(np.asarray(hs) - np.stack([np.asarray(m) for m in hidden_means])).max()
    print(f"hidden_states vs per-layer hidden_mean: max abs diff {err_h:.3e}")
    assert err_h < 1e-4, err_h

    # flash=True (jax.nn.dot_product_attention) path, informational.
    cfg_flash = TransformerConfig(**{**CONFIG_FIELDS, "flash": True})
    logits_flash = np.asarray(SimpleAttentionNetwork(cfg_flash).apply({"params": params}, tokens))
    print(f"flash=True vs flash=False logits: max abs diff {np.abs(logits_flash - logits).max():.3e}")

    # ---------------------------------------------------------- save
    out = {"tokens": tokens_np, "logits": logits,
           "config_json": np.array(json.dumps(cfg_dict))}
    for k, v in flat_params.items():
        out["param/" + k] = v
    for k, v in acts.items():
        v = np.asarray(v)
        if v.dtype == np.bool_:
            v = v.astype(np.uint8)
        elif v.dtype != np.int32:
            v = v.astype(np.float32)
        out["act/" + k] = v
    npz_path = os.path.join(HERE, f"reference{suffix}.npz")
    np.savez_compressed(npz_path, **out)
    print("wrote", npz_path, os.path.getsize(npz_path) // 1024, "KB")

    # ---------------------------------------------------------- PARAMS.md
    rows = []
    for k, v in flat_params.items():
        rows.append((k, v.shape, component_of(k), v.size))
    if perturb:
        print("perturbed run: PARAMS.md not rewritten")
        return 0
    with open(os.path.join(HERE, "PARAMS.md"), "w") as f:
        f.write("# SAN-dev parameters (Flax, `model.init(PRNGKey(0), tokens[2,128])`)\n\n")
        f.write(f"Config: `{json.dumps(cfg_dict)}`\n\n")
        f.write("Layout notes:\n"
                "- `nn.Dense` kernels are `(in, out)`: `y = x @ kernel`. Transpose for `torch.nn.Linear.weight`.\n"
                f"- Everything under `stack/layers/block/` is stacked by `nn.scan` on a leading layer axis of size {L}; "
                "`stack/mhc_*` are declared with an explicit leading layer axis (A:788-796). "
                "Layer `l` uses `[l]` of each.\n"
                "- `stack/mhc_phi_*` have input width `mhc_lanes*d_model` = 1024, indexed lane-major "
                "(`stream.reshape(B,T,n*C)`, A:715): row `lane*d + c`.\n"
                "- `stack/mhc_phi_res` maps to `n*n` logits reshaped row-major to `(n, n)` (A:727); `mhc_b_res` init is `4*I`.\n"
                "- `engrams_0/embedding` is `(tables, slots, sub_dim)` = (2, 18432, 128); table `i` is order "
                f"{orders} head 0; `taps` is the 4-tap dilated (dilation 3) causal conv on `value_proj` output (A:457-460).\n"
                "- `self_attn/{q,k,v}_taps` are `(3, width)` causal depthwise conv taps, identity init (`taps[0]=1`).\n"
                "- `hadamard_mlp/w{1,2,3}{a,b}` are the 16x16 Kronecker factors (normalized Walsh init); "
                "`_kron_apply(z,a,b)` computes `a.T @ Z @ b` on `Z = z.reshape(16,16)`.\n"
                "- All ZC-RMSNorm `scale`s are zero-init gains used as `(1+scale)` (A:28-36).\n"
                "- No prediction heads are created (`setup` is lazy and `__call__` never uses them).\n\n")
        f.write("| Parameter path | Shape | Component | Count |\n|---|---|---|---|\n")
        for k, shape, comp, cnt in rows:
            f.write(f"| `{k}` | {tuple(shape)} | {comp} | {cnt:,} |\n")
        f.write(f"\n**Total: {n_params:,} parameters** ")
        tables = flat_params["engrams_0/embedding"].size
        f.write(f"({n_params - tables:,} excluding the engram tables, {tables:,} in the tables).\n\n")
        by_comp = {}
        for k, shape, comp, cnt in rows:
            by_comp[comp] = by_comp.get(comp, 0) + cnt
        f.write("| Component | Count |\n|---|---|\n")
        for comp, cnt in sorted(by_comp.items(), key=lambda kv: -kv[1]):
            f.write(f"| {comp} | {cnt:,} |\n")
    print("wrote PARAMS.md")

    print("\nSAVED KEYS:")
    for k, v in out.items():
        print(f"  {k}: {getattr(v, 'shape', ())} {getattr(v, 'dtype', '')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(perturb="--perturb" in sys.argv[1:]))
