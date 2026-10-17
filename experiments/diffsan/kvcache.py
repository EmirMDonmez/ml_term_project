"""KV-cache incremental decoding for the DiffSAN / san_torch port (round 2, task B).

Two cached paths over the SAME weights and the SAME forward math as DiffSAN.hidden:

  * AR:        prefill(prompt) once, then decode_step(token) runs ONE position per forward,
               attending to the cached K/V of every earlier position.
  * diffusion: prefill(prompt) once, then every denoising step runs ONLY the L response
               positions (prefix-cached block diffusion), attending to the cached prompt K/V
               plus bidirectionally among themselves; nothing of the block is committed.

What has to be cached (read from san_torch.py / diffusion.py, not assumed)
-------------------------------------------------------------------------
  per attention layer   K, V after k/v proj -> 3-tap causal conv -> k_norm -> RoPE (V: conv only),
                        stored per KV head (GQA 12q/2kv; no repeat_interleave copy at decode time)
                        + the last (qkv_conv_taps-1)=2 RAW q/k/v projections (pre-conv), because the
                        depthwise conv of position p reads raw q/k/v at p-1, p-2 (MultiHeadAttention._conv).
  engram (input-only)   last max(orders)-1 = 2 token ids (2/3-gram hash and the zero_masked "hole"
                        test read tokens p-1, p-2) + per engram SITE the last 3*dilation = 9 pre-conv
                        value_proj rows (Engram.forward: v[p] = sum_j taps[j] * v_pre[p-3j], j<4).
  cache-free            embedding, mHC lane mixing (phi_pre/post/res, Sinkhorn, hpre/hpost) and its
                        lane offsets, ZCRMSNorms, attention gate, engram relevance gate, HadamardMLP,
                        final_norm, tied unembed: all act on one position at a time.
  masks                 tap_ok / ngram_ok are diagonals of the visibility mask; for every mask this
                        code supports (causal, or diffusion's causal|resp x resp, batch rows without
                        a pad tail) mask[p, p-k] == (p >= k), so they reduce to absolute-position tests.
                        Sliding window: DiffSAN uses the symmetric band |i-j| < sliding_window on the
                        non-global layers (== the causal (i-j) < window for causal masks); reproduced.
  ladder                exit_depth=D runs blocks ladder_layer_indices(20, D) with mHC lane offsets of
                        their SUB-NETWORK position (diffusion.sub_lane_offsets), global/engram flags by
                        original layer id, exactly like DiffSAN.hidden.

Restrictions (asserted): prompt_sees_response=False (otherwise the prompt depends on the block and
cannot be cached); all rows of a batch share one prompt length (no pad tail).  The generators
below process one prompt at a time (batch 1), which is the on-device setting being timed.

API
---
  cache = KVCache(model, batch=1, capacity=T_max, exit_depth=None|D)
  logits = forward_chunk(model, cache, ids, intra="causal"|"full", commit=True, logits="all"|"last"|"none")
  cache, last_logits = prefill(model, ids, exit_depth, capacity, logits="last")
  logits = decode_step(model, cache, tok)                    # (B, V), commits the token
  generate_ar_cached(model, prompt_ids, max_new, exit_depth=..)        -> GenResult (same as generate_ar)
  generate_diffusion_cached(model, prompt_ids, L, steps, remask=.., exit_depth=..)
                                                              -> GenResult (same as generate_diffusion)

Self-test (CPU fp32, real needle3 weights + round-1 checkpoints):
  .venv-torch/bin/python experiments/diffsan/kvcache.py --threads 4 [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diffusion import (DiffSAN, GenResult, _cut, _unmask_schedule, sub_lane_offsets, layout,  # noqa: E402
                       build_attention_mask, shift_logits, EOS_ID, PAD_ID, BOS_ID, IM_END_ID,
                       PROGRESS_LOG)
from san_torch import (engram_geometry, engram_indices, precompute_rope_freqs, head_dims, rms_unit,  # noqa: E402
                       _shift_right, _sinkhorn, ENGRAM_CONV_TAPS)


def log_r2(tag, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [r2:{tag}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------- cache object
class KVCache:
    """Preallocated per-layer K/V buffers + the short conv/engram histories (module docstring)."""

    def __init__(self, model, batch=1, capacity=1024, exit_depth=None, device=None, dtype=None):
        cfg = model.config
        p0 = next(model.parameters())
        device = device or p0.device
        dtype = dtype or p0.dtype
        self.cfg, self.B, self.capacity, self.exit_depth = cfg, batch, capacity, exit_depth
        self.device, self.dtype = device, dtype
        self.active = model.active_layers(exit_depth) if hasattr(model, "active_layers") \
            else tuple(range(cfg.num_layers))
        if exit_depth is not None:
            self.offsets = [sub_lane_offsets(i, cfg.mhc_lanes, device) for i in range(len(self.active))]
        else:
            self.offsets = [(model.layers[l].pre_off, model.layers[l].post_off) for l in self.active]
        qk_hd, v_hd = head_dims(cfg)
        KV = cfg.num_kv_heads
        self.K = {l: torch.zeros(batch, KV, capacity, qk_hd, device=device, dtype=dtype) for l in self.active}
        self.V = {l: torch.zeros(batch, KV, capacity, v_hd, device=device, dtype=dtype) for l in self.active}
        self.ntail = max(cfg.qkv_conv_taps - 1, 0)
        e = lambda d: torch.zeros(batch, 0, d, device=device, dtype=dtype)  # noqa: E731
        self.raw_tail = {l: [e(cfg.num_heads * qk_hd), e(KV * qk_hd), e(KV * v_hd)] for l in self.active}
        orders, _, _ = engram_geometry(cfg)
        self.orders = orders
        self.tok_ctx = max(orders) - 1
        self.eng_dil = max(orders)
        self.eng_ctx = (ENGRAM_CONV_TAPS - 1) * self.eng_dil
        self.tok_tail = torch.zeros(batch, 0, dtype=torch.long, device=device)
        self.sites = [model.sites[l] for l in self.active if l in model.sites]
        self.eng_tail = {s: e(cfg.d_model) for s in self.sites}
        cos, sin = precompute_rope_freqs(qk_hd, capacity, cfg.rope_theta, device)
        self.cos, self.sin = cos.to(dtype), sin.to(dtype)
        self.length = 0
        self.last_logits = None            # (B, V) logits of the last committed position (if computed)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for d in (self.K, self.V) for t in d.values())


# ----------------------------------------------------------------------------- pieces
def _rope_at(x, cos, sin):
    """apply_rope with explicit per-position tables cos/sin (n, hd/2)."""
    half = x.shape[-1] // 2
    cos, sin = cos[None, None], sin[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _pos_ok(pos0, n, k, device, dtype):
    """mask-diagonal test mask[p, p-k] == (p >= k) for absolute positions pos0..pos0+n-1 -> (n,)"""
    return (torch.arange(pos0, pos0 + n, device=device) >= k).to(dtype)


def _conv_chunk(z, tail, taps, pos0):
    """MultiHeadAttention._conv over a chunk: z (B,n,D) new raw rows, tail (B,h,D) raw history."""
    h = tail.shape[1]
    zc = torch.cat([tail, z], dim=1) if h else z
    n = z.shape[1]
    out = 0
    for j in range(taps.shape[0]):
        if j == 0:
            out = out + taps[0] * z
        else:
            ok = _pos_ok(pos0, n, j, z.device, z.dtype)[None, :, None]
            out = out + taps[j] * (_shift_right(zc, j)[:, h:] * ok)
    return out


def _engram_chunk(model, cache, ids, pos0):
    """DiffSAN._engram_kv + Engram.forward for the chunk positions -> {site: (k, v_conv, v_pre)}."""
    cfg = model.config
    if not cache.sites:
        return {}
    orders, heads, _ = engram_geometry(cfg)
    n = ids.shape[1]
    ht = cache.tok_tail.shape[1]
    toks = torch.cat([cache.tok_tail, ids], dim=1) if ht else ids
    indices = engram_indices(toks, orders, heads, cfg.engram_slots, cfg.engram_seed_heads)[:, ht:]
    ok = [_pos_ok(pos0, n, o - 1, ids.device, torch.bool) for o in orders for _ in range(heads)]
    ngram_ok = torch.stack(ok, dim=-1)[None].expand(ids.shape[0], n, len(ok))
    if getattr(model, "engram_mode", "hash_mask") == "zero_masked":
        is_mask = toks == model.mask_id
        holes = []
        for o in orders:
            hole = is_mask.clone()
            for j in range(1, o):
                hole = hole | _shift_right(is_mask, j)
            holes += [hole[:, ht:]] * heads
        ngram_ok = ngram_ok & ~torch.stack(holes, dim=-1)
    ngram_ok = ngram_ok.float()
    tap_ok = [_pos_ok(pos0, n, j * cache.eng_dil, ids.device, torch.float32) for j in range(ENGRAM_CONV_TAPS)]
    out = {}
    for s in cache.sites:
        e = model.engrams[s]
        B = ids.shape[0]
        fetched = torch.stack([tab(indices[..., i]) for i, tab in enumerate(e.tables)], dim=2)
        fetched = fetched * ngram_ok[..., None]
        flat = fetched.reshape(B, n, e.num_tables * e.sub_dim)
        k = e.key_proj(flat)
        v_pre = e.value_proj(flat)
        tail = cache.eng_tail[s]
        h = tail.shape[1]
        vc = torch.cat([tail, v_pre], dim=1) if h else v_pre
        v = sum(e.taps[j] * _shift_right(vc, j * e.dilation)[:, h:] * tap_ok[j][None, :, None]
                for j in range(ENGRAM_CONV_TAPS))
        out[s] = (k, v, v_pre)
    return out


def _visibility(pos0, n, intra, window, local, device):
    """(n, pos0+n) bool mask or None when everything is visible."""
    T = pos0 + n
    need_causal = intra == "causal" and n > 1
    need_band = local and window and T > window
    if not (need_causal or need_band):
        return None
    qp = torch.arange(pos0, T, device=device)[:, None]
    kp = torch.arange(T, device=device)[None, :]
    vis = torch.ones(n, T, dtype=torch.bool, device=device)
    if intra == "causal":
        vis = kp <= qp
    if need_band:
        vis = vis & ((qp - kp).abs() < window)
    return vis


def _attn_chunk(at, x, cache, l, pos0, intra, local, commit):
    cfg = cache.cfg
    B, n, _ = x.shape
    H, KV, qk_hd, v_hd = at.H, at.KV, at.qk_hd, at.v_hd
    q, k, v = at.q_proj(x), at.k_proj(x), at.v_proj(x)
    if at.n_taps:
        qt, kt, vt = cache.raw_tail[l]
        if commit:
            keep = cache.ntail
            cache.raw_tail[l] = [torch.cat([t, z], 1)[:, -keep:] if keep else t[:, :0]
                                 for t, z in ((qt, q), (kt, k), (vt, v))]
        q = _conv_chunk(q, qt, at.q_taps, pos0)
        k = _conv_chunk(k, kt, at.k_taps, pos0)
        v = _conv_chunk(v, vt, at.v_taps, pos0)
    q = at.q_norm(q.reshape(B, n, H, qk_hd).transpose(1, 2))
    k = at.k_norm(k.reshape(B, n, KV, qk_hd).transpose(1, 2))
    v = v.reshape(B, n, KV, v_hd).transpose(1, 2)
    cos, sin = cache.cos[pos0:pos0 + n], cache.sin[pos0:pos0 + n]
    q, k = _rope_at(q, cos, sin), _rope_at(k, cos, sin)
    T = pos0 + n
    if T > cache.capacity:
        raise ValueError(f"KVCache capacity {cache.capacity} < {T}")
    # scratch-write the chunk K/V behind the committed length; 'commit' only advances cache.length
    cache.K[l][:, :, pos0:T] = k
    cache.V[l][:, :, pos0:T] = v
    Kall, Vall = cache.K[l][:, :, :T], cache.V[l][:, :, :T]
    rep = H // KV
    vis = _visibility(pos0, n, intra, cfg.sliding_window, local, x.device)
    if cfg.attn_impl == "sdpa":
        kk = Kall.repeat_interleave(rep, dim=1) if rep > 1 else Kall
        vv = Vall.repeat_interleave(rep, dim=1) if rep > 1 else Vall
        out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=None if vis is None else vis[None, None],
                                             scale=1.0 / math.sqrt(qk_hd))
    else:                               # explicit softmax path, query heads grouped per KV head
        qg = q.reshape(B, KV, rep, n, qk_hd)
        w = torch.matmul(qg, Kall[:, :, None].transpose(-1, -2)) / math.sqrt(qk_hd)
        if vis is not None:
            w = w.masked_fill(~vis, torch.finfo(w.dtype).min)
        w = torch.softmax(w, dim=-1)
        out = torch.matmul(w, Vall[:, :, None]).reshape(B, H, n, v_hd)
    out = out.transpose(1, 2).reshape(B, n, H * v_hd)
    out = out * torch.sigmoid(at.gate_proj(x))
    return at.out_proj(out)


def _block_chunk(blk, x, attn_fn, engram_kv):
    """Block.forward with the attention call swapped."""
    if engram_kv is not None:
        ek, ev = engram_kv
        alpha = torch.sigmoid((rms_unit(x) * rms_unit(ek)).sum(-1) / math.sqrt(blk.d_model))
        x = x + alpha[..., None] * ev
    skip = x
    x = blk.post_attn_norm(attn_fn(blk.norm0(x)))
    x = skip + torch.sigmoid(blk.attn_gate) * x
    skip = x
    return skip + blk.hadamard_mlp(blk.pre_hada_norm(x))


def _mhc_chunk(layer, stream, block_fn, pre_off, post_off):
    """MHCLayer.forward / diffusion.mhc_advance with the block call swapped."""
    B, T, n, C = stream.shape
    xf = stream
    nx = rms_unit(stream.reshape(B, T, n * C))
    hpre = torch.sigmoid(layer.a_pre * layer.phi_pre(nx) + layer.b_pre + pre_off)
    u = torch.einsum("btn,btnc->btc", hpre, xf)
    hpost = 2 * torch.sigmoid(layer.a_post * layer.phi_post(nx) + layer.b_post + post_off)
    hres = _sinkhorn(layer.a_res * layer.phi_res(nx).reshape(B, T, n, n) + layer.b_res)
    y = block_fn(u) - u
    return torch.einsum("btij,btjc->btic", hres, xf) + hpost[..., None] * y[:, :, None, :]


# ----------------------------------------------------------------------------- forward over a chunk
@torch.no_grad()
def forward_chunk(model, cache, ids, intra="causal", commit=True, logits="all"):
    """Run positions cache.length .. cache.length+n-1 (ids (B,n)) against the cache.

    intra='causal': chunk positions see earlier chunk positions (prefill / AR decode).
    intra='full':   chunk positions see each other bidirectionally (diffusion response block;
                    == build_attention_mask(resp, valid, prompt_sees_response=False)).
    commit=True appends the chunk to the cache; commit=False leaves the cache unchanged (diffusion).
    logits: 'all' -> (B,n,V), 'last' -> (B,V), 'none' -> None.
    """
    assert intra in ("causal", "full") and logits in ("all", "last", "none")
    cfg = cache.cfg
    B, n = ids.shape
    assert B == cache.B
    pos0 = cache.length
    x = model.embedding(ids) * model.embed_scale
    ekv = _engram_chunk(model, cache, ids, pos0)
    stream = x[:, :, None, :].expand(B, n, cfg.mhc_lanes, cfg.d_model)
    for sub_pos, l in enumerate(cache.active):
        layer = model.layers[l]
        local = bool(cfg.sliding_window) and l not in cfg.global_layers
        s = model.sites.get(l)
        site_kv = ekv[s][:2] if s is not None and s in ekv else None
        attn_fn = lambda z, layer=layer, l=l, local=local: _attn_chunk(  # noqa: E731
            layer.block.self_attn, z, cache, l, pos0, intra, local, commit)
        block_fn = lambda u, layer=layer, site_kv=site_kv, attn_fn=attn_fn: _block_chunk(  # noqa: E731
            layer.block, u, attn_fn, site_kv)
        pre_off, post_off = cache.offsets[sub_pos]
        stream = _mhc_chunk(layer, stream, block_fn, pre_off, post_off)
    if logits == "none":
        out = None
    else:
        hm = stream[:, -1:] if logits == "last" else stream
        out = model.unembed(model.final_norm(hm.mean(2)))
        if logits == "last":
            out = out[:, 0]
    if commit:
        if cache.tok_ctx:
            cache.tok_tail = torch.cat([cache.tok_tail, ids], 1)[:, -cache.tok_ctx:]
        for s in cache.sites:
            cache.eng_tail[s] = torch.cat([cache.eng_tail[s], ekv[s][2]], 1)[:, -cache.eng_ctx:]
        cache.length = pos0 + n
        if out is not None:
            cache.last_logits = out if logits == "last" else out[:, -1]
    return out


def prefill(model, ids, exit_depth=None, capacity=None, logits="last"):
    """New cache filled with ids (B,T) (causal). Returns (cache, logits)."""
    if not torch.is_tensor(ids):
        ids = torch.tensor(ids, dtype=torch.long, device=next(model.parameters()).device)
    if ids.ndim == 1:
        ids = ids[None]
    cache = KVCache(model, ids.shape[0], capacity or ids.shape[1] + 128, exit_depth, ids.device)
    out = forward_chunk(model, cache, ids, "causal", True, logits)
    return cache, out


def decode_step(model, cache, tok):
    """One AR step: tok (B,) or int -> logits (B,V) for the next position; commits tok."""
    if not torch.is_tensor(tok):
        tok = torch.tensor([[int(tok)]] * cache.B, device=cache.device)
    tok = tok.reshape(cache.B, 1)
    return forward_chunk(model, cache, tok, "causal", True, "last")


# ----------------------------------------------------------------------------- generators
@torch.no_grad()
def generate_ar_cached(model, prompt_ids, max_new, exit_depth=None, tokenizer=None, eos_id=EOS_ID,
                       pad_id=PAD_ID, bos_id=BOS_ID, add_bos=True, stop_ids=(IM_END_ID,), device=None,
                       return_logits=False):
    """Greedy AR with KV cache; same outputs as diffusion.generate_ar (forward_passes counts the
    prefill as 1 pass + 1 per decoded position)."""
    device = device or next(model.parameters()).device
    stops = set(stop_ids) | {eos_id, pad_id}
    out, passes, all_logits = [], 0, []
    for p in prompt_ids:
        seq = ([bos_id] if add_bos else []) + list(p)
        cache, lg = prefill(model, torch.tensor([seq], device=device), exit_depth, len(seq) + max_new + 1)
        passes += 1
        gen, step_logits = [], []
        for _ in range(max_new):
            step_logits.append(lg[0])
            tok = int(lg[0].argmax())
            if tok in stops:
                break
            gen.append(tok)
            lg = decode_step(model, cache, tok)
            passes += 1
        out.append(gen)
        all_logits.append(torch.stack(step_logits) if step_logits else None)
    text = [tokenizer.decode(r) for r in out] if tokenizer is not None else None
    res = GenResult(ids=None, response=out, text=text, forward_passes=passes, trace=[])
    return (res, all_logits) if return_logits else res


def _select(model, x, resp, conf, tok, cum, s, remask, trace):
    """The exact selection rule of diffusion.generate_diffusion on full-T tensors."""
    if remask is None:
        cand = resp & (x == model.mask_id)
        k = cum[s] - (cum[s - 1] if s else 0)
        score = torch.where(cand, conf, torch.full_like(conf, -1.0))
        top = score.topk(k, dim=1).indices
        pick = torch.zeros_like(cand).scatter_(1, top, True) & cand
        x = torch.where(pick, tok, x)
        trace.append({"step": s, "unmasked": int(pick[0].sum())})
    else:
        score = torch.where(resp, conf, torch.full_like(conf, -1.0))
        top = score.topk(cum[s], dim=1).indices
        keep = torch.zeros_like(resp).scatter_(1, top, True) & resp
        prev_vis = resp & (x != model.mask_id)
        x = torch.where(keep, tok, torch.where(resp, torch.full_like(x, model.mask_id), x))
        trace.append({"step": s, "visible": int(keep[0].sum()), "remasked": int((prev_vis & ~keep)[0].sum())})
    return x


@torch.no_grad()
def diffusion_step_cached(model, cache, block, shift=True, upcast=True):
    """One prefix-cached denoising forward: block (B,L) ids -> pred (B,L,V) float, where pred[:, r]
    predicts response token r (shift: from position r-1; r=0 uses the prefill's last logits).
    upcast=True casts to float32 like generate_diffusion (.float()); False keeps the model dtype."""
    cast = (lambda t: t.float()) if upcast else (lambda t: t)  # noqa: E731
    lg = cast(forward_chunk(model, cache, block, "full", commit=False, logits="all"))
    if shift:
        assert cache.last_logits is not None, "prefill with logits='last' for shift=True"
        lg = torch.cat([cast(cache.last_logits)[:, None], lg[:, :-1]], dim=1)
    return lg


@torch.no_grad()
def generate_diffusion_cached(model, prompt_ids, L, steps, shift=True, remask=None, exit_depth=None,
                              prompt_sees_response=False, tokenizer=None, eos_id=EOS_ID, pad_id=PAD_ID,
                              bos_id=BOS_ID, add_bos=True, stop_ids=(IM_END_ID,), device=None,
                              return_preds=False):
    """diffusion.generate_diffusion with the prompt encoded once (prefill) and S forwards over the
    L response positions only. forward_passes counts the S block forwards (the prefill is separate,
    reported in trace[0]['prefill_positions'])."""
    assert not prompt_sees_response, "prefix caching requires prompt_sees_response=False"
    assert remask in (None, "low_conf")
    device = device or next(model.parameters()).device
    steps = max(1, min(steps, L))
    cum = _unmask_schedule(L, steps)
    neg = torch.finfo(torch.float32).min
    rows, texts, ids_out, preds_out, traces = [], [], [], [], []
    for p in prompt_ids:
        ids, resp, valid, plen, _ = layout([p], None, L, pad_id, eos_id, model.mask_id, bos_id, add_bos, device)
        P = int(plen[0])
        cache, _ = prefill(model, ids[:, :P], exit_depth, P + L)
        x = ids.clone()
        trace = [{"prefill_positions": P}]
        step_preds = []
        for s in range(steps):
            pred = diffusion_step_cached(model, cache, x[:, P:P + L], shift)
            pred[..., model.mask_id] = neg
            if return_preds:
                step_preds.append(pred.clone())
            c, t = torch.softmax(pred, dim=-1).max(-1)                     # (1,L)
            conf = torch.zeros(x.shape, dtype=c.dtype, device=device)
            tok = torch.zeros_like(x)
            conf[:, P:P + L], tok[:, P:P + L] = c, t
            x = _select(model, x, resp, conf, tok, cum, s, remask, trace)
        ids_out.append(x)
        rows.append(_cut(x[0, P:P + L].tolist(), eos_id, pad_id, stop_ids))
        preds_out.append(step_preds)
        traces.append(trace)
    text = [tokenizer.decode(r) for r in rows] if tokenizer is not None else None
    res = GenResult(ids=ids_out[0] if len(ids_out) == 1 else ids_out, response=rows, text=text,
                    forward_passes=steps * len(prompt_ids), trace=traces[0] if len(traces) == 1 else traces)
    return (res, preds_out) if return_preds else res


# ----------------------------------------------------------------------------- self-test
def _pick_prompts(rows, k):
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))
    idx = [round(i * (len(rows) - 1) / (k - 1)) for i in range(k)] if k > 1 else [len(rows) // 2]
    return [rows[i] for i in idx]


@torch.no_grad()
def test_ar(model, prompts, depth, max_new, tag):
    """Cached greedy vs FULL RE-FORWARD greedy (model(x, exit_depth) on the growing sequence,
    exactly diffusion.generate_ar): per-step last-position logits and the emitted tokens."""
    worst, n_steps, tok_eq, stop_eq = 0.0, 0, 0, 0
    per = []
    for r in prompts:
        p = r["prompt_ids"]
        seq = [BOS_ID] + list(p)
        cache, lg = prefill(model, torch.tensor([seq]), depth, len(seq) + max_new + 1)
        gen_c, gen_f, w = [], [], 0.0
        for t in range(max_new):                 # no early stop: compare every position
            ref = model(torch.tensor([seq + gen_f]), exit_depth=depth)[0, -1]
            d = float((ref - lg[0]).abs().max())
            w = max(w, d)
            tc, tf = int(lg[0].argmax()), int(ref.argmax())
            gen_c.append(tc); gen_f.append(tf)
            lg = decode_step(model, cache, tc)
            n_steps += 1
        worst = max(worst, w)
        tok_eq += gen_c == gen_f
        stops = {EOS_ID, PAD_ID, IM_END_ID}
        cut = lambda g: g[:next((i for i, v in enumerate(g) if v in stops), len(g))]  # noqa: E731
        stop_eq += cut(gen_c) == cut(gen_f)
        per.append({"id": r["id"], "prompt_len": len(seq), "max_abs_dlogit": w, "tokens_equal": gen_c == gen_f,
                    "n_until_stop": len(cut(gen_f))})
    return {"test": "ar_vs_full_reforward", "tag": tag, "depth": depth or 20, "prompts": len(prompts),
            "steps_per_prompt": max_new, "positions_compared": n_steps, "max_abs_dlogit": worst,
            "token_sequences_equal": f"{tok_eq}/{len(prompts)}", "stop_cut_equal": f"{stop_eq}/{len(prompts)}",
            "per_prompt": per}


@torch.no_grad()
def test_prefill_all(model, prompts, depth, tag, chunks=(1, 3)):
    """Teacher-forced: all-position logits of a (possibly chunked) cached prefill == one full forward."""
    worst, floor, amax = 0.0, 0.0, 0.0
    for r in prompts:
        seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
        ref = model(seq, exit_depth=depth)[0]
        # numerical floor of the REFERENCE itself: same positions, forward over T-1 instead of T
        floor = max(floor, float((model(seq[:, :-1], exit_depth=depth)[0] - ref[:-1]).abs().max()))
        amax = max(amax, float(ref.abs().max()))
        for nchunk in chunks:
            cache = KVCache(model, 1, seq.shape[1] + 1, depth)
            bounds = [round(i * seq.shape[1] / nchunk) for i in range(nchunk + 1)]
            outs = [forward_chunk(model, cache, seq[:, a:b], "causal", True, "all")[0]
                    for a, b in zip(bounds, bounds[1:]) if b > a]
            worst = max(worst, float((torch.cat(outs) - ref).abs().max()))
    return {"test": "prefill_all_positions(chunks=%s)" % (list(chunks),), "tag": tag, "depth": depth or 20,
            "prompts": len(prompts), "max_abs_dlogit": worst,
            "ref_vs_ref_floor_T_vs_Tminus1": floor, "max_abs_logit": amax}


@torch.no_grad()
def test_diffusion(model, prompts, depth, L, steps, remask, tag):
    """Joint trajectory: at each denoising step compute the UNCACHED pred (DiffSAN forward over the
    whole [BOS][prompt][block] with build_attention_mask, shift_logits) and the prefix-cached pred
    on the same x, compare, advance x with the uncached reference rule; then compare end-to-end
    generate_diffusion vs generate_diffusion_cached outputs."""
    from diffusion import generate_diffusion
    worst, n_cmp, e2e_eq = 0.0, 0, 0
    neg = torch.finfo(torch.float32).min
    per = []
    for r in prompts:
        p = r["prompt_ids"]
        ids, resp, valid, plen, _ = layout([p], None, L, mask_id=model.mask_id)
        P = int(plen[0])
        attn = build_attention_mask(resp, valid, False)
        cache, _ = prefill(model, ids[:, :P], depth, P + L)
        x = ids.clone()
        cum = _unmask_schedule(L, max(1, min(steps, L)))
        w = 0.0
        for s in range(len(cum)):
            full = shift_logits(model(x, attn_mask=attn, exit_depth=depth), True)
            got = diffusion_step_cached(model, cache, x[:, P:P + L], True, upcast=False)
            assert cache.length == P
            w = max(w, float((full[:, P:P + L] - got).abs().max()))
            n_cmp += 1
            full = full.float()
            full[..., model.mask_id] = neg
            conf, tok = torch.softmax(full, -1).max(-1)
            x = _select(model, x, resp, conf, tok, cum, s, remask, [])
        g_ref = generate_diffusion(model, [p], L, steps, remask=remask, exit_depth=depth)
        g_c = generate_diffusion_cached(model, [p], L, steps, remask=remask, exit_depth=depth)
        eq = torch.equal(g_ref.ids, g_c.ids)
        e2e_eq += eq
        worst = max(worst, w)
        per.append({"id": r["id"], "prompt_len": P, "max_abs_dlogit": w, "e2e_ids_equal": eq})
    return {"test": "diffusion_prefix_cached_vs_uncached", "tag": tag, "depth": depth or 20, "L": L,
            "S": steps, "remask": remask, "engram_mode": model.engram_mode, "prompts": len(prompts),
            "step_forwards_compared": n_cmp, "max_abs_dlogit": worst, "e2e_ids_equal": f"{e2e_eq}/{len(prompts)}",
            "per_prompt": per}


def use_float64():
    """san_torch hard-codes .float() in rms_unit / ZCRMSNorm / unembed (fp32 compute).  For an
    fp64 exactness check, replace them by dtype-preserving versions (identical math), in BOTH the
    reference (san_torch / diffusion) and this module.  Test-only; process-local monkeypatch."""
    import san_torch
    import diffusion
    def rms64(x, epsilon=1e-6):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon)
    def zc64(self, x):
        return (1 + self.scale) * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.epsilon)
    san_torch.rms_unit = diffusion.rms_unit = rms64
    globals()["rms_unit"] = rms64
    san_torch.ZCRMSNorm.forward = zc64
    san_torch.SAN.unembed = lambda self, h: self.lm_head(h)

    # RoPE tables are fp32 in san_torch, and fp32 cos/sin of the SAME angle can differ by 1 ulp
    # depending on the table length (vectorised body vs scalar tail), so the reference itself
    # changes by ~1e-6 (fp64 run) / ~3e-4 (fp32 run) at fixed positions when T changes by one.
    # In the fp64 check the tables are computed in fp64 for both paths.
    def rope64(head_dim, seq_len, theta=100000.0, device=None):
        freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device=device) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float64, device=device)
        angles = torch.outer(t, freqs)
        return torch.cos(angles), torch.sin(angles)
    san_torch.precompute_rope_freqs = rope64
    globals()["precompute_rope_freqs"] = rope64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--quick", action="store_true", help="3 prompts, short decodes (smoke)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ar-new-8", type=int, default=56)
    ap.add_argument("--ar-new-20", type=int, default=32)
    ap.add_argument("--only", default="", help="comma list of: ar8,ar20,pre,diff8,diff20,window")
    ap.add_argument("--out", default=os.path.join(HERE, "kvcache_equiv.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from common import load_model as _load, build_examples
    if a.dtype == "float64":
        use_float64()

    def load_model(*args):
        m = _load(*args)
        return m.double() if a.dtype == "float64" else m
    n = 3 if a.quick else a.n
    k8, k20 = (6, 4) if a.quick else (a.ar_new_8, a.ar_new_20)
    prompts = _pick_prompts(build_examples("gold"), n)
    only = set(a.only.split(",")) if a.only else {"ar8", "ar20", "pre", "diff8", "diff20", "window"}
    res = []
    TOL = 1e-4

    def frac_ok(v):
        x, y = v.split("/")
        return x == y

    def report(r):
        r["dtype"] = a.dtype
        r["within_1e-4"] = r["max_abs_dlogit"] < TOL
        exact = all(frac_ok(r[k]) for k in ("e2e_ids_equal", "token_sequences_equal") if k in r)
        # fp32: the reference itself moves by ~3.5e-4 on the same positions when T changes by one
        # (logits up to ~250), so fp32 passes at < 2e-3 (~8e-6 of max|logit|) + identical tokens;
        # the strict 1e-4 bound is checked in fp64.
        r["pass"] = exact and (r["within_1e-4"] if a.dtype == "float64" else r["max_abs_dlogit"] < 2e-3)
        res.append(r)
        short = {k: v for k, v in r.items() if k != "per_prompt"}
        log_r2("kvcache", json.dumps(short))

    t0 = time.time()
    log_r2("kvcache", f"equivalence tests CPU {a.dtype} threads={a.threads} prompts={n} "
           f"(gold prompt lens {[len(r['prompt_ids']) + 1 for r in prompts]}) tol={TOL}")
    if only & {"ar8", "pre", "window"}:
        m = load_model("zero_masked", "cpu", os.path.join(HERE, "ckpt", "ar8.pt"))
        if "ar8" in only:
            report(test_ar(m, prompts, 8, k8, "ar8.pt"))
        if "pre" in only:
            report(test_prefill_all(m, prompts[:3], 8, "ar8.pt"))
        if "window" in only:           # exercise the sliding-window band (gold prompts < 1024 never hit it)
            m.config.sliding_window = 32
            report(test_prefill_all(m, prompts[:2], 8, "ar8.pt sliding_window=32"))
            report(test_ar(m, prompts[:2], 8, 4, "ar8.pt sliding_window=32"))
            md = load_model("zero_masked", "cpu", os.path.join(HERE, "ckpt", "diff8_zero_masked.pt"))
            md.config.sliding_window = 32
            report(test_diffusion(md, prompts[:2], 8, 56, 4, None, "diff8 sliding_window=32 (L=56>window)"))
            del md
            m.config.sliding_window = 1024
        del m
    if "ar20" in only:
        m = load_model("hash_mask", "cpu", None)
        report(test_ar(m, prompts, None, k20, "base needle3 20L"))
        report(test_prefill_all(m, prompts[:2], None, "base needle3 20L"))
        del m
    if "diff8" in only:
        m = load_model("zero_masked", "cpu", os.path.join(HERE, "ckpt", "diff8_zero_masked.pt"))
        report(test_diffusion(m, prompts, 8, 56, 1 if a.quick else 8, None, "diff8_zero_masked.pt"))
        report(test_diffusion(m, prompts[:3], 8, 56, 4, "low_conf", "diff8_zero_masked.pt"))
        m.engram_mode = "hash_mask"
        report(test_diffusion(m, prompts[:3], 8, 56, 2, None, "diff8_zero_masked.pt weights, hash_mask engram"))
        del m
    if "diff20" in only:
        m = load_model("zero_masked", "cpu", None)
        report(test_diffusion(m, prompts[:3] if not a.quick else prompts[:1], None, 20, 4, None, "base needle3 20L"))
        del m
    ok = all(r["pass"] for r in res)
    json.dump({"torch": torch.__version__, "threads": a.threads, "dtype": a.dtype, "tol": TOL, "all_pass": ok,
               "wall_s": time.time() - t0, "results": res}, open(a.out, "w"), indent=1)
    log_r2("kvcache", f"equivalence {a.dtype} {'ALL PASS' if ok else 'FAIL'} ({len(res)} tests, {time.time() - t0:.0f}s) -> {a.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
