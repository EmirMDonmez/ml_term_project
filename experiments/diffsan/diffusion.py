"""Masked (block) diffusion on top of the PyTorch SAN port (experiments/san/san_torch.py).

Everything here is a *wrapper* around san_torch.SAN: DiffSAN subclasses SAN, re-uses every
submodule (embedding, engrams, MHCLayer/Block, final_norm, tied lm_head) and only overrides
the two methods that need hooks, `hidden` (attention-mask override + ladder exit depth) and
`_engram_kv` (engram masking modes). With default arguments DiffSAN.hidden is numerically
identical to SAN.hidden (test_diffusion.py::test_default_matches_san).

Decisions (see the task description for the numbered items)
------------------------------------------------------------
(1) MASK token: id 22 = `<imagen>` from needle3's SentencePiece vocab (8192 pieces, ids 0..27
    are control pieces, 28..283 byte fallbacks).  The vocab has no dedicated reserved/unused
    piece, so an unused *modality marker* is taken: needle3 is text-only ("modalities":
    ["text"] in config.json) and the `<imagen>`/`</imagen>`/`<tts>`/`</tts>` embedding rows
    (ids 20..23) sit in the same norm cluster (~1500-1580) as `<pad>`/`<unk>` in
    checkpoints/needle3.safetensors, i.e. they look never-updated, whereas `<speech>` (18,19)
    and `<image>` (16,17) rows are clearly trained.  Configurable via DiffSAN(mask_id=...).
(2) Attention mask: `build_attention_mask(resp, valid, prompt_sees_response)` builds a
    (B,1,T,T) bool visibility matrix: causal everywhere, plus full bidirectional visibility
    inside the response block; with prompt_sees_response=True every query also sees the
    whole response block.  Default (False) = prompt causal + response bidirectional with full
    view of the prompt (block-diffusion default).  DiffSAN.hidden takes `attn_mask=` and uses
    it everywhere san_torch used the causal mask (attention, qkv conv taps gating, engram
    n-gram/tap gating).  The sliding-window band is applied as |i-j| < window (identical to
    the original (i-j) < window for causal masks).
(3) Engram under masks: `engram_mode='hash_mask'` lets the mask id participate in the hashed
    2/3-gram index (the tables then see "n-grams with a hole" as ordinary, new keys);
    'zero_masked' multiplies the fetched table rows by 0 whenever any token of that n-gram is
    [MASK] (same mechanism san_torch/Flax use to drop n-grams that cross the sequence start).
(4) Objective: LLaDA-style masked diffusion on response tokens only: t ~ U(0,1) per sequence,
    each response token masked w.p. t (at least one), prompt never masked, CE on masked
    positions; `weight='1/t'` gives sum_masked CE / (t * L) per sequence (LLaDA eq. 5), and
    'none' gives the plain mean over masked tokens.  SHIFT: needle is trained next-token
    (finetune.py: logits[:, :-1] vs ids[:, 1:]), so with `shift=True` (default, the
    DiffuLLaMA/Dream convention) the token at response position r is predicted from the
    hidden state at r-1, which keeps the pretrained head semantics; `shift=False` is the
    LLaDA convention (position r predicts itself).
(5) Decoding: fixed response length L: layout [prompt][MASK*L][pad tail]; S steps; at step s
    the floor(L(s+1)/S)-floor(Ls/S) most confident still-masked positions are unmasked
    (greedy argmax, temperature 0); `remask='low_conf'` instead re-predicts ALL response
    positions each step and keeps the floor(L(s+1)/S) most confident, re-masking the rest
    (already-visible tokens can be revised; their confidence is biased upwards because the
    model can see them, documented approximation).  The mask id is forbidden as an output.
    Returns ids, text (if a tokenizer is given), and the number of forward passes (== S).
    `generate_ar` is a greedy no-KV-cache reference (forward passes == tokens emitted).
(6) Ladder: ported `ladder_order` (bisection order, blocks 0 and L-1 first) from
    architecture.py:131-149.  exit_depth=D runs only blocks with rank < D, and, exactly as
    the Flax subnetwork path (architecture.py:809-816), the mHC lane offsets are taken from
    the block's position *inside the subnetwork* (sub_pos % lanes), not its original index.
    Global/local attention and engram sites keep their original per-layer assignment.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SAN_DIR = os.path.join(os.path.dirname(HERE), "san")
if SAN_DIR not in sys.path:
    sys.path.insert(0, SAN_DIR)

from san_torch import (SAN, SANConfig, make_causal_mask, engram_geometry, engram_indices,  # noqa: E402
                       rms_unit, _mask_diag, _shift_right, _sinkhorn, _rec, ENGRAM_CONV_TAPS)

PROGRESS_LOG = os.path.join(HERE, "progress.log")

# needle tokenizer ids (needle/needle/model/tokenizer.py + tokenizer.vocab)
PAD_ID, EOS_ID, BOS_ID, UNK_ID = 0, 1, 2, 3
IM_END_ID = 5
MASK_ID = 22          # `<imagen>` -- see module docstring (1)
NEEDLE_VOCAB = 8192

ENGRAM_MODES = ("hash_mask", "zero_masked")


def log_progress(msg, tag="taskC"):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {msg}"
    with open(PROGRESS_LOG, "a") as f:
        f.write(line + "\n")
    return line


# ----------------------------------------------------------------------------- ladder
def ladder_order(num_layers):
    """Block selection order: endpoints first, then bisect the largest gap (A:131-149)."""
    if num_layers < 1:
        raise ValueError("models require at least one layer")
    if num_layers == 1:
        return (0,)
    selected = [0, num_layers - 1]
    order = list(selected)
    while len(order) < num_layers:
        selected.sort()
        _gap, left, right = max(
            ((right - left, left, right)
             for left, right in zip(selected, selected[1:]) if right - left > 1),
            key=lambda item: (item[0], -item[1]))
        candidate = (left + right) // 2
        selected.append(candidate)
        order.append(candidate)
    return tuple(order)


def ladder_layer_indices(num_layers, depth):
    """Sorted original block indices active at ladder depth `depth` (A:167-179)."""
    if not 2 <= depth <= num_layers:
        raise ValueError(f"ladder depth must be in [2, {num_layers}], got {depth}")
    return tuple(sorted(ladder_order(num_layers)[:depth]))


def ladder_layer_ranks(num_layers):
    order = ladder_order(num_layers)
    ranks = [0] * num_layers
    for rank, layer in enumerate(order):
        ranks[layer] = rank
    return tuple(ranks)


def ladder_parameters(model, depth):
    """Parameters touched by a forward at exit_depth=depth (for optimizers)."""
    active = set(ladder_layer_indices(model.config.num_layers, depth))
    sites = {model.sites[l] for l in active if l in model.sites}
    out = [p for n, p in model.named_parameters()
           if not n.startswith("layers.") and not n.startswith("engrams.")]
    for l in sorted(active):
        out += list(model.layers[l].parameters())
    for s in sorted(sites):
        out += list(model.engrams[s].parameters())
    return out


# ----------------------------------------------------------------------------- masks
def build_attention_mask(resp, valid=None, prompt_sees_response=False):
    """(B,1,T,T) bool visibility: vis[b,i,j] = query i may attend key j.

    resp:  (B,T) bool, response-block positions.
    valid: (B,T) bool, real positions (False = pad tail, hidden from every other query).
    causal everywhere; response<->response bidirectional; with prompt_sees_response also
    prompt->response.  The diagonal is always visible.
    """
    B, T = resp.shape
    dev = resp.device
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None]
    vis = causal | (resp[:, :, None] & resp[:, None, :])
    if prompt_sees_response:
        vis = vis | resp[:, None, :].expand(B, T, T)
    if valid is not None:
        vis = vis & (valid[:, None, :] | torch.eye(T, dtype=torch.bool, device=dev)[None])
    return vis[:, None]


def layout(prompt_ids, response_ids, L, pad_id=PAD_ID, eos_id=EOS_ID, mask_id=MASK_ID,
           bos_id=BOS_ID, add_bos=True, device=None):
    """Batch of [BOS][prompt][response block of length L][pad tail] -> ids, resp, valid, prompt_len.

    response_ids=None gives an all-[MASK] block (inference).  A training response is
    `target + EOS` then pads (the model learns to emit EOS then pads); if it is longer than L
    it is truncated and the sequence is flagged in `truncated`.
    """
    B = len(prompt_ids)
    bos = [bos_id] if add_bos else []
    plen = [len(bos) + len(p) for p in prompt_ids]
    T = max(plen) + L
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    resp = torch.zeros(B, T, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    truncated = []
    for b in range(B):
        p = bos + list(prompt_ids[b])
        ids[b, :len(p)] = torch.tensor(p)
        if response_ids is None:
            r = [mask_id] * L
        else:
            r = list(response_ids[b]) + [eos_id]
            truncated.append(len(r) > L)
            r = (r + [pad_id] * L)[:L]
        ids[b, len(p):len(p) + L] = torch.tensor(r)
        resp[b, len(p):len(p) + L] = True
        valid[b, :len(p) + L] = True
    if device is not None:
        ids, resp, valid = ids.to(device), resp.to(device), valid.to(device)
    return ids, resp, valid, torch.tensor(plen), truncated


# ----------------------------------------------------------------------------- mHC with explicit lane offsets
def mhc_advance(layer, stream, mask, rope, engram_kv, pre_off, post_off, cap=None):
    """MHCLayer.forward (san_torch) with the lane offsets passed in (A:712-730 `advance`).

    Needed for the ladder: a block running at sub-position p of the subnetwork uses the
    offsets of lane p % n, not of its original index.  Equal to layer(...) when
    pre_off/post_off are the layer's own buffers (test_diffusion.py::test_mhc_advance).
    """
    B, T, n, C = stream.shape
    xf = stream
    nx = rms_unit(stream.reshape(B, T, n * C))
    hpre = torch.sigmoid(layer.a_pre * layer.phi_pre(nx) + layer.b_pre + pre_off)
    u = torch.einsum("btn,btnc->btc", hpre, xf)
    hpost = 2 * torch.sigmoid(layer.a_post * layer.phi_post(nx) + layer.b_post + post_off)
    res_logits = layer.a_res * layer.phi_res(nx).reshape(B, T, n, n) + layer.b_res
    hres = _sinkhorn(res_logits)
    y = layer.block(u, mask, rope, engram_kv, cap=cap, p=f"layer{layer.layer}/") - u
    return torch.einsum("btij,btjc->btic", hres, xf) + hpost[..., None] * y[:, :, None, :]


def sub_lane_offsets(sub_pos, n, device):
    lane = torch.eye(n, device=device)[sub_pos % n]
    return 8 * lane - 4, -4 * (1 - lane)


# ----------------------------------------------------------------------------- model
class DiffSAN(SAN):
    """SAN with (a) an attention-mask override, (b) ladder exit depth, (c) engram mask modes."""

    def __init__(self, cfg: SANConfig, mask_id=MASK_ID, engram_mode="hash_mask"):
        super().__init__(cfg)
        assert engram_mode in ENGRAM_MODES, engram_mode
        assert 0 <= mask_id < cfg.vocab_size
        self.mask_id = mask_id
        self.engram_mode = engram_mode

    # (3) engram hook: san_torch._engram_kv with the 'zero_masked' option
    def _engram_kv(self, tokens, mask, cap=None):
        if not self.engrams:
            return None
        cfg = self.config
        orders, heads, _ = engram_geometry(cfg)
        indices = engram_indices(tokens, orders, heads, cfg.engram_slots, cfg.engram_seed_heads)
        ngram_ok = torch.stack([_mask_diag(mask, o - 1) for o in orders for _ in range(heads)], dim=-1)
        tap_ok = torch.stack([_mask_diag(mask, j * max(orders)) for j in range(ENGRAM_CONV_TAPS)])
        if self.engram_mode == "zero_masked":
            is_mask = tokens == self.mask_id                                  # (B,T)
            holes = []
            for o in orders:
                hole = is_mask.clone()
                for j in range(1, o):
                    hole = hole | _shift_right(is_mask, j)
                holes += [hole] * heads
            ngram_ok = ngram_ok & ~torch.stack(holes, dim=-1)
        _rec(cap, "engram_0/indices", indices)
        _rec(cap, "engram_0/ngram_ok", ngram_ok)
        _rec(cap, "engram_0/tap_ok", tap_ok)
        ngram_ok, tap_ok = ngram_ok.float(), tap_ok.float()
        return [e(indices, ngram_ok, tap_ok, cap=cap) for e in self.engrams]

    def active_layers(self, exit_depth=None):
        if exit_depth is None:
            return tuple(range(self.config.num_layers))
        return ladder_layer_indices(self.config.num_layers, exit_depth)

    # (2)+(6) hidden hook: SAN.hidden with attn_mask= and exit_depth=
    def hidden(self, idx, cap=None, attn_mask=None, exit_depth=None):
        cfg = self.config
        B, T = idx.shape
        device = idx.device
        mask = make_causal_mask(T, device) if attn_mask is None else attn_mask
        assert mask.dtype == torch.bool and mask.shape[-2:] == (T, T) and mask.ndim == 4
        x = self.embedding(idx) * self.embed_scale
        _rec(cap, "x0", x)
        rope = self._rope(T, device)
        _rec(cap, "mask", mask)
        local_mask = None
        if cfg.sliding_window:                          # A:777-781, symmetric band
            pos = torch.arange(T, device=device)
            band = ((pos[:, None] - pos[None, :]).abs() < cfg.sliding_window)[None, None]
            local_mask = mask & band
            _rec(cap, "mask_local", local_mask)
        ekv = self._engram_kv(idx, mask, cap=cap)

        stream = x[:, :, None, :].expand(B, T, cfg.mhc_lanes, cfg.d_model)
        for sub_pos, l in enumerate(self.active_layers(exit_depth)):
            layer = self.layers[l]
            layer_mask = mask if local_mask is None or l in cfg.global_layers else local_mask
            s = self.sites.get(l)
            site_kv = ekv[s] if ekv is not None and s is not None else None
            if exit_depth is None:
                stream = layer(stream, layer_mask, rope, site_kv, cap=cap)
            else:
                pre_off, post_off = sub_lane_offsets(sub_pos, cfg.mhc_lanes, device)
                stream = mhc_advance(layer, stream, layer_mask, rope, site_kv, pre_off, post_off, cap=cap)
        h = self.final_norm(stream.mean(2))
        _rec(cap, "stack_out", h)
        return h

    def forward(self, idx, targets=None, loss_reduction="mean", cap=None, attn_mask=None, exit_depth=None):
        logits = self.unembed(self.hidden(idx, cap=cap, attn_mask=attn_mask, exit_depth=exit_depth))
        _rec(cap, "logits", logits)
        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=loss_reduction)
        return logits

    @torch.no_grad()
    def load_safetensors(self, path, strict=True):
        """Load checkpoints/needle3.safetensors (Flax layout, F16) via san_torch.load_flax's mapping."""
        import numpy as np
        from safetensors.numpy import load_file
        import tempfile
        sd = load_file(path)
        sd = {k: v for k, v in sd.items() if not k.startswith("confidence_head/")}
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            np.savez(f, **{"param/" + k: v.astype(np.float32) for k, v in sd.items()})
            tmp = f.name
        try:
            return self.load_flax(tmp, strict=strict)
        finally:
            os.unlink(tmp)


# ----------------------------------------------------------------------------- objective
def shift_logits(logits, shift):
    """pred[:, r] = logits that predict the token at position r (shift: logits[:, r-1])."""
    if not shift:
        return logits
    return torch.cat([torch.zeros_like(logits[:, :1]), logits[:, :-1]], dim=1)


def mask_response(ids, resp, mask_id, t=None, generator=None, min_one=True):
    """LLaDA forward process on the response block: ids, resp (B,T) -> noisy ids, masked (B,T), t (B,)."""
    B, T = ids.shape
    if t is None:
        t = torch.rand(B, device=ids.device, generator=generator)
    u = torch.rand(B, T, device=ids.device, generator=generator)
    masked = (u < t[:, None]) & resp
    if min_one:                                     # guarantee >= 1 masked response token
        none = (~masked.any(1)) & resp.any(1)
        if none.any():
            pick = torch.where(resp, u, torch.full_like(u, 2.0)).argmin(1)
            masked[none, pick[none]] = True
    noisy = torch.where(masked, torch.full_like(ids, mask_id), ids)
    return noisy, masked, t


def diffusion_loss(model, ids, resp, valid=None, shift=True, weight="1/t", exit_depth=None,
                   prompt_sees_response=False, t=None, generator=None, return_stats=False):
    """Masked-diffusion CE on response tokens only (module docstring (4))."""
    assert weight in ("1/t", "none")
    noisy, masked, t = mask_response(ids, resp, model.mask_id, t=t, generator=generator)
    attn = build_attention_mask(resp, valid, prompt_sees_response)
    logits = model(noisy, attn_mask=attn, exit_depth=exit_depth)
    pred = shift_logits(logits, shift)
    ce = F.cross_entropy(pred.reshape(-1, pred.size(-1)).float(), ids.reshape(-1),
                         reduction="none").view_as(ids)
    ce = ce * masked
    if weight == "1/t":
        L = resp.sum(1).clamp(min=1).float()
        per_seq = ce.sum(1) / (t.clamp(min=1e-3) * L)
        loss = per_seq.mean()
    else:
        loss = ce.sum() / masked.sum().clamp(min=1)
    if return_stats:
        with torch.no_grad():
            acc = ((pred.argmax(-1) == ids) & masked).sum().float() / masked.sum().clamp(min=1)
        return loss, {"masked_tokens": int(masked.sum()), "masked_acc": float(acc),
                      "t_mean": float(t.mean()), "ce_mean": float(ce.detach().sum() / masked.sum().clamp(min=1))}
    return loss


# ----------------------------------------------------------------------------- decoding
@dataclass
class GenResult:
    ids: torch.Tensor            # (B,T) full sequence
    response: list               # per row: response ids cut at the first EOS/pad
    text: list                   # decoded strings (or None if no tokenizer)
    forward_passes: int
    trace: list                  # per step: number of positions unmasked (and remasked)


def _cut(resp_ids, eos_id, pad_id, stop_ids=()):
    out = []
    stops = set(stop_ids) | {eos_id, pad_id}
    for tok in resp_ids:
        if tok in stops:
            break
        out.append(tok)
    return out


def _unmask_schedule(L, steps):
    cum = [min(L, (L * (s + 1)) // steps) for s in range(steps)]
    cum[-1] = L
    return cum


@torch.no_grad()
def generate_diffusion(model, prompt_ids, L, steps, shift=True, remask=None, exit_depth=None,
                       prompt_sees_response=False, tokenizer=None, eos_id=EOS_ID, pad_id=PAD_ID,
                       bos_id=BOS_ID, add_bos=True, stop_ids=(IM_END_ID,), device=None):
    """Confidence-based parallel unmasking (module docstring (5)).

    prompt_ids: list of lists.  remask: None (top-k unmask, never revise) or 'low_conf'.
    Returns GenResult; forward_passes == min(steps, L).
    """
    assert remask in (None, "low_conf")
    device = device or next(model.parameters()).device
    steps = max(1, min(steps, L))
    ids, resp, valid, plen, _ = layout(prompt_ids, None, L, pad_id, eos_id, model.mask_id, bos_id, add_bos, device)
    attn = build_attention_mask(resp, valid, prompt_sees_response)
    B, T = ids.shape
    x = ids.clone()
    cum = _unmask_schedule(L, steps)
    trace = []
    neg = torch.finfo(torch.float32).min
    for s in range(steps):
        logits = model(x, attn_mask=attn, exit_depth=exit_depth).float()
        pred = shift_logits(logits, shift)
        pred[..., model.mask_id] = neg
        probs = torch.softmax(pred, dim=-1)
        conf, tok = probs.max(-1)                                    # (B,T)
        if remask is None:
            cand = resp & (x == model.mask_id)
            k = cum[s] - (cum[s - 1] if s else 0)
            score = torch.where(cand, conf, torch.full_like(conf, -1.0))
            top = score.topk(k, dim=1).indices
            pick = torch.zeros_like(cand).scatter_(1, top, True) & cand
            x = torch.where(pick, tok, x)
            trace.append({"step": s, "unmasked": int(pick[0].sum())})
        else:                                                        # revise everything, keep top cum[s]
            score = torch.where(resp, conf, torch.full_like(conf, -1.0))
            top = score.topk(cum[s], dim=1).indices
            keep = torch.zeros_like(resp).scatter_(1, top, True) & resp
            prev_vis = resp & (x != model.mask_id)
            x = torch.where(keep, tok, torch.where(resp, torch.full_like(x, model.mask_id), x))
            trace.append({"step": s, "visible": int(keep[0].sum()),
                          "remasked": int((prev_vis & ~keep)[0].sum())})
    response = [_cut(x[b, plen[b]:plen[b] + L].tolist(), eos_id, pad_id, stop_ids) for b in range(B)]
    text = [tokenizer.decode(r) for r in response] if tokenizer is not None else None
    return GenResult(ids=x, response=response, text=text, forward_passes=steps, trace=trace)


@torch.no_grad()
def generate_ar(model, prompt_ids, max_new, exit_depth=None, tokenizer=None, eos_id=EOS_ID,
                pad_id=PAD_ID, bos_id=BOS_ID, add_bos=True, stop_ids=(IM_END_ID,), device=None):
    """Greedy autoregressive reference, no KV cache, causal mask (accuracy checks only)."""
    device = device or next(model.parameters()).device
    stops = set(stop_ids) | {eos_id, pad_id}
    out, passes = [], 0
    for p in prompt_ids:
        seq = ([bos_id] if add_bos else []) + list(p)
        gen = []
        for _ in range(max_new):
            x = torch.tensor([seq], device=device)
            logits = model(x, exit_depth=exit_depth)
            passes += 1
            tok = int(logits[0, -1].argmax())
            if tok in stops:
                break
            gen.append(tok)
            seq.append(tok)
        out.append(gen)
    text = [tokenizer.decode(r) for r in out] if tokenizer is not None else None
    return GenResult(ids=None, response=out, text=text, forward_passes=passes, trace=[])


__all__ = ["DiffSAN", "SANConfig", "MASK_ID", "PAD_ID", "EOS_ID", "BOS_ID", "IM_END_ID",
           "build_attention_mask", "layout", "mask_response", "diffusion_loss", "shift_logits",
           "generate_diffusion", "generate_ar", "ladder_order", "ladder_layer_indices",
           "ladder_layer_ranks", "ladder_parameters", "mhc_advance", "log_progress", "GenResult"]
