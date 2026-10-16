"""PyTorch port of Cactus Needle 3's Simple Attention Network (SAN).

Structurally follows needle/needle/model/architecture_mlx.py (functional MLX port), with the
Flax model needle/needle/model/architecture.py as the source of truth. Every projection is an
nn.Linear (bias=False) and every table an nn.Embedding so Dust's forward hooks can attach
(each site takes one positional tensor and returns one tensor; embedding sites take a (B,T)
int index; the tied unembed is the `lm_head` Linear sharing `embedding.weight`); the
Monarch/Kronecker factors, diagonals, conv taps, norm gains and router biases/scales are
plain nn.Parameters.

Reference line numbers (A: architecture.py, AM: architecture_mlx.py) are given at each piece.
Only the plain forward (quant=False, no exit_depth / ladder / prediction heads) is ported.

Parameter conventions
---------------------
* Flax Dense kernels are (in, out); nn.Linear.weight is (out, in): `load_flax` transposes.
* Everything under stack/layers/block/ and stack/mhc_* has a leading scan axis (L); layer l
  takes [l].
* mhc phi_* act on the lane-major flattened stream (row = lane*d + c, A:715).
* phi_res produces n*n logits reshaped row-major to (n, n) (A:727); Sinkhorn normalises
  rows (axis -1) first, then columns (A:424-429).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ENGRAM_SUB_DIM = 128          # A:368
ENGRAM_CONV_TAPS = 4          # A:369
_ENGRAM_SEED = 0x9E3779B9     # A:370
_ENGRAM_PRIME = 0x01000193    # A:371
HADA_COND_RANK = 8            # A:574
_HADA_PERM_SEEDS = (11, 13)   # A:575
_U32 = 0xFFFFFFFF


# ----------------------------------------------------------------------------- config
@dataclass
class SANConfig:
    """Mirror of TransformerConfig (A:40-121) restricted to what the forward uses."""
    vocab_size: int = 16384
    d_model: int = 768
    num_heads: int = 12
    num_kv_heads: int = 2
    num_layers: int = 20
    qk_head_dim: int = 48
    v_head_dim: int = 64
    max_seq_len: int = 4096
    pad_token_id: int = 0
    rope_theta: float = 100000.0
    engram_orders: tuple = (2, 3)
    engram_heads: int = 0
    engram_slots: int = 18432
    engram_seed_heads: int = 0
    engram_layers: tuple = (3, 7, 11, 15, 19)
    global_layers: tuple = (4, 9, 14, 19)
    sliding_window: int = 1024
    ladder_widths: tuple = ()      # non-empty -> split Hadamard perms (A:583-591)
    mhc_lanes: int = 4
    qkv_conv_taps: int = 3
    out_vocab: int = 0
    attn_impl: str = "explicit"    # "explicit" (A:543-558) or "sdpa" (F.scaled_dot_product_attention)

    def __post_init__(self):
        self.engram_orders = tuple(self.engram_orders)
        self.engram_layers = tuple(self.engram_layers)
        self.global_layers = tuple(self.global_layers)
        self.ladder_widths = tuple(self.ladder_widths)
        assert all(l < self.num_layers for l in self.engram_layers)

    @classmethod
    def from_dict(cls, d):
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return asdict(self)

    # Dust-compatibility aliases (dust.py reads model.config.n_layer / vocab_size)
    @property
    def n_layer(self):
        return self.num_layers

    @property
    def hada_split(self):
        return bool(self.ladder_widths)


def head_dims(cfg):                                   # A:124-128
    legacy = cfg.d_model // cfg.num_heads
    return cfg.qk_head_dim or legacy, cfg.v_head_dim or legacy


def engram_geometry(cfg):                             # A:374-378
    orders = tuple(cfg.engram_orders)
    heads = cfg.engram_heads or max(1, cfg.d_model // (len(orders) * ENGRAM_SUB_DIM))
    sub_dim = cfg.d_model // (len(orders) * heads)
    return orders, heads, sub_dim


def _hada_blocks(n):                                  # A:578-580
    b = 1 << ((n - 1).bit_length() // 2)
    return b, n // b


def _hada_perms(n, split=False):                      # A:583-591
    if split:
        h = n // 2
        return tuple(np.concatenate([np.random.RandomState(s).permutation(h),
                                     h + np.random.RandomState(s + 977).permutation(h)])
                     for s in _HADA_PERM_SEEDS)
    return tuple(np.random.RandomState(s).permutation(n) for s in _HADA_PERM_SEEDS)


def _walsh_matrix(n):                                 # A:567-571
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return torch.from_numpy((H / np.sqrt(n)).astype(np.float32))


# ----------------------------------------------------------------------------- helpers
def _rec(cap, name, value):
    if cap is not None:
        cap[name] = value.detach()


def rms_unit(x, epsilon=1e-6):                        # A:415-417
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + epsilon)


class ZCRMSNorm(nn.Module):                            # A:28-36
    def __init__(self, dim, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + self.epsilon)
        return (1 + self.scale) * x / rms


def _shift_right(x, offset):                          # A:381-386, pads along dim 1
    if offset == 0:
        return x
    return F.pad(x, (0, 0) * (x.ndim - 2) + (offset, 0))[:, : x.shape[1]]


def _mask_diag(mask, offset):                         # A:389-397 ; mask (1,1,T,T) bool
    m = mask[:, 0]
    T = m.shape[-1]
    if offset >= T:
        return torch.zeros(m.shape[:-2] + (T,), dtype=m.dtype, device=m.device)
    d = torch.diagonal(m, offset=-offset, dim1=-2, dim2=-1)
    if offset == 0:
        return d
    return F.pad(d, (offset, 0))


def _sinkhorn(logits, iters=20):                      # A:424-429
    log_K = logits
    for _ in range(iters):
        log_K = log_K - torch.logsumexp(log_K, dim=-1, keepdim=True)
        log_K = log_K - torch.logsumexp(log_K, dim=-2, keepdim=True)
    return torch.exp(log_K)


def make_causal_mask(T, device=None):                 # A:1093-1095
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


def precompute_rope_freqs(head_dim, seq_len, theta=100000.0, device=None):   # A:351-355
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):                          # A:358-365 (half split)
    T = x.shape[2]
    half = x.shape[-1] // 2
    cos = cos[:T][None, None]
    sin = sin[:T][None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def engram_indices(tokens, orders, heads, slots, seed_heads=0):   # A:400-412 (uint32 hash)
    u = tokens.to(torch.int64)
    stride = seed_heads or heads
    idx = []
    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = (_ENGRAM_SEED * (oi * stride + h + 1)) & _U32
            acc = torch.full_like(u, seed)
            for j in range(order):
                acc = ((acc ^ _shift_right(u, j)) * _ENGRAM_PRIME) & _U32
            acc = acc ^ (acc >> 15)
            idx.append(acc % slots)
    return torch.stack(idx, dim=-1)


# ----------------------------------------------------------------------------- engram
class Engram(nn.Module):                               # A:436-461
    def __init__(self, cfg, site):
        super().__init__()
        orders, heads, sub_dim = engram_geometry(cfg)
        self.site = site
        self.num_tables = len(orders) * heads
        self.slots = cfg.engram_slots
        self.sub_dim = sub_dim
        self.dilation = max(orders)
        # Flax (tables, slots, sub_dim): one nn.Embedding per table, so every table is a Dust
        # embedding site with a (B,T) int input and a (B,T,sub_dim) output (like `embedding`).
        self.tables = nn.ModuleList([nn.Embedding(self.slots, sub_dim) for _ in range(self.num_tables)])
        self.key_proj = nn.Linear(self.num_tables * sub_dim, cfg.d_model, bias=False)
        self.value_proj = nn.Linear(self.num_tables * sub_dim, cfg.d_model, bias=False)
        self.taps = nn.Parameter(torch.zeros(ENGRAM_CONV_TAPS, cfg.d_model))

    def forward(self, indices, ngram_ok, tap_ok, cap=None):
        B, T, _ = indices.shape
        p = f"engram_{self.site}/"
        fetched = torch.stack([tab(indices[..., i]) for i, tab in enumerate(self.tables)], dim=2)
        fetched = fetched * ngram_ok[..., None]                        # (B,T,tables,sub)
        e = fetched.reshape(B, T, self.num_tables * self.sub_dim)
        k = self.key_proj(e)
        v = self.value_proj(e)
        _rec(cap, p + "key_proj", k)
        _rec(cap, p + "value_proj_preconv", v)
        v = sum(self.taps[j] * _shift_right(v, j * self.dilation) * tap_ok[j][..., None]
                for j in range(ENGRAM_CONV_TAPS))
        _rec(cap, p + "k", k)
        _rec(cap, p + "v", v)
        return k, v


# ----------------------------------------------------------------------------- attention
class MultiHeadAttention(nn.Module):                   # A:464-564 / AM:127-161
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        qk_hd, v_hd = head_dims(cfg)
        H, KV = cfg.num_heads, cfg.num_kv_heads
        self.qk_hd, self.v_hd, self.H, self.KV = qk_hd, v_hd, H, KV
        self.q_proj = nn.Linear(cfg.d_model, H * qk_hd, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, KV * qk_hd, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, KV * v_hd, bias=False)
        self.n_taps = cfg.qkv_conv_taps
        if self.n_taps:
            self.q_taps = nn.Parameter(torch.zeros(self.n_taps, H * qk_hd))
            self.k_taps = nn.Parameter(torch.zeros(self.n_taps, KV * qk_hd))
            self.v_taps = nn.Parameter(torch.zeros(self.n_taps, KV * v_hd))
        self.q_norm = ZCRMSNorm(qk_hd)
        self.k_norm = ZCRMSNorm(qk_hd)
        self.gate_proj = nn.Linear(cfg.d_model, H * v_hd, bias=False)
        self.out_proj = nn.Linear(H * v_hd, cfg.d_model, bias=False)

    def _conv(self, z, taps, tap_ok):                  # A:495-506 causal depthwise conv
        return sum(taps[j] * (z if j == 0 else _shift_right(z, j) * tap_ok[j])
                   for j in range(self.n_taps))

    def forward(self, x, mask, rope, cap=None, p=""):
        B, T, _ = x.shape
        H, KV, qk_hd, v_hd = self.H, self.KV, self.qk_hd, self.v_hd
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        _rec(cap, p + "q_proj", q)
        _rec(cap, p + "k_proj", k)
        _rec(cap, p + "v_proj", v)
        if self.n_taps:
            tap_ok = [None] + [_mask_diag(mask, j)[..., None].to(q.dtype) for j in range(1, self.n_taps)]
            q = self._conv(q, self.q_taps, tap_ok)
            k = self._conv(k, self.k_taps, tap_ok)
            v = self._conv(v, self.v_taps, tap_ok)
        q = q.reshape(B, T, H, qk_hd).transpose(1, 2)
        k = k.reshape(B, T, KV, qk_hd).transpose(1, 2)
        v = v.reshape(B, T, KV, v_hd).transpose(1, 2)
        q = self.q_norm(q)                              # QK-norm with learned gain, before RoPE
        k = self.k_norm(k)
        _rec(cap, p + "q_norm", q)
        _rec(cap, p + "k_norm", k)
        cos, sin = rope
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        repeats = H // KV
        if repeats > 1:                                 # jnp.repeat(axis=1) == repeat_interleave
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        if self.cfg.attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / math.sqrt(qk_hd))
        else:                                           # A:549-557 explicit softmax path
            w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(qk_hd)
            w = w.masked_fill(~mask, torch.finfo(w.dtype).min)
            w = torch.softmax(w, dim=-1)
            out = torch.matmul(w, v)
        out = out.transpose(1, 2).reshape(B, T, H * v_hd)
        g = self.gate_proj(x)
        _rec(cap, p + "gate_logits", g)
        out = out * torch.sigmoid(g)
        out = self.out_proj(out)
        _rec(cap, p + "out", out)
        return out


# ----------------------------------------------------------------------------- Hadamard / Monarch FFN
def _kron_apply(z, a, b):                              # A:594-598: a.T @ Z @ b on Z = z.reshape(ba, bb)
    lead = z.shape[:-1]
    z = z.reshape(*lead, a.shape[0], b.shape[0])
    z = torch.matmul(torch.matmul(a.t(), z), b)
    return z.reshape(*lead, a.shape[0] * b.shape[0])


class HadamardMLP(nn.Module):                          # A:606-637
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.n = n = 1 << (d - 1).bit_length()
        self.ba, self.bb = ba, bb = _hada_blocks(n)
        p1, p2 = _hada_perms(n, cfg.hada_split)
        self.register_buffer("p1", torch.from_numpy(np.ascontiguousarray(p1)).long(), persistent=False)
        self.register_buffer("p2", torch.from_numpy(np.ascontiguousarray(p2)).long(), persistent=False)
        for s in (1, 2, 3):
            setattr(self, f"w{s}a", nn.Parameter(_walsh_matrix(ba)))
            setattr(self, f"w{s}b", nn.Parameter(_walsh_matrix(bb)))
        self.d1 = nn.Parameter(torch.ones(n))
        self.d2 = nn.Parameter(torch.ones(n))
        self.b2 = nn.Parameter(torch.zeros(n))
        self.d3 = nn.Parameter(torch.ones(n))
        self.d4 = nn.Parameter(torch.full((n,), 0.02))
        self.cond_v = nn.Linear(d, HADA_COND_RANK, bias=False)     # Flax cond_v (d, 8)
        self.cond_u = nn.Linear(HADA_COND_RANK, n, bias=False)     # Flax cond_u (8, n)

    def forward(self, x):
        cond = 1 + self.cond_u(torch.softmax(self.cond_v(x), dim=-1))
        pad = self.n - self.d_model
        z = F.pad(x, (0, pad)) if pad else x
        z = _kron_apply(self.d1 * z, self.w1a, self.w1b)[..., self.p1]
        z = _kron_apply(F.silu(self.d2 * cond * z + self.b2), self.w2a, self.w2b)[..., self.p2]
        z = _kron_apply(self.d3 * z, self.w3a, self.w3b)
        return (self.d4 * z)[..., : self.d_model]


# ----------------------------------------------------------------------------- block
class Block(nn.Module):                                # A:640-678
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.norm0 = ZCRMSNorm(d)                       # Flax name ZCRMSNorm_0
        self.self_attn = MultiHeadAttention(cfg)
        self.post_attn_norm = ZCRMSNorm(d)
        self.attn_gate = nn.Parameter(torch.zeros(()))
        self.pre_hada_norm = ZCRMSNorm(d)
        self.hadamard_mlp = HadamardMLP(cfg)

    def forward(self, x, mask, rope, engram_kv=None, cap=None, p=""):
        if engram_kv is not None:                       # A:657-662 sigmoid relevance gate
            ek, ev = engram_kv
            alpha = torch.sigmoid((rms_unit(x) * rms_unit(ek)).sum(-1) / math.sqrt(self.d_model))
            inject = alpha[..., None] * ev
            _rec(cap, p + "engram_alpha", alpha)
            _rec(cap, p + "engram_inject", inject)
            x = x + inject
        _rec(cap, p + "block_in", x)
        skip = x
        x = self.norm0(x)
        _rec(cap, p + "norm0", x)
        x = self.self_attn(x, mask, rope, cap=cap, p=p + "attn/")
        x = self.post_attn_norm(x)
        _rec(cap, p + "post_attn_norm", x)
        x = skip + torch.sigmoid(self.attn_gate) * x
        _rec(cap, p + "x_mid", x)
        skip = x
        x = self.pre_hada_norm(x)
        _rec(cap, p + "pre_hada_norm", x)
        x = self.hadamard_mlp(x)
        _rec(cap, p + "mlp_out", x)
        out = skip + x
        _rec(cap, p + "block_out", out)
        return out


# ----------------------------------------------------------------------------- mHC layer
class MHCLayer(nn.Module):                             # A:712-730 advance() + A:785-799 params
    def __init__(self, cfg, layer):
        super().__init__()
        n, d = cfg.mhc_lanes, cfg.d_model
        self.n, self.d, self.layer = n, d, layer
        self.phi_pre = nn.Linear(n * d, n, bias=False)
        self.phi_post = nn.Linear(n * d, n, bias=False)
        self.phi_res = nn.Linear(n * d, n * n, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.b_res = nn.Parameter(4.0 * torch.eye(n))   # A:432-433
        self.a_pre = nn.Parameter(torch.full((), 0.01))
        self.a_post = nn.Parameter(torch.full((), 0.01))
        self.a_res = nn.Parameter(torch.full((), 0.01))
        lane = torch.eye(n)[layer % n]                  # A:786, 797-798 lane offsets
        self.register_buffer("pre_off", 8 * lane - 4, persistent=False)
        self.register_buffer("post_off", -4 * (1 - lane), persistent=False)
        self.block = Block(cfg)

    def forward(self, stream, mask, rope, engram_kv=None, cap=None):
        B, T, n, C = stream.shape
        p = f"layer{self.layer}/"
        _rec(cap, p + "lane_in", stream)
        xf = stream
        nx = rms_unit(stream.reshape(B, T, n * C))
        hpre = torch.sigmoid(self.a_pre * self.phi_pre(nx) + self.b_pre + self.pre_off)
        u = torch.einsum("btn,btnc->btc", hpre, xf)
        hpost = 2 * torch.sigmoid(self.a_post * self.phi_post(nx) + self.b_post + self.post_off)
        res_logits = self.a_res * self.phi_res(nx).reshape(B, T, n, n) + self.b_res
        hres = _sinkhorn(res_logits)
        _rec(cap, p + "nx", nx)
        _rec(cap, p + "hpre", hpre)
        _rec(cap, p + "u", u)
        _rec(cap, p + "hpost", hpost)
        _rec(cap, p + "res_logits", res_logits)
        _rec(cap, p + "hres", hres)
        y = self.block(u, mask, rope, engram_kv, cap=cap, p=p) - u
        _rec(cap, p + "y", y)
        out = torch.einsum("btij,btjc->btic", hres, xf) + hpost[..., None] * y[:, :, None, :]
        _rec(cap, p + "lane_out", out)
        _rec(cap, p + "hidden_mean", out.mean(2))
        return out


# ----------------------------------------------------------------------------- model
class SAN(nn.Module):                                  # A:973-1040 + Stack A:758-857
    def __init__(self, cfg: SANConfig):
        super().__init__()
        self.config = cfg
        d = cfg.d_model
        self.embedding = nn.Embedding(cfg.vocab_size, d)
        self.embed_scale = math.sqrt(d)
        # Tied unembed as a module so Dust can hook it as the `lm_head` site (input h cached,
        # logits as output). The weight IS embedding.weight (named_parameters lists it once).
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.engrams = nn.ModuleList([Engram(cfg, s) for s in range(len(cfg.engram_layers))])
        self.layers = nn.ModuleList([MHCLayer(cfg, l) for l in range(cfg.num_layers)])
        self.final_norm = ZCRMSNorm(d)
        self.sites = {layer: s for s, layer in enumerate(cfg.engram_layers)}
        self.init_weights()

    # -- init mirrors the Flax initialisers (A:18-23 and the per-param inits)
    @torch.no_grad()
    def init_weights(self):
        cfg = self.config
        resid = 0.02 / math.sqrt(2 * cfg.num_layers)
        nn.init.normal_(self.embedding.weight, std=0.02)
        for e in self.engrams:
            for tab in e.tables:
                nn.init.normal_(tab.weight, std=0.02)
            nn.init.normal_(e.key_proj.weight, std=0.02)
            nn.init.normal_(e.value_proj.weight, std=resid)
            e.taps.zero_(); e.taps[0] = 1.0
        for L in self.layers:
            for lin in (L.phi_pre, L.phi_post, L.phi_res):
                nn.init.normal_(lin.weight, std=0.02)
            L.b_pre.zero_(); L.b_post.zero_()
            L.b_res.copy_(4.0 * torch.eye(L.n))
            L.a_pre.fill_(0.01); L.a_post.fill_(0.01); L.a_res.fill_(0.01)
            blk = L.block
            blk.attn_gate.zero_()
            for nm in (blk.norm0, blk.post_attn_norm, blk.pre_hada_norm,
                       blk.self_attn.q_norm, blk.self_attn.k_norm):
                nm.scale.zero_()
            at = blk.self_attn
            for lin in (at.q_proj, at.k_proj, at.v_proj, at.gate_proj):
                nn.init.normal_(lin.weight, std=0.02)
            nn.init.normal_(at.out_proj.weight, std=resid)
            if at.n_taps:
                for t in (at.q_taps, at.k_taps, at.v_taps):
                    t.zero_(); t[0] = 1.0
            m = blk.hadamard_mlp
            for s in (1, 2, 3):
                getattr(m, f"w{s}a").copy_(_walsh_matrix(m.ba))
                getattr(m, f"w{s}b").copy_(_walsh_matrix(m.bb))
            m.d1.fill_(1.0); m.d2.fill_(1.0); m.b2.zero_(); m.d3.fill_(1.0); m.d4.fill_(0.02)
            nn.init.normal_(m.cond_v.weight, std=0.02)
            m.cond_u.weight.zero_()
        self.final_norm.scale.zero_()

    # -- pieces of the forward (AM:282-308)
    def _rope(self, T, device):
        qk_hd, _ = head_dims(self.config)
        return precompute_rope_freqs(qk_hd, T, self.config.rope_theta, device)

    def _engram_kv(self, tokens, mask, cap=None):      # A:997-1007
        if not self.engrams:
            return None
        cfg = self.config
        orders, heads, _ = engram_geometry(cfg)
        indices = engram_indices(tokens, orders, heads, cfg.engram_slots, cfg.engram_seed_heads)
        ngram_ok = torch.stack([_mask_diag(mask, o - 1) for o in orders for _ in range(heads)], dim=-1)
        tap_ok = torch.stack([_mask_diag(mask, j * max(orders)) for j in range(ENGRAM_CONV_TAPS)])
        _rec(cap, "engram_0/indices", indices)
        _rec(cap, "engram_0/ngram_ok", ngram_ok)
        _rec(cap, "engram_0/tap_ok", tap_ok)
        ngram_ok, tap_ok = ngram_ok.float(), tap_ok.float()
        return [e(indices, ngram_ok, tap_ok, cap=cap) for e in self.engrams]

    def hidden(self, idx, cap=None):
        """Stack output h (B,T,d) before the tied unembed (A:1016-1021, A:849-857)."""
        cfg = self.config
        B, T = idx.shape
        device = idx.device
        mask = make_causal_mask(T, device)
        emb = self.embedding(idx)
        _rec(cap, "embed_lookup", emb)
        x = emb * self.embed_scale
        _rec(cap, "x0", x)
        rope = self._rope(T, device)
        _rec(cap, "rope_cos", rope[0]); _rec(cap, "rope_sin", rope[1])
        _rec(cap, "mask_causal", mask)
        local_mask = None
        if cfg.sliding_window:                          # A:777-781
            pos = torch.arange(T, device=device)
            band = ((pos[:, None] - pos[None, :]) < cfg.sliding_window)[None, None]
            local_mask = mask & band
            _rec(cap, "mask_local", local_mask)
        ekv = self._engram_kv(idx, mask, cap=cap)

        stream = x[:, :, None, :].expand(B, T, cfg.mhc_lanes, cfg.d_model)   # A:800
        for l, layer in enumerate(self.layers):
            layer_mask = mask if local_mask is None or l in cfg.global_layers else local_mask
            s = self.sites.get(l)
            site_kv = ekv[s] if ekv is not None and s is not None else None
            stream = layer(stream, layer_mask, rope, site_kv, cap=cap)
        xm = stream.mean(2)
        _rec(cap, "final_mean", xm)
        h = self.final_norm(xm)
        _rec(cap, "final_norm", h); _rec(cap, "stack_out", h)
        return h

    def unembed(self, h):                               # tied head, no softcap (A:1030-1040)
        if self.config.out_vocab:                       # sliced head: no lm_head site
            return F.linear(h.float(), self.embedding.weight[: self.config.out_vocab])
        return self.lm_head(h.float())

    def forward(self, idx, targets=None, loss_reduction="mean", cap=None):
        logits = self.unembed(self.hidden(idx, cap=cap))
        _rec(cap, "logits", logits)
        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1, reduction=loss_reduction)
        return logits

    # -- loading the Flax reference ------------------------------------------------------
    @torch.no_grad()
    def load_flax(self, npz_path, prefix="param/", strict=True):
        """Map every Flax parameter from an npz written by flax_reference.py into this module.

        Dense kernels (in,out) are transposed; stacked (scan-axis) arrays are un-stacked per layer.
        Returns the list of npz keys consumed. With strict=True every `param/` key must be used
        and every module parameter must be set.
        """
        z = np.load(npz_path)
        src = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
        used = set()
        state = {}

        def take(key):
            used.add(key)
            return torch.from_numpy(np.ascontiguousarray(src[key], dtype=np.float32))

        state["embedding.weight"] = take("embedding/embedding")
        for s, e in enumerate(self.engrams):
            pre = f"engrams_{s}/"
            tables = take(pre + "embedding")                    # (tables, slots, sub)
            for i in range(tables.shape[0]):
                state[f"engrams.{s}.tables.{i}.weight"] = tables[i].contiguous()
            state[f"engrams.{s}.key_proj.weight"] = take(pre + "key_proj/kernel").t()
            state[f"engrams.{s}.value_proj.weight"] = take(pre + "value_proj/kernel").t()
            state[f"engrams.{s}.taps"] = take(pre + "taps")
        state["final_norm.scale"] = take("stack/final_norm/scale")

        BLK = "stack/layers/block/"
        stacked = {k: take(k) for k in src if k.startswith(BLK) or k.startswith("stack/mhc_")}
        for l, L in enumerate(self.layers):
            lp = {k[len(BLK):]: v[l] for k, v in stacked.items() if k.startswith(BLK)}
            hc = {k[len("stack/mhc_"):]: v[l] for k, v in stacked.items() if k.startswith("stack/mhc_")}
            t = f"layers.{l}."
            for nm in ("pre", "post", "res"):
                state[t + f"phi_{nm}.weight"] = hc[f"phi_{nm}"].t().contiguous()
                state[t + f"b_{nm}"] = hc[f"b_{nm}"]
                state[t + f"a_{nm}"] = hc[f"a_{nm}"]
            b = t + "block."
            state[b + "norm0.scale"] = lp["ZCRMSNorm_0/scale"]
            state[b + "post_attn_norm.scale"] = lp["post_attn_norm/scale"]
            state[b + "pre_hada_norm.scale"] = lp["pre_hada_norm/scale"]
            state[b + "attn_gate"] = lp["attn_gate"]
            a = b + "self_attn."
            for nm in ("q", "k", "v", "gate", "out"):
                state[a + f"{nm}_proj.weight"] = lp[f"self_attn/{nm}_proj/kernel"].t().contiguous()
            if L.block.self_attn.n_taps:
                for nm in ("q", "k", "v"):
                    state[a + f"{nm}_taps"] = lp[f"self_attn/{nm}_taps"]
            state[a + "q_norm.scale"] = lp["self_attn/q_norm/scale"]
            state[a + "k_norm.scale"] = lp["self_attn/k_norm/scale"]
            m = b + "hadamard_mlp."
            for nm in ("w1a", "w1b", "w2a", "w2b", "w3a", "w3b", "d1", "d2", "b2", "d3", "d4"):
                state[m + nm] = lp[f"hadamard_mlp/{nm}"]
            state[m + "cond_v.weight"] = lp["hadamard_mlp/cond_v"].t().contiguous()   # (8, d)
            state[m + "cond_u.weight"] = lp["hadamard_mlp/cond_u"].t().contiguous()   # (n, 8)

        unused = sorted(set(src) - used)
        if strict and unused:
            raise KeyError(f"unused Flax params: {unused}")
        own = dict(self.named_parameters())
        missing = sorted(set(own) - set(state))
        extra = sorted(set(state) - set(own))
        if strict and (missing or extra):
            raise KeyError(f"missing={missing} extra={extra}")
        for k, v in state.items():
            if own[k].shape != v.shape:
                raise ValueError(f"{k}: module {tuple(own[k].shape)} vs flax {tuple(v.shape)}")
            own[k].copy_(v)
        return sorted(used)

    def num_params(self, exclude_engram_tables=False):
        n = sum(p.numel() for p in self.parameters())
        if exclude_engram_tables:
            n -= sum(tab.weight.numel() for e in self.engrams for tab in e.tables)
        return n


__all__ = ["SAN", "SANConfig", "head_dims", "engram_geometry", "engram_indices",
           "make_causal_mask", "precompute_rope_freqs", "apply_rope"]
