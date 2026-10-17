"""Dust credit assignment for the PyTorch SAN (experiments/san/san_torch.py), following DESIGN.md §3-4.

Five operations (DESIGN §3.1):
  D  direct node perturbation: jitter a site at every token, reward = same-token loss drop, centered over
     the nrep draws of a chunk, estimate -(1/Kσ) Σ r a. Resumes from a cached point (R0 = the layer's
     lane stream, R1 = the hub O inside the block) instead of the embedding (DESIGN §4.1).
  L  local reward: jitter an interior site, recompute only the sub-module up to a site whose error was
     estimated by D, score <ĝ, Δy>. Antithetic (divisor 2σ) for the token-local kinds, one-sided for the
     attention kinds (as in dust.py); k/v scores are credited back over the attention window with γ^lag.
  R  exact weight-gradient reassembly of an op that is bilinear in (parameter, input).
  T  exact transpose through a map that is LINEAR in the activation inside one sub-module
     (conv taps, Kronecker mixers, permutations, padding, engram key/value projections, q/k/v/gate
     projections for the norm0 gain, the head matrix for the final_norm gain).
  No credit ever crosses a nonlinearity (SiLU, sigmoid, softmax, RMS-norm, Sinkhorn), attention, or a
  module/block boundary by algebra: those paths are D or L.

Sites (names used in the cache / error dicts; `@l` = layer index):
  D sites:  x0 (embedding output ·√d), rpre@l/rpost@l/rres@l (mHC router logits, 4/4/16),
            inject@l (engram ι = α·ev), hub@l (O = A ⊙ σ(z_g), the input of out_proj),
            rattn@l (σ(attn_gate)·post_attn_norm(o_p)), rmlp@l (Hadamard-MLP output).
  L sites:  q@l k@l v@l (post-conv projections), qn@l kn@l (post-QK-norm, pre-RoPE; only when gains are
            trained), zg@l (gate logits), op@l (out_proj output), h@l (pre-SiLU hidden),
            lc@l (cond_v logits, 8), ek@l (engram key).
  head:     logits (slab jitter on the cached logits, no softcap, max-subtracted LSE).

R/T scopes (each is exact local algebra on cached activations, see `reassemble`):
  * Linear sites: Σ_t g_t x_tᵀ.  Embedding/engram tables: scatter-add on the cached indices.
  * conv taps (q/k/v, engram value): ∇τ_j = Σ g[t] x[t-jδ] m_j[t];  T: g_x[t] = Σ_j τ_j g[t+jδ].
  * Kronecker: z' = Aᵀ Z B → ∇A = Σ Z B Gᵀ, ∇B = Σ Zᵀ A G, T: g_Z = A G Bᵀ (DESIGN §3.4.1).
  * diagonals / bias / scalar gates: elementwise products with the cached factor (DESIGN §3.4.2).
  * MLP chain from ĝ_rmlp (D): d4 ← crop/pad ← Kron3 ← d3 ← unperm p2 ← Kron2, input silu(h) cached:
    linear in the activation, no nonlinearity in scope.
  * MLP chain from ĝ_h (L): h = d2 ⊙ (1 + cond_u p) ⊙ Kron1(d1 ⊙ pad x_n)[p1] + b2 with p and x_n cached:
    gives b2, d2, cond_u, w1a/b, d1 (and the pre_hada_norm gain via T through d1/Kron1/pad and cond_v).
  * norm0 gain: T through the four projections of xa (linear), summed, times the cached unit vector.
  * final_norm gain: T through the tied head (linear), times the cached unit vector.
  * engram: g_ev = α ĝ_ι (swap), T through the dilated conv and W_v / W_k, scatter-add per table.
  * mHC: ∇Φ = a Σ nx ĝᵀ, ∇b = Σ ĝ, ∇a = Σ <ĝ, nx Φ>; rres noise is double-centered (Sinkhorn null space).
    The last layer's rres error is exactly zero (column-stochastic Sinkhorn + lane mean) and is not drawn.
Gradients are for the SUMMED token loss; `step` divides by the number of valid tokens (like dust.py).
"""
from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, 'dust')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from dust import DUST  # noqa: E402
from san_torch import (  # noqa: E402
    SAN, SANConfig, ENGRAM_CONV_TAPS, head_dims, engram_geometry, engram_indices, make_causal_mask,
    precompute_rope_freqs, apply_rope, _shift_right, _mask_diag, _sinkhorn, _kron_apply,
)

__all__ = ['DUSTSAN', 'SANRecipe', 'small_recipe', 'group_of', 'DEFAULT_SIGMA']


# ----------------------------------------------------------------------------- recipe
DEFAULT_SIGMA = dict(
    writer=0.2,        # × RMS(block input u)         rattn / rmlp / inject
    hub_shallow=0.2,   # × RMS(O), layers < L/2
    hub_deep=0.4,      # × RMS(O), layers >= L/2
    embedding=0.2,     # × RMS(x0)
    router=0.2,        # absolute, on the mHC logits. 0.5 over-estimated the res/post logit errors by up to
                       # 1.48x / 1.10x (Sinkhorn exp curvature; beta vs autograd, test 5); 0.2 gives <= 1.12x
    local=0.05,        # × RMS(site) for every L site
    head=0.05,         # absolute, on the logits
)
# DESIGN §4.5 profiles at P=256 (direct draws per layer); other depths are interpolated.
PROFILES_256 = {
    8: dict(writers=[52, 44, 22, 14, 8, 6, 2, 2], hubs=[12, 10, 8, 4, 4, 4, 4, 4], routers=[10, 8, 6, 4, 4, 4, 2, 2]),
    4: dict(writers=[80, 44, 16, 10], hubs=[16, 14, 10, 10], routers=[14, 12, 8, 6]),
}
# DESIGN §4.5 starting point was q2 k12 v20 gate32 op8 h16 lc4 ek8 (qn/kn 2). The cosine diagnostic
# (test 3 variants, tiny config) showed the kinds reached through a second L stage (out_proj, the
# h-derived MLP groups, QK-norm gains) gain 0.1-0.3 in cosine from x2-x4 local draws at a few percent of
# the step cost, so they are raised here. gate stays at 32 (its per-channel estimate is already ~1).
LOCAL_256 = dict(q=4, k=24, v=40, gate=32, op=32, h=64, lc=16, ek=32, qn=8, kn=24)
GAIN_PARAMS = ('norm0.scale', 'post_attn_norm.scale', 'pre_hada_norm.scale', 'q_norm.scale', 'k_norm.scale',
               'final_norm.scale')


@dataclass
class SANRecipe:
    """Draws per update. Lists have one entry per layer; `local` is per layer and per kind."""
    writers: list          # D: rattn + rmlp (+ inject) jointly, resume R0
    hubs: list             # D: hub O alone, resume R1
    routers: list          # D: the 24 mHC logits, resume R0
    embedding: int         # D: x0, full forward
    head: int              # slab draws on the cached logits
    local: dict            # q k v gate op h lc ek qn kn
    nrep: int              # draws per forward (batch repeated nrep times)
    lr: float = 0.1
    momentum: float = 0.9
    gamma: float = 0.98    # k/v credit decay per token of lag
    sigma: dict = field(default_factory=lambda: dict(DEFAULT_SIGMA))
    unbias: bool = True    # multiply centered estimates by nrep/(nrep-1) (head: B/(B-1)), DESIGN §3.1
    train_gains: bool = False  # ZC-RMSNorm gains (frozen until M3e in DESIGN §3.3)
    slab: int = 256        # head slab width
    # Noise projection for the Sinkhorn (res) logits. 'row': project off row offsets only (the exactly
    # invariant directions; unbiased). 'double': also project off column offsets as DESIGN §3.4.4 says;
    # the 20-sweep Sinkhorn is NOT column-invariant at this init (bias ceiling 0.83-1.0 per layer in
    # test 1) but the 7/16 variance reduction wins at P<=1024 (a_res cosine 0.93 vs 0.84 at P=1024).
    res_projection: str = 'double'


def _profile(L, key):
    if L in PROFILES_256:
        return list(PROFILES_256[L][key])
    base = np.array(PROFILES_256[8][key], dtype=float)
    xq = np.linspace(0, 1, L) if L > 1 else np.array([0.0])
    v = np.interp(xq, np.linspace(0, 1, 8), base)
    return list(v * base.sum() / v.sum())


def small_recipe(cfg, population, nrep=None, slab=256, **overrides):
    """DESIGN §4.5 allocation scaled to `population` direct draws and the model depth."""
    L = cfg.num_layers
    nrep = nrep or (2 if population <= 256 else 4)
    scale = population / 256

    def rounded(v):
        return max(nrep, int(round(v * scale / nrep)) * nrep)

    writers = [rounded(v) for v in _profile(L, 'writers')]
    hubs = [rounded(v) for v in _profile(L, 'hubs')]
    routers = [rounded(v) for v in _profile(L, 'routers')]
    slabs = cfg.vocab_size // slab
    unit = nrep * slabs
    head = max(unit, int(math.ceil(4 * population * cfg.vocab_size / 4096 / unit)) * unit)
    local = {k: rounded(v) for k, v in LOCAL_256.items()}
    return SANRecipe(writers, hubs, routers, rounded(16), head, local, nrep, slab=slab, **overrides)


def group_of(name):
    """Parameter name -> group label (layer / engram-site / table indices stripped)."""
    name = re.sub(r'^layers\.\d+\.', '', name)
    name = re.sub(r'^engrams\.\d+\.', 'engram.', name)
    name = re.sub(r'tables\.\d+\.weight', 'tables', name)
    name = name.replace('block.self_attn.', '').replace('block.hadamard_mlp.', 'mlp.').replace('block.', '')
    return name[:-len('.weight')] if name.endswith('.weight') else name


# ----------------------------------------------------------------------------- dtype-preserving helpers
def _rms_unit(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _zc_norm(mod, x):
    """ZCRMSNorm forward; also returns the unit vector x/rms (the factor of the gain gradient)."""
    unit = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + mod.epsilon)
    return (1 + mod.scale) * unit, unit


def _shift_left(x, off):
    if off == 0:
        return x
    return F.pad(x[:, off:], (0, 0) * (x.ndim - 2) + (0, off))


def _unperm(g, p):
    """Transpose of y = z[..., p]."""
    out = torch.empty_like(g)
    out[..., p] = g
    return out


def _kron_grads(z, a, b, g):
    """z' = Aᵀ Z B on Z = z.reshape(ba, bb). Returns (∇A, ∇B) given the input z and output error g."""
    Z, G = z.reshape(-1, a.shape[0], b.shape[0]), g.reshape(-1, a.shape[0], b.shape[0])
    return torch.einsum('tij,jl,tkl->ik', Z, b, G), torch.einsum('tij,ik,tkl->jl', Z, a, G)


def _kron_T(g, a, b):
    """Input error of z' = Aᵀ Z B: g_Z = A G Bᵀ."""
    G = g.reshape(-1, a.shape[0], b.shape[0])
    return torch.einsum('ik,tkl,jl->tij', a, G, b).reshape(g.shape)


def _rms(t):
    return t.detach().float().pow(2).mean().sqrt().item()


# ----------------------------------------------------------------------------- the estimator
class DUSTSAN(DUST):
    """Dust for SAN. Reuses DUST.noise/autocast/close; everything else is SAN-specific.

    The forward is re-implemented functionally (`run`) on top of the model's modules so that every site
    of DESIGN §3.2 can be captured and jittered, and so that draws can resume from a cached point.
    `run` with no jitter reproduces `model(idx, targets, 'none')` (checked by test_dust_san.py).
    """
    ATTN_KINDS = ('q', 'k', 'v', 'qn', 'kn')

    def __init__(self, model, settings, seed=42):
        self.model, self.settings, self.world = model, settings, 1
        self.cfg = cfg = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.generator = torch.Generator(self.device).manual_seed(seed + 3)
        self.cache, self.jitter, self.sites, self.hooks = {}, {}, set(), []
        self.capturing = False
        self._geometry = {}
        if cfg.out_vocab:
            raise ValueError('out_vocab (sliced head) is not supported: the tied lm_head site is needed')
        if model.lm_head.weight is not model.embedding.weight:
            pass  # untied is allowed (reassemble then returns both matrices)
        r = settings
        L = cfg.num_layers
        if not (len(r.writers) == len(r.hubs) == len(r.routers) == L):
            raise ValueError('Recipe lists must have one entry per layer')
        counts = list(r.writers) + list(r.hubs) + list(r.routers) + [r.embedding] + list(r.local.values())
        if any(k % r.nrep for k in counts):
            raise ValueError('Every draw count must be a multiple of nrep')
        slabs = cfg.vocab_size // r.slab
        if cfg.vocab_size % r.slab or r.head % (r.nrep * slabs):
            raise ValueError('Head draws must visit each slab equally')

    # ------------------------------------------------------------------ site API
    def site(self, name, y):
        if self.capturing:
            self.cache[name] = y
            self.sites.add(name)
            if y.requires_grad:
                y.retain_grad()
        j = self.jitter.get(name)
        return y if j is None else y + j.reshape(y.shape).to(y.dtype)

    def keep(self, name, y):
        if self.capturing:
            self.cache[name] = y

    def rep(self, t, rows):
        return t if t.shape[0] == rows else t.repeat(rows // t.shape[0], *([1] * (t.ndim - 1)))

    def window(self, l):
        cfg = self.cfg
        return self.length if not cfg.sliding_window or l in cfg.global_layers else cfg.sliding_window

    def geometry(self, T):
        """Causal / sliding masks per layer, per-layer conv tap masks and RoPE tables, cached per T."""
        if T in self._geometry:
            return self._geometry[T]
        cfg, dev = self.cfg, self.device
        mask = make_causal_mask(T, dev)
        local = None
        if cfg.sliding_window:
            pos = torch.arange(T, device=dev)
            local = mask & ((pos[:, None] - pos[None, :]) < cfg.sliding_window)[None, None]
        masks = [mask if local is None or l in cfg.global_layers else local for l in range(cfg.num_layers)]
        n_taps = cfg.qkv_conv_taps
        tap_oks = [[None] + [_mask_diag(m, j)[..., None].to(self.dtype) for j in range(1, n_taps)] for m in masks]
        qk_hd, _ = head_dims(cfg)
        cos, sin = precompute_rope_freqs(qk_hd, T, cfg.rope_theta, dev)
        geo = dict(mask=mask, masks=masks, tap_oks=tap_oks, rope=(cos.to(self.dtype), sin.to(self.dtype)))
        self._geometry[T] = geo
        return geo

    # ------------------------------------------------------------------ functional forward
    def engram_kv(self, idx, mask):
        cfg, m = self.cfg, self.model
        if not m.engrams:
            return
        R, T = idx.shape
        orders, heads, _ = engram_geometry(cfg)
        indices = engram_indices(idx.cpu(), orders, heads, cfg.engram_slots, cfg.engram_seed_heads).to(idx.device)
        ngram_ok = torch.stack([_mask_diag(mask, o - 1) for o in orders for _ in range(heads)], -1).to(self.dtype)
        tap_ok = torch.stack([_mask_diag(mask, j * max(orders)) for j in range(ENGRAM_CONV_TAPS)]).to(self.dtype)
        self.keep('eng_idx', indices)          # (R,T,tables)
        self.keep('eng_ngram_ok', ngram_ok)    # (1,T,tables)
        self.keep('eng_tap_ok', tap_ok)        # (taps,1,T)
        for s, eng in enumerate(m.engrams):
            l = cfg.engram_layers[s]
            fetched = torch.stack([tab(indices[..., i]) for i, tab in enumerate(eng.tables)], 2) * ngram_ok[..., None]
            e = fetched.reshape(R, T, eng.num_tables * eng.sub_dim)
            ek = self.site(f'ek@{l}', eng.key_proj(e))
            vpre = eng.value_proj(e)
            ev = sum(eng.taps[j] * _shift_right(vpre, j * eng.dilation) * tap_ok[j][..., None]
                     for j in range(ENGRAM_CONV_TAPS))
            self.keep(f'e@{l}', e)
            self.keep(f'vpre@{l}', vpre)
            self.keep(f'ev@{l}', ev)
            self.keep(f'ek_unit@{l}', _rms_unit(ek))

    def conv(self, z, taps, tap_ok):
        return sum(taps[j] * (z if j == 0 else _shift_right(z, j) * tap_ok[j]) for j in range(taps.shape[0]))

    def attend(self, q, k, v, mask):
        """q (R,H,T,qk), k (R,KV,T,qk), v (R,KV,T,vh) -> (R,T,H,vh). Exactly SAN's path (GQA by repeat)."""
        H, KV, qk = q.shape[1], k.shape[1], q.shape[-1]
        if H // KV > 1:
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
        if self.cfg.attn_impl == 'sdpa':
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0 / math.sqrt(qk))
        else:
            w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(qk)
            w = torch.softmax(w.masked_fill(~mask, torch.finfo(w.dtype).min), dim=-1)
            out = torch.matmul(w, v)
        return out.transpose(1, 2)

    def attention(self, l, qc, kc, vc, mask, rope):
        at = self.model.layers[l].block.self_attn
        R, T, _ = qc.shape
        H, KV, qk, vh = at.H, at.KV, at.qk_hd, at.v_hd
        q = qc.reshape(R, T, H, qk).transpose(1, 2)
        k = kc.reshape(R, T, KV, qk).transpose(1, 2)
        v = vc.reshape(R, T, KV, vh).transpose(1, 2)
        qn, q_unit = _zc_norm(at.q_norm, q)
        kn, k_unit = _zc_norm(at.k_norm, k)
        self.keep(f'q_unit@{l}', q_unit)
        self.keep(f'k_unit@{l}', k_unit)
        qn, kn = self.site(f'qn@{l}', qn), self.site(f'kn@{l}', kn)
        qr, kr = apply_rope(qn, *rope), apply_rope(kn, *rope)
        self.keep(f'qr@{l}', qr)
        self.keep(f'kr@{l}', kr)
        self.keep(f'vh@{l}', v)
        return self.attend(qr, kr, v, mask).reshape(R, T, H * vh)

    def block(self, l, u, mask, rope, tap_ok):
        m, C = self.model, self.cache
        blk = m.layers[l].block
        at = blk.self_attn
        R, T, d = u.shape
        x = u
        if l in m.sites:
            u_unit = _rms_unit(u)
            alpha = torch.sigmoid((u_unit * self.rep(C[f'ek_unit@{l}'], R)).sum(-1) / math.sqrt(d))
            self.keep(f'u_unit@{l}', u_unit)
            self.keep(f'alpha@{l}', alpha)
            x = u + self.site(f'inject@{l}', alpha[..., None] * self.rep(C[f'ev@{l}'], R))
        self.keep(f'xblk@{l}', x)
        xa, x_unit = _zc_norm(blk.norm0, x)
        self.keep(f'xa@{l}', xa)
        self.keep(f'x_unit@{l}', x_unit)
        q_raw, k_raw, v_raw, zg = at.q_proj(xa), at.k_proj(xa), at.v_proj(xa), at.gate_proj(xa)
        self.keep(f'qraw@{l}', q_raw)
        self.keep(f'kraw@{l}', k_raw)
        self.keep(f'vraw@{l}', v_raw)
        if at.n_taps:
            q_raw, k_raw, v_raw = (self.conv(z, t, tap_ok) for z, t in
                                   ((q_raw, at.q_taps), (k_raw, at.k_taps), (v_raw, at.v_taps)))
        qc, kc, vc = self.site(f'q@{l}', q_raw), self.site(f'k@{l}', k_raw), self.site(f'v@{l}', v_raw)
        A = self.attention(l, qc, kc, vc, mask, rope)
        zg = self.site(f'zg@{l}', zg)
        sg = torch.sigmoid(zg)
        self.keep(f'A@{l}', A)
        self.keep(f'sg@{l}', sg)
        O = self.site(f'hub@{l}', A * sg)
        return self.block_tail(l, O, x)

    def block_tail(self, l, O, x):
        blk = self.model.layers[l].block
        op = self.site(f'op@{l}', blk.self_attn.out_proj(O))
        nattn, op_unit = _zc_norm(blk.post_attn_norm, op)
        self.keep(f'nattn@{l}', nattn)
        self.keep(f'op_unit@{l}', op_unit)
        rattn = self.site(f'rattn@{l}', torch.sigmoid(blk.attn_gate) * nattn)
        xmid = x + rattn
        xn, xmid_unit = _zc_norm(blk.pre_hada_norm, xmid)
        self.keep(f'xn@{l}', xn)
        self.keep(f'xmid_unit@{l}', xmid_unit)
        return xmid + self.mlp(l, xn)

    def mlp(self, l, xn):
        mm = self.model.layers[l].block.hadamard_mlp
        lc = self.site(f'lc@{l}', mm.cond_v(xn))
        p = torch.softmax(lc, dim=-1)
        self.keep(f'p@{l}', p)
        pad = mm.n - mm.d_model
        xpad = F.pad(xn, (0, pad)) if pad else xn
        s1 = mm.d1 * xpad
        z1p = _kron_apply(s1, mm.w1a, mm.w1b)[..., mm.p1]
        self.keep(f'xpad@{l}', xpad)
        self.keep(f's1@{l}', s1)
        self.keep(f'z1p@{l}', z1p)
        return self.mlp_from_p(l, p, z1p)

    def mlp_from_p(self, l, p, z1p):
        mm = self.model.layers[l].block.hadamard_mlp
        cond = 1 + mm.cond_u(p)
        self.keep(f'cond@{l}', cond)
        h = self.site(f'h@{l}', mm.d2 * cond * z1p + mm.b2)
        return self.mlp_tail(l, h)

    def mlp_tail(self, l, h):
        mm = self.model.layers[l].block.hadamard_mlp
        sh = F.silu(h)
        z2p = _kron_apply(sh, mm.w2a, mm.w2b)[..., mm.p2]
        s3 = mm.d3 * z2p
        z3 = _kron_apply(s3, mm.w3a, mm.w3b)
        self.keep(f'sh@{l}', sh)
        self.keep(f'z2p@{l}', z2p)
        self.keep(f's3@{l}', s3)
        self.keep(f'z3@{l}', z3)
        return self.site(f'rmlp@{l}', (mm.d4 * z3)[..., :mm.d_model])

    def lane_write(self, hres, stream, hpost, y):
        return torch.einsum('btij,btjc->btic', hres, stream) + hpost[..., None] * y[:, :, None, :]

    def layer(self, l, stream, geo):
        L = self.model.layers[l]
        R, T, n, C = stream.shape
        self.keep(f'stream@{l}', stream)
        nx = _rms_unit(stream.reshape(R, T, n * C))
        self.keep(f'nx@{l}', nx)
        phi_pre, phi_post, phi_res = L.phi_pre(nx), L.phi_post(nx), L.phi_res(nx)
        self.keep(f'phipre@{l}', phi_pre)
        self.keep(f'phipost@{l}', phi_post)
        self.keep(f'phires@{l}', phi_res)
        lpre = self.site(f'rpre@{l}', L.a_pre * phi_pre + L.b_pre + L.pre_off)
        lpost = self.site(f'rpost@{l}', L.a_post * phi_post + L.b_post + L.post_off)
        lres = self.site(f'rres@{l}', L.a_res * phi_res + L.b_res.reshape(-1)).reshape(R, T, n, n)
        hpre, hpost, hres = torch.sigmoid(lpre), 2 * torch.sigmoid(lpost), _sinkhorn(lres)
        self.keep(f'hpre@{l}', hpre)
        self.keep(f'hpost@{l}', hpost)
        self.keep(f'hres@{l}', hres)
        u = torch.einsum('btn,btnc->btc', hpre, stream)
        self.keep(f'u@{l}', u)
        out = self.block(l, u, geo['masks'][l], geo['rope'], geo['tap_oks'][l])
        return self.lane_write(hres, stream, hpost, out - u)

    def run(self, idx, targets=None, start=None):
        """Full forward (start=None), or resumed from ('R0', l, stream) / ('R1', l, O). Per-token loss."""
        cfg, m, C = self.cfg, self.model, self.cache
        R, T = idx.shape
        geo = self.geometry(T)
        if self.capturing:
            self.keep('tokens', idx)
            self.engram_kv(idx, geo['mask'])
        if start is None:
            x0 = self.site('x0', m.embedding(idx) * m.embed_scale)
            stream, l0 = x0[:, :, None, :].expand(R, T, cfg.mhc_lanes, cfg.d_model), 0
        elif start[0] == 'R0':
            l0, stream = start[1], start[2]
        else:
            l0, O = start[1], start[2]
            out = self.block_tail(l0, self.site(f'hub@{l0}', O), self.rep(C[f'xblk@{l0}'], R))
            stream = self.lane_write(self.rep(C[f'hres@{l0}'], R), self.rep(C[f'stream@{l0}'], R),
                                     self.rep(C[f'hpost@{l0}'], R), out - self.rep(C[f'u@{l0}'], R))
            l0 += 1
        for l in range(l0, cfg.num_layers):
            stream = self.layer(l, stream, geo)
        xm = stream.mean(2)
        h, h_unit = _zc_norm(m.final_norm, xm)
        self.keep('h', h)
        self.keep('h_unit', h_unit)
        logits = self.site('logits', m.lm_head(h))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                               ignore_index=-1, reduction='none').view(R, T)

    def losses(self, x, y, resume=None):
        C, R = self.cache, x.shape[0]
        start = None
        if resume is not None:
            kind, l = resume
            start = (kind, l, self.rep(C[f'stream@{l}' if kind == 'R0' else f'hub@{l}'], R))
        with self.autocast():
            return self.run(x, y, start).float()

    def capture(self, x, y):
        self.x, self.y = x, y
        self.batch, self.length = x.shape
        self.cache, self.sites = {}, set()
        self.capturing = True
        try:
            self.clean_loss = self.losses(x, y)
        finally:
            self.capturing = False

    # ------------------------------------------------------------------ σ per site (DESIGN §3.5)
    def sigma_of(self, site):
        s, C = self.settings.sigma, self.cache
        kind, _, l = site.partition('@')
        if kind in ('rattn', 'rmlp', 'inject'):
            return s['writer'] * _rms(C[f'u@{l}'])
        if kind == 'hub':
            return (s['hub_shallow'] if int(l) < self.cfg.num_layers // 2 else s['hub_deep']) * _rms(C[site])
        if kind == 'x0':
            return s['embedding'] * _rms(C['x0'])
        if kind in ('rpre', 'rpost', 'rres'):
            return s['router']
        return s['local'] * _rms(C[site])

    # ------------------------------------------------------------------ D
    def direct_errors(self, sites, draws, sigma=None, resume=None):
        """Same-token loss-drop rewards, centered across each chunk of nrep draws; -(1/Kσ) Σ r a."""
        n, B, T = self.settings.nrep, self.batch, self.length
        x, y = self.x.repeat(n, 1), self.y.repeat(n, 1)
        sigma = sigma if isinstance(sigma, dict) else {s: (sigma or self.sigma_of(s)) for s in sites}
        width = {s: self.cache[s].shape[-1] for s in sites}
        errors = {s: torch.zeros(B, T, width[s], device=self.device, dtype=torch.float32) for s in sites}
        lanes = self.cfg.mhc_lanes
        for _ in range(draws // n):
            noise = {}
            for s in sites:
                a = self.noise(n * B, T, width[s])
                if s.startswith('rres') and self.settings.res_projection != 'none':
                    # Sinkhorn null space. The 20-sweep Sinkhorn starts with a row normalisation, so it is
                    # exactly invariant to M + r1ᵀ (the true error has zero row sums, test 1). Column
                    # offsets are only removed in the limit: from b_res = 4I each sweep contracts them by
                    # ~5%, so 'double' (DESIGN §3.4.4) also drops a real component (see SANRecipe).
                    a = a.view(n * B, T, lanes, lanes)
                    a = a - a.mean(-1, keepdim=True)
                    if self.settings.res_projection == 'double':
                        a = a - a.mean(-2, keepdim=True)   # (row means are already zero)
                    a = a.reshape(n * B, T, lanes * lanes)
                noise[s] = a
            self.jitter = {s: sigma[s] * a for s, a in noise.items()}
            try:
                perturbed = self.losses(x, y, resume).view(n, B, T)
            finally:
                self.jitter = {}
            reward = self.clean_loss.unsqueeze(0) - perturbed
            if n > 1:
                reward = reward - reward.mean(0, keepdim=True)
            for s, a in noise.items():
                errors[s] -= torch.einsum('nbt,nbtd->btd', reward.to(a.dtype), a.view(n, B, T, -1)).float() / sigma[s]
        unbias = n / (n - 1) if (self.settings.unbias and n > 1) else 1.0
        return {s: e * (unbias / draws) for s, e in errors.items()}

    # ------------------------------------------------------------------ head (no softcap)
    def head_error(self, draws, sigma=None):
        """Jitter one slab of the cached logits per chunk; CE from the cached log-sum-exp of the other slabs."""
        n, b, t = self.settings.nrep, self.batch, self.length
        sigma = sigma or self.settings.sigma['head']
        logits = self.cache['logits'].detach().float()
        V, slab = logits.shape[-1], self.settings.slab
        slabs = V // slab
        M = torch.logsumexp(logits.view(b, t, slabs, slab), -1)                       # (b,t,slabs)
        rest = torch.stack([torch.logsumexp(torch.cat([M[..., :k], M[..., k + 1:]], -1), -1)
                            for k in range(slabs)], -1) if slabs > 1 else torch.full_like(M, -float('inf'))
        target = self.y.clamp(min=0)
        clean_target = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        clean = torch.logsumexp(logits, -1) - clean_target
        target_rep, clean_target_rep = target.repeat(n, 1), clean_target.repeat(n, 1)
        valid = (self.y != -1).unsqueeze(0)
        error = torch.zeros_like(logits)
        for chunk in range(draws // n):
            k = chunk % slabs
            lo = k * slab
            a = self.noise(n * b, t, slab, dtype=torch.float32)
            changed = logits[..., lo:lo + slab].repeat(n, 1, 1) + sigma * a
            logZ = torch.logaddexp(rest[..., k].repeat(n, 1), torch.logsumexp(changed, -1))
            in_slab = (target_rep >= lo) & (target_rep < lo + slab)
            picked = changed.gather(-1, (target_rep - lo).clamp(0, slab - 1).unsqueeze(-1)).squeeze(-1)
            loss = (logZ - torch.where(in_slab, picked, clean_target_rep)).view(n, b, t)
            reward = torch.where(valid, clean.unsqueeze(0) - loss, torch.zeros_like(loss))
            if b > 1:
                reward = reward - reward.mean(1, keepdim=True)
            error[..., lo:lo + slab] -= torch.einsum('nbt,nbtd->btd', reward / sigma, a.view(n, b, t, slab))
        unbias = b / (b - 1) if (self.settings.unbias and b > 1) else 1.0
        return error * (unbias / (draws // slabs))

    # ------------------------------------------------------------------ L: attention internals
    def local_attention(self, kind, draws, targets):
        """q/k/v at the post-conv sites, qn/kn after the QK-norm. `targets[l]` = ĝ_A (B,T,H·vh).

        Recompute exactly SAN's order: ZC-RMSNorm(gain) -> half-split RoPE -> GQA repeat -> softmax.
        q kinds keep their own token's score; k/v kinds sum the scores of the q-heads in the kv group and
        credit later tokens inside the window with γ^lag (DESIGN §3.4.5).
        """
        cfg, C, n, B, T = self.cfg, self.cache, self.settings.nrep, self.batch, self.length
        geo = self.geometry(T)
        rope = geo['rope']
        pos = torch.arange(T, device=self.device)
        lag = pos[None, :] - pos[:, None]                      # [jitter position t, output position s]
        errors = {}
        for l in range(cfg.num_layers):
            at = self.model.layers[l].block.self_attn
            H, KV, qk, vh = at.H, at.KV, at.qk_hd, at.v_hd
            name = f'{kind}@{l}'
            base, sigma = C[name].detach(), self.sigma_of(name)
            heads, dim = (H, qk) if kind in ('q', 'qn') else (KV, qk) if kind in ('k', 'kn') else (KV, vh)
            rows = n * B
            qr, kr, v = (self.rep(C[f'{k}@{l}'].detach(), rows) for k in ('qr', 'kr', 'vh'))
            A = self.rep(C[f'A@{l}'].detach().view(B, T, H, vh), rows)
            gA = targets[l].view(B, T, H, vh).to(self.dtype)
            mask = geo['masks'][l]
            credit = ((lag >= 0) & (lag < self.window(l))).to(self.dtype) * self.settings.gamma ** lag.clamp(min=0)
            est = torch.zeros(B, T, heads, dim, device=self.device, dtype=torch.float32)
            for _ in range(draws // n):
                a = self.noise(n, B, T, heads, dim)
                if kind in ('q', 'k', 'v'):
                    pert = (base.view(B, T, heads * dim).unsqueeze(0) + sigma * a.view(n, B, T, -1)).view(rows, T, heads, dim)
                    pert = pert.transpose(1, 2)                                       # (rows, heads, T, dim)
                else:
                    pert = (base.unsqueeze(0) + sigma * a.permute(0, 1, 3, 2, 4)).view(rows, heads, T, dim)
                if kind == 'q':
                    out = self.attend(apply_rope(_zc_norm(at.q_norm, pert)[0], *rope), kr, v, mask) - A
                elif kind == 'k':
                    out = self.attend(qr, apply_rope(_zc_norm(at.k_norm, pert)[0], *rope), v, mask) - A
                elif kind == 'v':   # linear in v: no baseline
                    out = self.attend(qr, kr, (sigma * a.view(n, B, T, heads, dim)).view(rows, T, heads, dim).transpose(1, 2), mask)
                elif kind == 'qn':
                    out = self.attend(apply_rope(pert, *rope), kr, v, mask) - A
                else:
                    out = self.attend(qr, apply_rope(pert, *rope), v, mask) - A
                score = torch.einsum('bthd,nbthd->nbth', gA, out.reshape(n, B, T, H, vh))
                if heads == KV and H != KV:
                    score = score.view(n, B, T, KV, H // KV).sum(-1)
                if kind in ('k', 'v', 'kn'):
                    score = torch.einsum('nbsg,ts->nbtg', score, credit)
                est += torch.einsum('nbth,nbthd->bthd', score.float(), a.float()) / sigma
            est = est / draws
            errors[name] = est.reshape(B, T, heads * dim) if kind in ('q', 'k', 'v') else est.permute(0, 2, 1, 3).contiguous()
        return errors

    # ------------------------------------------------------------------ L: token-local antithetic kinds
    def _antithetic(self, layers, site_of, score_fn, draws, per_channel=False):
        """ĝ_u = (1/(K·2σ)) Σ (s(u+σa) − s(u−σa)) a, with s the per-token score (or per channel)."""
        n, B, T = self.settings.nrep, self.batch, self.length
        errors = {}
        for l in layers:
            name = site_of(l)
            base, sigma = self.cache[name].detach(), self.sigma_of(name)
            est = torch.zeros_like(base, dtype=torch.float32)
            for _ in range(draws // n):
                a = self.noise(n, *base.shape)
                plus = score_fn(l, (base.unsqueeze(0) + sigma * a).view(n * B, *base.shape[1:]))
                minus = score_fn(l, (base.unsqueeze(0) - sigma * a).view(n * B, *base.shape[1:]))
                s = (plus - minus).float()
                if per_channel:
                    est += (s.view(n, *base.shape) * a.float()).sum(0) / (2 * sigma)
                else:
                    est += torch.einsum('nbt,nbtw->btw', s.view(n, B, T), a.float().view(n, B, T, -1)).view(base.shape) / (2 * sigma)
            errors[name] = est / draws
        return errors

    def local_gate(self, draws, targets):
        """ΔO = A ⊙ (σ(z+σa) − σ(z−σa)), scored per channel against ĝ_O (the gate is elementwise)."""
        C, B = self.cache, self.batch

        def score(l, zg):
            rows = zg.shape[0]
            return self.rep(targets[l].to(self.dtype), rows) * self.rep(C[f'A@{l}'].detach(), rows) * torch.sigmoid(zg)
        return self._antithetic(range(self.cfg.num_layers), lambda l: f'zg@{l}', score, draws, per_channel=True)

    def local_op(self, draws, targets):
        """o_p -> post_attn_norm -> σ(attn_gate), scored against ĝ_rattn, token-local."""
        def score(l, op):
            blk = self.model.layers[l].block
            r = torch.sigmoid(blk.attn_gate) * _zc_norm(blk.post_attn_norm, op)[0]
            return (self.rep(targets[l].to(self.dtype), op.shape[0]) * r).sum(-1)
        return self._antithetic(range(self.cfg.num_layers), lambda l: f'op@{l}', score, draws)

    def local_h(self, draws, targets):
        """h -> silu -> Kron2 -> p2 -> d3 -> Kron3 -> d4 -> crop, scored against ĝ_rmlp, token-local."""
        def score(l, h):
            return (self.rep(targets[l].to(self.dtype), h.shape[0]) * self.mlp_tail(l, h)).sum(-1)
        return self._antithetic(range(self.cfg.num_layers), lambda l: f'h@{l}', score, draws)

    def local_lc(self, draws, targets):
        """cond_v logits -> softmax -> cond_u -> h -> MLP tail, scored against ĝ_rmlp, token-local."""
        def score(l, lc):
            rows = lc.shape[0]
            r = self.mlp_from_p(l, torch.softmax(lc, -1), self.rep(self.cache[f'z1p@{l}'].detach(), rows))
            return (self.rep(targets[l].to(self.dtype), rows) * r).sum(-1)
        return self._antithetic(range(self.cfg.num_layers), lambda l: f'lc@{l}', score, draws)

    def local_ek(self, draws, targets):
        """ek -> α = σ(<rms_unit(u), rms_unit(ek)>/√d); score = α · <ĝ_ι, ev>, token-local."""
        C, d = self.cache, self.cfg.d_model
        gev = {l: (targets[l].to(self.dtype) * C[f'ev@{l}'].detach()).sum(-1) for l in targets}

        def score(l, ek):
            rows = ek.shape[0]
            alpha = torch.sigmoid((self.rep(C[f'u_unit@{l}'].detach(), rows) * _rms_unit(ek)).sum(-1) / math.sqrt(d))
            return alpha * self.rep(gev[l], rows)
        return self._antithetic(sorted(targets), lambda l: f'ek@{l}', score, draws)

    # ------------------------------------------------------------------ R / T
    def reassemble(self, E):
        """Site errors -> parameter gradients (summed loss). Exact local algebra only; see module docstring."""
        cfg, m, C = self.cfg, self.model, self.cache
        d, L = cfg.d_model, cfg.num_layers
        G = {}
        tied = m.lm_head.weight is m.embedding.weight
        E = {k: v.to(self.dtype) for k, v in E.items()}

        # -- embedding, two credit sources (DESIGN §3.4.6)
        g_in = torch.zeros_like(m.embedding.weight)
        if 'x0' in E:
            g_in.index_add_(0, C['tokens'].reshape(-1), (E['x0'] * m.embed_scale).reshape(-1, d))
        g_out = torch.einsum('btv,btd->vd', E['logits'], C['h'].detach()) if 'logits' in E else torch.zeros_like(m.lm_head.weight)
        if tied:
            G['embedding.weight'] = g_in + g_out
        else:
            G['embedding.weight'], G['lm_head.weight'] = g_in, g_out
        if 'logits' in E:   # T through the (linear) head, then the final_norm gain (R)
            g_h = torch.einsum('btv,vd->btd', E['logits'], m.lm_head.weight.detach())
            G['final_norm.scale'] = (g_h * C['h_unit'].detach()).sum((0, 1))

        # -- engram (DESIGN §3.4.7)
        if m.engrams:
            idx, ngram_ok, tap_ok = C['eng_idx'], C['eng_ngram_ok'], C['eng_tap_ok']
            for s, eng in enumerate(m.engrams):
                l = cfg.engram_layers[s]
                p = f'engrams.{s}.'
                e, vpre, ev = (C[f'{k}@{l}'].detach() for k in ('e', 'vpre', 'ev'))
                g_e = torch.zeros_like(e)
                if f'inject@{l}' in E:
                    g_ev = C[f'alpha@{l}'].detach()[..., None] * E[f'inject@{l}']       # swap: ι = α ⊙ ev
                    taps, dil = eng.taps.detach(), eng.dilation
                    g_taps, g_vpre = [], torch.zeros_like(vpre)
                    for j in range(ENGRAM_CONV_TAPS):
                        masked = g_ev * tap_ok[j][..., None]
                        g_taps.append((masked * _shift_right(vpre, j * dil)).sum((0, 1)))
                        g_vpre = g_vpre + taps[j] * _shift_left(masked, j * dil)          # T: dilated conv
                    G[p + 'taps'] = torch.stack(g_taps)
                    G[p + 'value_proj.weight'] = torch.einsum('btd,bte->de', g_vpre, e)
                    g_e = g_e + g_vpre @ eng.value_proj.weight.detach()                   # T: linear
                if f'ek@{l}' in E:
                    G[p + 'key_proj.weight'] = torch.einsum('btd,bte->de', E[f'ek@{l}'], e)
                    g_e = g_e + E[f'ek@{l}'] @ eng.key_proj.weight.detach()               # T: linear
                g_e = g_e.view(*e.shape[:2], eng.num_tables, eng.sub_dim) * ngram_ok[..., None]
                for i, tab in enumerate(eng.tables):
                    g = torch.zeros_like(tab.weight)
                    G[p + f'tables.{i}.weight'] = g.index_add_(0, idx[..., i].reshape(-1), g_e[:, :, i].reshape(-1, eng.sub_dim))

        for l in range(L):
            Lm = m.layers[l]
            blk = Lm.block
            at, mm = blk.self_attn, blk.hadamard_mlp
            p = f'layers.{l}.'
            # -- mHC routers (DESIGN §3.4.4)
            nx = C[f'nx@{l}'].detach()
            for nm in ('pre', 'post', 'res'):
                g = E[f'r{nm}@{l}']
                a = getattr(Lm, f'a_{nm}').detach()
                G[p + f'phi_{nm}.weight'] = a * torch.einsum('btk,bti->ki', g, nx)
                G[p + f'b_{nm}'] = g.sum((0, 1)).reshape(getattr(Lm, f'b_{nm}').shape)
                G[p + f'a_{nm}'] = (g * C[f'phi{nm}@{l}'].detach()).sum()
            # -- attention writer chain: r_attn = σ(θ) (1+s) ⊙ rms_unit(o_p)
            g_r, nattn, op_unit = E[f'rattn@{l}'], C[f'nattn@{l}'].detach(), C[f'op_unit@{l}'].detach()
            theta = blk.attn_gate.detach()
            G[p + 'block.attn_gate'] = torch.sigmoid(theta) * (1 - torch.sigmoid(theta)) * (g_r * nattn).sum()
            G[p + 'block.post_attn_norm.scale'] = torch.sigmoid(theta) * (g_r * op_unit).sum((0, 1))
            # -- out_proj from the o_p error (L)
            G[p + 'block.self_attn.out_proj.weight'] = torch.einsum('btd,bto->do', E[f'op@{l}'], C[f'hub@{l}'].detach())
            # -- gate_proj, q/k/v (T through the conv taps, then R); accumulate T through the four projections
            xa = C[f'xa@{l}'].detach()
            G[p + 'block.self_attn.gate_proj.weight'] = torch.einsum('bto,bti->oi', E[f'zg@{l}'], xa)
            g_xa = E[f'zg@{l}'] @ at.gate_proj.weight.detach()
            tap_ok = self.geometry(self.length)['tap_oks'][l]
            for nm in ('q', 'k', 'v'):
                g_c, raw = E[f'{nm}@{l}'], C[f'{nm}raw@{l}'].detach()
                if at.n_taps:
                    taps = getattr(at, f'{nm}_taps').detach()
                    g_raw, g_taps = torch.zeros_like(raw), []
                    for j in range(at.n_taps):
                        masked = g_c if j == 0 else g_c * tap_ok[j]
                        g_taps.append((masked * _shift_right(raw, j)).sum((0, 1)))
                        g_raw = g_raw + taps[j] * _shift_left(masked, j)
                    G[p + f'block.self_attn.{nm}_taps'] = torch.stack(g_taps)
                else:
                    g_raw = g_c
                G[p + f'block.self_attn.{nm}_proj.weight'] = torch.einsum('bto,bti->oi', g_raw, xa)
                g_xa = g_xa + g_raw @ getattr(at, f'{nm}_proj').weight.detach()
            G[p + 'block.norm0.scale'] = (g_xa * C[f'x_unit@{l}'].detach()).sum((0, 1))
            for nm in ('q', 'k'):
                if f'{nm}n@{l}' in E:
                    G[p + f'block.self_attn.{nm}_norm.scale'] = (E[f'{nm}n@{l}'] * C[f'{nm}_unit@{l}'].detach()).sum((0, 1, 2))
            # -- MLP from ĝ_rmlp (D): linear chain d4 <- Kron3 <- d3 <- p2 <- Kron2 <- silu(h) (cached)
            g_rm, z3, s3, z2p, sh = E[f'rmlp@{l}'], *(C[f'{k}@{l}'].detach() for k in ('z3', 's3', 'z2p', 'sh'))
            pad = mm.n - mm.d_model
            G[p + 'block.hadamard_mlp.d4'] = F.pad((g_rm * z3[..., :d]).sum((0, 1)), (0, pad))
            g_z3 = F.pad(mm.d4.detach()[:d] * g_rm, (0, pad))
            G[p + 'block.hadamard_mlp.w3a'], G[p + 'block.hadamard_mlp.w3b'] = _kron_grads(s3, mm.w3a.detach(), mm.w3b.detach(), g_z3)
            g_s3 = _kron_T(g_z3, mm.w3a.detach(), mm.w3b.detach())
            G[p + 'block.hadamard_mlp.d3'] = (g_s3 * z2p).sum((0, 1))
            g_z2 = _unperm(mm.d3.detach() * g_s3, mm.p2)
            G[p + 'block.hadamard_mlp.w2a'], G[p + 'block.hadamard_mlp.w2b'] = _kron_grads(sh, mm.w2a.detach(), mm.w2b.detach(), g_z2)
            # -- MLP from ĝ_h (L): h = d2 ⊙ cond ⊙ z1p + b2, cond = 1 + cond_u p (p, x_n cached)
            g_h, cond, z1p, pp, s1, xpad = E[f'h@{l}'], *(C[f'{k}@{l}'].detach() for k in ('cond', 'z1p', 'p', 's1', 'xpad'))
            G[p + 'block.hadamard_mlp.b2'] = g_h.sum((0, 1))
            G[p + 'block.hadamard_mlp.d2'] = (g_h * cond * z1p).sum((0, 1))
            G[p + 'block.hadamard_mlp.cond_u.weight'] = torch.einsum('btn,btr->nr', g_h * mm.d2.detach() * z1p, pp)
            g_z1 = _unperm(g_h * mm.d2.detach() * cond, mm.p1)
            G[p + 'block.hadamard_mlp.w1a'], G[p + 'block.hadamard_mlp.w1b'] = _kron_grads(s1, mm.w1a.detach(), mm.w1b.detach(), g_z1)
            g_s1 = _kron_T(g_z1, mm.w1a.detach(), mm.w1b.detach())
            G[p + 'block.hadamard_mlp.d1'] = (g_s1 * xpad).sum((0, 1))
            g_xn = (mm.d1.detach() * g_s1)[..., :d]
            # -- cond_v from ĝ_lc (L); pre_hada_norm gain by T through d1/Kron1/pad and cond_v
            xn = C[f'xn@{l}'].detach()
            G[p + 'block.hadamard_mlp.cond_v.weight'] = torch.einsum('btr,bti->ri', E[f'lc@{l}'], xn)
            g_xn = g_xn + E[f'lc@{l}'] @ mm.cond_v.weight.detach()
            G[p + 'block.pre_hada_norm.scale'] = (g_xn * C[f'xmid_unit@{l}'].detach()).sum((0, 1))
        return G

    # ------------------------------------------------------------------ one estimate / one step
    @torch.no_grad()
    def estimate(self, x, y):
        """Clean capture, head, per-layer D groups, EMB, local kinds, reassembly (DESIGN §4.1)."""
        self.capture(x, y)
        r, C, L = self.settings, self.cache, self.cfg.num_layers
        E = {'logits': self.head_error(r.head)}
        for l in range(L):
            writers = [f'rattn@{l}', f'rmlp@{l}'] + ([f'inject@{l}'] if l in self.model.sites else [])
            E.update(self.direct_errors(writers, r.writers[l], resume=('R0', l)))
            E.update(self.direct_errors([f'hub@{l}'], r.hubs[l], resume=('R1', l)))
            # The last layer's Sinkhorn ends on a column normalisation, so its columns sum to 1 exactly and
            # the lane mean read by final_norm is independent of hres: the res logits of layer L-1 have an
            # exactly zero gradient (autograd: ~1e-15). Jittering them would only add noise to phi/a/b_res.
            routers = [f'rpre@{l}', f'rpost@{l}'] + ([f'rres@{l}'] if l < L - 1 else [])
            E.update(self.direct_errors(routers, r.routers[l], resume=('R0', l)))
            if l == L - 1:
                E[f'rres@{l}'] = torch.zeros_like(C[f'rres@{l}'], dtype=torch.float32)
        E.update(self.direct_errors(['x0'], r.embedding))
        gA = {l: E[f'hub@{l}'] * C[f'sg@{l}'].float() for l in range(L)}
        for kind in ('q', 'k', 'v') + (('qn', 'kn') if r.train_gains else ()):
            E.update(self.local_attention(kind, r.local[kind], gA))
        E.update(self.local_gate(r.local['gate'], {l: E[f'hub@{l}'] for l in range(L)}))
        E.update(self.local_op(r.local['op'], {l: E[f'rattn@{l}'] for l in range(L)}))
        E.update(self.local_h(r.local['h'], {l: E[f'rmlp@{l}'] for l in range(L)}))
        E.update(self.local_lc(r.local['lc'], {l: E[f'rmlp@{l}'] for l in range(L)}))
        if self.model.sites:
            E.update(self.local_ek(r.local['ek'], {l: E[f'inject@{l}'] for l in self.model.sites}))
        return self.reassemble(E), E

    @torch.no_grad()
    def step(self, x, y, optimizer):
        """One estimate, gradients into parameter.grad (mean loss), one optimizer step. Returns the clean loss."""
        grads, _ = self.estimate(x, y)
        valid = (y != -1).sum()
        optimizer.zero_grad(set_to_none=True)
        for name, parameter in self.model.named_parameters():
            frozen = not self.settings.train_gains and group_of(name) in GAIN_PARAMS
            if frozen:
                parameter.grad = None
                continue
            if name not in grads:   # never train a parameter silently with no estimate
                raise KeyError(f'No estimate for trainable parameter {name}')
            gradient = (grads[name] / valid).to(parameter.dtype)
            if not torch.isfinite(gradient).all():
                raise FloatingPointError(f'Non-finite estimate for {name}')
            parameter.grad = gradient
        optimizer.step()
        return self.clean_loss[y != -1].mean().item()
