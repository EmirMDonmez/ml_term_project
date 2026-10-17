"""Round 3 grammar-safe diffusion decoders with a call-length-matched block.

Per row: L_b = block length (length head on the prefill state, or oracle / fixed), canvas =
`<tool_call>` + [MASK]*(L_b-1).  The automaton is constrained.Grammar with merges=False (the
skeleton grammar; segment-wise tokenization == the round-3 training targets), max_calls 2
(4 on droidcall), distinct tools, m_str 16, m_num 6.

All commits use the JOINT MAP path of the current forward under the grammar (exact Viterbi over
the finite language of length L_b, product of per-position marginals, committed tokens clamped):
every committed set is a subset of one accepted path => always extendable => parse_fail == 0.

  skel, S=1    1 forward: the Viterbi path of the plan forward IS the output (plan+fill in one).
  skel, S>=2   forward 1 = PLAN: its Viterbi path fixes the STRUCTURE (refusal / #calls / tools /
               optional keys / value token lengths); literals become visible (skeleton, value
               slots [MASK], constrained.skeleton_from_path slot_len='plan'); forwards 2..S = FILL
               over the same L_b positions with the automaton pinned to the skeleton; fill forward
               j commits ceil(masked / forwards_left) most confident masked tokens of the pinned
               Viterbi path (last forward commits all).  S=2 = plan -> skeleton -> one fill.
  gram, S      S forwards on the full automaton; forward j commits the ceil(masked/forwards_left)
               most confident masked tokens of the Viterbi path (no EOS/PAD deferral).
  After every commit, grammar-forced positions are committed for free (constrained.forced_positions);
  a row stops as soon as nothing is masked (a row whose L_b only fits the refusal is fully forced
  and costs 0 forwards: the length head made that decision).
Confidence = log-prob of the path token under the forward's distribution.

Cost accounting per row: forwards, positions (= sum over its forwards of L_b, the unit of the
engine roofline T = positions / R_p), grammar CPU ms (time.process_time around everything that is
not the model forward: emissions, Viterbi, skeleton, forced positions).

Grammar cost reductions vs round 2 (78-127 ms/row): one Viterbi per forward instead of a
forward/backward reachability pass after every single commit (greedy_fill); emissions gather
precomputed token-index lists per token class instead of masking the full 8192 vocab per class.
"""
from __future__ import annotations

import math
import time

import torch
from torch.nn import functional as F

import data as D
import constrained as CD
from diffusion import MASK_ID, PAD_ID, EOS_ID, BOS_ID, IM_END_ID

NEG = float("-inf")
_FG = {}


class FastG:
    def __init__(self, g):
        self.g = g
        self.multi = [(int(ci), m.nonzero()[:, 0]) for ci, m in zip(g.multi_idx.tolist(), g.multi_masks)]
        self.multi = [(ci, idx) for ci, idx in self.multi if len(idx)]

    def emissions(self, lp):
        g = self.g
        P = lp.shape[0]
        Em = torch.full((P, g.C), NEG)
        Am = torch.zeros((P, g.C), dtype=torch.long)
        Em[:, g.single_idx] = lp[:, g.single_tok]
        Am[:, g.single_idx] = g.single_tok
        for ci, idx in self.multi:
            v, a = lp[:, idx].max(-1)
            Em[:, ci] = v
            Am[:, ci] = idx[a]
        return Em, Am


def fast(g):
    if id(g) not in _FG:
        _FG[id(g)] = FastG(g)
    return _FG[id(g)]


def _finish(tokens):
    out = []
    for t in tokens:
        if t in (EOS_ID, IM_END_ID):
            break
        if t == PAD_ID:
            continue
        out.append(int(t))
    return out


class RowDecoder:
    def __init__(self, g, L_b, mode, S, tok):
        assert mode in ("skel", "gram") and S >= 1
        self.g, self.fg, self.L, self.mode, self.S, self.tok = g, fast(g), int(L_b), mode, S, tok
        self.forwards = self.positions = 0
        self.s = 0
        self.edge_mask = None
        self.plan_text = None
        self.gram_s = 0.0
        t0 = time.process_time()
        self.c = torch.full((self.L,), -1, dtype=torch.long)
        self._force()
        self.gram_s += time.process_time() - t0
        if self.done and self.plan_text is None:
            self.plan_text = tok.decode(_finish(self.c.tolist()))

    @property
    def done(self):
        return not bool((self.c < 0).any())

    def canvas(self):
        return [MASK_ID if t < 0 else int(t) for t in self.c.tolist()]

    def _force(self):
        for p, t in self.g.forced_positions(self.c, self.edge_mask).items():
            self.c[p] = t

    def _path(self, logp):
        lp = logp.clone()
        cm = self.c >= 0
        if cm.any():
            pos = cm.nonzero(as_tuple=True)[0]
            keep = lp[pos, self.c[pos]].clone()
            lp[pos] = NEG
            lp[pos, self.c[pos]] = keep
        Em, Am = self.fg.emissions(lp)
        path = self.g.viterbi(Em, Am, self.edge_mask)
        assert path is not None, "no valid completion"
        return path, lp

    def update(self, logp):
        """logp (L_b, V) log-probs of this row's forward (MASK excluded)."""
        t0 = time.process_time()
        self.forwards += 1
        self.positions += self.L
        path, lp = self._path(logp)
        tok_path = torch.tensor(path["tokens"])
        left = self.S - self.s                                  # forwards left incl. this one
        if self.s == 0:
            self.plan_text = self.tok.decode(_finish(path["tokens"]))
        if self.mode == "skel" and self.s == 0:
            if self.S == 1:
                self.c = tok_path.clone()
            else:
                c, em, _ = CD.skeleton_from_path(self.g, path, "plan", self.L)
                assert len(c) == self.L
                self.c, self.edge_mask = c, em
                self._force()
        else:
            masked = (self.c < 0).nonzero(as_tuple=True)[0]
            if left <= 1:
                self.c[masked] = tok_path[masked]
            else:
                k = math.ceil(len(masked) / left)
                conf = lp[masked, tok_path[masked]]
                top = masked[conf.topk(k).indices]
                self.c[top] = tok_path[top]
                self._force()
        self.s += 1
        if not self.done and self.s >= self.S:                  # safety: never exceed S forwards
            path, _ = self._path(logp)
            m = self.c < 0
            self.c[m] = torch.tensor(path["tokens"])[m]
        self.gram_s += time.process_time() - t0

    def result(self):
        assert self.done
        r = _finish(self.c.tolist())
        return r, self.tok.decode(r)


@torch.no_grad()
def prompt_hidden_last(model, prompts, exit_depth, device):
    """Final hidden state at the last prompt position (BOS+prompt), batched == the prefill state."""
    B = len(prompts)
    plen = [1 + len(p) for p in prompts]
    T = max(plen)
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, :plen[i]] = torch.tensor([BOS_ID] + list(p))
    valid = torch.arange(T)[None] < torch.tensor(plen)[:, None]
    from diffusion import build_attention_mask
    attn = build_attention_mask(torch.zeros(B, T, dtype=torch.bool), valid).to(device)
    h = model.hidden(ids.to(device), attn_mask=attn, exit_depth=exit_depth)
    return h[torch.arange(B), torch.tensor(plen) - 1]


@torch.no_grad()
def decode_batch(model, lh, rows, mode, S, tok, device, exit_depth=8, len_mode="head", len_q=0.9, len_margin=0,
                 L_fixed=56, max_calls=2):
    """Batched (uncached, MPS-friendly) decode of rows (build_examples dicts with seg_len).
    Returns per row dict(response, text, forwards, positions, L_b, plan_text, gram_ms)."""
    from r3_common import choose_len, grammar_for
    prompts = [r["prompt_ids"] for r in rows]
    if len_mode == "head":
        ll = lh(prompt_hidden_last(model, prompts, exit_depth, device)).float().cpu()
        Ls = choose_len(ll, len_q, margin=len_margin).tolist()
    elif len_mode == "oracle":
        Ls = [max(5, r["seg_len"]) for r in rows]
    else:
        Ls = [L_fixed] * len(rows)
    decs = [RowDecoder(grammar_for(r["tools"], tok, max_calls), L, mode, S, tok) for r, L in zip(rows, Ls)]
    while True:
        act = [i for i, d in enumerate(decs) if not d.done]
        if not act:
            break
        lps, _ = CD._block_logp(model, [prompts[i] for i in act], [decs[i].canvas() for i in act], exit_depth, device)
        for i, lp in zip(act, lps):
            decs[i].update(lp)
    out = []
    for r, d, L in zip(rows, decs, Ls):
        resp, text = d.result()
        out.append({"response": resp, "text": text, "forwards": d.forwards, "positions": d.positions, "L_b": int(L),
                    "plan_text": d.plan_text, "gram_ms": 1e3 * d.gram_s})
    return out


@torch.no_grad()
def decode_row_cached(model, lh, r, mode, S, tok, exit_depth=8, len_mode="head", len_q=0.9, len_margin=0,
                      L_fixed=56, max_calls=2, timer=None):
    """Batch-1 CPU path with the prompt prefix KV cache (kvcache.py): prefill once (its final hidden
    state feeds the length head), then every forward runs only the L_b block positions.
    timer accumulates process-time of 'forward' (block forwards) and 'grammar'."""
    from r3_common import choose_len, grammar_for
    from kvcache import prefill, diffusion_step_cached
    cap = {}
    orig = model.unembed

    def grab(h):
        cap["h"] = h
        return orig(h)
    seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
    model.unembed = grab
    try:
        cache, _ = prefill(model, seq, exit_depth, seq.shape[1] + 130, logits="last")
    finally:
        model.unembed = orig
    if len_mode == "head":
        L = int(choose_len(lh(cap["h"][:, -1]).float(), len_q, margin=len_margin)[0])
    elif len_mode == "oracle":
        L = max(5, r["seg_len"])
    else:
        L = L_fixed
    d = RowDecoder(grammar_for(r["tools"], tok, max_calls), L, mode, S, tok)
    while not d.done:
        t0 = time.process_time()
        pred = diffusion_step_cached(model, cache, torch.tensor([d.canvas()]))[0]
        pred[:, MASK_ID] = NEG
        lp = F.log_softmax(pred, -1)
        if timer is not None:
            timer["forward"] += time.process_time() - t0
            timer["fwd_list"].append((L, time.process_time() - t0))
        d.update(lp)
    if timer is not None:
        timer["grammar"] += d.gram_s
    resp, text = d.result()
    return {"response": resp, "text": text, "forwards": d.forwards, "positions": d.positions, "L_b": int(L),
            "plan_text": d.plan_text, "gram_ms": 1e3 * d.gram_s}
