"""Round 5 task B: decoder improvements for the CONTIGUOUS layout (round-3 checkpoint layout).

Extends r4_decode.py.  With every new flag off (Dec5() defaults) the decoder is exactly the r4
contig decoder (RowDecoder4, layout='contig', fill='token'/'slot' == r3 plan -> plan-length
skeleton -> token-level fill); test_r5.py checks identity on real-shaped random/noisy logits.
All constraints still come from the prompt only (r4_decode.Grammar4: copy-from-query spans,
numeric range DFA); gold is never read by the decoder.

Terminology.  A ROUND is one sequential model call; a round may hold several canvases (a batch).
  forwards  = rounds per row (the latency unit on a launch-bound GPU, where a batch of k is ~1 call)
  batch_rows = canvases forwarded per row (sum over rounds of the batch size)
  positions = sum over all forwarded canvases of their length (the CPU / engine cost unit: the
              engine's C(k) is ~linear in positions, so a batch of k costs ~k x)
Every canvas has the length-head block length L_b (contiguous canvas; slack is the EOS+PAD tail),
so 'positions' = batch_rows x L_b.  Rows whose L_b only fits `[]` cost 0 (as in r3/r4).

(1) TRUNCATION FIX = "open" rounds (Dec5.open = 'copy' | 'copy+num' | 'none')
--------------------------------------------------------------------------------
Diagnosis (RESULTS_r4 3.1 + the contig r3-ckpt file): the plan forward (all-MASK canvas) fixes every
value's TOKEN LENGTH; the r3 skeleton fill then has to fill exactly that many positions, so a copy
span can only be one of the spans of the planned length ('Uptown Funk' -> 'Uptown').  The fill
forward cannot see that the value should be longer: the closing quote is a VISIBLE token at the
planned position, so there is no end-of-value probability to compare.
Fix: the END of an openable value (kind copy; with 'copy+num' also numbers) is decided in a forward
in which the end is still masked, conditioned on the committed START:
  open canvas (first not-yet-decided openable slot of the current path, start position p):
     positions < p   : as the current path (literals visible; earlier values masked at their
                       current widths, pinned to their slot, open_prev='mask'; or committed from the
                       path, open_prev='commit');
     position  p     : the span START token committed from the current path (open_start='commit',
                       the task's "commit the span start from the plan forward"), or masked
                       ('mask': the start is re-decided too, still pinned to this slot);
     positions > p   : ALL masked (later literals included), pinned only to the STRUCTURE of the
                       current path (position-free edge mask: the path's literal automaton nodes +
                       its slot uids + the EOS/PAD tail), so tools / keys / #calls cannot change but
                       every later value length (and hence every later literal position) is free.
  The joint Viterbi on this forward scores each candidate span WITH its explicit end term: the
  closing quote and the following literal run at the positions right after the span are masked
  model predictions here (not visible copies), so 'Uptown' is compared with 'Uptown Funk' by
  p(`"` | ...Uptown) vs p(Funk) p(`"`) at the next positions -- the end-of-value term.
  After an open round (not the last): commit the path through the end of the opened slot and the
  literal run after it; the next round RE-LAYS OUT the canvas from this round's path: next
  openable slot -> another open canvas; none left -> r3 skeleton with this round's widths
  (literals visible at their new positions, remaining values masked), token-level fill.
  Cost: an open round is one forward over the same L_b positions (the canvas length never
  changes; a longer value just eats into the PAD tail; a value can only grow if the tail has room).
  S=1 has no second forward, so 'open' is a no-op at S=1 (the S=1 joint Viterbi already shifts the
  literals with the span length; its problem is the all-MASK marginals, not the scoring).
  WHICH slot is opened (open_where, RowDecoder5._open_plan):
    first  the first openable slot of the path, in round 2; later rounds: next openable / skeleton.
           Problem (dev): every value AFTER the opened slot is decided in a forward whose suffix is
           all MASK (no visible literals), which breaks later values (e.g. minutes 180 -> 60).
    tail   only the TAIL value slot (nothing but the closing literals after it) is opened, and only in
           the LAST round; earlier rounds are r3 skeleton fills of the other values (the tail slot's
           positions are reserved), so every other value keeps the r3 fill.  S=2: round 2 = the open
           forward (values before the tail are masked at plan width, pinned, with all literals before
           the tail visible: a skeleton fill for them).  (Recommended.)
    both   left >= 2 rounds: open the first non-tail openable slot; tail as 'tail'.
  Flags: open_start commit|mask (the span start from the plan, or re-decided), open_prev mask|commit.

(2) PLAN RERANKING (Dec5.rerank = k in {2, 4})
-----------------------------------------------
Round 1 (plan) also yields the top-k distinct PLANS: exact max-marginals of the plan Viterbi (forward
+ backward max-product over the same automaton and positions):
     m(p, e) = best score of any accepted path that uses literal edge e at position p,
the best path through each (p, e) is reconstructed from the two back-pointer tables, in descending
m order, skipping (p, e) already on a reconstructed path (exact: that path attains m(p, e)), and
deduplicated by signature, until k plans (candidate 1 == the ordinary plan path, so k=1 == no
reranking).  rr_sig='struct': signature = literal token sequence (refusal / tools / #calls / keys);
rr_sig='align': (position, literal token) sequence, i.e. the same structure with different value
token lengths (= different literal positions in the contiguous canvas) is a different plan.
Round 2 builds each candidate's canvas (r3 skeleton with ITS widths, or an open canvas) and runs ONE
batched forward over the candidates; each candidate is scored over the same L_b positions:
  rr_score='chain'  sum_{committed} log p_plan(tok) + rr_lam * sum_{masked} log p_r2(Viterbi tok)
  rr_score='all2'   sum over ALL positions of log p_r2 (committed literals included: the round-2
                    forward's own predictions at its visible positions are informative -- dev
                    finding, see r5_dev results; the model does not simply copy visible tokens)
  rr_score='mix'    sum_{committed} log p_plan + rr_lam * sum_{all} log p_r2
A candidate with no masked position (refusal, zero-argument call) needs no forward and is scored by
the plan only, unless rr_fwd_all=True (then it is forwarded too, so all candidates have round-2
scores; costs its positions).  The best candidate continues as an ordinary single-canvas decoder.
Cost: round 2 has batch_rows = #candidates forwarded, positions = that x L_b (CPU / engine: k-fold;
MPS: a batch of k is close to one call -- task D measures).  Reranking needs a second round, so a
rerank config always has S >= 2.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict

import torch
from torch.nn import functional as F

import data as D
import constrained as CD
import r3_decode as R3
import r4_decode as R4
from diffusion import MASK_ID, PAD_ID, EOS_ID, BOS_ID

NEG = float("-inf")
OPEN_KINDS = {"none": (), "copy": ("copy",), "copy+num": ("copy", "num_range", "num_free", "num_appear"),
              "copy+num+str": ("copy", "num_range", "num_free", "num_appear", "str_free")}


@dataclass(frozen=True)
class Dec5:
    S: int = 2
    open: str = "none"            # none | copy | copy+num | copy+num+str
    open_start: str = "commit"    # commit | mask
    open_prev: str = "mask"       # mask | commit
    open_where: str = "first"     # first | tail | both  (RowDecoder5._open_plan)
    rerank: int = 1               # k structures (1 = off)
    rr_sig: str = "struct"        # struct | align
    rr_lam: float = 1.0
    rr_score: str = "chain"       # chain | all2 | mix  (RowDecoder5._cand_score)
    rr_fwd_all: bool = False      # also forward candidates with no masked position (comparable scores)

    def with_(self, **kw):
        d = asdict(self); d.update(kw)
        return Dec5(**d)

    def name(self):
        s = f"S{self.S}"
        if self.open != "none":
            s += f"_open-{self.open}-{self.open_start[0]}{self.open_prev[0]}" + \
                 ("" if self.open_where == "first" else self.open_where[0])
        if self.rerank > 1:
            s += f"_rr{self.rerank}" + ("" if self.rr_sig == "struct" else "-" + self.rr_sig) + \
                 ("" if self.rr_lam == 1.0 else f"-l{self.rr_lam:g}") + \
                 ("" if self.rr_score == "chain" else f"-s{self.rr_score}") + ("-fa" if self.rr_fwd_all else "")
        return s


# ----------------------------------------------------------------------------- automaton helpers
def fast_g(g):
    fg = getattr(g, "_fast", None)
    if fg is None:
        fg = g._fast = R3.FastG(g)
    return fg


def clamp_lp(logp, c):
    lp = logp.clone()
    cm = c >= 0
    if cm.any():
        pos = cm.nonzero(as_tuple=True)[0]
        keep = lp[pos, c[pos]].clone()
        lp[pos] = NEG
        lp[pos, c[pos]] = keep
    return lp


def fwd_bwd(g, Em, edge_mask=None):
    """Max-product forward/backward over the automaton for P positions.
    Returns m (P,E) = best accepted-path score using edge e at position p, and back-pointer lists
    bpf[p][node] (best edge INTO node at p) / bpb[p][node] (best edge OUT of node at p)."""
    P = Em.shape[0]
    N, E = g.n_nodes, g.E
    src, dst = g.src_t, g.dst_t
    ar = torch.arange(E)
    EmE = Em[:, g.cls_t]
    if edge_mask is not None:
        EmE = EmE.masked_fill(~edge_mask, NEG)
    alpha = torch.full((P + 1, N), NEG)
    alpha[0, g.start] = 0.0
    bpf = []
    for p in range(P):
        cand = alpha[p][src] + EmE[p]
        new = torch.full((N,), NEG).scatter_reduce(0, dst, cand, reduce="amax", include_self=True)
        hit = (cand == new[dst]) & (cand > NEG)
        bpf.append(torch.full((N,), E, dtype=torch.long).scatter_reduce(0, dst[hit], ar[hit], reduce="amin",
                                                                       include_self=True))
        alpha[p + 1] = new
    beta = torch.full((P + 1, N), NEG)
    beta[P, g.accept_t] = 0.0
    bpb = [None] * P
    for p in range(P - 1, -1, -1):
        cand = EmE[p] + beta[p + 1][dst]
        new = torch.full((N,), NEG).scatter_reduce(0, src, cand, reduce="amax", include_self=True)
        hit = (cand == new[src]) & (cand > NEG)
        bpb[p] = torch.full((N,), E, dtype=torch.long).scatter_reduce(0, src[hit], ar[hit], reduce="amin",
                                                                     include_self=True)
        beta[p] = new
    m = alpha[:-1][:, src] + EmE + beta[1:][:, dst]
    return m, torch.stack(bpf).tolist(), torch.stack(bpb).tolist()


def path_through(g, bpf, bpb, Am, p, e):
    P = len(bpf)
    edges = [0] * P
    edges[p] = e
    node = g.src[e]
    for q in range(p - 1, -1, -1):
        ee = bpf[q][node]
        edges[q] = ee
        node = g.src[ee]
    assert node == g.start
    node = g.dst[e]
    for q in range(p + 1, P):
        ee = bpb[q][node]
        edges[q] = ee
        node = g.dst[ee]
    toks = [Am[q][g.cls[edges[q]]] for q in range(P)]
    return {"tokens": toks, "edges": edges}


def signature(g, path, mode="struct"):
    out = []
    for p, (t, e) in enumerate(zip(path["tokens"], path["edges"])):
        if g.tag[e] is None:
            out.append((p, t) if mode == "align" else t)
            if g.dst[e] == g.eos_node:
                break
    return tuple(out)


def topk_structures(g, lp, c, k, sig_mode="struct", max_recon=64):
    """[(path, plan_score)] of up to k distinct structures, best first (best == g.viterbi path)."""
    lpc = clamp_lp(lp, c)
    Em, Am = fast_g(g).emissions(lpc)
    best = g.viterbi(Em, Am, None)
    assert best is not None, "no valid completion"
    out = [(best, best["score"])]
    if k <= 1:
        return out
    seen = {signature(g, best, sig_mode)}
    m, bpf, bpb = fwd_bwd(g, Em, None)
    lit = (g.tag_t == 0)
    mm = m.masked_fill(~lit[None], NEG).flatten()
    n_ok = int((mm > NEG).sum())
    vals, idx = mm.topk(min(n_ok, 8192))
    E = g.E
    covered = {(p, e) for p, e in enumerate(best["edges"])}
    Aml = Am.tolist()
    n_recon = 0
    for v, i in zip(vals.tolist(), idx.tolist()):
        p, e = divmod(i, E)
        if (p, e) in covered:
            continue
        path = path_through(g, bpf, bpb, Aml, p, e)
        n_recon += 1
        covered |= {(q, ee) for q, ee in enumerate(path["edges"])}
        s = signature(g, path, sig_mode)
        if s not in seen:
            seen.add(s)
            path["score"] = v
            out.append((path, v))
            if len(out) >= k:
                break
        if n_recon >= max_recon:
            break
    return out


def struct_edge_mask(g, path):
    """(E,) bool: edges compatible with the STRUCTURE of path at any position (literal nodes of the
    path, its slot uids, EOS/PAD tail)."""
    lit_nodes, uids = {g.eos_node, g.pad_node}, set()
    for e in path["edges"]:
        t = g.tag[e]
        if t is None:
            lit_nodes.add(g.dst[e])
        else:
            uids.add(g.uid_index[t])
    nodes = torch.zeros(g.n_nodes, dtype=torch.bool)
    nodes[torch.tensor(sorted(lit_nodes))] = True
    ut = torch.zeros(len(g.uid_index) + 1, dtype=torch.bool)
    if uids:
        ut[torch.tensor(sorted(uids), dtype=torch.long)] = True
    return ((g.tag_t == 0) & nodes[g.dst_t]) | ((g.tag_t > 0) & ut[g.tag_t])


def pin_row(g, path, p):
    """(E,) edge mask pinning position p to the path: literal -> same dst node, value -> same slot."""
    e = path["edges"][p]
    t = g.tag[e]
    return (g.dst_t == g.dst[e]) if t is None else (g.tag_t == g.uid_index[t])


def value_spans(g, path):
    """[(uid, start, width)] value slots of the path in position order (before EOS)."""
    return R4.slot_spans_of_path(g, path)


# ----------------------------------------------------------------------------- one candidate / the row state
class Branch:
    """Committed canvas c (P,), edge mask em (P,E) (None = unpinned), the path it came from, and how
    it was built ('plan' | 'skel' | 'open' + open slot)."""

    def __init__(self, c, em, path, kind, open_span=None, plan_score=0.0):
        self.c, self.em, self.path, self.kind, self.open_span = c, em, path, kind, open_span
        self.plan_score = plan_score
        self.force_fwd = False

    @property
    def wants_fwd(self):
        return self.force_fwd or not self.done

    @property
    def done(self):
        return not bool((self.c < 0).any())

    def canvas(self):
        return [MASK_ID if t < 0 else int(t) for t in self.c.tolist()]


class RowDecoder5:
    """One row, contiguous layout, grammar g (r4_decode.Grammar4 with layout='contig')."""

    def __init__(self, g, L_b, dec: Dec5, tok):
        assert g.o.layout == "contig", "r5 decoder is for the contiguous layout"
        assert dec.S >= 1 and dec.rerank >= 1
        assert not (dec.rerank > 1 and dec.S < 2), "reranking needs a second round (S >= 2)"
        self.g, self.d, self.tok = g, dec, tok
        self.kinds = OPEN_KINDS[dec.open]
        self.L = int(L_b)
        self.forwards = self.batch_rows = self.positions = 0
        self.s = 0
        self.gram_s = 0.0
        self.plan_text = self.struct_text = None
        self.n_cands = 1
        self.rr_changed = False
        self.open_rounds = 0
        t0 = time.process_time()
        c = torch.full((self.L,), -1, dtype=torch.long)
        for p, t in g.forced_positions(c, None).items():
            c[p] = t
        self.branches = [Branch(c, None, None, "plan")]
        self.gram_s += time.process_time() - t0
        if self.done:
            self.plan_text = self.struct_text = tok.decode(R3._finish(c.tolist()))

    # -- driver interface
    @property
    def done(self):
        return all(b.done for b in self.branches) and len(self.branches) == 1

    def pending(self):
        """Canvases of the next round (one per branch that still has a masked position)."""
        if self.done:
            return []
        return [b.canvas() for b in self.branches if b.wants_fwd]

    def update(self, lps):
        t0 = time.process_time()
        act = [b for b in self.branches if b.wants_fwd]
        assert len(lps) == len(act)
        self.forwards += 1
        self.batch_rows += len(act)
        self.positions += sum(len(b.c) for b in act)
        if self.s == 0:
            self._after_plan(lps[0])
        elif len(self.branches) > 1:
            self._after_rerank(act, lps)
        else:
            self._step(self.branches[0], lps[0], self.d.S - self.s)
        self.s += 1
        b = self.branches[0]
        if len(self.branches) == 1 and not b.done and self.s >= self.d.S:     # never exceed S rounds
            path = self._path(b, self.last_lp)
            b.c[b.c < 0] = torch.tensor(path["tokens"])[b.c < 0]
        self.gram_s += time.process_time() - t0

    def result(self):
        assert self.done
        r = R3._finish(self.branches[0].c.tolist())
        return r, self.tok.decode(r)

    # -- internals
    def _force(self, b):
        for p, t in self.g.forced_positions(b.c, b.em).items():
            b.c[p] = t

    def _path(self, b, logp):
        lp = clamp_lp(logp, b.c)
        Em, Am = fast_g(self.g).emissions(lp)
        path = self.g.viterbi(Em, Am, b.em)
        assert path is not None, "no valid completion"
        return path

    def _open_plan(self, b, path, left):
        """Round scheduler: ('open', span) or ('skel', reserved span | None) for the next round of b,
        given the current path and the rounds left (incl. that round).  open_where:
          first  open the first not-yet-decided openable slot; skeleton once none is left;
          tail   only the TAIL slot (the path's last value slot, nothing but literals after it) is
                 opened, in the LAST round (earlier rounds = skeleton fills of the other values,
                 which then are fully committed before the tail is opened); other openable slots
                 get the r3 skeleton fill;
          both   left >= 2: open the first non-tail openable slot; tail as 'tail'."""
        if not self.kinds:
            return "skel", None
        g, c = self.g, b.c
        spans = value_spans(g, path)
        op = [sp for sp in spans if g.slots[sp[0]]["kind"] in self.kinds and bool((c[sp[1]:sp[1] + sp[2]] < 0).any())]
        if not op:
            return "skel", None
        where = self.d.open_where
        if where == "first":
            return "open", op[0]
        tail = op[-1] if op[-1] == spans[-1] else None
        if where == "both" and left >= 2:
            non_tail = [sp for sp in op if sp != tail]
            if non_tail:
                return "open", non_tail[0]
        if tail is None:
            return "skel", None
        others = [p for uid, st, w in spans if uid != tail[0] for p in range(st, st + w) if c[p] < 0]
        if left <= 1 or not others:
            return "open", tail
        return "skel", tail

    def _open_branch(self, b, path, span):
        """Open canvas at span (see module docstring)."""
        g, d = self.g, self.d
        uid, p0, _ = span
        P = len(b.c)
        c = b.c.clone()
        em = torch.zeros(P, g.E, dtype=torch.bool)
        smask = struct_edge_mask(g, path)
        for p in range(P):
            if p < p0:
                em[p] = pin_row(g, path, p)
                if c[p] < 0:
                    is_lit = g.tag[path["edges"][p]] is None
                    if is_lit or d.open_prev == "commit":
                        c[p] = path["tokens"][p]
            elif p == p0:
                em[p] = pin_row(g, path, p)
                c[p] = path["tokens"][p] if d.open_start == "commit" else -1
            else:
                em[p] = smask
                c[p] = -1
        nb = Branch(c, em, path, "open", span, b.plan_score)
        self._force(nb)
        return nb

    def _skel_branch(self, b, path, reserve=None):
        """r3 skeleton of path (its widths); positions already committed in b stay committed.
        reserve = a span whose positions the next skeleton round must not commit (opened later)."""
        c, em, _ = CD.skeleton_from_path(self.g, path, "plan", len(b.c))
        assert len(c) == len(b.c)
        cm = b.c >= 0
        c[cm] = b.c[cm]
        nb = Branch(c, em, path, "skel", reserve, b.plan_score)
        self._force(nb)
        return nb

    def _next_branch(self, b, path, left):
        kind, span = self._open_plan(b, path, left)
        if kind == "open":
            self.open_rounds += 1
            return self._open_branch(b, path, span)
        return self._skel_branch(b, path, span)

    def _after_plan(self, lp):
        g, d = self.g, self.d
        b0 = self.branches[0]
        self.lp_plan = lp
        self.last_lp = lp
        cands = topk_structures(g, lp, b0.c, d.rerank if d.S >= 2 else 1, d.rr_sig)
        best = cands[0][0]
        self.plan_text = self.struct_text = self.tok.decode(R3._finish(best["tokens"]))
        self.n_cands = len(cands)
        if d.S == 1:
            b0.c = torch.tensor(best["tokens"])
            b0.path = best
            return
        self.branches = []
        n_open = self.open_rounds
        for path, sc in cands:
            nb = self._next_branch(b0, path, d.S - 1)
            nb.plan_score = sc
            self.branches.append(nb)
        self.open_rounds = n_open                          # counted for the chosen candidate only
        if len(self.branches) > 1 and d.rr_fwd_all:
            for b in self.branches:
                b.force_fwd = True
        if len(self.branches) == 1:
            self.open_rounds += self.branches[0].kind == "open"
        elif not any(b.wants_fwd for b in self.branches):          # no candidate needs a forward: choose now
            self._after_rerank([], [])

    def _cand_score(self, b, lp2):
        """Total log-likelihood of a round-2 candidate over its L_b positions:
          chain  sum_committed log p_plan + rr_lam * sum_masked log p_round2(Viterbi token)
          all2   sum over ALL positions of log p_round2 (committed tokens included: the round-2
                 forward's predictions at its own visible literal positions)
          mix    sum_committed log p_plan + rr_lam * (sum over all positions of log p_round2)."""
        cm = b.c >= 0
        pos = torch.arange(len(b.c))
        lit = float(self.lp_plan[pos[cm], b.c[cm]].sum())
        if lp2 is None:                                   # no forward: plan only (all positions committed)
            return (lit if self.d.rr_score != "mix" else (1 + self.d.rr_lam) * lit), None
        path = self._path(b, lp2)
        tp = torch.tensor(path["tokens"])
        val = float(lp2[pos[~cm], tp[~cm]].sum())
        vis = float(lp2[pos[cm], b.c[cm]].sum())
        if self.d.rr_score == "all2":
            return vis + val, path
        if self.d.rr_score == "mix":
            return lit + self.d.rr_lam * (vis + val), path
        return lit + self.d.rr_lam * val, path

    def _after_rerank(self, act, lps):
        lp_of = {id(b): lp for b, lp in zip(act, lps)}
        best, bsc, bpath, blp = None, NEG, None, None
        for i, b in enumerate(self.branches):
            lp2 = lp_of.get(id(b))
            sc, path = self._cand_score(b, lp2)
            if sc > bsc:
                best, bsc, bpath, blp = b, sc, path, lp2
        self.rr_changed = best is not self.branches[0]
        best.force_fwd = False
        self.branches = [best]
        self.struct_text = self.tok.decode(R3._finish(best.path["tokens"]))
        self.open_rounds += best.kind == "open"
        if blp is None or best.done:                      # chosen candidate has nothing left to commit
            return
        self.last_lp = blp
        self._commit(best, blp, self.d.S - self.s, path=bpath)

    def _step(self, b, lp, left):
        self.last_lp = lp
        self._commit(b, lp, left)

    def _commit(self, b, lp, left, path=None):
        """Commit after a forward of branch b (left = rounds left incl. this one), then lay out the
        next round's canvas from this round's path."""
        g = self.g
        if path is None:
            path = self._path(b, lp)
        tp = torch.tensor(path["tokens"])
        masked = (b.c < 0).nonzero(as_tuple=True)[0]
        if left <= 1:
            b.c[masked] = tp[masked]
            return
        c = b.c.clone()
        if b.kind == "open":
            # commit through the end of the opened slot + the literal run after it
            uid = b.open_span[0]
            spans = value_spans(g, path)
            st, w = next((s_, w_) for u_, s_, w_ in spans if u_ == uid and s_ == b.open_span[1])
            nxt = [s_ for u_, s_, w_ in spans if s_ >= st + w]
            end = nxt[0] if nxt else len(c)
            c[:end] = tp[:end]
        else:                                             # r3 token-level fill (reserved span excluded)
            res = b.open_span
            if res is not None:
                inr = (masked >= res[1]) & (masked < res[1] + res[2])
                masked = masked[~inr]
            k = math.ceil(len(masked) / (left - 1 if res is not None else left))
            if len(masked):
                conf = clamp_lp(lp, b.c)[masked, tp[masked]]
                top = masked[conf.topk(min(k, len(masked))).indices]
                c[top] = tp[top]
        base = Branch(c, None, path, "plan", None, b.plan_score)
        if base.done:
            b.c = c
            return
        nb = self._next_branch(base, path, left - 1)
        b.c, b.em, b.path, b.kind, b.open_span = nb.c, nb.em, nb.path, nb.kind, nb.open_span


# ----------------------------------------------------------------------------- drivers
def make_decoder5(r, L, dec: Dec5, tok, opts: R4.Opts, max_calls=2):
    o = opts.with_(layout="contig", max_calls=max_calls)
    g = R4.get_grammar4(r["tools"], R4.query_of_prompt(r["prompt_ids"], tok), tok, o)
    d = RowDecoder5(g, L, dec, tok)
    d.L_b = int(L)
    return d


def expand_cache(cache, k):
    """Copy of a batch-1 prefix KV cache with batch k (diffusion forwards do not commit)."""
    import copy
    if k == 1:
        return cache
    nc = copy.copy(cache)
    nc.B = k
    nc.K = {l: t.expand(k, *t.shape[1:]).clone() for l, t in cache.K.items()}
    nc.V = {l: t.expand(k, *t.shape[1:]).clone() for l, t in cache.V.items()}
    nc.raw_tail = {l: [t.expand(k, *t.shape[1:]) for t in v] for l, v in cache.raw_tail.items()}
    nc.tok_tail = cache.tok_tail.expand(k, *cache.tok_tail.shape[1:])
    nc.eng_tail = {s: t.expand(k, *t.shape[1:]) for s, t in cache.eng_tail.items()}
    nc.last_logits = None if cache.last_logits is None else cache.last_logits.expand(k, *cache.last_logits.shape[1:])
    return nc


def prefill_row(model, r, exit_depth=8, extra=200):
    """Prompt prefill (KV cache) + the final hidden state of the last prompt position (length head)."""
    from kvcache import prefill
    cap, orig = {}, model.unembed

    def grab(h):
        cap["h"] = h
        return orig(h)
    seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
    model.unembed = grab
    try:
        cache, _ = prefill(model, seq, exit_depth, seq.shape[1] + extra, logits="last")
    finally:
        model.unembed = orig
    return cache, cap["h"][:, -1]


@torch.no_grad()
def cached_forward(model, cache, canvases):
    """One batched prefix-cached diffusion forward over canvases of equal length -> [(L,V) log-probs]."""
    from kvcache import diffusion_step_cached
    k = len(canvases)
    cc = expand_cache(cache, k)
    pred = diffusion_step_cached(model, cc, torch.tensor(canvases))
    pred[:, :, MASK_ID] = NEG
    lp = F.log_softmax(pred, -1)
    return [lp[i] for i in range(k)]


@torch.no_grad()
def decode_row_cached5(model, lh, r, dec: Dec5, tok, opts: R4.Opts, exit_depth=8, len_q=0.9, len_margin=0,
                       max_calls=2, timer=None, L=None, prefilled=None):
    """Batch-1 CPU path: prefill once, every round = ONE batched cached forward over its canvases."""
    from r3_common import choose_len
    cache, h = prefilled or prefill_row(model, r, exit_depth)
    if L is None:
        L = int(choose_len(lh(h).float(), len_q, margin=len_margin)[0])
    t0 = time.process_time()
    d = make_decoder5(r, L, dec, tok, opts, max_calls)
    b = time.process_time() - t0
    while not d.done:
        cv = d.pending()
        t0 = time.process_time()
        lps = cached_forward(model, cache, cv)
        if timer is not None:
            dt = time.process_time() - t0
            timer["forward"] += dt
            timer["fwd_list"].append((len(cv), len(cv[0]), dt))
        d.update(lps)
    if timer is not None:
        timer["grammar"] += d.gram_s
        timer["build"] += b
    return out_dict(d, b)


def out_dict(d, build_s):
    resp, text = d.result()
    return {"response": resp, "text": text, "forwards": d.forwards, "batch_rows": d.batch_rows,
            "positions": d.positions, "L_b": d.L_b, "L_fill": d.L, "plan_text": d.plan_text,
            "struct_text": d.struct_text, "n_cands": d.n_cands, "rr_changed": d.rr_changed,
            "open_rounds": d.open_rounds, "gram_ms": 1e3 * d.gram_s, "build_ms": 1e3 * build_s}


@torch.no_grad()
def decode_batch5(model, lh, rows, dec: Dec5, tok, device, opts: R4.Opts, exit_depth=8, len_q=0.9, len_margin=0,
                  max_calls=2, len_mode="head"):
    """Batched uncached path (MPS-friendly): every round = one CD._block_logp call over all pending
    canvases of all rows (a row's k candidates are k batch elements with the same prompt)."""
    from r3_common import choose_len
    if len_mode == "head":
        ll = lh(R3.prompt_hidden_last(model, [r["prompt_ids"] for r in rows], exit_depth, device)).float().cpu()
        Ls = choose_len(ll, len_q, margin=len_margin).tolist()
    else:
        Ls = [max(5, R4.oracle_len(r, tok, opts.with_(layout="contig"), "contig")) for r in rows]
    decs, build = [], []
    for r, L in zip(rows, Ls):
        t0 = time.process_time()
        decs.append(make_decoder5(r, L, dec, tok, opts, max_calls))
        build.append(time.process_time() - t0)
    while True:
        req = [(i, cv) for i, d in enumerate(decs) for cv in d.pending()]
        if not req:
            break
        lps, _ = CD._block_logp(model, [rows[i]["prompt_ids"] for i, _ in req], [cv for _, cv in req],
                                exit_depth, device)
        by = {}
        for (i, _), lp in zip(req, lps):
            by.setdefault(i, []).append(lp)
        for i, l in by.items():
            decs[i].update(l)
    return [out_dict(d, b) for d, b in zip(decs, build)]
