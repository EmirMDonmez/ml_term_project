"""Round 7 shared layer (r7_design.md 1.6, 2.1-2.6, 3.1-3.2, 6.1; rules in r7_selection_rule.md).  Checked by test_r7.py.
No round-1..6 file is edited.  Everything of round 6 (prompt layout, structures, skeleton, SchemaHead, pointer
candidates, rendering, Sampler) is r6_common, imported here as C; the conventions of its docstring hold unchanged.

Conventions added by round 7
----------------------------
* CALL ORDER.  "canonical" = tool-list order, "gold" = the order of r["calls"] (query-mention order); the same two
  words r6_eval.gold_struct(r, order) takes.  ORDER[trunk] is the order a fill trunk was TRAINED on and therefore
  the only order its skeletons may be laid out in: the round-7 trunks (M4, M5) canonical, every earlier fill gold.
  C.enum_structures / C.decode_structure emit canonical order, so a head structure needs no reordering for M4 / M5.
* A CANONICAL VIEW of a row is a shallow copy with calls / seg_* (/ pad_*) / target* in tool-list order (the row itself
  when it is already in that order).  Training batches, the pilot measurements and r6_train_heads.Prep / row_loss all
  take views; slot-keyed targets (C.row_targets) do not depend on the order.
* LAYOUT "contig" = M4 (r5 layout, value of k tokens = k positions), "pad" = M5 (r4 PAD-slot layout, fixed slot width).
* MODULE SIDE EFFECT (design 6.1): importing this file rebinds r6_common.value_scores_row and
  r6_common.width_logits_row to the wrappers below.  They return the round-6 tensors for a round-6 head and add the
  round-7 term only for a SchemaHead7, so r6_train_heads.row_loss / evaluate / head_decode and r6_decode.head_widths /
  ptr_values serve the new head unchanged.  Every round-7 decoder calls assert_installed() once.
  This file never changes r4_decode.get_grammar4 (r5_train is imported lazily and its rebind is undone).

Interfaces
----------
constants   TRUNK_PARAMS 52,154,848; LIMIT 53,197,944 (+2%); HEAD_PARAMS {"m4": 995861, "m5": 659971, "m5f": 733715};
            HEAD_M4, HEAD_M5; INIT {"m4": ckpt/r5_diff8_s4000.pt, "m5": ckpt/r4_diff8_pad_s2739.pt};
            LAYOUT {"m4": "contig", "m5": "pad"}; ORDER {"m4", "m5": "canonical"; "r5", "r4pad": "gold"};
            OPTS_PAD (= C.OPTS_CR with layout="pad"); FRESH4_SHA (sha256 of data_dl/diffsan/heldout_fresh4.jsonl)

call order  is_reordered(r) -> bool                    gold call order != tool-list order (two-call rows only)
            canon_calls(r) -> [call]                   r["calls"] in tool-list order
            seg_canon(r, tok) -> view                  seg_ids / seg_isval / seg_len / target / target_ids canonical
            pad_canon(r, tok) -> view                  seg_canon + r4_train.add_pad (pad_ids, pad_slot, pad_slots,
                                                       pad_len, pad_ok; pad_ok False: a string > 16 tokens)
            PadSampler(train, aug, seed, tok).draw(B)  M5 rows: the C.Sampler(seed) stream, a row that is not pad_ok
                                                       replaced from a second C.Sampler(seed + 1000); .replaced, .train

joint step  skel_batch(rows, tok, gen, layout, device, t1=False, pad_T=64) -> namespace b
               b.rows (views) .ids .noisy .attn .resp .valid .masked .isval (B, T; attn (B,1,T,T)) .plen [int] .layout
               skeleton-only noise of design 2.3 / 3.2 via r5_train.make_batch / r4_train.make_batch: literals and EOS
               visible, no tail, value positions (pad: value tokens and slot PADs) masked w.p. t (t = 1 w.p. .5);
               t1=True masks every value position (no random mask).  Rows without a slot have no masked position.
            trunk_hidden(model, b, depth=8) -> h (B, T, d)        the ONE joint forward (prompt causal, block bidirectional)
            feats_from_h(h, plen, preps, gamma=1.0) -> [C.row_feats dict]   CPU; values independent of gamma, the
               gradient into h scaled by gamma (preps = [r6_train_heads.Prep(tok)(view)])
            tok_loss(model, h, b) -> (L_tok, {"row_ce", "has", "exact": (B,) cpu})   mean over rows with a masked
               position of that row's mean CE; exact = argmax == target at every masked position
            fill_exact_t1(model, rows, tok, layout, device, depth=8, batch=8) -> dict(n, skipped, lt, fx,
               lt_reordered, n_reordered, lt_same, n_same, rows)      LT / FX of r7_selection_rule.md 3
   one training step (r7_train):
       b = skel_batch(sampler.draw(B), tok, gen, layout, device);  preps = [prep(v) for v in b.rows]
       h = trunk_hidden(model, b);  fs = feats_from_h(h, b.plen, preps, gamma)
       L_head, terms = batch_loss([row_loss(head, f, v, p) for f, v, p in zip(fs, b.rows, preps)])
       L_tok, info = tok_loss(model, h, b);  loss = L_head + L_tok

heads       SchemaHead7(d, k, widths=True, values=True)   round-6 head + w_eq (enum -> query) + cnt (count readout)
            value_scores_row(head, f, z, slots, cands), width_logits_row(head, f, z)   the installed wrappers
            soft_count(head, f, z) -> (S, 1)              the count c of the round-7 width readout
            make_head(arm) -> head ("m4" | "m5"), param_counts(model, head, depth=8) -> dict(trunk, head, total, rel)
            assert_installed()

widths      value_text(v, schema) -> str                  the text a value has inside its slot (tokenised in isolation)
            cand_width(v, schema, tok) -> int             token width of a pointer candidate / any value
            cand_widths(c, schema, tok) -> [int]          for one C.row_cands entry
            width_mass(scores, ws, feas) -> {w: mass}     softmax over the candidates with a feasible width, summed per width
            width_logmass(scores, ws, feas) -> {w: log mass}   the same in log space (finite where the mass underflows to 0)
            ptr_widths(g, st, tools, slots, cands, ps, wl, tok, wsrc="top") -> (widths | None, ptr, src)
               widths None = a slot has no feasible width (render X.FAILED); ptr {slot: the pointer's best value of the
               chosen width | None}; src {slot: "ptr" | "head"} ("head" = width-head fallback: no candidate fits)

PAD (M5)    grammar_pad(rv, tok) -> Grammar4 (pad layout, copy + range, max_calls 2)
            pad_widths(gp, st, tools) -> {slot: schema width} | None
            pad_skeleton(gp, st, tools) -> (committed, edge_mask, spans) | None     C.skeleton with pad_widths, no tail
            decode: r6_decode.fill_decoder(gp, st, pad_widths(gp, st, tools), 0, tok)   (PADs are dropped by _finish)

checkpoints save_r7(path, model, head, arm, args, step, depth=8, **extra)   C.save_m3 format + round 7, arm, order,
               layout, params; asserts the head class, the parameter counts and the +2% limit; never overwrites
            load_r7(ckpt, device="cpu") -> (model, head | None, len_head | None, info)   any round-6 / round-7 file
               (trunk + head, heads-only with a "trunk" path, plain trunk); info = the file's non-tensor fields
               (args, step, round, arm, order, layout, params, trunk, head_cfg when present)
            C.load_r6 refuses a file with a SchemaHead7 (strict keys cnt / w_eq.weight)

test sets   FROZEN ("heldout_fresh3", "heldout_fresh4"); row_prompts(path, tok) -> [prompt ids of the json row lines]
            holds_frozen(prompts, tok) -> [names of the frozen sets a list of prompt ids touches]: the CONTENT guard
               of r7_eval / r7_bench / r7_guarded / r7_train (a renamed, re-cased, cut or reordered copy has the rows)
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import constrained as CD
import data as D
import r4_decode as R4
import r6_common as C
from common import DATA, HERE
from diffusion import ladder_parameters, MASK_ID
from r2_train import anneal_mask
from r3_common import grammar_for, load_r3

FRESH4_SHA = "08ccbd0c23bd9e3545c15389e8f77aec69db2042ad9f81c71a30c93e544da113"
TRUNK_PARAMS = 52154848
LIMIT = int(1.02 * TRUNK_PARAMS)                                  # 53,197,944 (design 4)
HEAD_M4, HEAD_M5 = 995861, 659971
HEAD_PARAMS = {"m4": HEAD_M4, "m5": HEAD_M5, "m5f": 733715}
INIT = {"m4": "ckpt/r5_diff8_s4000.pt", "m5": "ckpt/r4_diff8_pad_s2739.pt"}
LAYOUT = {"m4": "contig", "m5": "pad"}
ORDER = {"m4": "canonical", "m5": "canonical", "r5": "gold", "r4pad": "gold"}       # trunk -> trained call order
OPTS_PAD = C.OPTS_CR.with_(layout="pad")
# the noise arguments of design 2.3 (r5_train.make_batch, kind 2) and 3.2 (r4_train.make_batch, kind 1): no tail
_A5 = dict(slack_gen=0, skel_t1=0.5, w_struct=2.0, pad_weight=0.5, pad_near=4, pad_far_weight=0.1)
_A4 = dict(slack_short=0, p_slack_short=0.0, slack_max=0, skel_t1=0.5, pad_weight=0.5, slot_pad_weight=1.0)


# ============================================================================ call order (design 1.6 a, 2.3)
def _tool_index(r):
    return {t["name"]: i for i, t in enumerate(r["tools"])}


def is_reordered(r):
    """Gold call order differs from the tool-list order (the order the decoder emits)."""
    idx = _tool_index(r)
    o = [idx[c["name"]] for c in r["calls"]]
    return o != sorted(o)


def canon_calls(r):
    idx = _tool_index(r)
    return sorted(r["calls"], key=lambda c: idx[c["name"]])


def seg_canon(r, tok):
    """Canonical view of a row: the segment-wise block (r3_common.add_seg) of the calls in tool-list order.  The row
    itself when it is already in that order or cannot be segmented (seg_ok False).  Memoised on the row ('_canon')."""
    if not r.get("seg_ok") or not is_reordered(r):
        return r
    if "_canon" not in r:
        calls = canon_calls(r)
        toks, tags, _ = grammar_for(r["tools"], tok, max(2, len(calls))).segment_tokens(calls)
        text = tok.decode(toks)
        view = {k: v for k, v in r.items() if not k.startswith("pad_")}
        view.update(calls=calls, seg_ids=toks, seg_isval=[t is not None for t in tags], seg_len=len(toks) + 1,
                    target=text, target_ids=tok.encode(text))
        r["_canon"] = view
    return r["_canon"]


def pad_canon(r, tok):
    """seg_canon view with the round-4 PAD-slot layout of its (tool-list order) calls: r4_train.add_pad, caps 16 / 6."""
    v = seg_canon(r, tok)
    if "_pad7" not in v:
        import r4_train
        r4_train.add_pad([v], tok)
        v["_pad7"] = True
    return v


class PadSampler:
    """M5 training rows (r7_selection_rule.md 2): the main C.Sampler(seed) stream M4 sees; a drawn row that is not
    PAD-renderable is replaced by the next renderable row of a second C.Sampler(seed + 1000), so the main random
    stream is never touched."""

    def __init__(self, train, aug, seed, tok):
        self.main, self.alt = C.Sampler(train, aug, seed), C.Sampler(train, aug, seed + 1000)
        self.train, self.tok, self.replaced = self.main.train, tok, 0

    def draw(self, B):
        out = []
        for r in self.main.draw(B):
            if not pad_canon(r, self.tok)["pad_ok"]:
                self.replaced += 1
                while not pad_canon(r, self.tok)["pad_ok"]:
                    r = self.alt.draw(1)[0]
            out.append(r)
        return out


# ============================================================================ joint batch, loss (design 2.1-2.4, 3.2)
def _r5_train():
    """r5_train without its import side effect: it rebinds r4_decode.get_grammar4 to a version whose cache survives
    R4._G4.clear() (design 6.1), which would hide the grammar build time in a bench process."""
    keep = R4.get_grammar4
    import r5_train
    R4.get_grammar4 = keep
    return r5_train


def skel_batch(rows, tok, gen, layout, device, t1=False, pad_T=64):
    """Training / pilot canvas of the rows' canonical views (module docstring).  gen: torch.Generator of the noise
    (None: a private one, for t1=True where no random mask is used)."""
    assert layout in ("contig", "pad"), layout
    gen = gen or torch.Generator().manual_seed(0)
    B = len(rows)
    if layout == "contig":
        T, vs = _r5_train(), [seg_canon(r, tok) for r in rows]
        ids, _, resp, valid, masked, _, isval, plen, _, _ = T.make_batch(vs, [2] * B, gen, SimpleNamespace(pad_T=pad_T, **_A5), "cpu")
        blk = [len(v["seg_ids"]) for v in vs]
    else:
        import r4_train as T
        vs = [pad_canon(r, tok) for r in rows]
        bad = [v["id"] for v in vs if not v["pad_ok"]]
        assert not bad, ("rows that the PAD layout cannot render (use PadSampler / filter pad_ok)", bad)
        ids, _, resp, valid, masked, _, isval, _, plen, _, _ = T.make_batch(vs, [1] * B, gen, SimpleNamespace(pad_T=pad_T, **_A4), "cpu")
        blk = [len(v["pad_ids"]) for v in vs]
    plen = plen.tolist()
    assert max(blk) < T.LMAX and valid.sum(1).tolist() == [p + n + 1 for p, n in zip(plen, blk)], "truncated block or a tail"
    # make_batch masks the whole block of a row without a value slot (its 'plan' fallback): such a row is not noised
    masked = isval.clone() if t1 else masked & isval
    noisy = torch.where(masked, torch.full_like(ids, MASK_ID), ids)
    ids, noisy, resp, valid, masked, isval = (x.to(device) for x in (ids, noisy, resp, valid, masked, isval))
    return SimpleNamespace(rows=vs, ids=ids, noisy=noisy, attn=anneal_mask(resp, valid, 1.0), resp=resp, valid=valid,
                           masked=masked, isval=isval, plen=plen, layout=layout)


def trunk_hidden(model, b, depth=8):
    return model.hidden(b.noisy, attn_mask=b.attn, exit_depth=depth)


def feats_from_h(h, plen, preps, gamma=1.0):
    """Head inputs of every row from the joint forward (the gather of r6_train_m3.m3_feats: h_last, query-token
    states, anchors; moved to CPU).  The values do not depend on gamma (bit for bit); the gradient that flows back
    into h, and so into the trunk, is gamma x the head-loss gradient (design 2.4)."""
    out = []
    for b, p in enumerate(preps):
        lay = p["lay"]
        keys = list(lay["anchors"])
        nq = lay["q_last"] - lay["q_first"] + 1
        idx = [plen[b] - 1] + list(range(1 + lay["q_first"], 2 + lay["q_last"])) + [1 + lay["anchors"][k] for k in keys]
        x = h[b, torch.tensor(idx, device=h.device)].float().cpu()
        if gamma != 1.0:
            x = x.detach() + gamma * (x - x.detach())              # x - x.detach() is exactly 0
        out.append({"h_last": x[0], "q": x[1:1 + nq], "q_first": lay["q_first"], "anchors": dict(zip(keys, x[1 + nq:]))})
    return out


def tok_loss(model, h, b):
    """L_tok of design 2.4: mean over the rows with a masked position of the mean cross-entropy (nats) over that
    row's masked positions; position p is predicted from the state at p - 1 (r5_train.loss_and_stats).  Every weight
    is 1 (slot PADs included).  A batch without a masked position gives a zero that still back-propagates."""
    B = b.ids.shape[0]
    bi, ti = b.masked.nonzero(as_tuple=True)
    if not len(bi):
        z = torch.zeros(B)
        return h.sum() * 0.0, {"row_ce": z, "has": z.bool(), "exact": z.bool()}
    logits = model.unembed(h[bi, ti - 1]).float()
    tgt = b.ids[bi, ti]
    ce = F.cross_entropy(logits, tgt, reduction="none")
    zero = torch.zeros(B, device=ce.device)
    n = zero.index_add(0, bi, torch.ones_like(ce))
    row = zero.index_add(0, bi, ce) / n.clamp(min=1)
    has = n > 0
    wrong = zero.index_add(0, bi, (logits.detach().argmax(-1) != tgt).float())
    return row[has].mean(), {"row_ce": row.detach().cpu(), "has": has.cpu(), "exact": (has & (wrong == 0)).cpu()}


@torch.no_grad()
def fill_exact_t1(model, rows, tok, layout, device, depth=8, batch=8):
    """LT and FX of r7_selection_rule.md 3 on the slot rows among `rows` (call rows with at least one value slot):
    block in tool-list order, every value position masked, literals and EOS visible.  lt = mean row CE, fx = share of
    rows with every masked argmax (full vocabulary) right; lt_reordered / lt_same split by is_reordered (logged, no
    rule reads them).  skipped = slot rows that cannot be rendered (seg_ok False; pad: a string > 16 tokens); they
    are in neither mean."""
    view = pad_canon if layout == "pad" else seg_canon
    slot = [r for r in rows if any(c.get("arguments") for c in r["calls"])]
    use = [r for r in slot if r.get("seg_ok") and (layout != "pad" or view(r, tok)["pad_ok"])]
    was = model.training
    model.eval()
    per = []
    for i in range(0, len(use), batch):
        rb = use[i:i + batch]
        b = skel_batch(rb, tok, None, layout, device, t1=True)
        _, info = tok_loss(model, trunk_hidden(model, b, depth), b)
        assert bool(info["has"].all())
        per += [{"id": r["id"], "ce": float(c), "exact": bool(e), "reordered": is_reordered(r)}
                for r, c, e in zip(rb, info["row_ce"], info["exact"])]
    model.train(was)
    mean = lambda xs: sum(xs) / len(xs) if xs else None          # noqa: E731  (None, not NaN: the pilot file is JSON)
    ro, same = [p["ce"] for p in per if p["reordered"]], [p["ce"] for p in per if not p["reordered"]]
    return {"n": len(per), "skipped": len(slot) - len(use), "lt": mean([p["ce"] for p in per]),
            "fx": mean([float(p["exact"]) for p in per]), "lt_reordered": mean(ro), "n_reordered": len(ro),
            "lt_same": mean(same), "n_same": len(same), "rows": per}


# ============================================================================ round-7 head (design 2.2)
class SchemaHead7(C.SchemaHead):
    """The round-6 SchemaHead plus the two terms the round-6 audit asked for (r6_ERRATA 2, 6):
      values: w_eq (k x k, no bias): enum score(v) += max over query tokens i of (W_eq a_v) . a_i
      widths: cnt = (b, alpha), init (0, -4): logits_w -= softplus(alpha) * |c - w|, c = sum_i sigmoid((W_q z).a_i/16 + b)
    widths=True, values=True (M4): 995,861 parameters.  cfg["head"] = "r7" marks the checkpoint."""

    def __init__(self, d=768, k=256, widths=True, values=True, n_width=C.N_WIDTH):
        super().__init__(d, k, widths, values, n_width)
        self.cfg["head"] = "r7"
        if values:
            self.w_eq = nn.Linear(k, k, bias=False)
        if widths:
            self.cnt = nn.Parameter(torch.tensor([0.0, -4.0]))


_R6_VALUE = getattr(C.value_scores_row, "_r6", C.value_scores_row)        # the round-6 functions (reload safe)
_R6_WIDTH = getattr(C.width_logits_row, "_r6", C.width_logits_row)


def soft_count(head, f, z):
    """(S, 1) soft number of query tokens each slot's gate selects: a SUM over the query tokens, where the round-6
    readout has an attention average that carries no count."""
    aq = head.anchor(f["q"])
    return torch.sigmoid(head.w_q(z) @ aq.T / 16.0 + head.cnt[0]).sum(-1, keepdim=True)


def width_logits_row(head, f, z):
    """C.width_logits_row; for a SchemaHead7 minus softplus(alpha) * |c - w| for w = 1..n_width."""
    wl = _R6_WIDTH(head, f, z)
    if not isinstance(head, SchemaHead7):
        return wl
    w = torch.arange(1, wl.shape[-1] + 1, device=wl.device)
    return wl - F.softplus(head.cnt[1]) * (soft_count(head, f, z) - w).abs()


def value_scores_row(head, f, z, slots, cands):
    """C.value_scores_row; for a SchemaHead7 every enum value also looks for its own evidence in the query."""
    out = _R6_VALUE(head, f, z, slots, cands)
    if not isinstance(head, SchemaHead7):
        return out
    aq = None
    for i, s in enumerate(slots):
        c = cands[s]
        if c["values"] and c["kind"] == "enum":
            aq = head.anchor(f["q"]) if aq is None else aq
            av = head.anchor(torch.stack([f["anchors"][a] for a in c["anchors"]]))
            out[i] = out[i] + (head.w_eq(av) @ aq.T).amax(-1)
    return out


value_scores_row._r6, width_logits_row._r6 = _R6_VALUE, _R6_WIDTH
C.value_scores_row, C.width_logits_row = value_scores_row, width_logits_row


def assert_installed():
    assert C.value_scores_row is value_scores_row and C.width_logits_row is width_logits_row, \
        "r6_common does not carry the round-7 scorers (r7_common reloaded or r6_common rebound?)"


def make_head(arm):
    """Untrained head of a trained arm (r7_selection_rule.md 2): m4 = the round-7 head, m5 = the round-6 structure
    parts only.  The caller sets the n-calls prior (head.set_prior), as M3."""
    head = SchemaHead7(widths=True, values=True) if arm == "m4" else C.SchemaHead(widths=False, values=False)
    n = sum(p.numel() for p in head.parameters())
    assert n == HEAD_PARAMS[arm], (arm, n)
    return head


def param_counts(model, head, depth=8):
    nt = sum(p.numel() for p in ladder_parameters(model, depth))
    nh = sum(p.numel() for p in head.parameters()) if head is not None else 0
    return {"trunk": nt, "head": nh, "total": nt + nh, "rel": (nt + nh) / TRUNK_PARAMS - 1}


# ============================================================================ pointer -> width (design 2.6)
def value_text(v, schema):
    """The text of value v inside its slot, which the grammar and the targets tokenise in isolation
    (constrained.Grammar.segment_tokens): strings of a string slot without quotes, anything else as compact JSON;
    a number of a numeric slot first through C.number_value (the value C.render_calls writes)."""
    if schema.get("type") in ("integer", "number") and isinstance(v, (int, float)) and not isinstance(v, bool):
        v = C.number_value(v, schema)
    js = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return js[1:-1] if isinstance(v, str) and CD._is_str_slot(schema) else js


def cand_width(v, schema, tok):
    return len(tok.encode(value_text(v, schema)))


def cand_widths(c, schema, tok):
    return [cand_width(v, schema, tok) for v in c["values"]]


def width_mass(scores, ws, feas):
    """{width: summed softmax mass} over the candidates whose width is feasible (the `marg` rule; K2 reads it)."""
    ok = [n for n, w in enumerate(ws) if w in feas]
    out = {}
    if ok:
        for n, p in zip(ok, torch.softmax(scores.detach().float()[ok], 0).tolist()):
            out[ws[n]] = out.get(ws[n], 0.0) + p
    return out


def width_logmass(scores, ws, feas):
    """width_mass in log space: {width: log of the summed softmax mass}.  M4-K2 adds the log mass to a canvas score;
    a float32 mass is exactly 0.0 once a width is about 104 logits below the top, and math.log(0.0) raises."""
    ok = [n for n, w in enumerate(ws) if w in feas]
    if not ok:
        return {}
    lp = torch.log_softmax(scores.detach().float()[ok], 0)
    return {w: float(torch.logsumexp(lp[[i for i, n in enumerate(ok) if ws[n] == w]], 0))
            for w in dict.fromkeys(ws[n] for n in ok)}


def ptr_widths(g, st, tools, slots, cands, ps, wl, tok, wsrc="top"):
    """Design 2.6: the width of every slot from the pointer.  F_s = C.slot_widths(g, uid) (grammar-feasible).
      top   width of the highest-scoring candidate whose width is in F_s
      marg  argmax over w in F_s of the summed softmax mass of the candidates of width w (ties -> the smaller width)
      no candidate with a width in F_s -> the width head masked to F_s (wl row of the slot; src "head")
      F_s empty -> (None, ...): the caller renders a failed call
    ps = C.value_scores_row(head, f, z, slots, cands), wl = C.width_logits_row(head, f, z) (same slot order).
    -> (widths {slot: w} | None, ptr {slot: best candidate value of the chosen width | None}, src {slot: ptr | head})."""
    assert wsrc in ("top", "marg"), wsrc
    widths, ptr, src = {}, {}, {}
    for i, s in enumerate(slots):
        feas = C.slot_widths(g, C.uid_of(st, tools, s))
        if not feas:
            return None, ptr, src
        ws = cand_widths(cands[s], C._schema(tools, *s), tok)
        ok = [n for n, w in enumerate(ws) if w in feas]
        if not ok:
            widths[s], ptr[s], src[s] = C.choose_widths(wl[i:i + 1], [s], {s: feas})[s], None, "head"
            continue
        sc = ps[i].detach()
        if wsrc == "marg":
            m = width_mass(sc, ws, feas)
            w = max(sorted(m), key=m.get)
            ok = [n for n in ok if ws[n] == w]
        best = max(ok, key=lambda n: (float(sc[n]), -n))
        widths[s], ptr[s], src[s] = ws[best], cands[s]["values"][best], "ptr"
    return widths, ptr, src


# ============================================================================ PAD-slot skeleton (design 3.1)
def grammar_pad(rv, tok):
    """Grammar4 of the row's query in the PAD-slot layout (not r6_decode.grammar: it forces layout='contig')."""
    return R4.get_grammar4(rv["tools"], R4.query_of_prompt(rv["prompt_ids"], tok), tok, OPTS_PAD)


def pad_widths(gp, st, tools):
    """{slot: fixed width}: in the PAD grammar every slot has exactly one feasible width, its schema width (16
    strings, 6 numbers, the longest value for enums).  None if a slot has no feasible width (failed call)."""
    out = {}
    for s in C.slots_of(st):
        uid = C.uid_of(st, tools, s)
        w = C.slot_widths(gp, uid)
        if not w:
            return None
        assert w == [gp.slots[uid]["max_len"]], (s, w)
        out[s] = w[0]
    return out


def pad_skeleton(gp, st, tools):
    """PAD skeleton of a structure in the order st is given in: literals, every slot its schema width of MASKs, EOS,
    no tail.  An optional key that is not in st does not appear at all."""
    w = pad_widths(gp, st, tools)
    return None if w is None else C.skeleton(gp, st, w, 0)


# ============================================================================ checkpoints
def save_r7(path, model, head, arm, args, step, depth=8, **extra):
    """Trunk + head checkpoint of a trained round-7 arm in the C.save_m3 format, with round 7, the arm, its call
    order and layout and the parameter counts.  Asserts the design's counts and the +2% limit; never overwrites."""
    n = param_counts(model, head, depth)
    assert arm in LAYOUT and n["trunk"] == TRUNK_PARAMS and n["head"] == HEAD_PARAMS[arm] and n["total"] <= LIMIT, (arm, n)
    assert isinstance(head, SchemaHead7) == (arm == "m4"), (arm, type(head).__name__)
    assert not os.path.exists(path), f"refusing to overwrite {path}"
    C.save_m3(path, model, head, args, step, depth, round=7, arm=arm, order=ORDER[arm], layout=LAYOUT[arm], params=n,
              **extra)


def load_head7(sd, device="cpu"):
    cfg = sd["head_cfg"]
    cls = SchemaHead7 if cfg.get("head") == "r7" else C.SchemaHead
    h = cls(**{k: cfg[k] for k in ("d", "k", "widths", "values", "n_width")})
    h.load_state_dict(sd["schema_head"])
    return h.to(device).eval()


def load_r7(ckpt, device="cpu", engram_mode="zero_masked"):
    """C.load_r6 that also builds a SchemaHead7 -> (model, head | None, len_head | None, info)."""
    sd = torch.load(ckpt, map_location="cpu")
    trunk = sd.get("trunk") or ckpt
    if not os.path.isabs(trunk) and not os.path.exists(trunk):
        trunk = os.path.join(HERE, trunk)
    model, lh, _ = load_r3(trunk, device, engram_mode)
    head = load_head7(sd, device) if "schema_head" in sd else None
    info = {k: sd[k] for k in ("args", "step", "round", "arm", "order", "layout", "params", "trunk", "head_cfg") if k in sd}
    return model, head, lh, info


# ============================================================================ frozen test sets by content (design 5.1)
FROZEN = ("heldout_fresh3", "heldout_fresh4")
_FROZEN = {}


def _prompt(x, tok):
    return tuple(tok.encode(D.render_prompt(x["tools"], x["query"], x.get("system"))))


def row_prompts(path, tok):
    """Prompt token ids of every line of `path` that is a json row with tools and a query.  Anything else (a
    checkpoint, an eval json, a missing file) gives []."""
    out = []
    try:
        for line in open(path, encoding="utf-8"):
            try:
                out.append(_prompt(json.loads(line), tok))
            except (ValueError, KeyError, TypeError):
                pass
    except (OSError, UnicodeDecodeError):
        pass
    return out


def holds_frozen(prompts, tok):
    """Names of the frozen test sets that share a prompt (tools + query + system, token for token) with `prompts`.
    Data only.  A split name in another case, a renamed file and a cut or reordered copy all still hold the rows;
    no prompt of train_r3, r5_aug, dev, heldout_clean, heldout_fresh or heldout_fresh2 is in either set (check 13)."""
    for n in FROZEN:
        if n not in _FROZEN:
            _FROZEN[n] = set(row_prompts(os.path.join(DATA, f"{n}.jsonl"), tok))
            assert len(_FROZEN[n]) == 300, (n, len(_FROZEN[n]))
    seen = {tuple(p) for p in prompts}
    return [n for n in FROZEN if seen & _FROZEN[n]]
