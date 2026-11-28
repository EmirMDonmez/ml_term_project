"""Round 7 decoders (r7_design.md 2.6-2.7, 3.1-3.3, 5.4).  Pure functions of (prompt view, head outputs, log-probs),
in the r5_bench plug-in protocol of r6_decode (.done, .requests() -> [canvas], .update([lp]), .result(), .forwards /
.positions / .L_b).  r7_eval.py drives them, r7_bench.py times them.  Checked by test_r7.py (9, 11, 15, 18, 21, 25).

No function here reads a gold row except goldw_str, the oracle of the `osws` arms; plan_widths takes oracle widths
as an explicit argument (`goldw`).  This file does not import r5_train (design 6.1) and writes no AR automaton: the
AR|OS and AR|OSW automata are r6_decode.ar_cn(structure=..., widths=...).

  Shot7(g, skeleton, tok, post)       X.Shot that keeps the slot spans and the clamped log-probs; post(d) may rewrite
                                      d.tokens after the Viterbi (PoE, score='norm')
  fill7(g, st, widths, tok, post)     skeleton of structure st with the given widths -> Shot7 (FAILED if widths is None)
  plan_widths(head, f, u, g, st, tools, cands, tok, wkind, wsrc, goldw) -> plan    the width decision of one structure:
        wkind 'ptr'  K.ptr_widths (the pointer's value fixes the width; width-head fallback)        M4
              'head' X.head_widths (width head masked to the feasible widths)                       M4W, M2
              'gold' goldw as given, no head is read                                                osw arms
        goldw with 'ptr' / 'head': replaces the decision on exactly the slots it names               osws arms
  m4_values(head, f, u, st, rv, lay, tok, arm, ...)   value path of M4 / M4W / M4P / M4-PoE / M4-K2 for a GIVEN structure
  m4_decoder(head, f, rv, lay, tok, arm, wsrc, k2)    design 2.6 from prompt states (structure MAP + m4_values)
  poe_post(plan, tools, cands, tok)   M4-PoE: every enumerable slot re-chosen by fill log-prob + pointer log-prob
  k2_alt / K2                         M4-K2: second width of the least confident enumerable slot, two skeletons, the
                                      fill picks
  m5_decoder(gp, st, tools, tok, score, two)     M5 / M5F / x_m3_pad (PAD skeleton, ONE forward); two=True: M5-2F
  m5_from_states(head, f, rv, lay, tok, score, two)   the same from prompt states (bench)
  slot_report(d, tools, cands, tok)   per-slot record of a finished M4-family fill (pointer value, fill value, agree, ...)
  goldw_str(r, g, st, cands, tok)     ORACLE: gold token widths of the copy-string slots + the pointer candidates of
                                      those slots restricted to that width (the slots ar_cn(widths=...) restricts)
  copy_slots(g, st, tools), ar_copy_slots(rv, tok, st)   the copy-string slots on the fill side / on the AR side
  unif_p(widths, gcands)              osws_unif: expected exact of a uniform choice among gold-width candidates
  pin_values(d, values, tools, tok)   test only: the 'pinned fill' of design 2.7 (= M4P, proved by check 9)
"""
from __future__ import annotations

from types import SimpleNamespace

import torch

import r4_decode as R4
import r5_decode as R5
import r6_common as C
import r6_decode as X
import r7_common as K
from diffusion import PAD_ID

NEG = float("-inf")
M4_ARMS = ("m4", "m4w", "m4p", "m4poe", "m4k2")


def slot_of(g, uid):
    return uid[1], C.tool_keys(g.tools[uid[1]])[0][uid[2]]


def value_ids(v, schema, tok):
    return tok.encode(K.value_text(v, schema))


# ============================================================================ one fill forward
class Shot7(X.Shot):
    """X.Shot (skeleton, grammar-forced positions committed, ONE forward, Viterbi pinned to the skeleton) that keeps
    spans [(uid, start, width)] and the clamped log-probs lp of its forward.  post(d), if given, may rewrite d.tokens."""

    def __init__(self, g, sk, tok, post=None):
        c, em, self.spans = sk
        super().__init__(g, c, em, tok, force_em=em)
        self.post, self.lp, self.plan = post, None, None

    def update(self, lps):
        assert not self.done and len(lps) == 1
        self.open = self.c < 0                                   # the positions this forward decides
        self.lp = R5.clamp_lp(lps[0], self.c)
        path = self.g.viterbi(*R5.fast_g(self.g).emissions(self.lp), self.em)
        self.tokens = None if path is None else list(path["tokens"])
        if self.tokens is not None and self.post is not None:
            self.post(self)
        self.forwards += 1
        self.positions += len(self.c)
        self.done = True

    def score(self, mean=False):
        """Log-prob of the decoded tokens summed (mean=True: averaged) over the positions the forward decided;
        0 for a canvas that needed no forward, -inf without a valid completion."""
        if self.tokens is None:
            return NEG
        if self.lp is None or not bool(self.open.any()):
            return 0.0
        pos = self.open.nonzero().flatten()
        v = self.lp[pos, torch.tensor(self.tokens)[pos]]
        return float(v.mean() if mean else v.sum())


def fill7(g, st, widths, tok, post=None, cls=Shot7):
    """X.fill_decoder(g, st, widths, 0, tok) with a Shot7: no tail.  A structure without a slot is done at once."""
    if widths is None:
        return X.text_done(X.FAILED, tok)
    return cls(g, C.skeleton(g, st, widths, 0), tok, post)


def slot_tokens(d):
    """{slot: value token ids the decoder wrote (slot PADs dropped)}; {} for a failed decode."""
    if getattr(d, "tokens", None) is None or not hasattr(d, "spans"):
        return {}
    return {slot_of(d.g, uid): [t for t in d.tokens[s:s + w] if t != PAD_ID] for uid, s, w in d.spans}


# ============================================================================ M4 family (design 2.6, 2.7)
@torch.no_grad()
def plan_widths(head, f, u, g, st, tools, cands, tok, wkind="ptr", wsrc="top", goldw=None):
    """-> namespace(st, slots, widths {slot: w} | None, ptr {slot: value | None}, src {slot: ptr | head | gold}, ps).
    widths None: a slot has no feasible width (the caller renders X.FAILED).  goldw is an ORACLE handed in by the
    caller (module docstring); with wkind 'gold' it must name every slot."""
    slots = C.slots_of(st)
    p = SimpleNamespace(st=st, slots=slots, widths={}, ptr={}, src={}, ps=None)
    if not slots:
        return p
    if wkind == "gold":
        p.widths = {s: goldw[s] for s in slots}
    elif wkind == "head":
        p.widths = X.head_widths(head, f, u, g, st, tools)
    else:
        assert wkind == "ptr", wkind
        z = C.slot_z(head, f, u, slots)
        p.ps = C.value_scores_row(head, f, z, slots, cands)
        p.widths, p.ptr, p.src = K.ptr_widths(g, st, tools, slots, cands, p.ps, C.width_logits_row(head, f, z), tok, wsrc)
    if p.widths is None:
        return p
    for s in slots:
        p.src.setdefault(s, wkind)
        p.ptr.setdefault(s, None)
    if goldw and wkind != "gold":
        for s, w in goldw.items():
            p.widths[s], p.src[s], p.ptr[s] = w, "gold", None
    return p


def poe_post(p, tools, cands, tok):
    """M4-PoE (design 2.7): after the forward every enumerable slot (a grammar slot with a finite candidate list,
    i.e. copy / enum, whose width the pointer chose) is re-chosen as the argmax over the pointer candidates of that
    width of sum_i lp[p + i, tok_i] + log softmax(pointer scores)[c].  No temperature.  Ties keep the Viterbi value."""
    def post(d):
        for uid, s0, w in d.spans:
            s = slot_of(d.g, uid)
            if p.src.get(s) != "ptr" or d.g.slots[uid]["cands"] is None:
                continue
            lpp = torch.log_softmax(p.ps[p.slots.index(s)].detach().float(), 0)
            cur, pos, sch, best = d.tokens[s0:s0 + w], torch.arange(s0, s0 + w), C._schema(tools, *s), None
            lang = {tuple(x) for _, x in d.g.slots[uid]["cands"]}          # the fill language of the slot
            for n, v in enumerate(cands[s]["values"]):
                ids = value_ids(v, sch, tok)
                if len(ids) != w or tuple(ids) not in lang:
                    continue
                key = (float(d.lp[pos, torch.tensor(ids)].sum()) + float(lpp[n]), ids == cur)
                if best is None or key > best[0]:
                    best = (key, ids)
            if best is not None and best[0][0] > NEG:
                d.tokens[s0:s0 + w] = best[1]
    return post


def k2_alt(p, g, tools, cands, tok):
    """M4-K2 slot choice (design 2.7): s* = the ENUMERABLE pointer-width slot (grammar cands not None, i.e. copy /
    enum, as poe_post; number and e-mail slots are never s*) with the smallest top width mass under `marg` among the
    slots with at least two candidate widths in F_s (ties -> the first slot); w2 = its highest-mass width other than
    the one M4 chose.  Masses are compared and returned in log space (K.width_logmass): a width far below the top has
    float32 mass 0.0.  -> (s*, w2, {width: log mass}, the pointer's best value of width w2) | None."""
    best = None
    for i, s in enumerate(p.slots):
        if p.src[s] != "ptr" or g.slots[C.uid_of(p.st, tools, s)]["cands"] is None:
            continue
        # shortcut: tokenises the slot's candidates a second time (K.ptr_widths does not return the widths);
        # return them from ptr_widths if M4-K2's host time ever matters
        ws = K.cand_widths(cands[s], C._schema(tools, *s), tok)
        m = K.width_logmass(p.ps[i], ws, C.slot_widths(g, C.uid_of(p.st, tools, s)))
        if len(m) >= 2 and (best is None or max(m.values()) < best[0]):
            best = (max(m.values()), i, s, m, ws)
    if best is None:
        return None
    _, i, s, m, ws = best
    w2 = max((w for w in sorted(m) if w != p.widths[s]), key=m.get)
    n = max((n for n, w in enumerate(ws) if w == w2), key=lambda n: (float(p.ps[i][n]), -n))
    return s, w2, m, cands[s]["values"][n]


class K2:
    """M4-K2: two skeletons (M4's own and the one with the second width of s*), ONE fill forward each, run one
    after the other (cached_forward needs equal lengths; both are charged).  Output = the canvas with the higher
    score = Viterbi log-prob over the decided positions (summed, or averaged for k2='mean') + log pointer mass of
    its width for s*.  A tie keeps M4's canvas."""

    def __init__(self, shots, logm, mean, slot, ws):
        self.shots, self.logm, self.mean, self.slot, self.ws = shots, logm, mean, slot, ws
        self.L_b = self.L = max(d.L_b for d in shots)

    @property
    def done(self):
        return all(d.done for d in self.shots)

    @property
    def forwards(self):
        return sum(d.forwards for d in self.shots)

    @property
    def positions(self):
        return sum(d.positions for d in self.shots)

    def requests(self):
        return next(d for d in self.shots if not d.done).requests()

    def update(self, lps):
        next(d for d in self.shots if not d.done).update(lps)

    def scores(self):
        return [d.score(self.mean) + lm for d, lm in zip(self.shots, self.logm)]

    def best(self):
        sc = self.scores()
        return self.shots[0 if sc[0] >= sc[1] else 1]

    def result(self):
        return self.best().result()


def chosen(d):
    """The single-canvas decoder whose result is the output (K2: the picked canvas)."""
    return d.best() if isinstance(d, K2) else d


def m4_fill(p, g, tools, cands, tok, arm="m4", k2="sum"):
    """Width plan -> decoder.  m4 / m4w: ONE forward, the fill is free among all grammar values of the chosen
    widths (copy + range, e-mail str_free) and its value is the output, also where it differs from the pointer's."""
    d = fill7(g, p.st, p.widths, tok, poe_post(p, tools, cands, tok) if arm == "m4poe" else None)
    d.plan = p
    if arm == "m4k2" and p.widths is not None and p.ps is not None:
        alt = k2_alt(p, g, tools, cands, tok)
        if alt is not None:
            s, w2, m, v2 = alt
            p2 = SimpleNamespace(**{**vars(p), "widths": {**p.widths, s: w2}, "ptr": {**p.ptr, s: v2}})
            d2 = fill7(g, p.st, p2.widths, tok)
            d2.plan = p2
            d = K2([d, d2], [m[p.widths[s]], m[w2]], k2 == "mean", s, [p.widths[s], w2])
    return d


@torch.no_grad()
def m4_values(head, f, u, st, rv, lay, tok, arm="m4", wsrc="top", k2="sum", g=None, cands=None, goldw=None, wkind=None):
    """Value path of an M4-family arm for a GIVEN structure (head MAP or gold; laid out in the order st is in).
    arm m4p: the pointer's own values (X.ptr_values + X.ptr_decoder; zero fill forwards, an empty candidate list
    renders a failed call).  u = head.context(f['h_last']).  The decoder carries .plan (None for m4p)."""
    assert arm in M4_ARMS and wsrc in ("top", "marg") and k2 in ("sum", "mean"), (arm, wsrc, k2)
    K.assert_installed()
    tools = rv["tools"]
    wkind = wkind or ("head" if arm == "m4w" else "ptr")
    if cands is None and (arm == "m4p" or wkind == "ptr"):
        cands = C.row_cands(rv, tok, lay)
    if arm == "m4p":
        d = X.ptr_decoder(st, X.ptr_values(head, f, u, st, cands), tok)
        d.plan = None
        return d
    g = g or X.grammar(rv, tok)
    return m4_fill(plan_widths(head, f, u, g, st, tools, cands, tok, wkind, wsrc, goldw), g, tools, cands, tok, arm, k2)


@torch.no_grad()
def m4_decoder(head, f, rv, lay, tok, arm="m4", wsrc="top", k2="sum"):
    """Design 2.6 from the prompt states of ONE prefill: exact structure MAP (AR-language pruning only), then
    m4_values.  r7_eval.Row7 runs the same two steps with per-row memos."""
    st, sl = X.head_structure(head, f, rv["tools"], C.admissible_fast(rv["tools"], lay["query"], tok))
    return m4_values(head, f, sl["u"], st, rv, lay, tok, arm, wsrc, k2)


# ============================================================================ M5 family (design 3.1-3.3)
def norm_post(d):
    """score='norm': R4.norm_rescore on the skeleton's slots (mean value log-prob + mean PAD log-prob)."""
    R4.norm_rescore(d.g, d.tokens, d.lp, d.spans, d.c)


class TwoPass(Shot7):
    """M5-2F (design 3.2).  Forward 1 as M5; only each slot's length k (its PAD boundary) is kept and the slot PADs
    are committed.  Forward 2 writes the value tokens with the boundary visible: PAD is masked below k, the committed
    PADs fix everything from k on.  If forward 1 commits no PAD the canvas is unchanged and forward 2 is skipped
    (it would return the same log-probs)."""
    stage = 0

    def update(self, lps):
        if self.stage == 0:
            c0 = self.c.clone()
            super().update(lps)
            if self.tokens is None:
                return
            self.k = {uid: sum(t != PAD_ID for t in self.tokens[s:s + w]) for uid, s, w in self.spans}
            for uid, s, w in self.spans:
                c0[s + self.k[uid]:s + w] = PAD_ID
            if bool((c0 != self.c).any()) and bool((c0 < 0).any()):
                self.c, self.stage, self.done = c0, 1, False
            return
        lp = lps[0].clone()
        for uid, s, w in self.spans:
            lp[s:s + self.k[uid], PAD_ID] = NEG
        super().update([lp])


def m5_decoder(gp, st, tools, tok, score="sum", two=False):
    """PAD skeleton of structure st (every slot its schema width), forced positions committed, ONE forward, Viterbi
    in gp: value and in-slot length together from per-position marginals.  two=True: M5-2F."""
    assert score in ("sum", "norm"), score
    return fill7(gp, st, K.pad_widths(gp, st, tools), tok, norm_post if score == "norm" else None, TwoPass if two else Shot7)


@torch.no_grad()
def m5_from_states(head, f, rv, lay, tok, score="sum", two=False):
    st, _ = X.head_structure(head, f, rv["tools"], C.admissible_fast(rv["tools"], lay["query"], tok))
    return m5_decoder(K.grammar_pad(rv, tok), st, rv["tools"], tok, score, two)


# ============================================================================ per-slot record, oracles, controls
def slot_report(d, tools, cands, tok):
    """[{slot 't.k', kind, w, src, fill (text)} + for a pointer-width slot {ptr, agree, n_same}] of a finished fill
    that carries a width plan: agree = the fill wrote the pointer's value token for token; n_same = pointer
    candidates of the chosen width.  For a copy / enum slot that is the fill's choice set (r7_report's uniform
    baseline); for a number or e-mail slot it is not: there the fill is free over the grammar's whole language."""
    d = chosen(d)
    p, got = getattr(d, "plan", None), slot_tokens(d)
    if p is None or p.widths is None or not got:
        return []
    out = []
    for s in p.slots:
        sch = C._schema(tools, *s)
        rec = {"slot": f"{s[0]}.{s[1]}", "kind": d.g.slots[C.uid_of(p.st, tools, s)]["kind"], "w": p.widths[s],
               "src": p.src[s], "fill": tok.decode(got[s])}
        if p.src[s] == "ptr":
            rec.update(ptr=p.ptr[s], agree=got[s] == value_ids(p.ptr[s], sch, tok),
                       n_same=sum(w == p.widths[s] for w in K.cand_widths(cands[s], sch, tok)))
        out.append(rec)
    return out


def copy_slots(g, st, tools):
    """The copy-string slots of st in grammar g: exactly the slots r4_constraints.RowConstraints.str holds for the
    AR|OS reduced schema, i.e. the slots ar_cn(widths=...) restricts (test_r7 check 21)."""
    return [s for s in C.slots_of(st) if g.slots[C.uid_of(st, tools, s)]["kind"] == "copy"]


def ar_copy_slots(rv, tok, st, cfg="copy_range"):
    """The slots r6_decode.ar_cn(structure=st, widths=...) restricts on the AR side: RowConstraints.str of the AR|OS
    reduced schema (built as ar_cn builds it).  r7_eval asserts copy_slots == this on every osws row."""
    rc = X.RC.RowConstraints(X.reduced_tools(rv["tools"], st), X.RC.query_of_prompt(rv["prompt_ids"], tok), tok,
                             X.CD.get_vocab(tok), X.RA.parse_cfg(cfg)[0])
    return sorted(rc.str)


def goldw_str(r, g, st, cands, tok):
    """ORACLE of the `osws` arms (design 1.6 b), the only function of this file that reads a gold row.
    -> ({copy-string slot: gold token width}, cands with those slots restricted to their gold-width candidates
    (r6_eval.goldw_cands, kept for those slots only); enum / number / format slots are left alone)."""
    import r6_eval as E
    copy = copy_slots(g, st, r["tools"])
    gw, gc = C.row_targets(r, tok)["widths"], E.goldw_cands(r, cands, tok)
    return {s: gw[s] for s in copy}, {**cands, **{s: gc[s] for s in copy}}


def unif_p(widths, gcands):
    """osws_unif: expected exact of a uniform choice among the gold-width candidates of every copy-string slot,
    every other slot taken as right: prod_s 1 / n_s (no sampling)."""
    p = 1.0
    for s in widths:
        p /= max(1, len(gcands[s]["values"]))
    return p


def pin_values(d, values, tools, tok):
    """Test only (design 2.7, check 9): commit the tokens of {slot: value} into the canvas of an undecoded Shot7,
    so that its Viterbi can only return those values.  d.done stays False: the caller still runs update()."""
    for uid, s0, w in d.spans:
        s = slot_of(d.g, uid)
        ids = value_ids(values[s], C._schema(tools, *s), tok)
        assert len(ids) == w, (s, ids, w)
        d.c[s0:s0 + w] = torch.tensor(ids)
    return d
