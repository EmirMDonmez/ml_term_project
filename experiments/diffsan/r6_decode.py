"""Round 6 decoders (r6_design.md 2.3-2.5, 3.2-3.3, 5.4).  Pure functions of (prompt view, head outputs,
log-probs); r6_eval.py drives them, r6_bench.py times them.  Gold enters only the oracle-structure (OS)
helpers, which take the gold structure as an explicit argument.

Decoders follow the r5_bench plug-in protocol: .done, .requests() -> [canvas], .update([lp]), .result()
-> (response_ids, text), .forwards / .positions / .L_b.

  grammar(rv, tok, opts)                       Grammar4 (contig, max_calls 2) of the row's query
  head_structure(head, f, tools, adm)          exact joint MAP over enum_structures(tools, adm) -> (structure, sl)
  head_widths(head, f, u, g, structure, tools) width head masked to slot_widths -> {slot: w} | None (a slot with no width)
  fill_decoder(g, structure, widths, tail, tok)   M2 value fill: skeleton, forced positions committed, ONE forward,
                                               pinned Viterbi (design 2.5).  0 forwards without a masked position.
  ptr_values(head, f, u, structure, cands)     argmax pointer value per slot (None = empty candidate list)
  Done(resp, text)                             a finished decoder (pointer arms, failed rows)
  os_path(g, structure, tools)                 gold path of a structure's ORACLE block in g (None = not in the language)
  m1_os_decoder(g, gold_path, L, tok)          M1|OS: all-MASK canvas of L_head, Viterbi under the broadcast
                                               struct_edge_mask (widths free)
  m1_osw_decoder(g, gold_path, tok)            M1|OSW: canvas of the gold block length, per-position pin_row
  reduced_tools(tools, structure)              AR|OS schema: gold tools, gold keys only, all required
  OSCN(cn, n_calls, tok)                       AR|OS automaton: refusal token and early list-close masked
  ar_cn(rv, tok, cfg, structure=None)          r4_constrained_ar.cn_of (structure given: the AR|OS reduced grammar)
                                               widths given: AR|OSW, copy slots restricted to gold-width spans (errata)
  ar_decode(model, rv, cn, max_new=56)         r4_constrained_ar.decode_row (KV cache, forced-token skipping)
"""
from __future__ import annotations

import json
import time

import torch

import data as D
import constrained as CD
import r3_decode as R3
import r4_constrained_ar as RA
import r4_constraints as RC
import r4_decode as R4
import r5_decode as R5
import r6_common as C
from diffusion import MASK_ID, EOS_ID, IM_END_ID
from r2e_constrained_ar import NFA

OPTS_CR = C.OPTS_CR                                                         # AR / M1 / M2 language
OPTS_LANG = R4.Opts(layout="contig", num_mode="appear", num_words=True, copy_formats=True)   # M2-lang (design 4)
FAILED = D.TOOL_CALL_START + D.TOOL_CALL_END                                # parses to None: scored wrong


def grammar(rv, tok, opts=OPTS_CR, max_calls=2):
    return R4.get_grammar4(rv["tools"], R4.query_of_prompt(rv["prompt_ids"], tok), tok,
                           opts.with_(layout="contig", max_calls=max_calls))


# ============================================================================ heads
def head_structure(head, f, tools, adm):
    """Design 2.3: structure MAP over the enumerated set; admissibility from the copy+range language."""
    sl = C.struct_logits(head, f, tools)
    return C.decode_structure(C.enum_structures(tools, adm), tools, sl), sl


def head_widths(head, f, u, g, structure, tools):
    """{slot: width} from the width head masked to g's feasible widths; None if a slot has none."""
    slots = C.slots_of(structure)
    if not slots:
        return {}
    allowed = {s: C.slot_widths(g, C.uid_of(structure, tools, s)) for s in slots}
    if not all(w for w in allowed.values()):
        return None
    z = C.slot_z(head, f, u, slots)
    return C.choose_widths(C.width_logits_row(head, f, z), slots, allowed)


def ptr_values(head, f, u, structure, cands):
    slots = C.slots_of(structure)
    if not slots:
        return {}
    z = C.slot_z(head, f, u, slots)
    return C.choose_values(C.value_scores_row(head, f, z, slots, cands), slots, cands)


# ============================================================================ decoders
class Done:
    """A decoder that needs no forward."""

    def __init__(self, resp, text, L_b=0):
        self.resp, self.text = resp, text
        self.done, self.forwards, self.positions, self.L_b, self.L = True, 0, 0, L_b, L_b

    def requests(self):
        return []

    def result(self):
        return self.resp, self.text


def text_done(text, tok):
    return Done(tok.encode(text), text)


class Shot(Done):
    """One forward on canvas c (committed, -1 = MASK) and Viterbi under edge mask em ((P,E) or None).
    force_em: edge mask used to commit the grammar-forced positions first (False = no forcing)."""

    def __init__(self, g, c, em, tok, force_em=None):
        self.g, self.c, self.em, self.tok = g, c.clone(), em, tok
        if force_em is not False:
            for p, t in g.forced_positions(self.c, force_em).items():
                self.c[p] = t
        self.forwards = self.positions = 0
        self.L_b = self.L = len(self.c)
        self.tokens = self.c.tolist()
        self.done = not bool((self.c < 0).any())

    def canvas(self):
        return [MASK_ID if t < 0 else int(t) for t in self.c.tolist()]

    def requests(self):
        return [] if self.done else [self.canvas()]

    def update(self, lps):
        assert not self.done and len(lps) == 1
        path = self.g.viterbi(*R5.fast_g(self.g).emissions(R5.clamp_lp(lps[0], self.c)), self.em)
        self.tokens = None if path is None else path["tokens"]
        self.forwards += 1
        self.positions += len(self.c)
        self.done = True

    def result(self):
        if self.tokens is None:                       # no valid completion: scored wrong, never guessed
            return self.tok.encode(FAILED), FAILED
        resp = R3._finish(self.tokens)
        return resp, self.tok.decode(resp)


def fill_decoder(g, structure, widths, tail, tok):
    """Design 2.4-2.5 (M2 / M2-lang / any structure source x diffusion fill)."""
    if widths is None:
        return text_done(FAILED, tok)
    c, em, _ = C.skeleton(g, structure, widths, tail)
    return Shot(g, c, em, tok, force_em=em)


def ptr_decoder(structure, values, tok):
    _, text = C.render_calls(structure, values)
    return text_done(text, tok)


# ============================================================================ oracle structure (OS) helpers
def os_path(g, calls):
    """Gold calls -> Viterbi path of their block on oracle logits in grammar g (None if the block is not in
    the language): the OS-subset test of design 5.4 and the path M1|OS / M1|OSW pin to."""
    try:
        block = g.target_block(calls)
    except (AssertionError, KeyError, ValueError):
        return None
    lp = torch.full((len(block), g.vocab.V), float("-inf"))
    lp[torch.arange(len(block)), torch.tensor(block)] = 0.0
    path = g.viterbi(*g.emissions(lp))
    return path if path is not None and path["tokens"] == block else None


def m1_os_decoder(g, gold_path, L, tok):
    """M1|OS (design 5.4): all-MASK canvas of the head length L (S1's forced positions), Viterbi under
    struct_edge_mask broadcast to every position.  A gold block longer than L is a failed row."""
    if len(gold_path["tokens"]) > L:
        d = text_done(FAILED, tok)
        d.L_b = d.L = L
        return d
    sm = R5.struct_edge_mask(g, gold_path)
    c = torch.full((L,), -1, dtype=torch.long)
    return Shot(g, c, sm[None].expand(L, -1), tok, force_em=None)


def m1_osw_decoder(g, gold_path, tok):
    """M1|OSW: canvas of the gold block length (incl. EOS), every position pinned with pin_row."""
    P = len(gold_path["tokens"])
    em = torch.stack([R5.pin_row(g, gold_path, p) for p in range(P)])
    return Shot(g, torch.full((P,), -1, dtype=torch.long), em, tok, force_em=None)


# ============================================================================ AR (full and |OS)
def reduced_tools(tools, structure):
    """Gold tools only (tool-list order), properties restricted to the gold keys (schema order), all required."""
    used = dict(structure)
    out = []
    for t in tools:
        if t["name"] not in used:
            continue
        props = t["parameters"]["properties"]
        ks = [k for k in props if k in used[t["name"]]]
        p = dict(t["parameters"], properties={k: props[k] for k in ks}, required=ks)
        out.append(dict(t, parameters=p))
    return out


def list_state(text):
    """(#calls started, list closed) of a decoded AR prefix: JSON scan outside strings."""
    body = text.split(D.TOOL_CALL_START, 1)[1] if D.TOOL_CALL_START in text else text
    closed = D.TOOL_CALL_END in body
    body = body.split(D.TOOL_CALL_END, 1)[0]
    depth = n = 0
    ins = esc = opened = False
    for ch in body:
        if ins:
            esc, ins = (False, ins) if esc else (ch == "\\", ch != '"')
            continue
        if ch == '"':
            ins = True
        elif ch in "[{":
            n += ch == "{" and depth == 1
            depth += 1
            opened = True
        elif ch in "]}":
            depth -= 1
            closed |= opened and depth == 0
    return n, closed


class OSCN:
    """AR|OS wrapper of a CNFA (design 5.4): masks the refusal token `[]` and every token that closes the call
    list (or ends the response) while fewer than n_calls calls have been started.  Each mask applies only when
    another token remains allowed.  Stateful: one instance per decoded row (step() records the tokens)."""

    _CLOSE = None

    def __init__(self, cn, n_calls, tok):
        self.cn, self.g, self.start, self.n, self.tok = cn, cn.g, cn.start, n_calls, tok
        self.vr, self.n_empty = None, cn.n_empty
        self.out = []
        self.refusal = tok.encode(D.TOOL_CALL_START + "[]" + D.TOOL_CALL_END + D.IM_END)[1]
        if OSCN._CLOSE is None:
            V = CD.get_vocab(tok)
            m = torch.tensor(["]" in V.piece[i] for i in range(V.V)])
            m[[EOS_ID, IM_END_ID, D.TOOL_CALL_END_ID]] = True
            OSCN._CLOSE = m
        self.masked = 0

    def _drop(self, m, ids):
        for t in ids:
            if bool(m[t]) and int(m.sum()) > 1:
                m[t] = False
                self.masked += 1

    def allowed(self, nodes, st):
        m = self.cn.allowed(nodes, st).clone()
        self._drop(m, [self.refusal])
        bad = []
        for t in (m & OSCN._CLOSE).nonzero().flatten().tolist():
            if t in (EOS_ID, IM_END_ID):
                bad.append(t)
                continue
            n, closed = list_state(self.tok.decode(self.out + [t]))
            if closed and n < self.n:
                bad.append(t)
        self._drop(m, bad)
        return m

    def step(self, nodes, st, t):
        self.out.append(t)
        return self.cn.step(nodes, st, t)


_GI = {}


def ar_cn(rv, tok, cfg="copy_range", structure=None, m_str=16, m_num=6, widths=None):
    """r4_constrained_ar.cn_of (main(), :366) for the full schema, or the AR|OS reduced schema when a
    structure is given (then wrapped in OSCN).  The prompt is never changed.
    widths {slot: gold token width} (errata 2026-11-26, AR|OSW, post hoc): every copy slot is restricted to the
    request spans of that width, the candidate set M2|OSW's fill sees; numbers and enums are not restricted."""
    opts, vr = RA.parse_cfg(cfg)
    assert not vr, "+vr is not used by round 6"
    tools = rv["tools"] if structure is None else reduced_tools(rv["tools"], structure)
    n_calls = 2 if structure is None else len(structure)
    k = (json.dumps(tools, sort_keys=True), n_calls)
    if k not in _GI:
        if len(_GI) > 256:
            _GI.clear()
        _GI[k] = RA.GInfo(NFA(CD.get_grammar(tools, tok, max_calls=n_calls, m_str=m_str, m_num=m_num, distinct=True,
                                             slot_pad=False, merges=True)))
    q = RC.query_of_prompt(rv["prompt_ids"], tok)
    rc = RC.RowConstraints(tools, q, tok, CD.get_vocab(tok), opts, m_str=m_str, m_num=m_num)
    if widths is not None:
        for s in list(rc.str):
            rc.str[s] = RC.SpanTrie([(sp, ids) for sp, ids in rc.trie.cands if len(ids) == widths[s]], tok, m_str,
                                    CD.get_vocab(tok).str_ok)
    cn = RA.CNFA(_GI[k], rc)
    cn.vr = None
    return cn if structure is None else OSCN(cn, n_calls, tok)


def ar_decode(model, rv, cn, max_new=56, depth=8):
    timer = {"grammar": 0.0, "forward": 0.0}
    t0 = time.process_time()
    resp, fwd, nf, nemit, chunk, _ = RA.decode_row(model, rv["prompt_ids"], cn, max_new, depth, timer, None)
    d = Done(resp, cn.g.tok.decode(resp))
    d.forwards, d.forwards_incl_prefill, d.chunks, d.forced = fwd - 1, fwd, chunk, nf
    d.cpu_ms = 1e3 * (time.process_time() - t0)
    return d


def gold_walk(cn, ids):
    """RA.gold_accepted for a (possibly OSCN-wrapped) automaton: teacher-forced walk of ids + EOS."""
    nodes, st = {cn.start}, {}
    for t in list(ids) + [EOS_ID]:
        if not bool(cn.allowed(nodes, st)[t]):
            return False
        nodes, st = cn.step(nodes, st, t)
        if not nodes:
            return False
    return bool(nodes & set(cn.g.accept))
