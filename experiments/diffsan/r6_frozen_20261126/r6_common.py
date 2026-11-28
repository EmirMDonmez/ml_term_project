"""Round 6 shared layer (r6_design.md sections 2-3): prompt spans/anchors, prompt states, structures,
skeletons, SchemaHead, pointer candidates, rendering, loading.  Checked by test_r6.py.

Conventions used by every r6_* script
-------------------------------------
* "prompt index" i = position in r["prompt_ids"]; the prefill sequence is [BOS] + prompt_ids, so the
  state of prompt token i is h_all[0, 1 + i] and h_last = h_all[0, -1].
* A STRUCTURE is a tuple of calls ((tool, (key, ...)), ...): () = refusal; keys in schema order.
  `enum_structures` emits calls in tool-list order (the decode order, design 2.3); `gold_structure`
  keeps the gold call order (used to reproduce gold target tokens exactly).
* A SLOT is (tool, key): unique inside a structure (tools are distinct).  Widths, values, candidates
  and targets are keyed by slot.  Grammar uids (used, tool, j) appear only inside grammar helpers.

Interfaces
----------
  token_spans(tok, text, ids=None) -> [(id, c0, c1)]            char offsets (sentencepiece 0.2.0 safe)
  prompt_layout(r, tok) -> dict(text, query, q0c, spans, holder, q_first, q_last, anchors, env)
       anchors: {("tool", t) | ("key", t, k) | ("enum", t, k, vtext): prompt index}
  prefill_states(model, rv, exit_depth=8) -> (cache, h_all (1, 1+len(prompt), d))
  row_feats(h_all, lay) -> dict(h_last (d,), q (Q, d), q_first, anchors {key: (d,)})   (CPU path; r6_feats
       produces the same dict from its cache via r6_feats.Feats.row)
  tool_keys(tool) -> (keys, required set, optional list)
  enum_structures(tools, admissible=None, max_calls=2) -> [structure]
  admissible_fast(tools, query, tok) / admissible_from_grammar(g) -> {slot: bool}
  gold_structure(calls, tools), canonical(structure, tools), slots_of(structure)
  slot_widths(g, uid) -> sorted widths;  uid_of(structure, slot) ;  skeleton(g, structure, widths, tail)
  SchemaHead(widths=..., values=...) + struct_logits / decode_structure / slot_z / width_logits_row /
       choose_widths / value_scores_row / choose_values
  copy_spans_pos(query, tok), number_cands(query, schema, words), row_cands(r, tok, lay, words)
  row_targets(r, tok, cands=None) -> dict(n_calls, tools, keys, widths, values, pos)
  number_value(v, schema), render_calls(structure, values, tools) -> (calls | None, text), score_texts
  load_rows(split, tok), Sampler (the r5 draw), save_m3 / save_ar6 / save_heads / load_r6
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F

import data as D
import constrained as CD
import r4_decode as R4
from common import build_examples, load_model, CACHE, HERE
from r3_common import add_seg, load_split, grammar_for, load_r3
from diffusion import BOS_ID, EOS_ID, MASK_ID, ladder_parameters

NEG = float("-inf")
N_WIDTH = 16
LMAX = 128                         # r5_train aug filter (seg_len < LMAX - 1)
REFUSAL_KINDS = {"irrelevant", "negation", "missing", "invalid"}
OPTS_CR = R4.Opts(layout="contig", num_mode="range")          # copy + trim_punct + range (= M1, design 2.4)


# ============================================================================ prompt text, spans, anchors
def token_spans(tok, text, ids=None):
    """[(id, c0, c1)] char spans of tok.encode(text).  Data.Tokenizer.encode_with_spans crashes under
    sentencepiece 0.2.0 (proto out_type returns bytes).  encode_as_immutable_proto works; its begin/end are
    CHAR offsets in 0.2.0 (checked, not bytes as the design assumed), so the spans are taken from the piece
    surfaces (their concatenation is the text: identity normaliser, no dummy prefix) and must agree with
    begin/end.  Byte-fallback pieces have empty surfaces; the last byte piece of a char holds the char."""
    pieces = tok.sp.encode_as_immutable_proto(text).pieces
    out, c = [], 0
    for p in pieces:
        n = len(p.surface)
        assert p.begin == c and p.end == c + n, ("span mismatch", p.piece, p.begin, p.end, c)
        out.append((p.id, c, c + n))
        c += n
    assert c == len(text), "surfaces do not cover the text"
    got = [i for i, _, _ in out]
    assert got == tok.encode(text)
    if ids is not None:
        assert got == list(ids), "prompt text does not re-encode to prompt_ids"
    return out


def prompt_text(r, tok):
    """(text, query, system): D.render_prompt(tools, query, system) with query = the decoder's view
    (R4.query_of_prompt) and system parsed from the prompt; asserted to re-encode to prompt_ids."""
    dec = tok.decode(r["prompt_ids"])
    pre = D.IM_START + "system\n"
    system = dec[len(pre):dec.index(D.IM_END)] if dec.startswith(pre) else None
    query = R4.query_of_prompt(r["prompt_ids"], tok)
    text = D.render_prompt(r["tools"], query, system)
    assert tok.encode(text) == list(r["prompt_ids"]), ("prompt text mismatch", r.get("id"))
    return text, query, system


def env_key(tools):
    return hashlib.sha1(D.compact(tools).encode()).hexdigest()[:12]


def _once(region, pat, what):
    n = region.count(pat)
    assert n == 1, (what, pat, n)
    return region.index(pat)


def schema_anchors(tools, text, holder):
    """{anchor key: prompt index} (design 2.1): tool = token holding the last char of the name in
    "name":"<tool>"; key = last char of <key> in "<key>":{ inside the tool's "properties":{...};
    enum = last char of <v> inside that key's "enum":[...].  Every pattern must match exactly once in
    its region."""
    tj = D.compact(tools)
    t0 = text.index(D.TOOLS_START) + len(D.TOOLS_START)
    assert text[t0:t0 + len(tj)] == tj
    out = {}
    pos = t0 + 1
    for t in tools:
        ts = D.compact(t)
        assert text[pos:pos + len(ts)] == ts
        pat = '"name":"' + t["name"] + '"'
        out[("tool", t["name"])] = holder[pos + _once(ts, pat, "tool") + len(pat) - 2]
        props = (t.get("parameters") or {}).get("properties") or {}
        if props:
            pp = '"properties":' + D.compact(props)
            p0 = pos + _once(ts, pp, "props") + len('"properties":')
            ps = D.compact(props)
            for k, sch in props.items():
                kp = '"' + k + '":{'
                k0 = p0 + _once(ps, kp, "key")
                out[("key", t["name"], k)] = holder[k0 + len(k)]
                if "enum" in sch:
                    ks = '"' + k + '":' + D.compact(sch)
                    s0 = p0 + _once(ps, ks, "keyschema") + len(k) + 3
                    ss = D.compact(sch)
                    ep = '"enum":' + D.compact(sch["enum"])
                    e0 = s0 + _once(ss, ep, "enum") + len('"enum":')
                    es = D.compact(sch["enum"])
                    for v, vt in zip(sch["enum"], CD._literal_values(sch)):
                        vp = D.compact(v)
                        v0 = e0 + _once(es, vp, "enumval")
                        out[("enum", t["name"], k, vt)] = holder[v0 + len(vp) - (2 if isinstance(v, str) else 1)]
        pos += len(ts) + 1
    return out


def prompt_layout(r, tok):
    """Everything position-related about one prompt (no model)."""
    text, query, system = prompt_text(r, tok)
    spans = token_spans(tok, text, r["prompt_ids"])
    holder = [None] * len(text)
    for i, (_, c0, c1) in enumerate(spans):
        for c in range(c0, c1):
            holder[c] = i
    tail = D.IM_END + "\n" + D.IM_START + "assistant\n"
    q1c = len(text) - len(tail)
    q0c = q1c - len(query)
    assert text[q0c:q1c] == query and text.endswith(tail)
    qi = [i for i, (_, c0, c1) in enumerate(spans)
          if (c1 > q0c and c0 < q1c) or (c0 == c1 and q0c <= c0 < q1c)]
    assert qi and qi == list(range(qi[0], qi[-1] + 1)), "query tokens not contiguous"
    return {"text": text, "query": query, "system": system, "q0c": q0c, "spans": spans, "holder": holder,
            "q_first": qi[0], "q_last": qi[-1], "anchors": schema_anchors(r["tools"], text, holder),
            "env": env_key(r["tools"])}


def query_tokens(lay):
    return list(range(lay["q_first"], lay["q_last"] + 1))


def char_tokens(lay, s, e):
    """(first, last) prompt index of query chars [s, e) (query-relative offsets)."""
    return lay["holder"][lay["q0c"] + s], lay["holder"][lay["q0c"] + e - 1]


# ============================================================================ prompt states
@torch.no_grad()
def prefill_states(model, rv, exit_depth=8, extra=200):
    """R5.prefill_row with logits='all' and a grab hook that unembeds only the last position:
    returns (cache, h_all (1, T, d)); cache.last_logits is set as by prefill_row."""
    from kvcache import prefill
    cap, orig = {}, model.unembed

    def grab(h):
        cap["h"] = h
        return orig(h[:, -1:])
    seq = torch.tensor([[BOS_ID] + list(rv["prompt_ids"])], device=next(model.parameters()).device)
    model.unembed = grab
    try:
        cache, _ = prefill(model, seq, exit_depth, seq.shape[1] + extra, logits="all")
    finally:
        model.unembed = orig
    return cache, cap["h"]


def row_feats(h_all, lay):
    """Head inputs of one row from a CPU prefill (same dict as r6_feats.Feats.row)."""
    h = h_all[0] if h_all.dim() == 3 else h_all
    return {"h_last": h[-1], "q": h[1 + lay["q_first"]:2 + lay["q_last"]], "q_first": lay["q_first"],
            "anchors": {k: h[1 + i] for k, i in lay["anchors"].items()}}


# ============================================================================ structures
def tool_keys(tool):
    p = tool.get("parameters") or {}
    keys = list(p.get("properties") or {})
    req = set(p.get("required") or [])
    return keys, req, [k for k in keys if k not in req]


def _schema(tools, t, k):
    return next(x for x in tools if x["name"] == t)["parameters"]["properties"][k] or {}


def admissible_fast(tools, query, tok):
    """{slot: non-empty in Grammar4 copy+range} without building the grammar: enum/literal always,
    copy iff the query has a copy span of <= 16 tokens, range iff the range DFA has an accepted number
    of <= 6 tokens (schema-level), str_free always.  Equal to admissible_from_grammar (test_r6 check 3)."""
    out = {}
    spans = None
    for t in tools:
        keys, _, _ = tool_keys(t)
        for k in keys:
            s = _schema(tools, t["name"], k)
            if CD._literal_values(s) is not None:
                ok = True
            elif s.get("type") in ("integer", "number"):
                lo = R4._bounds(s)[0]
                ok = True if lo is None or lo < 0 else bool(_range_widths(s))
            elif s.get("type", "string") == "string" and "format" not in s:
                if spans is None:
                    spans = R4.copy_spans(query, tok, CD.get_vocab(tok), R4.M_STR, True)
                ok = bool(spans)
            else:
                ok = True
            out[(t["name"], k)] = ok
    return out


_RW = {}


def _range_widths(s):
    key = json.dumps(s, sort_keys=True)
    if key not in _RW:
        dfa, trans = R4.range_transitions(CD.get_vocab(), (*R4._bounds(s), s.get("type") == "number"), R4.M_NUM)
        level, ws = {dfa.start}, set()
        for d in range(1, R4.M_NUM + 1):
            level = {s1 for s0 in level for s1 in trans.get(s0, {})}
            ws |= {d} if any(dfa.accept(x) for x in level) else set()
        _RW[key] = ws
    return _RW[key]


def slot_widths(g, uid):
    """Feasible token widths of slot uid in grammar g: BFS over the uid-tagged edges from the slot's
    entry nodes, depths at which an exit node is reached (design 2.4)."""
    info = g.slots[uid]
    adj = getattr(g, "_r6_adj", None)
    if adj is None:
        adj = g._r6_adj = defaultdict(list)
        for e, t in enumerate(g.tag):
            if t is not None:
                adj[(t, g.src[e])].append(g.dst[e])
    exits = set(info["exits"])
    level, out = {v for _, v in info["entry"]}, []
    for d in range(1, info["max_len"] + 1):
        if not level:
            break
        if level & exits:
            out.append(d)
        level = {v for u in level for v in adj.get((uid, u), ())}
    return out


def admissible_from_grammar(g):
    out = {}
    for uid in g.slots:
        t, j = uid[1], uid[2]
        out[(t, tool_keys(g.tools[t])[0][j])] = bool(slot_widths(g, uid))
    return out


def enum_structures(tools, admissible=None, max_calls=2):
    """All structures of the Grammar language (design 2.3): refusal, or 1..max_calls distinct tools in
    tool-list order, each with required(t) + any subset of optional(t).  admissible {slot: bool}: a tool
    whose required slot is inadmissible is dropped, an inadmissible optional key is never used."""
    ok = (lambda s: True) if admissible is None else (lambda s: admissible.get(s, False))
    per_tool = []
    for t in tools:
        keys, req, opt = tool_keys(t)
        if not all(ok((t["name"], k)) for k in req):
            continue
        opt = [k for k in opt if ok((t["name"], k))]
        ks = []
        for n in range(len(opt) + 1):
            for sub in itertools.combinations(opt, n):
                ks.append(tuple(k for k in keys if k in req or k in sub))
        per_tool.append([(t["name"], k) for k in ks])
    out = [()]
    for n in range(1, max_calls + 1):
        for combo in itertools.combinations(per_tool, n):
            out += [tuple(c) for c in itertools.product(*combo)]
    return out


def gold_structure(calls, tools):
    """Structure of a call list in GOLD call order, keys in schema order (raises on a non-schema key)."""
    tk = {t["name"]: tool_keys(t)[0] for t in tools}
    out = []
    for c in calls:
        args = c.get("arguments") or {}
        assert set(args) <= set(tk[c["name"]]), ("non-schema key", c)
        out.append((c["name"], tuple(k for k in tk[c["name"]] if k in args)))
    return tuple(out)


def canonical(structure, tools):
    order = {t["name"]: i for i, t in enumerate(tools)}
    return tuple(sorted(structure, key=lambda c: order[c[0]]))


def slots_of(structure):
    return [(t, k) for t, keys in structure for k in keys]


def uid_of(structure, tools, slot):
    """Grammar uid (used, tool, key index) of a slot in this structure's call order."""
    names = [t for t, _ in structure]
    c = names.index(slot[0])
    return tuple(names[:c + 1]), slot[0], tool_keys(next(x for x in tools if x["name"] == slot[0]))[0].index(slot[1])


# ============================================================================ skeleton (M2)
def _dummy(schema):
    lits = CD._literal_values(schema)
    if "enum" in schema:
        return schema["enum"][0]
    if lits is not None:
        return json.loads(lits[0]) if not CD._is_str_slot(schema) else lits[0]
    return 1 if schema.get("type") in ("integer", "number") else "x"


def skeleton(g, structure, widths, tail=0):
    """Design 2.4: literals of the structure (values are tokenised separately, so the literal tokens
    depend on the structure only), every slot `widths[slot]` MASKs pinned to its uid, EOS, `tail` PADs.
    Returns R4.skeleton_from_segs(...) = (committed (P,), edge_mask (P,E), spans [(uid, start, w)])."""
    tl = {t["name"]: t for t in g.tools.values()}
    calls = [{"name": t, "arguments": {k: _dummy(tl[t]["parameters"]["properties"][k] or {}) for k in keys}}
             for t, keys in structure]
    toks, tags, _ = g.segment_tokens(calls)
    segs, p = [], 0
    while p < len(toks):
        if tags[p] is None:
            segs.append(("lit", toks[p]))
            p += 1
            continue
        uid, q = tags[p], p
        while q < len(toks) and tags[q] == uid:
            q += 1
        slot = (uid[1], tool_keys(tl[uid[1]])[0][uid[2]])
        segs.append(("slot", uid, [MASK_ID] * int(widths[slot])))
        p = q
    n = sum(1 if s[0] == "lit" else len(s[2]) for s in segs)
    return R4.skeleton_from_segs(g, segs, L=n + 1 + tail, slot_len="plan")


# ============================================================================ SchemaHead
class SchemaHead(nn.Module):
    """Design 2.2.  widths=True: W_q + width (M2); values=True: W_enum, W_start, W_end (M2-ptr, M3).
    M2 (widths only) = 733,715 params; M2-ptr / M3 (values only) = 856,579."""

    def __init__(self, d=768, k=256, widths=True, values=False, n_width=N_WIDTH):
        super().__init__()
        self.cfg = {"d": d, "k": k, "widths": widths, "values": values, "n_width": n_width}
        self.ln_c, self.ctx = nn.LayerNorm(d), nn.Linear(d, k)
        self.ln_a, self.anc = nn.LayerNorm(d), nn.Linear(d, k)
        self.slot = nn.Linear(2 * k, k)
        self.ncalls = nn.Linear(k, 3)
        self.w_tool, self.w_key = nn.Linear(k, k, bias=False), nn.Linear(k, k, bias=False)
        if widths:
            self.w_q, self.width = nn.Linear(k, k, bias=False), nn.Linear(2 * k, n_width)
        if values:
            self.w_enum, self.w_start, self.w_end = (nn.Linear(k, k, bias=False) for _ in range(3))

    @torch.no_grad()
    def set_prior(self, n_calls, smooth=0.5):
        cnt = torch.full((3,), smooth)
        for n in n_calls:
            cnt[int(n)] += 1
        self.ncalls.bias.copy_((cnt / cnt.sum()).log())

    def context(self, h_last):                      # (..., d) -> u (..., k)
        return F.gelu(self.ctx(self.ln_c(h_last.float())))

    def anchor(self, h):                            # (..., d) -> a (..., k)
        return self.anc(self.ln_a(h.float()))

    def slot_vec(self, u, a_key):                   # u (k,), a_key (S, k) -> z (S, k)
        return F.gelu(self.slot(torch.cat([u.expand_as(a_key), a_key], -1)))


def struct_logits(head, f, tools):
    """Differentiable structure scores of one row: dict(u, ncalls (3,), tool (T,) in tool-list order,
    key {(tool, optional key): scalar})."""
    u = head.context(f["h_last"])
    A = f["anchors"]
    at = head.anchor(torch.stack([A[("tool", t["name"])] for t in tools]))
    opt = [(t["name"], k) for t in tools for k in tool_keys(t)[2]]
    out = {"u": u, "ncalls": head.ncalls(u), "tool": at @ head.w_tool(u), "key": {}}
    if opt:
        ak = head.anchor(torch.stack([A[("key", t, k)] for t, k in opt]))
        out["key"] = dict(zip(opt, ak @ head.w_key(u)))
    return out


def structure_scores(structs, tools, sl):
    """score(T, K) of design 2.3 for every structure (python floats)."""
    lpn = F.log_softmax(sl["ncalls"].detach().float(), -1).tolist()
    st = sl["tool"].detach().float()
    pos, neg = F.logsigmoid(st).tolist(), F.logsigmoid(-st).tolist()
    names = [t["name"] for t in tools]
    kpos = {s: float(F.logsigmoid(v.detach())) for s, v in sl["key"].items()}
    kneg = {s: float(F.logsigmoid(-v.detach())) for s, v in sl["key"].items()}
    opts = {t["name"]: tool_keys(t)[2] for t in tools}
    out = []
    for s in structs:
        used = {t: set(k) for t, k in s}
        v = lpn[len(s)] + sum(pos[i] if n in used else neg[i] for i, n in enumerate(names))
        for t, ks in used.items():
            v += sum(kpos[(t, k)] if k in ks else kneg[(t, k)] for k in opts[t])
        out.append(v)
    return out


def decode_structure(structs, tools, sl):
    """Exact joint MAP over the enumerated set (ties -> first in enumeration order)."""
    sc = structure_scores(structs, tools, sl)
    return structs[max(range(len(sc)), key=lambda i: (sc[i], -i))]


def slot_z(head, f, u, slots):
    if not slots:
        return None
    ak = head.anchor(torch.stack([f["anchors"][("key", t, k)] for t, k in slots]))
    return head.slot_vec(u, ak)


def width_logits_row(head, f, z):
    """(S, n_width) width logits (class w-1 = width w); attention over the query-token states."""
    aq = head.anchor(f["q"])
    att = torch.softmax(head.w_q(z) @ aq.T / 16.0, -1)
    return head.width(torch.cat([z, att @ aq], -1))


def choose_widths(wl, slots, allowed):
    """allowed {slot: feasible widths} (slot_widths) -> {slot: argmax width within the set}."""
    out = {}
    for i, s in enumerate(slots):
        ok = [w for w in allowed[s] if 1 <= w <= wl.shape[-1]]
        assert ok, ("no feasible width", s)
        out[s] = max(ok, key=lambda w: float(wl[i, w - 1].detach()))
    return out


def value_scores_row(head, f, z, slots, cands):
    """[(n_cands,) scores] per slot (differentiable).  enum: (W_enum z).a_v; span / num: max over the
    candidate's occurrences of (W_start z).a_i + (W_end z).a_j (i, j = first / last prompt token)."""
    aq = head.anchor(f["q"])
    q0 = f["q_first"]
    out = []
    for i, s in enumerate(slots):
        c = cands[s]
        if not c["values"]:
            out.append(torch.zeros(0))
        elif c["kind"] == "enum":
            av = head.anchor(torch.stack([f["anchors"][a] for a in c["anchors"]]))
            out.append(av @ head.w_enum(z[i]))
        else:
            st, en = aq @ head.w_start(z[i]), aq @ head.w_end(z[i])
            ci = torch.tensor([n for n, occ in enumerate(c["occ"]) for _ in occ])
            ii = torch.tensor([a - q0 for occ in c["occ"] for a, _ in occ])
            jj = torch.tensor([b - q0 for occ in c["occ"] for _, b in occ])
            sc = torch.full((len(c["values"]),), NEG).scatter_reduce(0, ci, st[ii] + en[jj], "amax", include_self=False)
            out.append(sc)
    return out


def choose_values(scores, slots, cands):
    """{slot: value or None (empty candidate list -> failed call)}."""
    return {s: (cands[s]["values"][int(sc.argmax())] if len(sc) else None) for s, sc in zip(slots, scores)}


# ============================================================================ pointer candidates (M3 / M2-ptr)
def copy_spans_pos(query, tok, max_tok=R4.M_STR, trim_punct=True):
    """R4.copy_spans with every occurrence kept: [(text, [(c0, c1), ...])] in R4's first-occurrence order."""
    vocab = CD.get_vocab(tok)
    atoms = [(m.start(), m.end()) for m in R4._ATOM.finditer(query)]
    txt = [query[s:e] for s, e in atoms]
    out, bad = {}, set()
    for a in range(len(atoms)):
        if trim_punct and txt[a] in R4.EDGE_PUNCT:
            continue
        for b in range(a, len(atoms)):
            if trim_punct and txt[b] in R4.EDGE_PUNCT:
                continue
            s, e = atoms[a][0], atoms[b][1]
            text = query[s:e]
            if text in bad:
                continue
            if text not in out:
                ids = tok.encode(text)
                if json.dumps(text, ensure_ascii=False)[1:-1] != text or len(ids) > max_tok \
                        or not all(bool(vocab.str_ok[i]) for i in ids):
                    bad.add(text)
                    continue
                out[text] = []
            out[text].append((s, e))
    return list(out.items())


def number_value(v, schema):
    v = float(v)
    return int(v) if schema.get("type") == "integer" or v.is_integer() else v


def number_cands(query, schema, words=True):
    """[(value, [(c0, c1), ...])]: R4.query_numbers matches (digits; number words if words) kept iff
    R4.in_range, deduplicated by value (first-occurrence order)."""
    occ = []
    for m in R4._NUM_RE.finditer(query):
        occ.append((float(m.group(1).replace(",", "") + (m.group(2) or "")), m.span()))
    if words:
        for m in R4._WORD_RE.finditer(query):
            if m.group(1):
                v = R4._TENS[m.group(1).lower()] + (R4._UNITS.index(m.group(2).lower()) if m.group(2) else 0)
            else:
                v = R4._UNITS.index(m.group(3).lower())
            occ.append((float(v), m.span()))
    out = {}
    for v, sp in occ:
        if R4.in_range(v, schema):
            out.setdefault(number_value(v, schema), []).append(sp)
    return list(out.items())


def row_cands(r, tok, lay, words=True):
    """{slot: dict(kind enum|span|num, values [python values], occ [[(i, j) prompt idx]] | None,
    anchors [anchor key] for enum)} for every (tool, key) of the row's tools (design 3.2)."""
    q = lay["query"]
    spans = [(t, [char_tokens(lay, s, e) for s, e in o]) for t, o in copy_spans_pos(q, tok)]
    out = {}
    for t in r["tools"]:
        for k in tool_keys(t)[0]:
            s = _schema(r["tools"], t["name"], k)
            if "enum" in s:
                lv = CD._literal_values(s)
                out[(t["name"], k)] = {"kind": "enum", "values": list(s["enum"]), "occ": None,
                                       "anchors": [("enum", t["name"], k, vt) for vt in lv]}
            elif CD._literal_values(s) is not None:
                raise NotImplementedError(f"const/boolean slot {t['name']}.{k}: no anchor in the prompt")
            elif s.get("type") in ("integer", "number"):
                nc = number_cands(q, s, words)
                out[(t["name"], k)] = {"kind": "num", "values": [v for v, _ in nc],
                                       "occ": [[char_tokens(lay, a, b) for a, b in o] for _, o in nc]}
            else:
                out[(t["name"], k)] = {"kind": "span", "values": [x for x, _ in spans], "occ": [o for _, o in spans]}
    return out


def is_positive(kind, cand, gold):
    if kind == "num":
        return not isinstance(gold, bool) and isinstance(gold, (int, float)) and float(cand) == float(gold)
    if isinstance(cand, str) and isinstance(gold, str):
        return cand.casefold() == gold.casefold()
    return cand == gold


# ============================================================================ targets, rendering
def row_targets(r, tok, cands=None):
    """Teacher-forced targets on the gold structure (design 2.6 / 3.5).  widths = run length of the
    slot's uid in grammar_for(tools).segment_tokens(calls) (= r5 seg widths); pos {slot: [candidate
    indices equal to gold]} when cands is given (empty list = unreachable slot, skipped by the loss)."""
    tools, calls = r["tools"], r["calls"]
    assert len(calls) <= 2
    gs = gold_structure(calls, tools)
    used = {t: set(k) for t, k in gs}
    out = {"n_calls": len(calls), "structure": gs,
           "tools": [int(t["name"] in used) for t in tools],
           "keys": {(t, k): int(k in used[t]) for t in used for k in tool_keys(next(x for x in tools if x["name"] == t))[2]},
           "values": {(c["name"], k): v for c in calls for k, v in (c.get("arguments") or {}).items()},
           "widths": {}}
    if calls:
        g = grammar_for(tools, tok, max(2, len(calls)))
        toks, tags, _ = g.segment_tokens(calls)
        for uid in tags:
            if uid is not None:
                s = (uid[1], tool_keys(g.tools[uid[1]])[0][uid[2]])
                out["widths"][s] = out["widths"].get(s, 0) + 1
    if cands is not None:
        out["pos"] = {s: [i for i, v in enumerate(cands[s]["values"]) if is_positive(cands[s]["kind"], v, gv)]
                      for s, gv in out["values"].items()}
    return out


def render_calls(structure, values, tools=None):
    """Structure + {slot: python value} -> (calls, text) with text = <tool_call> + D.compact(calls) +
    </tool_call> (the scored serialization, design 3.3).  A slot value None -> (None, '<tool_call></tool_call>'),
    which parses to None (scored wrong).  tools is unused (kept for call-site symmetry)."""
    calls = []
    for t, keys in structure:
        args = {}
        for k in keys:
            v = values.get((t, k))
            if v is None:
                return None, D.TOOL_CALL_START + D.TOOL_CALL_END
            args[k] = v
        calls.append({"name": t, "arguments": args})
    return calls, D.TOOL_CALL_START + D.compact(calls) + D.TOOL_CALL_END


def score_texts(rows, texts, tok, L=56):
    """evaluate.score with the diffusion convention of r5e_primary.py:82."""
    from evaluate import score
    return score(rows, [(tok.encode(t), tok.encode(t + D.IM_END) + [EOS_ID]) for t in texts], tok, L)


# ============================================================================ rows, sampler
def load_rows(split, tok):
    """train_r3 / dev (r3 load_split), r5_aug (cache/r5_aug.pt, r5_train filter), or any
    common.build_examples split (sorted by id); all with add_seg."""
    if split in ("train_r3", "dev"):
        rows = load_split(split, tok)[0]
    elif split == "r5_aug":
        rows = torch.load(os.path.join(CACHE, "r5_aug.pt"))
        add_seg(rows, tok)
        rows = [r for r in rows if r["seg_ok"] and r["seg_len"] < LMAX - 1]
    else:
        rows = sorted(build_examples(split, tok), key=lambda r: r["id"])
    add_seg(rows, tok)
    return rows


class Sampler:
    """r5_train.draw (r5_train.py:432-440): rows by kind weight (refusal x w_refusal, parallel x
    w_parallel), a call row swapped for one of its r5_aug variants w.p. p_aug.  train is filtered to
    seg_ok as in r5_train."""

    def __init__(self, train, aug, seed, w_refusal=2.0, w_parallel=1.5, p_aug=0.35):
        self.train = [r for r in train if r["seg_ok"]]
        self.by_orig = defaultdict(list)
        for r in aug:
            self.by_orig[r["meta"]["orig"]].append(r)
        kinds = [r["meta"].get("kind", "single") for r in self.train]
        self.wts = [w_refusal if k in REFUSAL_KINDS else w_parallel if k == "parallel" else 1.0 for k in kinds]
        self.p_aug, self.rng = p_aug, random.Random(seed)

    def draw(self, B):
        rows = []
        for i in self.rng.choices(range(len(self.train)), weights=self.wts, k=B):
            r = self.train[i]
            if r["calls"] and r["id"] in self.by_orig and self.rng.random() < self.p_aug:
                r = self.rng.choice(self.by_orig[r["id"]])
            rows.append(r)
        return rows


# ============================================================================ checkpoints
def save_m3(path, model, head, args, step, depth=8, **extra):
    """M3 / AR6 (head=None) checkpoint: state_dict = ladder params only (common.load_model loads it with
    no unexpected keys; for AR6 this is the r2_ar8 format r4_constrained_ar.py loads), head apart."""
    keep = {id(p) for p in ladder_parameters(model, depth)}
    sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
    rec = {"state_dict": sd, "args": args, "step": step, "round": 6, **extra}
    if head is not None:
        rec["schema_head"] = {k: v.cpu() for k, v in head.state_dict().items()}
        rec["head_cfg"] = head.cfg
    torch.save(rec, path)


def save_ar6(path, model, args, step, depth=8, **extra):
    save_m3(path, model, None, args, step, depth, **extra)


def save_heads(path, head, args, step, trunk, **extra):
    """M2 / M2-ptr heads on a frozen trunk checkpoint (no trunk tensors)."""
    torch.save({"schema_head": {k: v.cpu() for k, v in head.state_dict().items()}, "head_cfg": head.cfg,
                "trunk": trunk, "args": args, "step": step, "round": 6, **extra}, path)


def load_head(sd, device="cpu"):
    h = SchemaHead(**{k: sd["head_cfg"][k] for k in ("d", "k", "widths", "values", "n_width")})
    h.load_state_dict(sd["schema_head"])
    return h.to(device).eval()


def load_r6(ckpt, device="cpu", engram_mode="zero_masked"):
    """-> (model, head or None, len_head or None, args).  Heads-only file: trunk from sd['trunk']
    (r3/r5 format, with its LenHead); M3 / AR6 / r5 / r2 file: trunk from ckpt itself."""
    sd = torch.load(ckpt, map_location="cpu")
    trunk = sd.get("trunk") or ckpt
    if not os.path.isabs(trunk) and not os.path.exists(trunk):
        trunk = os.path.join(HERE, trunk)
    model, lh, _ = load_r3(trunk, device, engram_mode)       # lh None when the trunk file has no len_head
    head = load_head(sd, device) if "schema_head" in sd else None
    return model, head, lh, sd.get("args", {})


def sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:8]
