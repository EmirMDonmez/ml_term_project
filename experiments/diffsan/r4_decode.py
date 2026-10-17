"""Round 4 task A: prompt-derived VALUE constraints for the grammar-safe diffusion decoder.

Extends r3_decode.py (r3 behaviour stays reachable: Opts(layout='contig', copy=False,
num_mode='free'), fill='token' == r3 skel decoder, checked by test_r4.py on real logits).

All constraints come from the PROMPT only (query text + the tool schemas in the prompt), never from
gold.  Everything is a finite-length token automaton (constrained.Grammar subclass `Grammar4`, one
per (tool list, query, options)), so the r3 machinery (exact joint-MAP Viterbi under the product of
per-position marginals, forced positions, pinned skeleton fill) applies unchanged and
parse_fail == 0 / no constraint violation holds by construction.

Value slots by schema type
--------------------------
  enum / const / boolean      unchanged: the listed values (tokenised in isolation).
  free string = type 'string' (or no type) without enum/const/format
      COPY (Opts.copy, default on): the value must be a contiguous word-boundary span of the query.
      Atoms = regex  \\w+ | [^\\w\\s]  (word runs, single punctuation chars) with their character
      offsets; a span is query[start(atom a) : end(atom b)], a <= b, i.e. the exact query
      substring (case preserved, NO normalisation: the scorer casefolds, so a case-only variant
      would never help and is not generated).  Spans whose first or last atom is one of , ; :
      are dropped (Opts.trim_punct; '!' '?' '.' are kept: gold replies end with them, e.g.
      'Got the tickets!').  A span is
      dropped if JSON would escape it (`"` / `\\` / control chars: the string-safe piece set
      cannot emit escapes, same as r3) or if any of its tokens is not string-safe.  Tokens =
      tok.encode(span) IN ISOLATION: the needle SentencePiece model has add_dummy_prefix=False and
      the identity normaliser, so this is exactly the segment-wise tokenisation of the value
      inside `"..."` used by the r3 / r4 training targets (Grammar.segment_tokens); verified by
      test_r4.py (gold value == span -> identical token ids, 0 exceptions).  Cap: 16 tokens.
  string with a `format` (only create_contact.email here): free string (r3 piece automaton),
      unless Opts.copy_formats.
  integer / number
      num_mode='free'   r3: JSON-number piece DFA, no range (sign and fraction allowed).
      num_mode='range'  (DEFAULT) digits-only character DFA (no sign, no exponent; '.digits' only
                        for type number, no leading zeros) intersected with the schema range
                        minimum/maximum and exclusiveMinimum/exclusiveMaximum (exact for integer
                        bounds >= 0, which is every numeric field of the env suite / heldout_clean;
                        non-integer bounds are rounded outward = looser; a field without a lower
                        bound or with a negative one falls back to 'free').  Lifted to SentencePiece
                        pieces: an edge class per (DFA state -> DFA state) over the number pieces,
                        any piece split of the digit string is allowed (like r3).
      num_mode='appear' the value must be one of the numbers mentioned in the query, in range:
                        digit strings  (?<![\\w.])\\d+(\\.\\d+)?(?!\\.?\\d)  and 1,234-style thousands;
                        with Opts.num_words also the English number words zero..nineteen,
                        twenty..ninety and 'twenty five' / 'twenty-five' compounds ('half', 'a
                        dozen', 'couple' etc. are NOT parsed: ambiguous).  Candidates: the canonical
                        JSON text (int for integers, json.dumps(float) for fractional numbers) and the
                        surface form when it is a different valid JSON number ('64.20' next to
                        '64.2').  Tokenised in isolation (canonical piece split).  A slot with no
                        in-range candidate is impossible -> that key / tool is removed from the
                        language (e.g. 'set the kitchen lights to 180 percent' cannot produce a
                        brightness 180 call).
Layouts
-------
  contig  r3 layout: slots are contiguous, a value of k tokens occupies k positions (the r3
          checkpoint's training layout).  S=1 = joint Viterbi over structure AND span/number choice
          (all lengths, the literals after a slot shift with its length).  S>=2 = r3 plan ->
          skeleton with PLAN-LENGTH slots (the value-length freeze of round 3 remains; the copy
          constraint then only admits spans with that token length) -> token-level fill.
  pad     PAD-FILLED SLOTS of exactly m positions: value (k tokens) + PAD*(m-k), then the next
          literal (== constrained.skeleton_target(slot_len='max') for str_cap='16'; test_r4 checks
          identity).  m = 16 (or min(16, #tokens of the whole query), Opts.str_cap='query') for
          strings, 6 for numbers, longest value for enums/booleans.  The block length no longer
          depends on any value, so value lengths are free at every forward:
            S=1   one forward on the all-MASK canvas of length L_b; the joint Viterbi scores every
                  candidate of every length in every slot from this ONE forward:
                     score(span at slot start p) = sum_{i<k} log p(span_i at p+i)
                                                 + sum_{k<=i<m} log p(PAD at p+i)
                  (mean-field: per-position marginals of one forward treated as independent),
                  jointly with the structure.  Plan and fill are the same forward.
            S>=2  forward 1 = PLAN (Viterbi structure); skeleton = literals visible + every slot m
                  MASKs; forwards 2..S fill SLOT-LEVEL: the pinned Viterbi path is computed, the
                  ceil(slots_left / forwards_left) slots with the highest mean path log-prob are
                  committed whole (value + its PADs); the last forward commits everything.
            fill='iter' (S>=2): the plan forward also commits its ceil(slots/S) most confident
                  slots (so S=2 = "commit the best span, re-run for the rest").
            fill='token': r3-style token-level confidence commits inside the PAD skeleton.
            score='norm' (variant): after each Viterbi, every enumerable slot (copy / enum /
                  appear-number) is re-chosen by  mean_{i<k} log p(c_i) + mean_{k<=i<m} log p(PAD)
                  (length-normalised; structure still from the sum-Viterbi).
  hybrid  plan on the CONTIG grammar/canvas (r3 length head, r3 plan), fill on the PAD skeleton of
          that structure (S>=2; S=1 == contig S=1).  For checkpoints trained contiguous (r3).
Forward accounting is r3's: forwards per row (plan + fills; prefill/length head not counted, a row
whose L_b only fits `[]` costs 0), positions = sum of canvas lengths over forwards (the PAD layout
canvas is longer: report L_b), grammar CPU ms (process time outside the model forward; grammar
construction per query reported separately as build ms).
"""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, asdict

import torch
from torch.nn import functional as F

import data as D
import constrained as CD
from constrained import Grammar, NUM_ACCEPT, _literal_values
from diffusion import MASK_ID, PAD_ID, EOS_ID, BOS_ID, IM_END_ID
import r3_decode as R3

NEG = float("-inf")
M_STR, M_NUM = 16, 6


@dataclass(frozen=True)
class Opts:
    layout: str = "pad"            # contig | pad   (hybrid = contig plan grammar + pad fill grammar)
    copy: bool = True
    copy_formats: bool = False
    trim_punct: bool = True
    num_mode: str = "range"        # free | range | appear
    num_words: bool = False
    str_cap: str = "16"            # "16" | "query"
    m_num: int = M_NUM
    max_calls: int = 2

    def with_(self, **kw):
        d = asdict(self); d.update(kw)
        return Opts(**d)


R3_OPTS = Opts(layout="contig", copy=False, num_mode="free")


# ----------------------------------------------------------------------------- query candidates
_ATOM = re.compile(r"\w+|[^\w\s]", re.UNICODE)
EDGE_PUNCT = set(",;:")


def copy_spans(query, tok, vocab, max_tok=M_STR, trim_punct=True):
    """[(text, token tuple)] of the contiguous word-boundary spans of the query (see docstring)."""
    atoms = [(m.start(), m.end()) for m in _ATOM.finditer(query)]
    txt = [query[s:e] for s, e in atoms]
    out = {}
    for a in range(len(atoms)):
        if trim_punct and txt[a] in EDGE_PUNCT:
            continue
        for b in range(a, len(atoms)):
            if trim_punct and txt[b] in EDGE_PUNCT:
                continue
            text = query[atoms[a][0]:atoms[b][1]]
            if text in out or json.dumps(text, ensure_ascii=False)[1:-1] != text:
                continue
            ids = tok.encode(text)
            if len(ids) > max_tok or not all(bool(vocab.str_ok[i]) for i in ids):
                continue
            out[text] = tuple(ids)
    return list(out.items())


_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\.?\d)")
_WORD_RE = re.compile(r"\b(" + "|".join(_TENS) + r")(?:[ -](" + "|".join(_UNITS[1:10]) + r"))?\b|\b("
                      + "|".join(_UNITS) + r")\b", re.IGNORECASE)


def query_numbers(query, words=False):
    """[(value: float, surface: str)] numbers mentioned in the query (see docstring)."""
    out = []
    for m in _NUM_RE.finditer(query):
        surf = m.group(1).replace(",", "") + (m.group(2) or "")
        out.append((float(surf), surf))
    if words:
        for m in _WORD_RE.finditer(query):
            if m.group(1):
                v = _TENS[m.group(1).lower()] + (_UNITS.index(m.group(2).lower()) if m.group(2) else 0)
            else:
                v = _UNITS.index(m.group(3).lower())
            out.append((float(v), str(v)))
    return out


def _bounds(schema):
    """(lo, lo_excl, hi, hi_excl) as integers (rounded outward), None = unbounded."""
    lo = hi = None
    lo_x = hi_x = False
    if "exclusiveMinimum" in schema and not isinstance(schema["exclusiveMinimum"], bool):
        lo, lo_x = schema["exclusiveMinimum"], True
    if "minimum" in schema and (lo is None or schema["minimum"] > lo):
        lo, lo_x = schema["minimum"], False
    if "exclusiveMaximum" in schema and not isinstance(schema["exclusiveMaximum"], bool):
        hi, hi_x = schema["exclusiveMaximum"], True
    if "maximum" in schema and (hi is None or schema["maximum"] < hi):
        hi, hi_x = schema["maximum"], False
    if lo is not None and lo != int(lo):
        lo, lo_x = math.floor(lo), False
    if hi is not None and hi != int(hi):
        hi, hi_x = math.ceil(hi), False
    return (None if lo is None else int(lo)), lo_x, (None if hi is None else int(hi)), hi_x


def in_range(v, schema):
    lo, lo_x, hi, hi_x = _bounds(schema)
    if schema.get("type") == "integer" and float(v) != int(v):
        return False
    if lo is not None and (v < lo or (lo_x and v == lo)):
        return False
    if hi is not None and (v > hi or (hi_x and v == hi)):
        return False
    return True


def number_candidates(qnums, schema):
    """JSON texts of the query numbers admissible for this numeric schema."""
    out = []
    for v, surf in qnums:
        if not in_range(v, schema):
            continue
        if schema.get("type") == "integer":
            cand = [str(int(v))]
        else:
            cand = [str(int(v))] if "." not in surf else [json.dumps(v)]
            if surf not in cand and re.fullmatch(r"(0|[1-9]\d*)(\.\d+)?", surf):
                cand.append(surf)
        for c in cand:
            if c not in out:
                out.append(c)
    return out


# ----------------------------------------------------------------------------- range DFA
class RangeDFA:
    """Character DFA of JSON numbers without sign/exponent ('.digits' only if frac) whose value lies
    in [lo, hi] (exclusive flags; lo >= 0 integer, hi integer or None).  States are tuples:
      ('i', n, clo, chi, z)   integer part of n digits read; clo/chi = comparison (-1/0/1) of the
                              digits so far with the same-length prefix of str(lo) / str(hi)
                              (clo = 1 once longer than lo); z = integer part is '0'.
      ('f', rlo, rhi, nf, fz) after '.', rlo/rhi = relation of the integer part to lo/hi, nf
                              fraction digits, fz = fraction all zeros."""

    def __init__(self, lo, lo_x, hi, hi_x, frac, max_int_digits=12):
        self.lo, self.lo_x, self.hi, self.hi_x, self.frac = lo, lo_x, hi, hi_x, frac
        self.ls = str(lo)
        self.hs = None if hi is None else str(hi)
        self.maxn = len(self.hs) if hi is not None else max_int_digits
        self.start = ("i", 0, 0, 0, False)

    def _rel(self, n, clo, chi):
        rlo = 1 if n > len(self.ls) else -1 if n < len(self.ls) else clo
        rhi = -1 if self.hs is None or n < len(self.hs) else chi
        return rlo, rhi

    def step(self, st, ch):
        if st[0] == "i":
            _, n, clo, chi, z = st
            if ch.isdigit():
                if z or n >= self.maxn:
                    return None
                if n == 0 and ch == "0":
                    z2 = True
                else:
                    z2 = False
                clo2 = 1 if n >= len(self.ls) else (clo if clo else (ch > self.ls[n]) - (ch < self.ls[n]))
                if self.hs is None:
                    chi2 = -1
                else:
                    chi2 = chi if chi else (ch > self.hs[n]) - (ch < self.hs[n])
                    if n + 1 == len(self.hs) and chi2 > 0:
                        return None
                return ("i", n + 1, clo2, chi2, z2)
            if ch == "." and self.frac and n >= 1:
                rlo, rhi = self._rel(n, clo, chi)
                if rhi > 0 or rlo < 0:
                    return None
                return ("f", rlo, rhi, 0, True)
            return None
        _, rlo, rhi, nf, fz = st
        if ch.isdigit() and nf < 8:
            return ("f", rlo, rhi, nf + 1, fz and ch == "0")
        return None

    def accept(self, st):
        if st[0] == "i":
            _, n, clo, chi, z = st
            if n == 0:
                return False
            rlo, rhi = self._rel(n, clo, chi)
            return (rlo > 0 or (rlo == 0 and not self.lo_x)) and (rhi < 0 or (rhi == 0 and not self.hi_x))
        _, rlo, rhi, nf, fz = st
        if nf == 0:
            return False
        return (rlo > 0 or (rlo == 0 and (not self.lo_x or not fz))) and (rhi < 0 or (rhi == 0 and fz and not self.hi_x))

    def run(self, s, st=None):
        st = self.start if st is None else st
        for ch in s:
            st = self.step(st, ch)
            if st is None:
                return None
        return st


_PIECE_TRANS = {}


def range_transitions(vocab, dfa_key, m):
    """{depth d: {s0: {s1: bool mask (V,)}}} piece transitions of the range DFA reachable within m
    pieces, and the accepting states.  Cached per (bounds, frac, m)."""
    key = (dfa_key, m)
    if key in _PIECE_TRANS:
        return _PIECE_TRANS[key]
    dfa = RangeDFA(*dfa_key)
    pieces = list(vocab.num_text.items())
    trans = {}
    level = {dfa.start}
    seen = set()
    for _ in range(m):
        nxt = set()
        for s0 in level:
            if s0 in trans:
                nxt |= set(trans[s0])
                continue
            out = {}
            for i, txt in pieces:
                s1 = dfa.run(txt, s0)
                if s1 is not None:
                    out.setdefault(s1, []).append(i)
            trans[s0] = {s1: torch.zeros(vocab.V, dtype=torch.bool).index_fill_(0, torch.tensor(ids), True)
                         for s1, ids in out.items()}
            nxt |= set(out)
        seen |= level
        level = nxt
    res = (dfa, trans)
    _PIECE_TRANS[key] = res
    return res


# ----------------------------------------------------------------------------- grammar
class Grammar4(Grammar):
    """constrained.Grammar (merges=False, skeleton grammar) with prompt-derived value automata and
    the contig / PAD-filled exact-width slot layouts (module docstring)."""

    def __init__(self, tools, vocab, query, opts: Opts):
        self.q, self.o = query, opts
        tok = vocab.tok
        self._mask_reg = {}
        self._kind_cache = {}
        self.copy_cands = copy_spans(query, tok, vocab, M_STR, opts.trim_punct) if opts.copy else None
        self.str_cap = M_STR if opts.str_cap == "16" else max(1, min(M_STR, len(tok.encode(query.strip()))))
        self.qnums = query_numbers(query, opts.num_words) if opts.num_mode == "appear" else None
        t0 = time.process_time()
        super().__init__(tools, vocab, max_calls=opts.max_calls, m_str=self.str_cap, m_num=opts.m_num,
                         slot_pad=(opts.layout == "pad"), distinct=True, merges=False)
        self.build_s = time.process_time() - t0

    def _maskcls(self, key, mask):
        if key not in self._mask_reg:
            self._mask_reg[key] = mask
        return self._cls(("mask", key))

    def slot_kind(self, tool, key, schema):
        """(kind, cap m, finite candidate list [(text, ids)] or None, extra)."""
        ck = (tool, key)
        if ck in self._kind_cache:
            return self._kind_cache[ck]
        tok = self.tok
        lits = _literal_values(schema)
        typ = schema.get("type", "string")
        if lits is not None:
            seqs = [(v, tuple(tok.encode(v))) for v in lits]
            res = ("literal", max(len(s) for _, s in seqs), seqs, None)
        elif typ in ("integer", "number"):
            frac = typ == "number"
            lo, lo_x, hi, hi_x = _bounds(schema)
            if self.o.num_mode == "appear":
                c = [(t, tuple(tok.encode(t))) for t in number_candidates(self.qnums, schema)]
                res = ("num_appear", self.m_num, [x for x in c if len(x[1]) <= self.m_num], None)
            elif self.o.num_mode == "range" and lo is not None and lo >= 0:
                res = ("num_range", self.m_num, None, (lo, lo_x, hi, hi_x, frac))
            else:
                res = ("num_free", self.m_num, None, frac)
        elif typ == "string" and self.o.copy and ("format" not in schema or self.o.copy_formats):
            res = ("copy", self.str_cap, [x for x in self.copy_cands if len(x[1]) <= self.str_cap], None)
        else:
            res = ("str_free", self.str_cap, None, None)
        self._kind_cache[ck] = res
        return res

    def _slot(self, uid):
        if uid in self.slots:
            return self.slots[uid]
        used, tool, j = uid
        keys, props, req = self._props(tool)
        key = keys[j]
        schema = props[key] or {}
        kind, m, cands, extra = self.slot_kind(tool, key, schema)
        info = {"uid": uid, "call": len(used) - 1, "tool": tool, "key": key, "schema": schema, "kind": kind,
                "max_len": m, "cands": cands}
        entry, ends = [], []                                  # ends: (node, depth = #value tokens)
        if cands is not None:
            trie = {}
            for _, s in cands:
                parent = None
                for d in range(len(s)):
                    k = s[:d + 1]
                    if k not in trie:
                        n = self._node()
                        trie[k] = n
                        c = self._tokcls(s[d])
                        if parent is None:
                            entry.append((c, n))
                        else:
                            self._edge(parent, n, c, tag=uid)
                    parent = trie[k]
                if (parent, len(s)) not in ends:
                    ends.append((parent, len(s)))
        elif kind == "num_range":
            dfa, trans = range_transitions(self.vocab, extra, m)
            nodes = {}
            level = {dfa.start: None}
            for d in range(1, m + 1):
                nxt = {}
                for s0, u in level.items():
                    for s1, mask in trans.get(s0, {}).items():
                        if (s1, d) not in nodes:
                            nodes[(s1, d)] = self._node()
                            if dfa.accept(s1):
                                ends.append((nodes[(s1, d)], d))
                        c = self._maskcls(("rng", extra, s0, s1), mask)
                        if u is None:
                            entry.append((c, nodes[(s1, d)]))
                        else:
                            self._edge(u, nodes[(s1, d)], c, tag=uid)
                        nxt[s1] = nodes[(s1, d)]
                level = nxt
        elif kind == "num_free":
            frac = extra
            nodes = {(s, cnt): self._node() for cnt in range(1, m + 1) for s in range(1, 6)}
            for s1 in range(1, 6):
                if self.vocab.num_class(frac, 0, s1).any():
                    entry.append((self._cls(("num", frac, 0, s1)), nodes[(s1, 1)]))
            for cnt in range(1, m):
                for s0 in range(1, 6):
                    for s1 in range(1, 6):
                        if self.vocab.num_class(frac, s0, s1).any():
                            self._edge(nodes[(s0, cnt)], nodes[(s1, cnt + 1)], self._cls(("num", frac, s0, s1)), tag=uid)
            ends = [(nodes[(s, c)], c) for c in range(1, m + 1) for s in NUM_ACCEPT]
        else:                                                  # str_free
            cs = [self._node() for _ in range(m)]
            c = self._cls(("str",))
            entry.append((c, cs[0]))
            for a, b in zip(cs, cs[1:]):
                self._edge(a, b, c, tag=uid)
            ends = [(n, i + 1) for i, n in enumerate(cs)]
        if self.o.layout == "pad":                             # exact width m: value + PAD*(m-k)
            exits = [n for n, d in ends if d == m]
            if m >= 2 and any(d < m for _, d in ends):
                pcs = {i: self._node() for i in range(2, m + 1)}
                pc = self._tokcls(PAD_ID)
                for n, d in ends:
                    if d < m:
                        self._edge(n, pcs[d + 1], pc, tag=uid)
                for i in range(2, m):
                    self._edge(pcs[i], pcs[i + 1], pc, tag=uid)
                exits.append(pcs[m])
        else:
            exits = list(dict.fromkeys(n for n, _ in ends))
        info["entry"], info["exits"], info["n_ends"] = entry, exits, len(ends)
        self.slots[uid] = info
        self._attach(exits, self._after_value(used, tool, j), merge_str=None)
        return info

    def _finalize(self):
        self.E = len(self.src)
        self.src_t = torch.tensor(self.src, dtype=torch.long)
        self.dst_t = torch.tensor(self.dst, dtype=torch.long)
        self.cls_t = torch.tensor(self.cls, dtype=torch.long)
        self.accept_t = torch.tensor(self.accept, dtype=torch.long)
        self.accept_mask = torch.zeros(self.n_nodes, dtype=torch.bool)
        self.accept_mask[self.accept_t] = True
        single, single_tok, multi, masks = [], [], [], []
        for ci, key in enumerate(self.class_key):
            if key[0] == "tok":
                single.append(ci); single_tok.append(key[1])
                continue
            multi.append(ci)
            if key[0] == "str":
                masks.append(self.vocab.str_ok)
            elif key[0] == "mask":
                masks.append(self._mask_reg[key[1]])
            elif key[0] == "num":
                masks.append(self.vocab.num_class(*key[1:]))
            else:
                raise ValueError(key)
        self.single_idx = torch.tensor(single, dtype=torch.long)
        self.single_tok = torch.tensor(single_tok, dtype=torch.long)
        self.multi_idx = torch.tensor(multi, dtype=torch.long)
        self.multi_masks = torch.stack(masks) if masks else torch.zeros(0, self.vocab.V, dtype=torch.bool)
        self.C = len(self.class_key)
        uids = sorted({t for t in self.tag if t is not None}, key=str)
        self.uid_index = {u: i + 1 for i, u in enumerate(uids)}
        self.uid_of = {i: u for u, i in self.uid_index.items()}
        self.tag_t = torch.tensor([0 if t is None else self.uid_index[t] for t in self.tag], dtype=torch.long)

    def class_mask(self, ci):
        """(V,) bool token mask of edge class ci (for NFA-style users, e.g. constrained AR)."""
        key = self.class_key[ci]
        if key[0] == "tok":
            m = torch.zeros(self.vocab.V, dtype=torch.bool); m[key[1]] = True
            return m
        return self.multi_masks[self.multi_idx.tolist().index(ci)]

    # -- gold rendering in this grammar's layout (tests, oracle length, training targets)
    def target_block(self, calls):
        """Gold calls -> block tokens up to and incl. EOS in this layout (values tokenised in
        isolation; PAD layout: each slot padded to its m).  Raises if a key is not in the grammar."""
        toks, tags, _ = self.segment_tokens(calls)
        out, p = [], 0
        while p < len(toks):
            if tags[p] is None:
                out.append(toks[p]); p += 1
                continue
            uid = tags[p]
            q = p
            while q < len(toks) and tags[q] == uid:
                q += 1
            out += toks[p:q]
            if self.o.layout == "pad":
                out += [PAD_ID] * max(0, self.slots[uid]["max_len"] - (q - p))
            p = q
        return out + [EOS_ID]

    def in_language(self, block_with_eos, P=None):
        return self.accepts(block_with_eos[:-1], P)


_G4 = {}


def get_grammar4(tools, query, tok, opts: Opts):
    key = (json.dumps(tools, sort_keys=True), query if (opts.copy or opts.num_mode == "appear" or opts.str_cap == "query")
           else "", opts)
    if key not in _G4:
        if len(_G4) > 64:
            _G4.clear()
        _G4[key] = Grammar4(tools, CD.get_vocab(tok), query, opts)
    return _G4[key]


def query_of_prompt(prompt_ids, tok):
    """Query text recovered from the PROMPT tokens (what the decoder is allowed to see)."""
    p = tok.decode(prompt_ids)
    return p.split(D.TOOLS_END + "\n", 1)[1].rsplit(D.IM_END + "\n" + D.IM_START + "assistant", 1)[0]


# ----------------------------------------------------------------------------- skeleton helpers
def path_segments(g, path):
    """Viterbi path -> [('lit', tok) | ('slot', uid, [toks incl. slot PADs])] up to EOS."""
    toks, edges = path["tokens"], path["edges"]
    end = next(p for p, e in enumerate(edges) if g.dst[e] == g.eos_node)
    segs = []
    for p in range(end):
        t = g.tag[edges[p]]
        if t is None:
            segs.append(("lit", toks[p]))
        elif segs and segs[-1][0] == "slot" and segs[-1][1] == t:
            segs[-1][2].append(toks[p])
        else:
            segs.append(("slot", t, [toks[p]]))
    return segs


def skeleton_from_segs(g, segs, L, slot_len="max"):
    """Skeleton canvas in grammar g: literals visible, every slot MASK (width m for slot_len='max',
    the segment's own length for 'plan'), EOS, PAD tail to max(L, len).  Literal positions are
    pinned to tag-free edges of that token, slot positions to the slot's edges.
    Returns committed (P,), edge_mask (P,E), spans [(uid, start, width)]."""
    block, pin, spans = [], [], []
    for s in segs:
        if s[0] == "lit":
            block.append(s[1]); pin.append(("tok", s[1]))
        else:
            n = g.slots[s[1]]["max_len"] if slot_len == "max" else len(s[2])
            spans.append((s[1], len(block), n))
            block += [MASK_ID] * n
            pin += [("tag", s[1])] * n
    block.append(EOS_ID); pin.append(("node", g.eos_node))
    P = max(L, len(block))
    block += [PAD_ID] * (P - len(block))
    pin += [("node", g.pad_node)] * (P - len(pin))
    committed = torch.tensor([t if t != MASK_ID else -1 for t in block], dtype=torch.long)
    edge_mask = torch.zeros(P, g.E, dtype=torch.bool)
    lit_edge = g.tag_t == 0
    for p, (kind, v) in enumerate(pin):
        if kind == "tok":
            ci = g.class_index.get(("tok", int(v)))
            edge_mask[p] = lit_edge & (g.cls_t == ci) if ci is not None else False
        elif kind == "tag":
            edge_mask[p] = g.tag_t == g.uid_index[v]
        else:
            edge_mask[p] = g.dst_t == v
    return committed, edge_mask, spans


def slot_spans_of_path(g, path):
    out, prev = [], None
    for p, e in enumerate(path["edges"]):
        t = g.tag[e]
        if t is not None and out and prev == t and out[-1][1] + out[-1][2] == p:
            out[-1] = (t, out[-1][1], out[-1][2] + 1)
        elif t is not None:
            out.append((t, p, 1))
        prev = t
    return out


def norm_rescore(g, tokens, lp, spans, committed=None):
    """score='norm': re-choose every enumerable slot by mean value log-prob + mean PAD log-prob
    (PAD layout only: every candidate covers the same m positions).  In place on tokens (list)."""
    for uid, st, w in spans:
        info = g.slots[uid]
        if info["cands"] is None or not info["cands"]:
            continue
        best, bv = None, NEG
        for _, s in info["cands"]:
            k = len(s)
            if k > w:
                continue
            seq = list(s) + [PAD_ID] * (w - k)
            if committed is not None and any(committed[st + i] >= 0 and int(committed[st + i]) != seq[i] for i in range(w)):
                continue
            v = float(lp[torch.arange(st, st + k), torch.tensor(s)].mean())
            if k < w:
                v += float(lp[st + k:st + w, PAD_ID].mean())
            if v > bv:
                best, bv = seq, v
        if best is not None:
            tokens[st:st + w] = best
    return tokens


# ----------------------------------------------------------------------------- decoder
class RowDecoder4:
    """One row.  layout from the grammars: g_plan (plan forward), g_fill (skeleton fill)."""

    def __init__(self, g_plan, g_fill, L_b, S, tok, fill="slot", score="sum", exact=False):
        assert S >= 1 and fill in ("slot", "iter", "token") and score in ("sum", "norm")
        self.gp, self.gf, self.S, self.tok, self.fill, self.score = g_plan, g_fill, S, tok, fill, score
        self.pad_fill = g_fill.o.layout == "pad"
        self.forwards = self.positions = self.s = 0
        self.edge_mask, self.plan_text, self.spans = None, None, []
        self.g = g_plan
        self.gram_s = 0.0
        t0 = time.process_time()
        self.L = int(L_b)
        self.c = torch.full((self.L,), -1, dtype=torch.long)
        self.exact = exact
        if exact:      # round-4 task E len_mode='exact' (task D's exact-length plan): EOS at position L-1
            self.edge_mask = torch.ones(self.L, self.g.E, dtype=torch.bool)
            self.edge_mask[self.L - 1] = self.g.dst_t == self.g.eos_node
        self._force()
        self.gram_s += time.process_time() - t0
        if self.done:
            self.plan_text = tok.decode(R3._finish(self.c.tolist()))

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
        fg = getattr(self.g, "_fast", None)
        if fg is None:
            fg = self.g._fast = R3.FastG(self.g)      # per-grammar (r3's id()-keyed cache would pin every grammar)
        Em, Am = fg.emissions(lp)
        path = self.g.viterbi(Em, Am, self.edge_mask)
        assert path is not None, "no valid completion"
        return path, lp

    def _slot_conf(self, lp, tok_path, spans):
        return [float(lp[torch.arange(st, st + w), tok_path[st:st + w]].mean()) for _, st, w in spans]

    def _commit_slots(self, lp, tok_path, k):
        """Commit the k most confident not-yet-complete slots of the current skeleton whole."""
        open_ = [sp for sp in self.spans if bool((self.c[sp[1]:sp[1] + sp[2]] < 0).any())]
        if not open_:
            return
        conf = self._slot_conf(lp, tok_path, open_)
        order = sorted(range(len(open_)), key=lambda i: -conf[i])[:k]
        for i in order:
            _, st, w = open_[i]
            seg = slice(st, st + w)
            m = self.c[seg] < 0
            self.c[seg] = torch.where(m, tok_path[seg], self.c[seg])

    def update(self, logp):
        t0 = time.process_time()
        assert logp.shape[0] == self.L, (logp.shape, self.L)
        self.forwards += 1
        self.positions += self.L
        path, lp = self._path(logp)
        toks = list(path["tokens"])
        if self.s == 0:
            if self.score == "norm" and self.g.o.layout == "pad":
                toks = norm_rescore(self.g, toks, lp, slot_spans_of_path(self.g, path))
            self.plan_text = self.tok.decode(R3._finish(toks))
            if self.S == 1:
                self.c = torch.tensor(toks)
            elif self.g.o.layout == "contig" and not self.pad_fill:
                # r3: plan-length skeleton, token-level fill
                c, em, _ = CD.skeleton_from_path(self.g, path, "plan", self.L)
                self.c, self.edge_mask = c, em
                self._force()
            else:
                segs = path_segments(self.g, path)
                same = self.g is self.gf
                c, em, spans = skeleton_from_segs(self.gf, segs, self.L if same else 0, "max")
                self.g, self.c, self.edge_mask, self.spans = self.gf, c, em, spans
                if self.L != len(c):
                    self.L = len(c)
                if self.fill == "iter" and same:
                    k = math.ceil(len(spans) / self.S)
                    self._commit_slots(lp, torch.tensor(toks), k)
                self._force()
        else:
            tok_path = torch.tensor(toks)
            if self.score == "norm" and self.pad_fill:
                tok_path = torch.tensor(norm_rescore(self.g, toks, lp, self.spans, self.c))
            left = self.S - self.s
            masked = (self.c < 0).nonzero(as_tuple=True)[0]
            if left <= 1:
                self.c[masked] = tok_path[masked]
            elif self.fill == "token" or not self.spans:
                k = math.ceil(len(masked) / left)
                conf = lp[masked, tok_path[masked]]
                top = masked[conf.topk(k).indices]
                self.c[top] = tok_path[top]
                self._force()
            else:
                n_open = sum(bool((self.c[st:st + w] < 0).any()) for _, st, w in self.spans)
                self._commit_slots(lp, tok_path, math.ceil(n_open / left))
                self._force()
        self.s += 1
        if not self.done and self.s >= self.S:                       # never exceed S forwards
            path, _ = self._path(logp)
            m = self.c < 0
            self.c[m] = torch.tensor(path["tokens"])[m]
        self.gram_s += time.process_time() - t0

    def result(self):
        assert self.done
        r = R3._finish(self.c.tolist())
        return r, self.tok.decode(r)


def grammars_for(tools, query, tok, opts: Opts, layout):
    """(g_plan, g_fill) for layout contig | pad | hybrid."""
    if layout == "hybrid":
        return (get_grammar4(tools, query, tok, opts.with_(layout="contig")),
                get_grammar4(tools, query, tok, opts.with_(layout="pad")))
    g = get_grammar4(tools, query, tok, opts.with_(layout=layout))
    return g, g


def oracle_len(r, tok, opts, layout):
    g = get_grammar4(r["tools"], query_of_prompt(r["prompt_ids"], tok), tok,
                     opts.with_(layout="contig" if layout == "hybrid" else layout))
    try:
        return len(g.target_block(r["calls"]))
    except Exception:                                              # noqa: BLE001
        return r.get("seg_len", 56)


def make_decoder(r, L, S, tok, opts, layout, fill, score, max_calls):
    """L: int, or (L_exact, L_fallback) for len_mode='exact' (round-4 task E): plan on the length
    head's ARGMAX length with EOS forced at the last position (task D's exact-length plan; pad
    layout: every slot is exactly m wide, so only structures whose block length is L_exact are
    decodable); if no structure has that length (forced_positions finds an empty position),
    fall back to the q-quantile length with the ordinary PAD tail.  Sets d.len_exact."""
    o = opts.with_(max_calls=max_calls)
    gp, gf = grammars_for(r["tools"], query_of_prompt(r["prompt_ids"], tok), tok, o, layout)
    if isinstance(L, (tuple, list)):
        try:
            d = RowDecoder4(gp, gf, L[0], S, tok, fill, score, exact=True)
            d.len_exact, d.L_b = True, int(L[0])
            return d
        except (RuntimeError, AssertionError):
            L = L[1]
        d = RowDecoder4(gp, gf, L, S, tok, fill, score)
        d.len_exact, d.L_b = False, int(L)
        return d
    d = RowDecoder4(gp, gf, L, S, tok, fill, score)
    d.len_exact, d.L_b = None, int(L)
    return d


def _lengths(model, lh, rows, tok, device, exit_depth, len_mode, len_q, len_margin, L_fixed, opts, layout):
    from r3_common import choose_len
    if len_mode in ("head", "exact"):
        ll = lh(R3.prompt_hidden_last(model, [r["prompt_ids"] for r in rows], exit_depth, device)).float().cpu()
        Lq = choose_len(ll, len_q, margin=len_margin).tolist()
        if len_mode == "exact":
            return [(int(x), q) for x, q in zip(ll.argmax(-1).clamp(5, ll.shape[-1] - 1).tolist(), Lq)]
        return Lq
    if len_mode == "oracle":
        return [max(5, oracle_len(r, tok, opts, layout)) for r in rows]
    return [L_fixed] * len(rows)


@torch.no_grad()
def decode_batch4(model, lh, rows, S, tok, device, opts: Opts, layout="pad", fill="slot", score="sum", exit_depth=8,
                  len_mode="head", len_q=0.9, len_margin=0, L_fixed=56, max_calls=2):
    """Batched, uncached forwards (CD._block_logp).  Per row: response, text, forwards, positions,
    L_b, L_fill (canvas length of the fill forwards), plan_text, gram_ms, build_ms."""
    Ls = _lengths(model, lh, rows, tok, device, exit_depth, len_mode, len_q, len_margin, L_fixed, opts, layout)
    decs, build = [], []
    for r, L in zip(rows, Ls):
        t0 = time.process_time()
        d = make_decoder(r, L, S, tok, opts, layout, fill, score, max_calls)
        build.append(time.process_time() - t0)
        decs.append(d)
    prompts = [r["prompt_ids"] for r in rows]
    while True:
        act = [i for i, d in enumerate(decs) if not d.done]
        if not act:
            break
        lps, _ = CD._block_logp(model, [prompts[i] for i in act], [decs[i].canvas() for i in act], exit_depth, device)
        for i, lp in zip(act, lps):
            decs[i].update(lp)
    out = []
    for r, d, L, b in zip(rows, decs, Ls, build):
        resp, text = d.result()
        out.append({"response": resp, "text": text, "forwards": d.forwards, "positions": d.positions, "L_b": d.L_b,
                    "L_fill": d.L, "plan_text": d.plan_text, "gram_ms": 1e3 * d.gram_s, "build_ms": 1e3 * b,
                    "len_exact": d.len_exact})
    return out


@torch.no_grad()
def decode_row_cached4(model, lh, r, S, tok, opts: Opts, layout="pad", fill="slot", score="sum", exit_depth=8,
                       len_mode="head", len_q=0.9, len_margin=0, L_fixed=56, max_calls=2, timer=None):
    """Batch-1 CPU path with the prompt prefix KV cache (as r3_decode.decode_row_cached)."""
    from r3_common import choose_len
    from kvcache import prefill, diffusion_step_cached
    cap, orig = {}, model.unembed

    def grab(h):
        cap["h"] = h
        return orig(h)
    seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
    model.unembed = grab
    try:
        cache, _ = prefill(model, seq, exit_depth, seq.shape[1] + 200, logits="last")
    finally:
        model.unembed = orig
    if len_mode in ("head", "exact"):
        ll = lh(cap["h"][:, -1]).float()
        L = int(choose_len(ll, len_q, margin=len_margin)[0])
        if len_mode == "exact":
            L = (int(ll.argmax(-1).clamp(5, ll.shape[-1] - 1)[0]), L)
    elif len_mode == "oracle":
        L = max(5, oracle_len(r, tok, opts, layout))
    else:
        L = L_fixed
    t0 = time.process_time()
    d = make_decoder(r, L, S, tok, opts, layout, fill, score, max_calls)
    b = time.process_time() - t0
    while not d.done:
        t0 = time.process_time()
        pred = diffusion_step_cached(model, cache, torch.tensor([d.canvas()]))[0]
        pred[:, MASK_ID] = NEG
        lp = F.log_softmax(pred, -1)
        if timer is not None:
            timer["forward"] += time.process_time() - t0
            timer["fwd_list"].append((d.L, time.process_time() - t0))
        d.update(lp)
    if timer is not None:
        timer["grammar"] += d.gram_s
        timer["build"] += b
    resp, text = d.result()
    return {"response": resp, "text": text, "forwards": d.forwards, "positions": d.positions, "L_b": d.L_b,
            "L_fill": d.L, "plan_text": d.plan_text, "gram_ms": 1e3 * d.gram_s, "build_ms": 1e3 * b,
            "len_exact": d.len_exact}


# ----------------------------------------------------------------------------- independent validator
def violations(text, tools, query, opts: Opts, tok=None):
    """Constraint check of a decoded response text, independent of the automaton: parse, schema
    keys / required / types / enums, string token cap, copy (value is a query span), number
    range, appear-in-query.  Returns a list of violation strings ([] = valid)."""
    calls = D.parse_call(text + D.TOOL_CALL_END if D.TOOL_CALL_END not in text else text)
    if calls is None:
        return ["parse"]
    tool = {t["name"]: t for t in tools}
    out = []
    spans = None
    if len(calls) > opts.max_calls:
        out.append("ncalls")
    if len({c["name"] for c in calls}) != len(calls):
        out.append("repeat_tool")
    for c in calls:
        if c["name"] not in tool:
            out.append("tool"); continue
        p = tool[c["name"]].get("parameters") or {}
        props, req = p.get("properties") or {}, set(p.get("required") or [])
        args = c["arguments"]
        if not req <= set(args):
            out.append("required")
        for k, v in args.items():
            if k not in props:
                out.append("key"); continue
            s = props[k] or {}
            lits = _literal_values(s)
            typ = s.get("type", "string")
            if lits is not None:
                js = json.dumps(v, ensure_ascii=False)
                if (js[1:-1] if isinstance(v, str) else js) not in lits:
                    out.append(f"enum:{k}")
            elif typ in ("integer", "number"):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or (typ == "integer" and not isinstance(v, int)):
                    out.append(f"type:{k}"); continue
                lo = _bounds(s)[0]
                if opts.num_mode in ("range", "appear") and lo is not None and lo >= 0 and not in_range(v, s):
                    out.append(f"range:{k}")
                if opts.num_mode == "appear" and not any(in_range(q, s) and float(q) == float(v)
                                                         for q, _ in query_numbers(query, opts.num_words)):
                    out.append(f"appear:{k}")
            else:
                if not isinstance(v, str):
                    out.append(f"type:{k}"); continue
                if opts.copy and typ == "string" and ("format" not in s or opts.copy_formats):
                    if spans is None:
                        atoms = [(m.start(), m.end()) for m in _ATOM.finditer(query)]
                        spans = {query[a[0]:b[1]] for i, a in enumerate(atoms) for b in atoms[i:]}
                    if v not in spans:
                        out.append(f"copy:{k}")
    return out


def _rep(ids):
    """r3_audit criterion: adjacent repeated token, or a repeated token pair."""
    return any(x == y for x, y in zip(ids, ids[1:])) or any(ids[i:i + 2] == ids[i + 2:i + 4] for i in range(len(ids) - 3))


def value_errors(per_row, tok):
    """r3_audit value-error anatomy over rows with the right structure (names + key sets) but a
    wrong value: wrong values, predicted-token repetition, token length vs gold."""
    import collections
    c = collections.Counter()

    def vt(v):
        return tok.encode(v) if isinstance(v, str) else tok.encode(json.dumps(v))
    for r in per_row:
        calls = D.parse_call(r["text"])
        if r["exact"] or not calls or not r["gold"]:
            continue
        gs, cs = sorted(r["gold"], key=lambda x: x["name"]), sorted(calls, key=lambda x: x["name"])
        if [x["name"] for x in gs] != [x["name"] for x in cs] or any(
                sorted(g.get("arguments") or {}) != sorted(x.get("arguments") or {}) for g, x in zip(gs, cs)):
            continue
        c["rows"] += 1
        for g, x in zip(gs, cs):
            for k, gv in (g.get("arguments") or {}).items():
                xv = x["arguments"][k]
                if D._fold(xv) == D._fold(gv):
                    continue
                gi, ci = vt(gv), vt(xv)
                c["wrong_values"] += 1; c["pred_repetition"] += _rep(ci)
                c["len_longer"] += len(ci) > len(gi); c["len_shorter"] += len(ci) < len(gi); c["len_equal"] += len(ci) == len(gi)
    return dict(c)
