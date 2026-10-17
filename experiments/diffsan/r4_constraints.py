"""Round 4: token-NFA overlay of the round-4 VALUE constraints, for decoders that walk the
merges=True automaton of constrained.Grammar token by token (constrained AR, r4_constrained_ar.py).

SINGLE SOURCE OF TRUTH = Task A's r4_decode.py.  The admissible value sets are computed with A's
functions, unchanged:
  free strings   r4_decode.copy_spans(query, tok, vocab, 16, opts.trim_punct)  (atoms \\w+|[^\\w\\s],
                 contiguous atom spans, edge , ; : trimmed, JSON-safe, <=16 tokens, string-safe
                 pieces); applied to schema type 'string' without enum/const, and only without a
                 `format` unless opts.copy_formats -- exactly r4_decode.Grammar4.slot_kind.
  numbers        num_mode 'range': r4_decode.RangeDFA over r4_decode._bounds(schema) (digits-only
                 character DFA intersected with the schema range; only when a lower bound >= 0
                 exists, else free -- as in A);  'appear': r4_decode.number_candidates(
                 r4_decode.query_numbers(query, opts.num_words), schema) with <= m_num tokens;
                 'free': no constraint (the round-2 JSON-number DFA of the base grammar).
  query          r4_decode.query_of_prompt(prompt_ids, tok)  (from the prompt only).
(An earlier Task-B-only version of this file had its own span / number code; it was replaced by
this adapter once r4_decode.py existed, per the A-wins rule.)

What differs from A is only the TOKENIZATION freedom, not the value sets: the AR walks the
round-2 merges=True grammar (canonical SentencePiece boundary merges `":3`, `<rest>","`, which the
AR model was trained on and which the r2/r3 constrained AR used), so
  * a copy value may be emitted as its isolated tokenization (A's trie) or as the tokenization the
    span gets inside `{"k":"<span>"}` (identical in practice), and may end with a merged
    `<rest>","`-style exit piece when <rest> is exactly the remaining span text;
  * a number may use any piece split (A: any split for 'range', isolated split for 'appear') and
    a merged `":<digits>` entry piece.
EMPTY slots (no admissible value: 'appear' with no in-range query number, copy with no span) are
removed with their paths by the decoder (r4_constrained_ar.CNFA), like A's automaton, where such a
slot has no entry edge.
"""
from __future__ import annotations

import r4_decode as R4

query_of_prompt = R4.query_of_prompt


def span_tokenizations(span, ids, tok):
    v = [tuple(ids)]
    pre = '{"k":"'
    full = tok.encode(pre + span + '"}')
    a, b = len(pre), len(pre) + len(span)
    bounds = [len(tok.decode(full[:k])) for k in range(len(full) + 1)]
    if a in bounds and b in bounds:
        inner = tuple(full[bounds.index(a):bounds.index(b)])
        if inner and inner != v[0]:
            v.append(inner)
    return v


class SpanTrie:
    """Token trie over A's copy candidates [(text, ids)].  Node 0 = root.  children[n] {tok: node};
    ends[n]: a candidate ends here; rems[n]: non-empty remaining candidate texts through n."""

    def __init__(self, cands, tok, m_str=16, str_ok=None):
        self.children, self.ends, self.rems = [{}], [False], [set()]
        self.cands = cands
        for sp, ids0 in cands:
            for ids in span_tokenizations(sp, ids0, tok):
                if not ids or len(ids) > m_str or (str_ok is not None and not all(bool(str_ok[t]) for t in ids)):
                    continue
                n = 0
                for d, t in enumerate(ids):
                    pref = tok.decode(list(ids[:d]))
                    if sp.startswith(pref) and len(pref) < len(sp):
                        self.rems[n].add(sp[len(pref):])
                    if t not in self.children[n]:
                        self.children.append({}); self.ends.append(False); self.rems.append(set())
                        self.children[n][t] = len(self.children) - 1
                    n = self.children[n][t]
                self.ends[n] = True

    @property
    def empty(self):
        return not self.children[0]


class NumConstraint:
    """mode 'range' (A's RangeDFA) or 'appear' (A's candidates).  prefix_ok(text, ntok): the value
    text built from ntok pieces can still be completed to an admissible value within m_num pieces;
    complete_ok(text): admissible value."""

    def __init__(self, schema, mode, vocab, m_num=6, cands=None):
        self.mode, self.m_num = mode, m_num
        if mode == "range":
            lo, lo_x, hi, hi_x = R4._bounds(schema)
            key = (lo, lo_x, hi, hi_x, schema.get("type") == "number")
            self.dfa, self.trans = R4.range_transitions(vocab, key, m_num)
            self._reach = {}
            self.cands = None
        else:
            self.cands = list(cands)
            self.prefixes = {c[:k] for c in self.cands for k in range(len(c) + 1)}

    @property
    def empty(self):
        if self.mode == "appear":
            return not self.cands
        return not self.reach(self.dfa.start, self.m_num)

    def reach(self, st, k):
        key = (st, k)
        if key not in self._reach:
            self._reach[key] = (st != self.dfa.start and self.dfa.accept(st)) or \
                (k > 0 and any(self.reach(s1, k - 1) for s1 in self.trans.get(st, {})))
        return self._reach[key]

    def prefix_ok(self, text, ntok):
        if self.mode == "appear":
            return text in self.prefixes
        st = self.dfa.run(text)
        return st is not None and self.reach(st, self.m_num - ntok)

    def complete_ok(self, text):
        if self.mode == "appear":
            return text in self.cands
        st = self.dfa.run(text)
        return st is not None and self.dfa.accept(st)


class RowConstraints:
    """Constraints of one row keyed by (tool, key): .str -> SpanTrie, .num -> NumConstraint,
    .empty -> set of (tool, key) without any admissible value.  opts: r4_decode.Opts."""

    def __init__(self, tools, query, tok, vocab, opts, m_str=16, m_num=6):
        self.query, self.opts = query, opts
        self.str, self.num, self.empty = {}, {}, set()
        trie = qnums = None
        for t in tools:
            props = (t.get("parameters") or {}).get("properties") or {}
            for k, sc in props.items():
                sc = sc or {}
                if R4._literal_values(sc) is not None:
                    continue
                typ = sc.get("type", "string")
                if typ in ("integer", "number"):
                    if opts.num_mode == "appear":
                        if qnums is None:
                            qnums = R4.query_numbers(query, opts.num_words)
                        c = [x for x in R4.number_candidates(qnums, sc) if len(tok.encode(x)) <= m_num]
                        nc = NumConstraint(sc, "appear", vocab, m_num, c)
                    elif opts.num_mode == "range":
                        lo = R4._bounds(sc)[0]
                        if lo is None or lo < 0:
                            continue
                        nc = NumConstraint(sc, "range", vocab, m_num)
                    else:
                        continue
                    self.num[(t["name"], k)] = nc
                    if nc.empty:
                        self.empty.add((t["name"], k))
                elif typ == "string" and opts.copy and ("format" not in sc or opts.copy_formats):
                    if trie is None:
                        trie = SpanTrie(R4.copy_spans(query, tok, vocab, m_str, opts.trim_punct), tok, m_str, vocab.str_ok)
                    self.str[(t["name"], k)] = trie
                    if trie.empty:
                        self.empty.add((t["name"], k))
        self.trie = trie
