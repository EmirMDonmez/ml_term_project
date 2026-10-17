"""Schema-constrained decoding for the masked-diffusion SAN (round 2, task A).

Two modes, both built on ONE token-level automaton per tool list (class `Grammar`) and the
same machinery over it (forward/backward reachability -> exact per-position grammar masks;
Viterbi -> joint MAP path):

  skeleton  (primary)   1 PLAN forward + S FILL forwards.
  grammar   (secondary) S forwards, every position constrained at every step.

Everything works on the call-only response format of round 1:
    <tool_call>[{"name":"T","arguments":{"k":v,...}},...]</tool_call><|im_end|>  then EOS, PAD...
(`[]` = refusal), exactly data.render_target(calls) + EOS + pads, i.e. the layout of
diffusion.layout / the round-1 training block.

Grammar (the language every output of both modes belongs to)
------------------------------------------------------------
* 0 calls (`[]`), or 1..max_calls (default 2) calls; within one response every call uses a
  DIFFERENT tool (gold_env_suite and the 9000 synth train targets never repeat a tool in a row,
  and the train data never has more than 2 calls -- both are options: max_calls, distinct).
* argument keys appear in SCHEMA ORDER (checked: gold 132/132 calls, teacher outputs 156/156,
  train template targets 9901/9901 follow the `properties` order); every `required` key is
  present; OPTIONAL KEYS: any subset (still in schema order) -- the choice is made by the
  model's likelihood exactly like the tool choice (see "plan" below), not by a fixed rule.
* values by schema type:  enum / const -> exactly one of the listed values;  boolean ->
  true|false;  integer -> JSON integer (-?(0|[1-9][0-9]*));  number -> JSON number without
  exponent;  string -> 1..m_str tokens (default 16) of "string-safe" pieces (no `"`, no `\\`,
  no control chars; byte-fallback pieces allowed except bytes <0x20, 0x22, 0x5C, 0x7F; a
  lone >=0x80 byte decodes to U+FFFD which is still valid JSON).  Numbers use 1..m_num tokens
  (default 6) of pieces made only of [0-9.-], validated by a 6-state JSON-number DFA.
  NOT enforced (documented approximations): minimum/maximum, minLength/maxLength (other than
  the m_str token cap), pattern/format, escaped quotes inside strings; array/object types are
  treated as free strings (none occur in the env suite).
* tokenization: every maximal run of literal text between two value slots (e.g.
  `","arguments":{"room":"`, `"}}]</tool_call><|im_end|>`) is tokenized as ONE string with the
  needle SentencePiece model, and each alternative continuation (next optional key / close /
  next call with tool T / ...) is tokenized separately; the alternatives are merged into a
  token trie.  Values are emitted piece by piece (string/number) or as the isolated
  tokenization of each allowed literal (enum/boolean) = the "segment-wise" tokenization.
  SentencePiece sometimes merges a literal char with a value char across a slot boundary:
  `":3`+`50` for `":350` (11/192 gold rows, all `":<digit>`), `1","` / `.","` at the end of a
  string.  merges=True (grammar mode default) adds these pieces as extra edges, so the
  canonical tokenization of every gold row is in the language; merges=False (skeleton mode:
  every literal is its own visible token) accepts only the segment-wise tokenization (decoded
  TEXT identical; token identity with canonical is reported by test_constrained.py).

Automaton = Mealy NFA: nodes, edges (src, dst, emission class, tag).  A class is either one
token id or a token set (string-safe set, number-DFA transition sets).  The language is
finite-length; the response block has fixed length P: grammar tokens, then EOS, then PAD*
(accept = {EOS node, PAD node}).  Content edges carry the tag of their value slot.

Grammar masks and commits (shared by both modes)
-------------------------------------------------
`Grammar.grammar_mask(committed)`: forward/backward reachability over the automaton for the
fixed block length P gives, for every position, the exact set of tokens that occur in SOME
accepted completion of the committed tokens.  A position whose mask is a single token is
FORCED and is committed for free (no forward), before the first forward and after every commit.
`greedy_fill` (default commit rule): restrict each masked position's distribution to its
grammar mask, renormalise, and commit the most confident position's argmax; recompute the
masks (no forward) and repeat until k positions are committed; EOS/PAD argmaxes are deferred
until nothing else is left ("defer_tail": the PAD tail of an all-masked canvas is the most
confident part of the round-1 model's output and committing it first squeezes the response).
Every intermediate committed set is extendable (each commit is in the current mask), so every
final output is in the language => parse_fail == 0 by construction (refusal always fits).
Alternative commit rule 'viterbi': commit the k most confident tokens of the joint MAP path
(`Grammar.viterbi`, exact max over the language of the product of per-position marginals).

SKELETON mode
-------------
 plan (1 forward, counted): canvas = prompt + `<tool_call>` (forced, the only forced token of
   the empty canvas) + MASK*(L-1).  From this ONE forward's marginals a complete valid
   response is decoded without further forwards (plan_rule='greedy': greedy_fill to the end;
   'joint': Viterbi MAP over all P positions incl. the EOS/PAD tail; 'local': refusal from the
   2-way restricted distribution at position 1, first tool = argmax of the summed log-probs of
   its name tokens + terminator at their positions, Viterbi for the rest).  Its literal tokens
   fix the STRUCTURE: refusal / number of calls / tool(s) / optional keys -- i.e. candidates are
   scored by the likelihood of their tokens at their positions given the masked canvas, under
   the grammar.
 skeleton: the plan path's literal tokens (markers, punctuation, tool names, keys, the
   closing/tail tokens) become VISIBLE forced tokens, never predicted again; every value slot
   becomes MASK positions:
     slot_len='plan' (default): the slot keeps the plan's token length (the canvas stays
       contiguous text, like training; but an enum can then only switch to a value with the
       same token length);
     slot_len='max': each slot gets its maximum length (m_str / m_num / longest enum value)
       and a value may end early, the rest of the slot is PAD (grammar built with
       slot_pad=True; PADs are removed from the output text).  Off-distribution for a model
       trained on contiguous text -- `skeleton_target` renders gold calls in this layout so a
       model can be fine-tuned on it.
 fill (S forwards, counted): each step = forward on the skeleton canvas, then greedy_fill of
   k = ceil(remaining / steps_left) value positions under the grammar masks of the automaton
   PINNED to the skeleton (edge mask: a literal position may only use edges into the same
   automaton node as the plan path, a value position only content edges of its own slot), so
   the structure cannot change and each slot only receives tokens valid for its type; forced
   value positions (e.g. the 2nd token of a multi-token enum once the 1st is chosen) are free.
   A row stops as soon as it has no masked position: a refusal / zero-argument call costs 1
   forward, a call with N free value positions at most 1 + min(S, N).  S=0 returns the plan
   path itself (1 forward).
GRAMMAR mode
------------
 canvas = prompt + MASK*L (position 0 is forced to `<tool_call>` for free); S steps, each:
 forward, then commit k = ceil(masked/steps_left) positions with greedy_fill under the
 grammar masks of the full automaton (the last step commits everything).  Structure (tool,
 #calls, optional keys, value lengths) emerges from the commits.  This is per-position
 grammar-masked confidence unmasking in the spirit of Dang & Ermon 2026 / the ETH
 CFG-constrained diffusion work, in its simplest exact form for a finite language and a
 fixed block length.  With the same automaton (merges=False), grammar S=1 == skeleton S=0.
 A row may finish before S forwards (forced cascades), forwards are counted per row.

Forward accounting (returned per row and per batch)
---------------------------------------------------
 forwards_row[b]  = number of forwards in which row b had at least one masked position
                    (skeleton: 1 plan + fill steps; grammar: steps used).
 forwards_batch   = number of batched model calls made (rows that are done are dropped from
                    later batched calls, so these never exceed 1+S resp. S).
 tokens_forwarded = sum over forwards of (prompt + block) tokens actually run.
 Logits are only computed (unembedded) at the block positions; the hidden stack runs on the
 full prompt + block (no KV/prefix cache), exactly like round-1 diffusion decoding.
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict

import torch
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
from diffusion import (build_attention_mask, shift_logits, MASK_ID, PAD_ID, EOS_ID, BOS_ID,  # noqa: E402
                       IM_END_ID)

NEG = float("-inf")
CONSTRAINED_MODES = ("none", "skeleton", "grammar")

# JSON number DFA: 0 start, 1 after '-', 2 int "0", 3 int [1-9][0-9]*, 4 after '.', 5 frac digits
NUM_ACCEPT = (2, 3, 5)


def _num_step(state, ch, frac):
    d = ch.isdigit()
    if state == 0:
        return 1 if ch == "-" else 2 if ch == "0" else 3 if d else None
    if state == 1:
        return 2 if ch == "0" else 3 if d else None
    if state == 2:
        return 4 if (ch == "." and frac) else None
    if state == 3:
        return 3 if d else 4 if (ch == "." and frac) else None
    if state in (4, 5):
        return 5 if d else None
    return None


# ----------------------------------------------------------------------------- vocabulary
class Vocab:
    """Token classes of the needle SentencePiece vocab (computed once)."""

    def __init__(self, tok: D.Tokenizer):
        from sentencepiece import sentencepiece_model_pb2 as spm_pb
        mp = spm_pb.ModelProto()
        with open(D.TOKENIZER_PATH, "rb") as f:
            mp.ParseFromString(f.read())
        self.tok = tok
        self.V = V = len(mp.pieces)
        self.types = [p.type for p in mp.pieces]     # 1 normal, 2 unk, 3 control, 4 user-defined, 6 byte
        self.piece = [p.piece for p in mp.pieces]
        str_ok = torch.zeros(V, dtype=torch.bool)
        self.num_text = {}                           # id -> text, pieces made of [0-9.-]
        for i, (t, pc) in enumerate(zip(self.types, self.piece)):
            if t == 1:
                s = pc.replace("▁", " ")
                if not any(c in '"\\' or ord(c) < 0x20 or ord(c) == 0x7F for c in s):
                    str_ok[i] = True
                if s and set(s) <= set("0123456789.-"):
                    self.num_text[i] = s
            elif t == 6:
                b = int(pc[3:5], 16)
                if (0x20 <= b < 0x7F and b not in (0x22, 0x5C)) or b >= 0x80:
                    str_ok[i] = True
        assert not str_ok[MASK_ID] and not str_ok[PAD_ID] and not str_ok[EOS_ID]
        self.str_ok = str_ok
        self._num = {}

    def merged_num_class(self, lit_id, frac, s1):
        """pieces = literal piece `lit_id` text + a non-empty number prefix ending in state s1
        (SentencePiece merges e.g. `":` + `3` -> `":3`)."""
        key = ("m", lit_id, frac, s1)
        if key not in self._num:
            lit = self.piece[lit_id]
            m = torch.zeros(self.V, dtype=torch.bool)
            for i, (t, pc) in enumerate(zip(self.types, self.piece)):
                if t != 1 or not pc.startswith(lit) or len(pc) == len(lit):
                    continue
                st = 0
                for ch in pc[len(lit):]:
                    st = _num_step(st, ch, frac)
                    if st is None:
                        break
                if st == s1:
                    m[i] = True
            self._num[key] = m
        return self._num[key]

    def merged_str_class(self, lit_id):
        """pieces = non-empty string-safe text + the whole text of literal piece `lit_id`
        (SentencePiece merges e.g. `1` + `","` -> `1","` at the end of a string value)."""
        key = ("s", lit_id)
        if key not in self._num:
            lit = self.piece[lit_id]
            m = torch.zeros(self.V, dtype=torch.bool)
            for i, (t, pc) in enumerate(zip(self.types, self.piece)):
                if t != 1 or not pc.endswith(lit) or len(pc) == len(lit):
                    continue
                s = pc[:-len(lit)].replace("\u2581", " ")
                if not any(c in '"\\' or ord(c) < 0x20 or ord(c) == 0x7F for c in s):
                    m[i] = True
            self._num[key] = m
        return self._num[key]

    def num_class(self, frac, s0, s1):
        """bool mask of number pieces taking the number DFA from s0 to s1."""
        key = (frac, s0, s1)
        if key not in self._num:
            m = torch.zeros(self.V, dtype=torch.bool)
            for i, s in self.num_text.items():
                st = s0
                for ch in s:
                    st = _num_step(st, ch, frac)
                    if st is None:
                        break
                if st == s1:
                    m[i] = True
            self._num[key] = m
        return self._num[key]


# ----------------------------------------------------------------------------- grammar
def _is_str_slot(schema):
    if "enum" in schema:
        return all(isinstance(v, str) for v in schema["enum"])
    if "const" in schema:
        return isinstance(schema["const"], str)
    return schema.get("type", "string") not in ("integer", "number", "boolean")


def _literal_values(schema):
    """Finite value sets as the text inside the slot (string values without their quotes)."""
    if "enum" in schema:
        vals = schema["enum"]
    elif "const" in schema:
        vals = [schema["const"]]
    elif schema.get("type") == "boolean":
        vals = [True, False]
    else:
        return None
    out = []
    for v in vals:
        js = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        out.append(js[1:-1] if isinstance(v, str) else js)
    return out


class Grammar:
    """Token-level automaton of all valid call-only responses for one tool list."""

    def __init__(self, tools, vocab: Vocab, max_calls=2, m_str=16, m_num=6, slot_pad=False, distinct=True,
                 merges=True):
        self.vocab, self.tok = vocab, vocab.tok
        self.tools = {t["name"]: t for t in tools}
        self.order = [t["name"] for t in tools]
        self.max_calls, self.m_str, self.m_num = max_calls, m_str, m_num
        self.slot_pad, self.distinct, self.merges = slot_pad, distinct, merges
        self.src, self.dst, self.cls, self.tag = [], [], [], []
        self.n_nodes = 0
        self.class_key, self.class_index = [], {}
        self.slots = {}                                   # uid -> info
        self._pad_nodes = set()
        self.start = self._node()
        self.eos_node, self.pad_node = self._node(), self._node()
        self._edge(self.eos_node, self.pad_node, self._tokcls(PAD_ID))
        self._edge(self.pad_node, self.pad_node, self._tokcls(PAD_ID))
        self.accept = [self.eos_node, self.pad_node]
        alts = [(D.TOOL_CALL_START + "[]" + D.TOOL_CALL_END + D.IM_END, ("end",))]
        for t in self.order:
            alts += self._args_open((t,), t, D.TOOL_CALL_START + '[{"name":"' + t + '","arguments":{')
        self._attach([self.start], alts)
        self._finalize()

    # -- construction helpers
    def _node(self):
        self.n_nodes += 1
        return self.n_nodes - 1

    def _cls(self, key):
        if key not in self.class_index:
            self.class_index[key] = len(self.class_key)
            self.class_key.append(key)
        return self.class_index[key]

    def _tokcls(self, tid):
        return self._cls(("tok", int(tid)))

    def _edge(self, u, v, c, tag=None):
        self.src.append(u); self.dst.append(v); self.cls.append(c); self.tag.append(tag)

    def _props(self, tool):
        p = self.tools[tool].get("parameters") or {}
        props = p.get("properties") or {}
        return list(props), props, set(p.get("required") or [])

    def _args_open(self, used, tool, prefix):
        """prefix ends with the '{' that opens `arguments`."""
        keys, props, req = self._props(tool)
        out = []
        for j, k in enumerate(keys):
            if any(p in req for p in keys[:j]):
                break
            out.append((prefix + '"' + k + '":' + ('"' if _is_str_slot(props[k]) else ""), ("slot", (used, tool, j))))
        if not req:
            out += self._call_close(used, prefix + "}}")
        return out

    def _after_value(self, used, tool, j):
        keys, props, req = self._props(tool)
        q = '"' if _is_str_slot(props[keys[j]]) else ""
        out = []
        for jj in range(j + 1, len(keys)):
            if any(p in req for p in keys[j + 1:jj]):
                break
            out.append((q + ',"' + keys[jj] + '":' + ('"' if _is_str_slot(props[keys[jj]]) else ""),
                        ("slot", (used, tool, jj))))
        if not any(p in req for p in keys[j + 1:]):
            out += self._call_close(used, q + "}}")
        return out

    def _call_close(self, used, prefix):
        """prefix ends with '}}' closing a call."""
        out = [(prefix + "]" + D.TOOL_CALL_END + D.IM_END, ("end",))]
        if len(used) < self.max_calls:
            for t in self.order:
                if self.distinct and t in used:
                    continue
                out += self._args_open(used + (t,), t, prefix + ',{"name":"' + t + '","arguments":{')
        return out

    def _attach(self, from_nodes, alts, merge_str=None):
        """Token trie of the alternatives, rooted at every node of from_nodes (merge_str = uid
        of the string slot whose exits these are: enables value+literal merged pieces)."""
        trie = {}
        for text, action in alts:
            ids = self.tok.encode(text)
            assert ids and self.tok.decode(ids) == text, (text, ids)
            parent = None
            for d in range(len(ids)):
                key = tuple(ids[:d + 1])
                if key not in trie:
                    n = self._node()
                    trie[key] = n
                    c = self._tokcls(ids[d])
                    if parent is None:
                        for u in from_nodes:
                            self._edge(u, n, c)
                        if self.merges and merge_str is not None and self.vocab.merged_str_class(ids[0]).any():
                            # boundary merge: last string chars + this literal piece (e.g. `1","`)
                            mc = self._cls(("mstr", ids[0]))
                            for u in from_nodes:
                                if u not in self._pad_nodes:     # no content after a slot PAD
                                    self._edge(u, n, mc, tag=merge_str)
                    else:
                        self._edge(parent, n, c)
                parent = trie[key]
            if action[0] == "end":
                self._edge(parent, self.eos_node, self._tokcls(EOS_ID))
            else:
                info = self._slot(action[1])
                for c, v in info["entry"]:
                    self._edge(parent, v, c, tag=action[1])
                if info["kind"] == "number" and self.merges:
                    # boundary merge literal `":` + leading digits (canonical SentencePiece output)
                    lit_id = ids[-1]
                    before = [trie[tuple(ids[:-1])]] if len(ids) > 1 else list(from_nodes)
                    for s1 in range(1, 6):
                        if self.vocab.merged_num_class(lit_id, info["frac"], s1).any():
                            c = self._cls(("mnum", lit_id, info["frac"], s1))
                            for u in before:
                                self._edge(u, info["num_nodes"][(s1, 1)], c, tag=action[1])

    def _slot(self, uid):
        if uid in self.slots:
            return self.slots[uid]
        used, tool, j = uid
        keys, props, req = self._props(tool)
        key = keys[j]
        schema = props[key] or {}
        lits = _literal_values(schema)
        entry, exits = [], []
        info = {"uid": uid, "call": len(used) - 1, "tool": tool, "key": key, "schema": schema}
        if lits is not None:
            info["kind"] = "literal"
            seqs = [self.tok.encode(v) for v in lits]
            info["values"] = lits
            info["max_len"] = max(len(s) for s in seqs)
            trie = {}
            for s in seqs:
                parent = None
                for d in range(len(s)):
                    k = tuple(s[:d + 1])
                    if k not in trie:
                        n = self._node()
                        trie[k] = n
                        c = self._tokcls(s[d])
                        if parent is None:
                            entry.append((c, n))
                        else:
                            self._edge(parent, n, c, tag=uid)
                    parent = trie[k]
                if parent not in exits:
                    exits.append(parent)
        elif schema.get("type") in ("integer", "number"):
            frac = schema.get("type") == "number"
            info["kind"] = "number"
            info["max_len"] = self.m_num
            nodes = {}
            for cnt in range(1, self.m_num + 1):
                for s in range(1, 6):
                    nodes[(s, cnt)] = self._node()
            for s1 in range(1, 6):
                m = self.vocab.num_class(frac, 0, s1)
                if m.any():
                    entry.append((self._cls(("num", frac, 0, s1)), nodes[(s1, 1)]))
            for cnt in range(1, self.m_num):
                for s0 in range(1, 6):
                    for s1 in range(1, 6):
                        if self.vocab.num_class(frac, s0, s1).any():
                            self._edge(nodes[(s0, cnt)], nodes[(s1, cnt + 1)], self._cls(("num", frac, s0, s1)), tag=uid)
            exits = [nodes[(s, c)] for c in range(1, self.m_num + 1) for s in NUM_ACCEPT]
            info["num_nodes"], info["frac"] = nodes, frac
        else:
            info["kind"] = "string"
            info["max_len"] = self.m_str
            cs = [self._node() for _ in range(self.m_str)]
            c = self._cls(("str",))
            entry.append((c, cs[0]))
            for a, b in zip(cs, cs[1:]):
                self._edge(a, b, c, tag=uid)
            exits = list(cs)
        if self.slot_pad:
            pn = self._node()
            self._pad_nodes.add(pn)
            pc = self._tokcls(PAD_ID)
            for x in exits:
                self._edge(x, pn, pc, tag=uid)
            self._edge(pn, pn, pc, tag=uid)
            exits = exits + [pn]
        info["entry"], info["exits"] = entry, exits
        self.slots[uid] = info
        self._attach(exits, self._after_value(used, tool, j),
                     merge_str=uid if info["kind"] == "string" else None)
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
            elif key[0] == "str":
                multi.append(ci); masks.append(self.vocab.str_ok)
            elif key[0] == "mstr":
                multi.append(ci); masks.append(self.vocab.merged_str_class(key[1]))
            elif key[0] == "mnum":
                multi.append(ci); masks.append(self.vocab.merged_num_class(*key[1:]))
            else:
                multi.append(ci); masks.append(self.vocab.num_class(*key[1:]))
        self.single_idx = torch.tensor(single, dtype=torch.long)
        self.single_tok = torch.tensor(single_tok, dtype=torch.long)
        self.multi_idx = torch.tensor(multi, dtype=torch.long)
        self.multi_masks = torch.stack(masks) if masks else torch.zeros(0, self.vocab.V, dtype=torch.bool)
        self.C = len(self.class_key)
        uids = sorted({t for t in self.tag if t is not None}, key=str)
        self.uid_index = {u: i + 1 for i, u in enumerate(uids)}
        self.uid_of = {i: u for u, i in self.uid_index.items()}
        self.tag_t = torch.tensor([0 if t is None else self.uid_index[t] for t in self.tag], dtype=torch.long)

    def stats(self):
        return {"nodes": self.n_nodes, "edges": self.E, "classes": self.C, "slots": len(self.slots)}

    # -- projection
    def emissions(self, logp):
        """logp (P,V) -> class emission (P,C) = max over the class, argmax token (P,C)."""
        P = logp.shape[0]
        Em = torch.full((P, self.C), NEG)
        Am = torch.zeros((P, self.C), dtype=torch.long)
        Em[:, self.single_idx] = logp[:, self.single_tok]
        Am[:, self.single_idx] = self.single_tok
        for ci, m in zip(self.multi_idx.tolist(), self.multi_masks):
            v, a = logp.masked_fill(~m, NEG).max(-1)
            Em[:, ci] = v
            Am[:, ci] = a
        return Em, Am

    def viterbi(self, Em, Am, edge_mask=None):
        P = Em.shape[0]
        N, E = self.n_nodes, self.E
        src, dst, cls = self.src_t, self.dst_t, self.cls_t
        ar = torch.arange(E)
        score = torch.full((N,), NEG)
        score[self.start] = 0.0
        bps = []
        for p in range(P):
            cand = score[src] + Em[p, cls]
            if edge_mask is not None:
                cand = cand.masked_fill(~edge_mask[p], NEG)
            new = torch.full((N,), NEG).scatter_reduce(0, dst, cand, reduce="amax", include_self=True)
            hit = (cand == new[dst]) & (cand > NEG)
            bp = torch.full((N,), E, dtype=torch.long).scatter_reduce(0, dst[hit], ar[hit], reduce="amin",
                                                                       include_self=True)
            bps.append(bp)
            score = new
        acc_scores = score[self.accept_t]
        if not bool((acc_scores > NEG).any()):
            return None
        node = int(self.accept_t[acc_scores.argmax()])
        total = float(acc_scores.max())
        toks, edges = [0] * P, [0] * P
        for p in range(P - 1, -1, -1):
            e = int(bps[p][node])
            assert e < E
            edges[p] = e
            toks[p] = int(Am[p, self.cls[e]])
            node = self.src[e]
        assert node == self.start
        return {"score": total, "tokens": toks, "edges": edges}

    def viable_committed(self, committed, edge_mask=None):
        """(P,E) bool: edge may emit at p (any token if p is masked, the committed token else)."""
        P = committed.shape[0]
        viable = torch.ones(P, self.E, dtype=torch.bool)
        cm = committed >= 0
        if cm.any():
            t = committed[cm]
            member = torch.zeros(len(t), self.C, dtype=torch.bool)
            member[:, self.single_idx] = self.single_tok[None, :] == t[:, None]
            if len(self.multi_idx):
                member[:, self.multi_idx] = self.multi_masks[:, t].T
            viable[cm] = member[:, self.cls_t]
        if edge_mask is not None:
            viable = viable & edge_mask
        return viable

    def grammar_mask(self, committed, edge_mask=None):
        """(P,V) bool: tokens that occur at p in SOME accepted completion of the committed tokens."""
        return self.allowed_tokens(self.active_edges(None, viable=self.viable_committed(committed, edge_mask)))

    def active_edges(self, Em, edge_mask=None, viable=None):
        """(P,E) bool: edge usable at position p on SOME complete accepted path."""
        N = self.n_nodes
        src, dst = self.src_t, self.dst_t
        if viable is None:
            viable = Em[:, self.cls_t] > NEG
            if edge_mask is not None:
                viable = viable & edge_mask
        P = viable.shape[0]
        fr = torch.zeros(P + 1, N, dtype=torch.bool)
        fr[0, self.start] = True
        for p in range(P):
            a = viable[p] & fr[p][src]
            fr[p + 1, dst[a]] = True
        br = torch.zeros(P + 1, N, dtype=torch.bool)
        br[P] = self.accept_mask
        for p in range(P - 1, -1, -1):
            a = viable[p] & br[p + 1][dst]
            br[p, src[a]] = True
        return viable & fr[:-1][:, src] & br[1:][:, dst]

    def allowed_tokens(self, act):
        """(P,E) active edges -> (P,V) bool grammar mask per position."""
        P = act.shape[0]
        act_cls = torch.zeros(P, self.C, dtype=torch.bool)
        rows, cols = act.nonzero(as_tuple=True)
        act_cls[rows, self.cls_t[cols]] = True
        allowed = torch.zeros(P, self.vocab.V, dtype=torch.bool)
        sc = act_cls[:, self.single_idx]
        r, c = sc.nonzero(as_tuple=True)
        allowed[r, self.single_tok[c]] = True
        if len(self.multi_idx):
            mc = act_cls[:, self.multi_idx].float()
            allowed |= (mc @ self.multi_masks.float()) > 0
        return allowed

    def project(self, logp, committed, edge_mask=None, need_conf=True):
        """logp (P,V) float (-inf allowed); committed (P,) long, -1 = masked.
        Returns path tokens/edges, per-position confidence (renormalised over the grammar mask)
        and the grammar-mask size per position."""
        lp = logp.clone()
        cm = committed >= 0
        if cm.any():
            lp[cm] = NEG
            lp[cm.nonzero(as_tuple=True)[0], committed[cm]] = 0.0
        Em, Am = self.emissions(lp)
        path = self.viterbi(Em, Am, edge_mask)
        if path is None:
            raise RuntimeError("no valid completion (block too short?)")
        if not need_conf:
            return path
        act = self.active_edges(Em, edge_mask)
        allowed = self.allowed_tokens(act)
        logz = logp.masked_fill(~allowed, NEG).logsumexp(-1)
        tok = torch.tensor(path["tokens"])
        conf = (logp.gather(1, tok[:, None])[:, 0] - logz).exp()
        path["conf"] = conf
        path["n_allowed"] = allowed.sum(-1)
        path["allowed"] = allowed
        return path

    def forced_positions(self, committed, edge_mask=None):
        """Positions whose grammar mask (given committed tokens) is a single token -> token."""
        allowed = self.grammar_mask(committed, edge_mask)
        n = allowed.sum(-1)
        if bool((n == 0).any()):
            raise RuntimeError("inconsistent commits")
        out = {}
        for p in ((n == 1) & (committed < 0)).nonzero(as_tuple=True)[0].tolist():
            out[p] = int(allowed[p].nonzero()[0])
        return out

    # -- gold paths / skeleton rendering
    def segment_tokens(self, calls):
        """Segment-wise token sequence of a call list (literals as tokenized by this automaton,
        values tokenized in isolation) + per-token slot uid (None = literal) -- the canvas a
        skeleton filled with these values has.  Also returns value texts per slot."""
        def args_open(used, tool, prefix, args):
            keys, props, req = self._props(tool)
            present = [k for k in keys if k in args]
            assert set(present) == set(args), ("non-schema key", args)
            return present

        items = []          # ('lit', text) | ('val', uid, text)
        lit = D.TOOL_CALL_START + "["
        if not calls:
            items.append(("lit", lit + "]" + D.TOOL_CALL_END + D.IM_END))
        used = ()
        for ci, call in enumerate(calls):
            tool = call["name"]
            used = used + (tool,)
            keys, props, req = self._props(tool)
            args = call.get("arguments") or {}
            present = args_open(used, tool, None, args)
            lit += ("," if ci else "") + '{"name":"' + tool + '","arguments":{'
            for n, k in enumerate(present):
                j = keys.index(k)
                sq = _is_str_slot(props[k])
                lit += ("," if n else "") + '"' + k + '":' + ('"' if sq else "")
                items.append(("lit", lit))
                v = args[k]
                vt = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                items.append(("val", (used, tool, j), vt[1:-1] if isinstance(v, str) and sq else vt))
                lit = '"' if sq else ""
            lit += "}}"
        if calls:
            items.append(("lit", lit + "]" + D.TOOL_CALL_END + D.IM_END))
        toks, tags, values = [], [], {}
        for it in items:
            if it[0] == "lit":
                ids = self.tok.encode(it[1])
                toks += ids; tags += [None] * len(ids)
            else:
                ids = self.tok.encode(it[2])
                toks += ids; tags += [it[1]] * len(ids)
                values[it[1]] = it[2]
        return toks, tags, values

    def accepts(self, tokens, P=None):
        """Is tokens (+EOS+PAD to length P) in the language?  (exact check by clamped Viterbi)"""
        seq = list(tokens) + [EOS_ID]
        P = P or len(seq)
        seq = seq + [PAD_ID] * (P - len(seq))
        lp = torch.full((P, self.vocab.V), NEG)
        lp[torch.arange(P), torch.tensor(seq)] = 0.0
        Em, Am = self.emissions(lp)
        path = self.viterbi(Em, Am)
        return path is not None and path["tokens"] == seq


_VOCAB = None
_GRAMMARS = {}


def get_vocab(tok=None):
    global _VOCAB
    if _VOCAB is None:
        _VOCAB = Vocab(tok or D.Tokenizer())
    return _VOCAB


def get_grammar(tools, tok=None, **kw):
    key = (json.dumps(tools, sort_keys=True), tuple(sorted(kw.items())))
    if key not in _GRAMMARS:
        _GRAMMARS[key] = Grammar(tools, get_vocab(tok), **kw)
    return _GRAMMARS[key]


# ----------------------------------------------------------------------------- skeleton helpers
def slot_capacity(g: Grammar, uid):
    return g.slots[uid]["max_len"]


def skeleton_from_path(g: Grammar, path, slot_len="plan", L=56):
    """Plan path -> (block tokens with MASK in value slots, committed (P,), edge_mask (P,E)).

    Literal positions are pinned to edges entering the same automaton node as the plan path,
    value positions to the content edges of their slot (tag)."""
    toks, edges = path["tokens"], path["edges"]
    # strip tail (EOS + PAD) -> grammar part
    end = next(p for p, e in enumerate(edges) if g.dst[e] == g.eos_node)
    segs = []                                       # ('lit', tok, dst_node) | ('slot', uid, [toks])
    for p in range(end):
        e = edges[p]
        t = g.tag[e]
        if t is None:
            segs.append(("lit", toks[p], g.dst[e]))
        else:
            if segs and segs[-1][0] == "slot" and segs[-1][1] == t:
                segs[-1][2].append(toks[p])
            else:
                segs.append(("slot", t, [toks[p]]))
    block, pin = [], []                             # pin: ('node', dst) | ('tag', uid)
    for s in segs:
        if s[0] == "lit":
            block.append(s[1]); pin.append(("node", s[2]))
        else:
            n = len(s[2]) if slot_len == "plan" else max(slot_capacity(g, s[1]), len(s[2]))
            block += [MASK_ID] * n
            pin += [("tag", s[1])] * n
    block.append(EOS_ID); pin.append(("node", g.eos_node))
    P = max(L, len(block))
    block += [PAD_ID] * (P - len(block))
    pin += [("node", g.pad_node)] * (P - len(pin))
    committed = torch.tensor([t if t != MASK_ID else -1 for t in block], dtype=torch.long)
    edge_mask = torch.zeros(P, g.E, dtype=torch.bool)
    for p, (kind, v) in enumerate(pin):
        if kind == "node":
            edge_mask[p] = g.dst_t == v
        else:
            edge_mask[p] = g.tag_t == g.uid_index[v]
    return committed, edge_mask, segs


def skeleton_target(calls, tools, tok=None, slot_len="max", L=56, **kw):
    """Gold calls rendered in the skeleton slot layout (value + PAD fill, slot_len='max') --
    a training target for slot-aware fine-tuning.  Returns block token ids (len >= L)."""
    kw.setdefault("merges", False)                  # skeleton grammar (literals are own tokens)
    g = get_grammar(tools, tok, slot_pad=(slot_len == "max"), **kw)
    toks, tags, _ = g.segment_tokens(calls)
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
        if slot_len == "max":
            out += [PAD_ID] * (slot_capacity(g, uid) - (q - p))
        p = q
    out.append(EOS_ID)
    return out + [PAD_ID] * max(0, L - len(out))


# ----------------------------------------------------------------------------- decoding
def _block_logp(model, prompts, blocks, exit_depth, device):
    """One batched forward: rows = BOS+prompt+block, response-block attention as in round 1.
    Returns list of (P_b, V) log-prob tensors (shifted; MASK id excluded) and #tokens run."""
    B = len(prompts)
    plen = [1 + len(p) for p in prompts]
    lens = [pl + len(b) for pl, b in zip(plen, blocks)]
    T = max(lens)
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    resp = torch.zeros(B, T, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    for i in range(B):
        seq = [BOS_ID] + list(prompts[i]) + list(blocks[i])
        ids[i, :len(seq)] = torch.tensor(seq)
        resp[i, plen[i]:lens[i]] = True
        valid[i, :lens[i]] = True
    ids, resp, valid = ids.to(device), resp.to(device), valid.to(device)
    attn = build_attention_mask(resp, valid, False)
    h = model.hidden(ids, attn_mask=attn, exit_depth=exit_depth)
    out = []
    for i in range(B):
        hp = h[i, plen[i] - 1:lens[i] - 1]               # shift: position r read from hidden r-1
        lg = model.unembed(hp).float().cpu()
        lg[:, MASK_ID] = NEG
        out.append(F.log_softmax(lg, dim=-1))
    return out, sum(lens)


def _commit_step(g, logp, committed, edge_mask, steps_left, defer_tail=False, commit_rule="greedy"):
    """Projection + commit the k most confident masked path tokens + free forced commits.

    defer_tail: positions whose Viterbi token is EOS/PAD are not eligible for confidence
    commits before the last step (and do not count in k); they are only committed when forced
    or at the last step.  Without it the very confident PAD tail of the all-masked canvas is
    committed first and squeezes the response (the Viterbi path then has to end early)."""
    if commit_rule == "greedy":
        n = int((committed < 0).sum())
        k = None if steps_left <= 1 else math.ceil(n / steps_left)
        c, n_conf = greedy_fill(g, logp, committed, edge_mask, k, defer_tail)
        return c, None, n_conf
    path = g.project(logp, committed, edge_mask)
    tok = torch.tensor(path["tokens"])
    masked = (committed < 0).nonzero(as_tuple=True)[0]
    if steps_left <= 1:
        committed = committed.clone()
        committed[masked] = tok[masked]
        return committed, path, int(len(masked))
    if defer_tail:
        content = masked[(tok[masked] != PAD_ID) & (tok[masked] != EOS_ID)]
        if len(content):
            masked = content
    n = len(masked)
    k = math.ceil(n / steps_left)
    conf = path["conf"][masked]
    top = masked[conf.topk(k).indices]
    committed = committed.clone()
    committed[top] = tok[top]
    for p, t in g.forced_positions(committed, edge_mask).items():
        committed[p] = t
    return committed, path, int(k)


def plan_path(g: Grammar, logp, committed, rule="joint", tok=None, ref_threshold=0.5):
    """Structure decision from the plan forward's log-probs (no extra forward).

    rule='greedy' (default): greedy_fill on the plan log-probs: positions committed one by one
      in confidence order under the grammar mask, EOS/PAD deferred (mean-field greedy decoding
      of the single forward); the result is a complete valid response = the plan path.
    rule='joint': Viterbi over the whole block (all P positions incl. the EOS/PAD tail);
      exact MAP under the factorised marginals but dominated by the PAD tail when the
      all-masked marginals are PAD-heavy (round-1 checkpoint: it then always refuses).
    rule='local': hierarchical local decisions at the divergence points, then joint for the rest:
      (i)  refusal iff p(`[]`) / (p(`[]`) + p(`[{"`)) at position 1 > ref_threshold;
      (ii) first tool = argmax_T sum of log p of the literal tokens `name":"T","` at their
           positions (the name tokens + the terminator; common tokens cancel);
      (iii) Viterbi (joint) over the rest with (i)/(ii) clamped: optional keys, 2nd call,
           value lengths."""
    if rule == "joint":
        return g.project(logp, committed, None, need_conf=False), {}
    if rule == "greedy":
        c, _ = greedy_fill(g, logp, committed, None, None, defer_tail=True)
        return g.project(logp, c, None, need_conf=False), {}
    assert rule == "local", rule
    c = committed.clone()
    tok = tok or g.tok
    ref_id = tok.encode(D.TOOL_CALL_START + "[]")[-1]
    call_id = tok.encode(D.TOOL_CALL_START + '[{"')[-1]
    lr, lc = float(logp[1, ref_id]), float(logp[1, call_id])
    p_ref = math.exp(lr - torch.logsumexp(torch.tensor([lr, lc]), 0).item())
    out = {"p_refusal": p_ref}
    if p_ref > ref_threshold:
        c[1] = ref_id
    else:
        best, best_t = None, None
        for t in g.order:
            ids = tok.encode(D.TOOL_CALL_START + '[{"name":"' + t + '","')
            s = float(sum(logp[p, i] for p, i in enumerate(ids) if p >= 1))
            if best is None or s > best:
                best, best_t, best_ids = s, t, ids
        out["tool_scores_best"] = best_t
        for p, i in enumerate(best_ids):
            c[p] = i
    return g.project(logp, c, None, need_conf=False), out


def greedy_fill(g: Grammar, logp, committed, edge_mask=None, k=None, defer_tail=True):
    """Commit masked positions one at a time in order of confidence under the GRAMMAR MASK of
    the current committed set (restricted, renormalised distribution; argmax token), re-deriving
    the masks after every commit (no forward needed) and committing forced positions for free.
    Stops after k confidence commits (k=None: until every position is committed).
    defer_tail: positions whose restricted argmax is EOS/PAD are taken only when no other
    masked position is left (see _commit_step).  Every intermediate committed set is
    extendable by construction (each commit is a token of the current grammar mask)."""
    c = committed.clone()
    n_conf = 0
    while True:
        allowed = g.grammar_mask(c, edge_mask)
        cnt = allowed.sum(-1)
        if bool((cnt == 0).any()):
            raise RuntimeError("inconsistent commits")
        masked = c < 0
        forced = masked & (cnt == 1)
        if bool(forced.any()):
            idx = forced.nonzero(as_tuple=True)[0]
            c[idx] = allowed[idx].float().argmax(-1)
            continue
        if not bool(masked.any()) or (k is not None and n_conf >= k):
            break
        lp = logp.masked_fill(~allowed, NEG)
        mx, am = lp.max(-1)
        conf = (mx - lp.logsumexp(-1)).exp()
        cand = masked
        if defer_tail:
            nt = masked & (am != PAD_ID) & (am != EOS_ID)
            if bool(nt.any()):
                cand = nt
        p = int(conf.masked_fill(~cand, -1.0).argmax())
        c[p] = am[p]
        n_conf += 1
    return c, n_conf


def _finish(tokens):
    """block tokens -> response ids (cut at EOS / IM_END, PAD removed)."""
    out = []
    for t in tokens:
        if t in (EOS_ID, IM_END_ID):
            break
        if t == PAD_ID:
            continue
        out.append(int(t))
    return out


@torch.no_grad()
def generate_constrained(model, prompts, tools_list, L, steps, mode="skeleton", slot_len="plan",
                         exit_depth=None, device=None, tok=None, max_calls=2, m_str=16, m_num=6,
                         distinct=True, plan_cache=None, merges=None, plan_rule="greedy", ref_threshold=0.5,
                         defer_tail=True, commit_rule="greedy"):
    """Batch decode. prompts: list of prompt id lists; tools_list: per-row tool schemas.
    Returns dict(response, text, block, forwards_row, forwards_batch, tokens_forwarded, info).
    plan_cache (optional dict) memoises the plan forward's log-probs per prompt (identical
    computation for skeleton S>=0 and grammar step 0); its forwards are still COUNTED.
    merges: allow SentencePiece literal/value boundary-merge pieces (default: grammar mode yes,
    skeleton mode no -- in a skeleton every literal is its own visible token)."""
    assert mode in ("skeleton", "grammar")
    device = device or next(model.parameters()).device
    tok = tok or D.Tokenizer()
    B = len(prompts)
    kw = dict(max_calls=max_calls, m_str=m_str, m_num=m_num, distinct=distinct,
              slot_pad=(mode == "skeleton" and slot_len == "max"),
              merges=(mode == "grammar") if merges is None else merges)
    gs = [get_grammar(t, tok, **kw) for t in tools_list]
    fwd_row = [0] * B
    fwd_batch = 0
    tokens_fw = 0
    info = [{} for _ in range(B)]

    # ---- the empty canvas (grammar step 0 == skeleton plan)
    committed = []
    for b in range(B):
        c = torch.full((L,), -1, dtype=torch.long)
        for p, t in gs[b].forced_positions(c).items():
            c[p] = t
        committed.append(c)

    def run(rows, blocks):
        """One batched forward over `rows` (block None = the current committed canvas).
        Every row in `rows` is charged one forward; plan_cache only saves wall time."""
        nonlocal fwd_batch, tokens_fw
        canv = [[MASK_ID if t < 0 else int(t) for t in committed[b].tolist()] if blk is None else blk
                for b, blk in zip(rows, blocks)]
        keys = [(tuple(prompts[b]), tuple(c)) for b, c in zip(rows, canv)]
        res = [plan_cache.get(k) if plan_cache is not None else None for k in keys]
        todo = [i for i, r in enumerate(res) if r is None]
        if todo:
            lps, _ = _block_logp(model, [prompts[rows[i]] for i in todo], [canv[i] for i in todo],
                                 exit_depth, device)
            for i, lp in zip(todo, lps):
                res[i] = lp
                if plan_cache is not None and blocks[i] is None:
                    plan_cache[keys[i]] = lp
        fwd_batch += 1
        tokens_fw += sum(1 + len(prompts[b]) + len(c) for b, c in zip(rows, canv))
        for b in rows:
            fwd_row[b] += 1
        return res

    if mode == "grammar":
        edge_masks = [None] * B
        S = max(1, steps)
        for s in range(S):
            rows = [b for b in range(B) if bool((committed[b] < 0).any())]
            if not rows:
                break
            blocks = [None if s == 0 else [MASK_ID if t < 0 else int(t) for t in committed[b].tolist()]
                      for b in rows]
            lps = run(rows, blocks)
            for b, lp in zip(rows, lps):
                committed[b], _, k = _commit_step(gs[b], lp, committed[b], None, S - s, defer_tail, commit_rule)
                info[b].setdefault("commits", []).append(k)
        final = [c.tolist() for c in committed]
    else:
        # ---- plan (1 forward)
        rows = list(range(B))
        lps = run(rows, [None] * B)
        edge_masks, segs_all = [None] * B, [None] * B
        for b, lp in zip(rows, lps):
            pkey = ("plan", tuple(prompts[b]), tuple(committed[b].tolist()), plan_rule, ref_threshold, id(gs[b]))
            if plan_cache is not None and pkey in plan_cache:
                path, pinfo = plan_cache[pkey]
            else:
                path, pinfo = plan_path(gs[b], lp, committed[b], plan_rule, tok, ref_threshold)
                if plan_cache is not None:
                    plan_cache[pkey] = (path, pinfo)
            info[b].update(pinfo)
            info[b]["plan_text"] = tok.decode(_finish(path["tokens"]))
            info[b]["plan_score"] = path["score"]
            if steps <= 0:
                committed[b] = torch.tensor(path["tokens"])
                continue
            c, em, segs = skeleton_from_path(gs[b], path, slot_len, L)
            c_before = c.clone()
            for p, t in gs[b].forced_positions(c, em).items():
                c[p] = t
            committed[b], edge_masks[b], segs_all[b] = c, em, segs
            info[b]["n_slots"] = int(sum(1 for s in segs if s[0] == "slot"))
            info[b]["n_slot_positions"] = int(sum(1 for t in c_before.tolist() if t < 0))
            info[b]["n_free_positions"] = int((c < 0).sum())
        # ---- fill (S forwards)
        for s in range(max(0, steps)):
            rows = [b for b in range(B) if bool((committed[b] < 0).any())]
            if not rows:
                break
            blocks = [[MASK_ID if t < 0 else int(t) for t in committed[b].tolist()] for b in rows]
            lps = run(rows, blocks)
            for b, lp in zip(rows, lps):
                committed[b], _, k = _commit_step(gs[b], lp, committed[b], edge_masks[b], steps - s, defer_tail,
                                                  commit_rule)
                info[b].setdefault("commits", []).append(k)
        final = [c.tolist() for c in committed]

    responses, texts = [], []
    for b in range(B):
        assert all(t >= 0 for t in final[b]), "uncommitted positions left"
        r = _finish(final[b])
        responses.append(r)
        texts.append(tok.decode(r))
    return {"response": responses, "text": texts, "block": final, "forwards_row": fwd_row,
            "forwards_batch": fwd_batch, "tokens_forwarded": tokens_fw, "info": info}
