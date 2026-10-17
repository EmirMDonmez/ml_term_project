"""Task D sanity decode on the DEV split only (not heldout): PAD-slot decoder (r4_layout.md) for a
round-4 PAD-slot checkpoint vs the round-3 decoder for the round-3 checkpoint.  No value constraints
(copy/range are task A/B); this isolates the layout change.

PAD-slot decoder: L_b from the length head (q); plan forward on <tool_call>+MASK*(L_b-1) under
Grammar(slot_pad=True, merges=False, m_str 16, m_num 6) (joint Viterbi, as r3_decode); S=1 output =
plan path; S>=2: skeleton = plan literals pinned, each slot exactly W MASK positions (W = slot
max_len: 6 / 16 / longest enum value), EOS, no trailing PAD; fill forwards as r3_decode (Viterbi
under the pinned automaton, ceil(masked/left) most confident commits per forward).
"""
import argparse
import time
from collections import Counter

import torch

import data as D
import constrained as CD
import r3_decode as R3
from r3_common import load_split, add_seg, load_r3, choose_len, grammar_for, GRAMMAR_KW
from diffusion import MASK_ID, EOS_ID, PAD_ID
from common import append_result


def grammar_pad(tools, tok, max_calls=2):
    kw = dict(GRAMMAR_KW, slot_pad=True)
    return CD.get_grammar(tools, tok, max_calls=max_calls, **kw)


def skeleton_fixed_w(g, path):
    """Plan path -> committed (P,), edge_mask (P,E): literals pinned, every slot exactly W MASKs."""
    toks, edges = path["tokens"], path["edges"]
    end = next(p for p, e in enumerate(edges) if g.dst[e] == g.eos_node)
    segs = []
    for p in range(end):
        e = edges[p]
        t = g.tag[e]
        if t is None:
            segs.append(("lit", toks[p], g.dst[e]))
        elif segs and segs[-1][0] == "slot" and segs[-1][1] == t:
            pass
        else:
            segs.append(("slot", t))
    block, pin = [], []
    for s in segs:
        if s[0] == "lit":
            block.append(s[1]); pin.append(("node", s[2]))
        else:
            W = g.slots[s[1]]["max_len"]
            block += [MASK_ID] * W; pin += [("tag", s[1])] * W
    block.append(EOS_ID); pin.append(("node", g.eos_node))
    P = len(block)
    committed = torch.tensor([t if t != MASK_ID else -1 for t in block], dtype=torch.long)
    em = torch.zeros(P, g.E, dtype=torch.bool)
    for p, (k, v) in enumerate(pin):
        em[p] = (g.dst_t == v) if k == "node" else (g.tag_t == g.uid_index[v])
    return committed, em


class PadRowDecoder(R3.RowDecoder):
    def update(self, logp):
        if not (self.mode == "skel" and self.s == 0 and self.S > 1):
            return super().update(logp)
        t0 = time.process_time()
        self.forwards += 1
        self.positions += self.L
        path, _ = self._path(logp)
        self.plan_text = self.tok.decode(R3._finish(path["tokens"]))
        self.c, self.edge_mask = skeleton_fixed_w(self.g, path)
        self.L = len(self.c)
        self._force()
        self.s += 1
        self.gram_s += time.process_time() - t0


@torch.no_grad()
def decode(model, lh, rows, S, tok, device, padslot, q=0.9, max_calls=2, depth=8, exact=False, stats=None):
    prompts = [r["prompt_ids"] for r in rows]
    ll = lh(R3.prompt_hidden_last(model, prompts, depth, device)).float().cpu()
    Ls = choose_len(ll, q).tolist()
    if exact:
        Lx = ll.argmax(-1).tolist()
        decs = []
        for r, L, lx in zip(rows, Ls, Lx):
            try:
                decs.append(PadRowDecoder(bounded_grammar(r["tools"], tok, max_calls, exact=True), lx, "skel", S, tok))
                stats["exact_len"] += 1
            except (RuntimeError, AssertionError):
                decs.append(PadRowDecoder(grammar_pad(r["tools"], tok, max_calls), L, "skel", S, tok))
                stats["fallback"] += 1
    elif padslot:
        decs = [PadRowDecoder(grammar_pad(r["tools"], tok, max_calls), L, "skel", S, tok) for r, L in zip(rows, Ls)]
    else:
        decs = [R3.RowDecoder(grammar_for(r["tools"], tok, max_calls), L, "skel", S, tok) for r, L in zip(rows, Ls)]
    while True:
        act = [i for i, d in enumerate(decs) if not d.done]
        if not act:
            break
        lps, _ = CD._block_logp(model, [prompts[i] for i in act], [decs[i].canvas() for i in act], depth, device)
        for i, lp in zip(act, lps):
            decs[i].update(lp)
    return [(d.result()[1], d.forwards, d.positions) for d in decs]


def value_errors(pred, gold):
    """Wrong values among calls with matching name+keys; stutter = repeated adjacent word/char-run."""
    n = st = 0
    if not pred or not gold or len(pred) != len(gold):
        return 0, 0
    for p, g in zip(pred, gold):
        if p.get("name") != g["name"] or set((p.get("arguments") or {})) != set(g.get("arguments") or {}):
            continue
        for k, v in g["arguments"].items():
            pv = p["arguments"][k]
            if pv != v:
                n += 1
                s = str(pv)
                gs = str(v)
                st += int(len(s) > len(gs) and any(s[i:i + m] == s[i + m:i + 2 * m] and gs.count(s[i:i + m] * 2) == 0
                                                   for m in range(1, 6) for i in range(len(s) - 2 * m + 1)))
    return n, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--padslot", action="store_true")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--steps", default="1,2")
    ap.add_argument("--q", type=float, default=0.9)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--exact-len", action="store_true", help="padslot: plan on the head-argmax length, exact-width slots, EOS last")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    assert a.split == "dev", "task D sanity check runs on dev only"
    from diffusion import log_progress
    L = lambda m: print(log_progress(m, tag=f"r4:{a.tag}"), flush=True)  # noqa: E731
    tok = D.Tokenizer()
    dev = torch.device(a.device)
    model, lh, _ = load_r3(a.ckpt, dev)
    rows, src = load_split(a.split, tok)
    add_seg(rows, tok)
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))
    if a.limit:
        rows = rows[::max(1, len(rows) // a.limit)][:a.limit]
    for S in [int(s) for s in a.steps.split(",")]:
        t0 = time.time()
        outs = []
        xst = Counter()
        for i in range(0, len(rows), a.batch):
            outs += decode(model, lh, rows[i:i + a.batch], S, tok, dev, a.padslot, a.q, exact=a.exact_len, stats=xst)
            if a.device == "mps":
                torch.mps.empty_cache()
        ex = nv = ns = sok = 0
        for r, (text, f, p) in zip(rows, outs):
            calls = D.parse_call(text)
            ex += int(D.calls_match(calls, r["calls"]))
            sok += int(calls is not None and len(calls) == len(r["calls"]) and all(
                c.get("name") == g["name"] and set(c.get("arguments") or {}) == set(g.get("arguments") or {})
                for c, g in zip(calls, r["calls"])))
            v, s = value_errors(calls, r["calls"])
            nv += v; ns += s
        n = len(rows)
        rec = {"kind": "r4_devdecode", "tag": a.tag, "ckpt": a.ckpt, "padslot": a.padslot, "exact_len": a.exact_len, "exact_len_stats": dict(xst), "split": a.split, "S": S,
               "q": a.q, "n": n, "exact": ex / n, "struct_ok": sok / n, "exact_given_struct": ex / max(1, sok), "wrong_values": nv, "stutter_values": ns,
               "fwd_row": sum(o[1] for o in outs) / n, "pos_row": sum(o[2] for o in outs) / n,
               "wall_s": time.time() - t0}
        append_result(rec)
        L(f"[{a.tag}] {('padslot-exactlen ' + str(dict(xst))) if a.exact_len else 'padslot' if a.padslot else 'r3'} decoder ckpt={a.ckpt} {a.split} n={n} S={S} q={a.q}: exact {ex / n:.3f} struct {sok / n:.3f} exact|struct {ex / max(1, sok):.3f} "
          f"wrong values {nv} (stutter {ns}) fwd/row {rec['fwd_row']:.2f} pos/row {rec['pos_row']:.1f} wall {rec['wall_s']:.0f}s")



# ----------------------------------------------------------------------------- exact-length variant
class BoundedGrammar(CD.Grammar):
    """Every value slot is EXACTLY W positions (value k tokens + W-k PADs, W = slot max_len), i.e.
    the training layout; exact=True: the block must end with EOS at its last position (no tail PAD),
    so a block length admits only the structures whose PAD-slot length is exactly that length."""

    def __init__(self, tools, vocab, exact=False, **kw):
        kw["slot_pad"] = False
        super().__init__(tools, vocab, **kw)
        if exact:
            self.accept = [self.eos_node]
            self._finalize()

    def _slot(self, uid):
        if uid in self.slots:
            return self.slots[uid]
        used, tool, j = uid
        keys, props, req = self._props(tool)
        schema = props[keys[j]] or {}
        lits = CD._literal_values(schema)
        entry, exits = [], []                      # exits: (node, depth)
        info = {"uid": uid, "call": len(used) - 1, "tool": tool, "key": keys[j], "schema": schema}
        if lits is not None:
            info["kind"] = "literal"
            seqs = [self.tok.encode(v) for v in lits]
            info["values"] = lits
            info["max_len"] = W = max(len(s) for s in seqs)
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
                if (parent, len(s)) not in exits:
                    exits.append((parent, len(s)))
        elif schema.get("type") in ("integer", "number"):
            frac = schema.get("type") == "number"
            info["kind"] = "number"
            info["max_len"] = W = self.m_num
            nodes = {}
            for cnt in range(1, W + 1):
                for s in range(1, 6):
                    nodes[(s, cnt)] = self._node()
            for s1 in range(1, 6):
                if self.vocab.num_class(frac, 0, s1).any():
                    entry.append((self._cls(("num", frac, 0, s1)), nodes[(s1, 1)]))
            for cnt in range(1, W):
                for s0 in range(1, 6):
                    for s1 in range(1, 6):
                        if self.vocab.num_class(frac, s0, s1).any():
                            self._edge(nodes[(s0, cnt)], nodes[(s1, cnt + 1)], self._cls(("num", frac, s0, s1)), tag=uid)
            exits = [(nodes[(s, c)], c) for c in range(1, W + 1) for s in CD.NUM_ACCEPT]
            info["num_nodes"], info["frac"] = nodes, frac
        else:
            info["kind"] = "string"
            info["max_len"] = W = self.m_str
            cs = [self._node() for _ in range(W)]
            c = self._cls(("str",))
            entry.append((c, cs[0]))
            for a, b in zip(cs, cs[1:]):
                self._edge(a, b, c, tag=uid)
            exits = [(n, i + 1) for i, n in enumerate(cs)]
        pc = self._tokcls(PAD_ID)
        pn = {d: self._node() for d in range(2, W + 1)}
        for d in range(2, W):
            self._edge(pn[d], pn[d + 1], pc, tag=uid)
        for n, d in exits:
            if d < W:
                self._edge(n, pn[d + 1], pc, tag=uid)
        final = [n for n, d in exits if d == W] + ([pn[W]] if W >= 2 else [])
        self._pad_nodes.update(pn.values())
        info["entry"], info["exits"] = entry, final
        self.slots[uid] = info
        self._attach(final, self._after_value(used, tool, j), merge_str=None)
        return info


_BG = {}


def bounded_grammar(tools, tok, max_calls=2, exact=False):
    import json as _j
    key = (_j.dumps(tools, sort_keys=True), max_calls, exact)
    if key not in _BG:
        kw = {k: v for k, v in GRAMMAR_KW.items() if k != "slot_pad"}
        _BG[key] = BoundedGrammar(tools, CD.get_vocab(tok), exact=exact, max_calls=max_calls, **kw)
    return _BG[key]


if __name__ == "__main__":
    main()
