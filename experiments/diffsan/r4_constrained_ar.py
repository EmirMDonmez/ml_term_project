"""Round 4 task B: constrained AR with the round-4 VALUE constraints (copy-from-query free strings,
numeric range, optional numbers-appear-in-query), on top of the round-2 grammar-constrained AR
with forced-token skipping (r2e_constrained_ar.py, unchanged: same NFA, KV cache, batch 1, CPU,
forward counting incl. the prefill).

The constraint set is the shared one of r4_constraints.py (also used by the diffusion decoder):
derived only from the prompt (query text recovered from the rendered prompt + tool schema).

How the constraints act on the token NFA (constrained.Grammar, merges=True):
  every edge is classified relative to the free-string / numeric slot it belongs to
    start         entry edge into the slot (first value token)
    start_merged  `":<digits>` boundary-merged piece (number slot entry)
    cont          next value token inside the slot
    close         literal edge leaving a slot content node (closing quote / `,"` / `}}` ...)
    close_merged  `<rest>","`-style boundary-merged string exit piece
  and filtered by the slot's constraint state (string: node of the query-span token trie;
  number: value text so far + tokens used).  Slots whose constraint admits no value (EMPTY) have
  their entry edges removed and the automaton is pruned to the nodes that can still reach accept,
  so a required EMPTY slot removes its tool, an optional one its key; `[]` always survives.
  Forced-token skipping is unchanged: a position with exactly one allowed token costs no forward
  (copy constraints make most within-span tokens forced).

Configs (--cfg, comma list, each a separate scored run in the same process); value sets = Task A's
r4_decode.Opts(copy, num_mode) (trim_punct on, copy_formats off, num_words off = A's defaults):
  base        copy off, num free      (must reproduce eval_r3a_car_r2_ar8_heldout: 0.703)
  copy        copy on,  num free
  range       copy off, num range
  appear      copy off, num appear (in range)
  copy_range  copy on,  num range     (= A's default Opts)
  copy_appear copy on,  num appear
  <cfg>+vr    + NUMERIC-VIOLATION REFUSAL (an extra decision rule, not a constraint): at every
              position where the numeric constraints change the allowed set, the decoder also
              takes the argmax under the round-2 grammar WITHOUT value constraints; if that token
              is not admissible under the numeric constraints (the model wants an out-of-range /
              not-in-query number, or a tool/key whose number slot is EMPTY), the row is answered
              with the refusal `[]` (forced tokens, no extra forward).  Such positions are run as
              decisions (a forward) even if the constrained set is a single token.

usage: r4_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split heldout_clean --cfg base,copy,all --tag NAME
       r4_constrained_ar.py ... --rows-file PATH   (any jsonl in the heldout_clean row format)
       r4_constrained_ar.py --check-gold --split heldout_clean   (no model: gold acceptance test)
       r4_constrained_ar.py --report --tag NAME --cfg base,copy,...   (fix/break table)
"""
import argparse, json, os, time
from collections import Counter, defaultdict, deque

import torch

import data as D
import constrained as CD
import r4_constraints as RC
import r4_decode as R4
from common import load_model, build_examples, HERE, append_result
from diffusion import log_progress, EOS_ID, BOS_ID, IM_END_ID, PAD_ID
from evaluate import score
from kvcache import KVCache, forward_chunk
from r2e_constrained_ar import NFA

# cfg -> r4_decode.Opts fields (copy, num_mode); A's default decoder = copy_range
CFGS = {"base": (False, "free"), "copy": (True, "free"), "range": (False, "range"), "appear": (False, "appear"),
        "copy_range": (True, "range"), "copy_appear": (True, "appear")}


REFUSAL_IDS = None


def parse_cfg(name):
    """'copy_range' or 'copy_range+vr' (vr = numeric-violation refusal, see decode_row)."""
    base, *flags = name.split("+")
    assert base in CFGS and set(flags) <= {"vr"}, name
    copy, nm = CFGS[base]
    return R4.Opts(layout="contig", copy=copy, num_mode=nm, max_calls=2), "vr" in flags


# ----------------------------------------------------------------------------- automaton overlay
class GInfo:
    """Per-grammar edge classification (computed once per tool list)."""

    def __init__(self, nfa: NFA):
        g = self.g = nfa.g
        self.nfa = nfa
        self.content = {}
        node_slot = {}
        for uid, info in g.slots.items():
            if info["kind"] == "string":
                ns = set(info["exits"]) - g._pad_nodes
            elif info["kind"] == "number":
                ns = set(info["num_nodes"].values())
            else:
                continue
            self.content[uid] = ns
            for n in ns:
                node_slot[n] = uid
        self.kind, self.euid = [None] * g.E, [None] * g.E
        for e in range(g.E):
            t, key, u = g.tag[e], g.class_key[g.cls[e]], g.src[e]
            if t is not None and t in self.content:
                k = ("close_merged" if key[0] == "mstr" else "start_merged" if key[0] == "mnum"
                     else "cont" if u in self.content[t] else "start")
                self.kind[e], self.euid[e] = k, t
            elif t is None and u in node_slot:
                self.kind[e], self.euid[e] = "close", node_slot[u]
        self.rev = [[] for _ in range(g.n_nodes)]
        for e in range(g.E):
            self.rev[g.dst[e]].append(e)
        V = g.vocab
        self.toks = {}                                      # class index -> token list (multi classes)
        for ci, key in enumerate(g.class_key):
            if key[0] != "tok":
                self.toks[ci] = nfa.cmask[ci].nonzero().flatten().tolist()
        self.ptext = {}                                     # piece text (number / merged pieces)

    def piece_text(self, t):
        if t not in self.ptext:
            self.ptext[t] = self.g.vocab.piece[t].replace("▁", " ")
        return self.ptext[t]


class CNFA:
    """Row-specific constrained automaton = GInfo + RowConstraints (+ pruning of EMPTY slots)."""

    def __init__(self, gi: GInfo, rc):
        self.gi, self.g, self.nfa = gi, gi.g, gi.nfa
        g = self.g
        self.cons = {}
        if rc is not None:
            for uid in gi.content:
                key = (g.slots[uid]["tool"], g.slots[uid]["key"])
                c = rc.str.get(key) if g.slots[uid]["kind"] == "string" else rc.num.get(key)
                if c is not None:
                    self.cons[uid] = c
        empty = {uid for uid, c in self.cons.items() if c.empty}
        removed = [gi.euid[e] in empty and gi.kind[e] in ("start", "start_merged") for e in range(g.E)]
        live = [False] * g.n_nodes
        dq = deque(g.accept)
        for a in g.accept:
            live[a] = True
        while dq:
            v = dq.popleft()
            for e in gi.rev[v]:
                if not removed[e] and not live[g.src[e]]:
                    live[g.src[e]] = True; dq.append(g.src[e])
        assert live[g.start]
        self.out = [[e for e in self.nfa.out[u] if not removed[e] and live[g.dst[e]]] for u in range(g.n_nodes)]
        self.n_empty = len(empty)
        self.n_removed_edges = sum(1 for u in range(g.n_nodes) for e in self.nfa.out[u]) - sum(map(len, self.out))
        self.start = g.start

    # -- one edge: returns (allowed token list or 'all'), state function
    def _edge_tokens(self, e, st):
        gi, g = self.gi, self.g
        kind, uid, ci = gi.kind[e], gi.euid[e], g.cls[e]
        c = self.cons.get(uid) if uid is not None else None
        if kind is None or c is None:
            return "all"
        cm = self.nfa.cmask[ci]
        s = st.get(uid)
        if isinstance(c, RC.SpanTrie):
            if kind in ("start", "cont"):
                n = 0 if kind == "start" else s
                return [t for t in c.children[n] if bool(cm[t])]
            if kind == "close":
                return "all" if c.ends[s] else []
            if kind == "close_merged":
                lit = g.class_key[ci][1]
                ll = len(gi.piece_text(lit))
                return [t for t in gi.toks[ci] if gi.piece_text(t)[:-ll] in c.rems[s]]
            return "all"
        # numbers
        if kind == "start":
            return [t for t in gi.toks[ci] if c.prefix_ok(gi.piece_text(t), 1)]
        if kind == "start_merged":
            ll = len(gi.piece_text(g.class_key[ci][1]))
            return [t for t in gi.toks[ci] if c.prefix_ok(gi.piece_text(t)[ll:], 1)]
        if kind == "cont":
            txt, k = s
            return [t for t in gi.toks[ci] if c.prefix_ok(txt + gi.piece_text(t), k + 1)]
        if kind == "close":
            return "all" if c.complete_ok(s[0]) else []
        return "all"

    def _new_state(self, e, t, st):
        gi, g = self.gi, self.g
        kind, uid = gi.kind[e], gi.euid[e]
        c = self.cons.get(uid) if uid is not None else None
        if c is None or kind not in ("start", "cont", "start_merged"):
            return None
        if isinstance(c, RC.SpanTrie):
            return c.children[0 if kind == "start" else st[uid]][t]
        if kind == "start":
            return (gi.piece_text(t), 1)
        if kind == "start_merged":
            return (gi.piece_text(t)[len(gi.piece_text(g.class_key[g.cls[e]][1])):], 1)
        return (st[uid][0] + gi.piece_text(t), st[uid][1] + 1)

    def allowed(self, nodes, st):
        V = self.g.vocab.V
        m = torch.zeros(V, dtype=torch.bool)
        for u in nodes:
            for e in self.out[u]:
                r = self._edge_tokens(e, st)
                if r == "all":
                    m |= self.nfa.cmask[self.g.cls[e]]
                elif r:
                    m[r] = True
        return m

    def step(self, nodes, st, t):
        nn, ns = set(), {}
        for u in nodes:
            for e in self.out[u]:
                if not bool(self.nfa.cmask[self.g.cls[e]][t]):
                    continue
                r = self._edge_tokens(e, st)
                if r != "all" and t not in r:
                    continue
                nn.add(self.g.dst[e])
                s = self._new_state(e, t, st)
                if s is not None:
                    uid = self.gi.euid[e]
                    assert ns.get(uid, s) == s
                    ns[uid] = s
        return nn, ns


# ----------------------------------------------------------------------------- decoding
@torch.no_grad()
def decode_row(model, prompt, cn: CNFA, max_new, depth, timer, vr=None):
    """vr = (cn_num, cn_free): numeric-violation refusal (module doc).  cn_num = same numeric
    constraints without copy, cn_free = no value constraints; both are tracked on the same tokens."""
    seq = [BOS_ID] + list(prompt)
    cache = KVCache(model, 1, len(seq) + max_new + 2, depth, torch.device("cpu"))
    pending, out, fwd, n_forced, chunk = list(seq), [], 0, 0, []
    nodes, st = {cn.start}, {}
    if vr:
        vn, vst, fn, fst = {cn.start}, {}, {cn.start}, {}
    refused = False
    while len(out) < max_new:
        tg = time.process_time()
        allowed = cn.allowed(nodes, st)
        n_allowed = int(allowed.sum())
        assert n_allowed > 0
        check = False
        if vr:
            a_num, a_free = vr[0].allowed(vn, vst), vr[1].allowed(fn, fst)
            check = int(a_free.sum()) > 1 and not torch.equal(a_num, a_free)
        timer["grammar"] += time.process_time() - tg
        if n_allowed == 1 and not check:
            t = int(allowed.nonzero()[0]); n_forced += 1
        else:
            tf = time.process_time()
            lg = forward_chunk(model, cache, torch.tensor([pending]), "causal", True, "last")[0]
            timer["forward"] += time.process_time() - tf
            fwd += 1; chunk.append(len(pending)); pending = []
            lg = lg.float()
            if check and not bool(a_num[int(lg.masked_fill(~a_free, float("-inf")).argmax())]):
                refused = True
                break
            t = int(lg.masked_fill(~allowed, float("-inf")).argmax())
        tg = time.process_time()
        nodes, st = cn.step(nodes, st, t)
        if vr:
            vn, vst = vr[0].step(vn, vst, t)
            fn, fst = vr[1].step(fn, fst, t)
        timer["grammar"] += time.process_time() - tg
        if t == EOS_ID:
            break
        out.append(t); pending.append(t)
    if refused:                                       # forced refusal path, no forwards
        out = list(REFUSAL_IDS)
    resp = []
    for t in out:
        if t in (EOS_ID, IM_END_ID):
            break
        resp.append(t)
    return resp, fwd, n_forced, len(out), chunk, refused


def gold_accepted(cn: CNFA, ids):
    """teacher-forced walk of the canonical gold target (+EOS) through the constrained automaton
    (sanity test only; gold is never used for decoding)."""
    nodes, st = {cn.start}, {}
    for t in list(ids) + [EOS_ID]:
        if not bool(cn.allowed(nodes, st)[t]):
            return False
        nodes, st = cn.step(nodes, st, t)
        if not nodes:
            return False
    return bool(nodes & set(cn.g.accept))


# ----------------------------------------------------------------------------- data
def load_rows(a, tok):
    if a.rows_file:
        out = []
        with open(a.rows_file) as f:
            for l in f:
                r = json.loads(l)
                key = "gold_calls" if "gold_calls" in r else "calls"
                prompt = D.render_prompt(r["tools"], r["query"], r.get("system"))
                target = D.render_target(r[key])
                out.append({"id": r["id"], "meta": r.get("meta", {}), "calls": r[key], "tools": r["tools"],
                            "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target), "target": target})
        return out
    return build_examples(a.split, tok)


def value_errors(pr, tools):
    """(#wrong values, #rows) for rows whose call structure (names + key sets) is right."""
    got = D.parse_call(pr["text"] + D.TOOL_CALL_END) if D.TOOL_CALL_END not in pr["text"] else D.parse_call(pr["text"])
    gold = pr["gold"]
    if got is None or pr["exact"] or not gold:
        return 0
    if sorted((c["name"], tuple(sorted(c["arguments"]))) for c in got) != \
       sorted((c["name"], tuple(sorted(c["arguments"]))) for c in gold):
        return 0
    gs = {c["name"]: c["arguments"] for c in gold}
    n = 0
    for c in got:
        for k, v in c["arguments"].items():
            n += D._fold(v) != D._fold(gs[c["name"]][k])
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--split", default="heldout_clean")
    ap.add_argument("--rows-file", default=None, help="jsonl in the heldout_clean row format (overrides --split)")
    ap.add_argument("--cfg", default="base,copy,range,appear,copy_range,copy_appear")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--max-calls", type=int, default=2)
    ap.add_argument("--m-str", type=int, default=16)
    ap.add_argument("--m-num", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="r4b_car")
    ap.add_argument("--log-tag", default="r4:taskB")
    ap.add_argument("--check-gold", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda m: print(log_progress(m, tag=a.log_tag), flush=True)  # noqa: E731
    cfgs = a.cfg.split(",")
    if a.report:
        return report(a, cfgs, log)
    tok = D.Tokenizer()
    vocab = CD.get_vocab(tok)
    rows = load_rows(a, tok)
    if a.limit:
        rows = rows[:a.limit]
    split = a.rows_file or a.split
    global REFUSAL_IDS
    REFUSAL_IDS = tok.encode(D.TOOL_CALL_START + "[]" + D.TOOL_CALL_END + D.IM_END)
    ginfos = {}

    def gi_of(r):
        k = json.dumps(r["tools"], sort_keys=True)
        if k not in ginfos:
            ginfos[k] = GInfo(NFA(CD.get_grammar(r["tools"], tok, max_calls=a.max_calls, m_str=a.m_str,
                                                 m_num=a.m_num, distinct=True, slot_pad=False, merges=True)))
        return ginfos[k]

    def cn_of(r, cfg):
        opts, vr = parse_cfg(cfg)
        q = RC.query_of_prompt(r["prompt_ids"], tok)
        rc = RC.RowConstraints(r["tools"], q, tok, vocab, opts, m_str=a.m_str, m_num=a.m_num)
        cn = CNFA(gi_of(r), rc)
        if vr:
            rcn = RC.RowConstraints(r["tools"], q, tok, vocab, opts.with_(copy=False), m_str=a.m_str, m_num=a.m_num)
            cn.vr = (CNFA(gi_of(r), rcn), CNFA(gi_of(r), None))
        else:
            cn.vr = None
        return cn

    if a.check_gold:
        for cfg in cfgs:
            c = Counter()
            for r in rows:
                cn = cn_of(r, cfg)
                ok = gold_accepted(cn, r["target_ids"])
                c["accepted" if ok else "rejected"] += 1
                c["refusal_rows" if not r["calls"] else "call_rows"] += 1
                c["rows_with_empty_slots"] += cn.n_empty > 0
                if not ok:
                    print("REJECT", cfg, r["id"], r["target"])
            log(f"[{a.tag}] check-gold split={split} cfg={cfg}: {dict(c)}")
        return

    model = load_model(a.engram_mode, torch.device("cpu"), a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    log(f"[{a.tag}] r4 constrained-AR ckpt={a.ckpt} split={split} rows={len(rows)} cfgs={cfgs} max_new={a.max_new} "
        f"max_calls={a.max_calls} m_str={a.m_str} m_num={a.m_num} merges=True cpu threads={a.threads}")
    for r in rows[:2]:                                  # untimed warm-up
        decode_row(model, r["prompt_ids"], cn_of(r, "base"), a.max_new, depth, {"grammar": 0.0, "forward": 0.0})[0]
    for cfg in cfgs:
        cns = [cn_of(r, cfg) for r in rows]             # constraints built outside the timers
        timer = {"grammar": 0.0, "forward": 0.0}
        outputs, per = [], []
        w0 = time.time()
        for r, cn in zip(rows, cns):
            t_g, t_f = timer["grammar"], timer["forward"]
            resp, fwd, nf, nemit, chunk, refused = decode_row(model, r["prompt_ids"], cn, a.max_new, depth, timer, cn.vr)
            outputs.append((resp, resp + [EOS_ID]))
            per.append({"forwards": fwd, "forced": nf, "emitted": nemit, "chunks": chunk, "vr_refused": refused,
                        "empty_slots": cn.n_empty, "cpu_forward_s": timer["forward"] - t_f,
                        "cpu_grammar_s": timer["grammar"] - t_g})
        wall = time.time() - w0
        res, per_row = score(rows, outputs, tok, a.max_new)
        for pr, d in zip(per_row, per):
            pr.update(d)
        n = len(rows)
        opts, vr = parse_cfg(cfg)
        cs, nm = opts.copy, opts.num_mode
        verr = [value_errors(pr, None) for pr in per_row]
        # independent check with Task A's validator (r4_decode.violations) under the same Opts
        viol = Counter()
        for r, pr in zip(rows, per_row):
            for x in R4.violations(pr["text"], r["tools"], RC.query_of_prompt(r["prompt_ids"], tok), opts, tok):
                viol[x.split(":")[0]] += 1
        rec = {"kind": "eval", "round": "r4", "tag": f"{a.tag}_{cfg}", "mode": "ar_cached_grammar_r4", "cfg": cfg,
               "copy": cs, "num_mode": nm, "violation_refusal": vr, "opts": dict(opts.__dict__),
               "vr_refusals": sum(d["vr_refused"] for d in per), "a_violations": dict(viol), "S": None, "L": a.max_new, "depth": a.depth,
               "ckpt": a.ckpt, "split": split, "wall_s": wall,
               "forwards_row_mean": sum(d["forwards"] for d in per) / n,
               "decode_forwards_row_mean": sum(d["forwards"] - 1 for d in per) / n,
               "forced_row_mean": sum(d["forced"] for d in per) / n,
               "emitted_row_mean": sum(d["emitted"] for d in per) / n,
               "cpu_forward_ms_row_mean": 1e3 * sum(d["cpu_forward_s"] for d in per) / n,
               "cpu_grammar_ms_row_mean": 1e3 * sum(d["cpu_grammar_s"] for d in per) / n,
               "rows_with_empty_slots": sum(d["empty_slots"] > 0 for d in per),
               "value_errors": sum(verr), "value_error_rows": sum(v > 0 for v in verr),
               "threads": a.threads, "max_calls": a.max_calls, "m_str": a.m_str, "m_num": a.m_num,
               "engram_mode": a.engram_mode, **res}
        append_result(rec)
        log(f"[{a.tag}_{cfg}] r4 car cfg={cfg} (copy={cs} num={nm} vr={vr}): exact {res['exact']:.3f} "
            f"names {res['names']:.3f} parse_fail {res['parse_fail']:.3f} fwd/row {rec['forwards_row_mean']:.2f} "
            f"(decode {rec['decode_forwards_row_mean']:.2f}) forced/row {rec['forced_row_mean']:.2f} "
            f"value errors {rec['value_errors']} in {rec['value_error_rows']} rows; empty-slot rows {rec['rows_with_empty_slots']}; vr refusals {rec['vr_refusals']}; A-validator violations {dict(viol) or 0}; "
            f"cpu fwd {rec['cpu_forward_ms_row_mean']:.0f} ms/row grammar {rec['cpu_grammar_ms_row_mean']:.1f} ms/row wall {wall:.0f}s "
            f"cats {{{', '.join(f'{k}:{v[0]:.3f}' for k, v in res['by_category'].items())}}}")
        with open(os.path.join(HERE, f"eval_{a.tag}_{cfg}_SNone.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


def report(a, cfgs, log):
    """fix / break counts of each cfg against cfg 'base' of the same tag (or --base-file)."""
    def load(cfg):
        with open(os.path.join(HERE, f"eval_{a.tag}_{cfg}_SNone.json")) as f:
            return json.load(f)
    base = load("base")
    bmap = {r["id"]: r for r in base["rows"]}
    lines = ["| cfg | exact | fwd/row | decode fwd/row | forced/row | value errs (rows) | fixed | broken | net | "
             + " | ".join(sorted(base["summary"]["by_category"])) + " |",
             "|---|---|---|---|---|---|---|---|---|" + "---|" * len(base["summary"]["by_category"])]
    fixes = {}
    for cfg in cfgs:
        d = load(cfg)
        s = d["summary"]
        fx = [r for r in d["rows"] if r["exact"] and not bmap[r["id"]]["exact"]]
        br = [r for r in d["rows"] if not r["exact"] and bmap[r["id"]]["exact"]]
        fixes[cfg] = (Counter(r["cat"] for r in fx), Counter(r["cat"] for r in br), fx, br)
        lines.append(f"| {cfg} | {s['exact']:.3f} ({round(s['exact'] * s['n'])}/{s['n']}) | {s['forwards_row_mean']:.2f} | "
                     f"{s['decode_forwards_row_mean']:.2f} | {s['forced_row_mean']:.2f} | {s['value_errors']} ({s['value_error_rows']}) | "
                     f"{len(fx)} | {len(br)} | {len(fx) - len(br):+d} | "
                     + " | ".join(f"{v[0]:.3f}" for _, v in sorted(s["by_category"].items())) + " |")
    print("\n".join(lines))
    for cfg in cfgs:
        fc, bc, fx, br = fixes[cfg]
        print(f"\n{cfg}: fixed by category {dict(fc)}; broken by category {dict(bc)}")
        for r in fx:
            print(f"  FIX   {r['id']} {r['cat']}: was {bmap[r['id']]['text'][11:]}  now {r['text'][11:]}")
        for r in br:
            print(f"  BREAK {r['id']} {r['cat']}: was {bmap[r['id']]['text'][11:]}  now {r['text'][11:]}  gold {json.dumps(r['gold'])}")


if __name__ == "__main__":
    main()
