"""Round 2 task E: how many forwards does grammar-constrained AR need on the GOLD targets?
Walk the canonical gold token sequence (+EOS) through the same NFA as r2e_constrained_ar.py and
count positions whose allowed set has >1 token (decision = needs a forward), split into
value-slot decisions and literal decisions (refusal/call, tool-name tokens, optional key, close/2nd call)."""
import json, os, statistics, collections, sys
import data as D, constrained as CD
from common import build_examples, HERE
from diffusion import EOS_ID
from r2e_constrained_ar import NFA
split = sys.argv[1] if len(sys.argv) > 1 else "gold"
mc = int(sys.argv[2]) if len(sys.argv) > 2 else 2
tok = D.Tokenizer()
rows = build_examples(split, tok)
nf = {}
res = []
for r in rows:
    k = json.dumps(r["tools"], sort_keys=True)
    if k not in nf:
        nf[k] = NFA(CD.get_grammar(r["tools"], tok, max_calls=mc, m_str=16, m_num=6, distinct=True, slot_pad=False, merges=True))
    n = nf[k]; g = n.g
    seq = list(r["target_ids"]) + [EOS_ID]
    nodes = {g.start}; dv = dl = 0; ok = True
    for t in seq:
        al = n.allowed(nodes)
        if not bool(al[t]):
            ok = False; break
        if int(al.sum()) > 1:
            tags = {g.tag[e] for u in nodes for e in n.out[u] if bool(n.cmask[g.cls[e]][t])}
            if any(x is not None for x in tags): dv += 1
            else: dl += 1
        nodes = n.step(nodes, t)
    res.append({"id": r["id"], "ok": ok, "len": len(seq), "dec_value": dv, "dec_literal": dl, "ncalls": len(r["calls"])})
okr = [x for x in res if x["ok"]]
f = lambda key: statistics.mean(x[key] for x in okr)
summ = {"split": split, "rows": len(res), "in_grammar": len(okr), "target_tokens_mean_incl_eos": f("len"),
        "decisions_value_mean": f("dec_value"), "decisions_literal_mean": f("dec_literal"),
        "decisions_total_mean": statistics.mean(x["dec_value"] + x["dec_literal"] for x in okr),
        "decisions_total_median": statistics.median(x["dec_value"] + x["dec_literal"] for x in okr),
        "forced_frac": 1 - sum(x["dec_value"] + x["dec_literal"] for x in okr) / sum(x["len"] for x in okr),
        "by_ncalls": {c: statistics.mean(x["dec_value"] + x["dec_literal"] for x in okr if x["ncalls"] == c)
                      for c in sorted({x["ncalls"] for x in okr})}}
print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "rows": res}, open(os.path.join(HERE, f"r2e_decisions_{split}.json"), "w"), indent=1)
