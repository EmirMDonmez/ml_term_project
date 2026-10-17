"""Round 4 task C: overlap audit of an eval set against an arbitrary REFERENCE set, r3a_overlap.py /
r2e_overlap.py methodology with the reference pool swapped in for train (used for heldout_fresh vs
heldout_clean; r3a_overlap.py itself does heldout_fresh vs train and vs gold_env_suite).

Per eval row, identical definitions to r3a_overlap.py: best difflib ratio vs same-tool-list reference
queries (lowercased, autojunk off), best word-Jaccard, value-masked template (gold argument values -> <v>,
digits -> <n>) in the reference (same env / any env; reference templates masked with ITS OWN calls:
'template_calls' for synth train rows, 'gold_calls' otherwise), (template, call-structure) match,
free-string gold values occurring verbatim in some reference query, and exact query equality.

usage: python r4c_overlap.py EVAL.jsonl REF.jsonl TAG      (files in data_dl/diffsan)
  python r4c_overlap.py heldout_fresh.jsonl heldout_clean.jsonl heldout_fresh_vs_heldout_clean
"""
import json, os, re, difflib, collections, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan")
rows = lambda p: [json.loads(l) for l in open(os.path.join(DATA, p))]
EVAL, REF, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
ev, ref = rows(EVAL), rows(REF)
rkey = "template_calls" if "template_calls" in ref[0] else "gold_calls"
key = lambda r: json.dumps(sorted(t["name"] for t in r["tools"]))
by_env = collections.defaultdict(list)
for r in ref: by_env[key(r)].append(r)


def vals(calls):
    return [str(v) for c in calls for v in (c.get("arguments") or {}).values()]


def mask(q, calls):
    q = q.lower()
    for v in sorted(vals(calls), key=len, reverse=True):
        if len(v) >= 1: q = q.replace(v.lower(), "<v>")
    return re.sub(r"\d+", "<n>", q).strip()


def struct(calls):
    return json.dumps(sorted((c["name"], sorted((c.get("arguments") or {}).keys())) for c in calls))


def enum_keys(r):
    return {(t["name"], k) for t in r["tools"] for k, s in t["parameters"]["properties"].items() if "enum" in s}


words = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
ref_text = "\n".join(r["query"].lower() for r in ref)
tmask = collections.defaultdict(set)
for r in ref: tmask[key(r)].add((mask(r["query"], r[rkey]), struct(r[rkey])))
tmask_q = {k: {a for a, _ in s} for k, s in tmask.items()}
tmask_any = set().union(*tmask_q.values())
ref_q = {(key(r), r["query"].strip().lower()) for r in ref}
ref_free_vals = set()
for r in ref:
    ek = enum_keys(r)
    for c in r[rkey]:
        for k, v in (c.get("arguments") or {}).items():
            if isinstance(v, str) and (c["name"], k) not in ek:
                ref_free_vals.add(v.casefold())


def nearest(q, pool):
    sm = difflib.SequenceMatcher(None, "", q, autojunk=False)
    best, bq = 0, None
    for r in pool:
        sm.set_seq1(r["query"].lower())
        if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best:
            continue
        x = sm.ratio()
        if x > best: best, bq = x, r["query"]
    return best, bq


out = []
for g in ev:
    pool = by_env[key(g)]
    q = g["query"].lower()
    best, bq = nearest(q, pool)
    gw = words(q)
    bj = max((len(gw & words(r["query"])) / max(1, len(gw | words(r["query"]))) for r in pool), default=0)
    m = mask(g["query"], g["gold_calls"])
    ek = enum_keys(g)
    sv_free = [str(v) for c in g["gold_calls"] for k, v in (c.get("arguments") or {}).items()
               if isinstance(v, str) and (c["name"], k) not in ek]
    out.append({"id": g["id"], "cat": g["meta"].get("category"), "env": g["meta"].get("env"), "n_pool": len(pool),
                "best_ratio": round(best, 3), "best_ref": bq, "query": g["query"], "best_jaccard": round(bj, 3),
                "masked_template": m, "masked_template_in_ref": m in tmask_q.get(key(g), set()),
                "masked_template_and_struct_in_ref": (m, struct(g["gold_calls"])) in tmask.get(key(g), set()),
                "masked_template_in_ref_any_env": m in tmask_any,
                "exact_in_ref": (key(g), g["query"].strip().lower()) in ref_q,
                "free_values": len(sv_free),
                "free_values_in_ref_queries": [v for v in sv_free if v.lower() in ref_text],
                "free_values_equal_ref_gold_value": [v for v in sv_free if v.casefold() in ref_free_vals]})
n = len(out)
frac = lambda f: sum(1 for o in out if f(o)) / n
rs = sorted(o["best_ratio"] for o in out)
q_ = lambda p: rs[min(n - 1, int(p * n))]
hist = collections.Counter(min(9, int(o["best_ratio"] * 10)) for o in out)
summ = {"eval": EVAL, "ref": REF, "eval_rows": n, "ref_rows": len(ref), "ref_call_key": rkey,
        "ratio>=0.9": frac(lambda o: o["best_ratio"] >= 0.9), "ratio>=0.8": frac(lambda o: o["best_ratio"] >= 0.8),
        "ratio<0.8": frac(lambda o: o["best_ratio"] < 0.8),
        "ratio_quantiles": {"min": rs[0], "p10": q_(0.1), "p25": q_(0.25), "median": rs[n // 2], "p75": q_(0.75),
                            "p90": q_(0.9), "max": rs[-1]},
        "ratio_hist_deciles": {f"{k/10:.1f}-{(k+1)/10:.1f}": hist.get(k, 0) for k in range(10)},
        "jaccard>=0.8": frac(lambda o: o["best_jaccard"] >= 0.8),
        "masked_template_in_ref": frac(lambda o: o["masked_template_in_ref"]),
        "masked_template_and_struct_in_ref": frac(lambda o: o["masked_template_and_struct_in_ref"]),
        "masked_template_in_ref_any_env": frac(lambda o: o["masked_template_in_ref_any_env"]),
        "exact_query_in_ref": frac(lambda o: o["exact_in_ref"]),
        "free_values": sum(o["free_values"] for o in out),
        "free_values_seen_in_ref_queries": sum(len(o["free_values_in_ref_queries"]) for o in out),
        "free_values_seen_list": sorted({v for o in out for v in o["free_values_in_ref_queries"]}),
        "free_values_equal_to_a_ref_gold_value": sorted({v for o in out for v in o["free_values_equal_ref_gold_value"]})}
by_cat = collections.defaultdict(list)
for o in out: by_cat[o["cat"]].append(o["best_ratio"])
summ["by_category"] = {c: {"n": len(v), "ratio_median": sorted(v)[len(v) // 2], "ratio>=0.8": sum(x >= 0.8 for x in v)}
                       for c, v in sorted(by_cat.items())}
json.dump({"summary": summ, "rows": out}, open(os.path.join(HERE, f"r4c_overlap_{TAG}.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
print("highest nearest-ref ratios:")
for o in sorted(out, key=lambda o: -o["best_ratio"])[:15]:
    print(f"  {o['best_ratio']} [{o['cat']}] {o['query']} | {o['best_ref']}")
