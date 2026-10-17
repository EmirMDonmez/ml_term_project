"""Round 3 task A: train/eval contamination audit, r2e_overlap.py methodology, parameterised by eval file.

Train = the rows the checkpoints were trained on (synth_env_prompts.jsonl minus exact gold_env_suite
queries, = common.build_examples('train')).  Per eval row, identical to r2e_overlap.py:
  best difflib ratio vs same-tool-list train queries (lowercased), best word-Jaccard, value-masked
  template (argument values -> <v>, digits -> <n>) in train, (template, call-structure) in train,
  string argument values (non-numeric) occurring verbatim in some train query.
Additions (round 3): template match against ANY env's train templates, the split of string values
into enum vs free-string, the ratio distribution, and the same nearest-ratio vs gold_env_suite.

usage: python r3a_overlap.py [eval.jsonl (in data_dl/diffsan)] [out_tag]
  python r3a_overlap.py gold_env_suite.jsonl gold   -> must reproduce r2e_overlap.out
  python r3a_overlap.py heldout_clean.jsonl heldout_clean
"""
import json, os, re, difflib, collections, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan")
rows = lambda p: [json.loads(l) for l in open(os.path.join(DATA, p))]
EVAL = sys.argv[1] if len(sys.argv) > 1 else "heldout_clean.jsonl"
TAG = sys.argv[2] if len(sys.argv) > 2 else "heldout_clean"
gold, ev, train = rows("gold_env_suite.jsonl"), rows(EVAL), rows("synth_env_prompts.jsonl")
gq = {r["query"].strip().lower() for r in gold}
train = [r for r in train if r["query"].strip().lower() not in gq]
key = lambda r: json.dumps(sorted(t["name"] for t in r["tools"]))
by_env = collections.defaultdict(list)
for r in train: by_env[key(r)].append(r)
gold_by_env = collections.defaultdict(list)
for r in gold: gold_by_env[key(r)].append(r)


def vals(calls):
    out = []
    for c in calls:
        for v in (c.get("arguments") or {}).values():
            out.append(str(v))
    return out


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
train_text = "\n".join(r["query"].lower() for r in train)
tmask = collections.defaultdict(set)
for r in train: tmask[key(r)].add((mask(r["query"], r["template_calls"]), struct(r["template_calls"])))
tmask_q = {k: {a for a, _ in s} for k, s in tmask.items()}
tmask_any = set().union(*tmask_q.values())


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
    sv, sv_enum, sv_free = [], [], []
    for c in g["gold_calls"]:
        for k, v in (c.get("arguments") or {}).items():
            v = str(v)
            if re.fullmatch(r"-?[\d.]+|true|false", v.lower()):
                continue
            sv.append(v); (sv_enum if (c["name"], k) in ek else sv_free).append(v)
    o = {"id": g["id"], "cat": g["meta"].get("category"), "env": g["meta"].get("env"), "n_pool": len(pool),
         "best_ratio": round(best, 3), "best_train": bq, "query": g["query"], "best_jaccard": round(bj, 3),
         "masked_template": m,
         "masked_template_in_train": m in tmask_q.get(key(g), set()),
         "masked_template_and_struct_in_train": (m, struct(g["gold_calls"])) in tmask.get(key(g), set()),
         "masked_template_in_train_any_env": m in tmask_any,
         "str_values": len(sv), "str_values_in_train_queries": sum(v.lower() in train_text for v in sv),
         "enum_values": len(sv_enum), "enum_values_in_train_queries": sum(v.lower() in train_text for v in sv_enum),
         "free_values": len(sv_free), "free_values_in_train_queries": sum(v.lower() in train_text for v in sv_free),
         "free_values_seen": [v for v in sv_free if v.lower() in train_text]}
    if EVAL != "gold_env_suite.jsonl":
        gb, gbq = nearest(q, gold_by_env[key(g)])
        o.update({"best_ratio_vs_gold": round(gb, 3), "best_gold": gbq, "exact_in_gold": q.strip() in gq})
    out.append(o)
n = len(out)
frac = lambda f: sum(1 for o in out if f(o)) / n
rs = sorted(o["best_ratio"] for o in out)
q_ = lambda p: rs[min(n - 1, int(p * n))]
hist = collections.Counter(min(9, int(o["best_ratio"] * 10)) for o in out)
summ = {"eval": EVAL, "eval_rows": n, "train_rows_after_exact_dedup": len(train),
        "env_tool_lists_shared": len({key(g) for g in ev} & set(by_env)), "eval_tool_lists": len({key(g) for g in ev}),
        "ratio>=0.9": frac(lambda o: o["best_ratio"] >= 0.9), "ratio>=0.8": frac(lambda o: o["best_ratio"] >= 0.8),
        "ratio<0.8": frac(lambda o: o["best_ratio"] < 0.8),
        "ratio_quantiles": {"min": rs[0], "p10": q_(0.1), "p25": q_(0.25), "median": rs[n // 2], "p75": q_(0.75),
                            "p90": q_(0.9), "max": rs[-1]},
        "ratio_hist_deciles": {f"{k/10:.1f}-{(k+1)/10:.1f}": hist.get(k, 0) for k in range(10)},
        "jaccard>=0.8": frac(lambda o: o["best_jaccard"] >= 0.8),
        "masked_template_in_train": frac(lambda o: o["masked_template_in_train"]),
        "masked_template_and_struct_in_train": frac(lambda o: o["masked_template_and_struct_in_train"]),
        "masked_template_in_train_any_env": frac(lambda o: o["masked_template_in_train_any_env"]),
        "str_values": sum(o["str_values"] for o in out),
        "str_values_seen_in_train_queries": sum(o["str_values_in_train_queries"] for o in out),
        "enum_values": sum(o["enum_values"] for o in out),
        "enum_values_seen_in_train_queries": sum(o["enum_values_in_train_queries"] for o in out),
        "free_values": sum(o["free_values"] for o in out),
        "free_values_seen_in_train_queries": sum(o["free_values_in_train_queries"] for o in out),
        "free_values_seen_list": sorted({v for o in out for v in o["free_values_seen"]}),
        "system_prompts_shared": len({g["system"] for g in ev} & {r["system"] for r in train}),
        "eval_system_prompts": len({g["system"] for g in ev})}
tq = {(key(r), r["query"].strip().lower()) for r in train}
summ["exact_query_in_train"] = sum((key(g), g["query"].strip().lower()) in tq for g in ev) / n
if EVAL != "gold_env_suite.jsonl":
    summ["exact_query_in_gold_env_suite"] = frac(lambda o: o["exact_in_gold"])
    summ["ratio_vs_gold>=0.8"] = frac(lambda o: o["best_ratio_vs_gold"] >= 0.8)
    summ["ratio_vs_gold_median"] = sorted(o["best_ratio_vs_gold"] for o in out)[n // 2]
by_cat = collections.defaultdict(list)
for o in out: by_cat[o["cat"]].append(o["best_ratio"])
summ["by_category"] = {c: {"n": len(v), "ratio_median": sorted(v)[len(v) // 2], "ratio>=0.8": sum(x >= 0.8 for x in v)}
                       for c, v in sorted(by_cat.items())}
json.dump({"summary": summ, "rows": out}, open(os.path.join(HERE, f"r3a_overlap_{TAG}.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
print("highest nearest-train ratios:")
for o in sorted(out, key=lambda o: -o["best_ratio"])[:15]:
    print(f"  {o['best_ratio']} [{o['cat']}] {o['query']} | {o['best_train']}")
