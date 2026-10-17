"""Round 2 task E: train/gold contamination audit (synth_env_prompts vs gold_env_suite).

Checks per gold row: exact query match (already removed by common.build_examples), best
difflib ratio against same-tool-list train queries, best word-Jaccard, query after masking the
argument values, identical (query-masked, call-structure) pairs, and whether every gold argument
string value occurs verbatim in some train query (filler-pool overlap)."""
import json, os, re, difflib, collections, sys
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan")
rows = lambda p: [json.loads(l) for l in open(os.path.join(DATA, p))]
gold, train = rows("gold_env_suite.jsonl"), rows("synth_env_prompts.jsonl")
gq = {r["query"].strip().lower() for r in gold}
train = [r for r in train if r["query"].strip().lower() not in gq]
key = lambda r: json.dumps(sorted(t["name"] for t in r["tools"]))
by_env = collections.defaultdict(list)
for r in train: by_env[key(r)].append(r)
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
words = lambda s: set(re.findall(r"[a-z0-9']+", s.lower()))
train_text = "\n".join(r["query"].lower() for r in train)
tmask = collections.defaultdict(set)
for r in train: tmask[key(r)].add((mask(r["query"], r["template_calls"]), struct(r["template_calls"])))
tmask_q = collections.defaultdict(set)
for k, s in tmask.items(): tmask_q[k] = {a for a, _ in s}
out = []
for g in gold:
    pool = by_env[key(g)]
    q = g["query"].lower()
    sm = difflib.SequenceMatcher(None, "", q, autojunk=False)
    best, bq = 0, None
    gw = words(q); bj = 0
    for r in pool:
        sm.set_seq1(r["query"].lower())
        if sm.real_quick_ratio() <= best or sm.quick_ratio() <= best: 
            pass
        else:
            x = sm.ratio()
            if x > best: best, bq = x, r["query"]
        tw = words(r["query"]); j = len(gw & tw) / max(1, len(gw | tw)); bj = max(bj, j)
    m = mask(g["query"], g["gold_calls"])
    sv = [v for v in vals(g["gold_calls"]) if not re.fullmatch(r"-?[\d.]+|true|false", v.lower())]
    out.append({"id": g["id"], "cat": g["meta"].get("category"), "n_pool": len(pool), "best_ratio": round(best, 3),
                "best_train": bq, "query": g["query"], "best_jaccard": round(bj, 3),
                "masked_template_in_train": m in tmask_q[key(g)],
                "masked_template_and_struct_in_train": (m, struct(g["gold_calls"])) in tmask[key(g)],
                "str_values": len(sv), "str_values_in_train_queries": sum(v.lower() in train_text for v in sv)})
n = len(out)
def frac(f): return sum(1 for o in out if f(o)) / n
summ = {"gold_rows": n, "train_rows_after_exact_dedup": len(train),
        "env_tool_lists_shared": len({key(g) for g in gold} & set(by_env)), "gold_tool_lists": len({key(g) for g in gold}),
        "ratio>=0.9": frac(lambda o: o["best_ratio"] >= 0.9), "ratio>=0.8": frac(lambda o: o["best_ratio"] >= 0.8),
        "ratio_median": sorted(o["best_ratio"] for o in out)[n // 2],
        "jaccard>=0.8": frac(lambda o: o["best_jaccard"] >= 0.8),
        "masked_template_in_train": frac(lambda o: o["masked_template_in_train"]),
        "masked_template_and_struct_in_train": frac(lambda o: o["masked_template_and_struct_in_train"]),
        "gold_str_values": sum(o["str_values"] for o in out),
        "gold_str_values_seen_in_train_queries": sum(o["str_values_in_train_queries"] for o in out),
        "system_prompts_shared": len({g["system"] for g in gold} & {r["system"] for r in train}),
        "gold_system_prompts": len({g["system"] for g in gold})}
json.dump({"summary": summ, "rows": out}, open(os.path.join(HERE, "r2e_overlap.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1))
for o in sorted(out, key=lambda o: -o["best_ratio"])[:6]: print(o["best_ratio"], "|", o["query"], "|", o["best_train"])
