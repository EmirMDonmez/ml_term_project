"""Error decomposition of an r3_eval per-row file (first failing stage, in order):
length head too short (L_b < true len) -> plan refusal wrong -> names wrong -> struct (keys) wrong -> values wrong."""
import json, sys
from collections import Counter
for f in sys.argv[1:]:
    rows = json.load(open(f))["rows"]
    c = Counter()
    for r in rows:
        p = r["plan_ok"]
        if r["exact"]:
            k = "exact"
        elif r["L_b"] < r["true_len"]:
            k = "L_b < true length (block too short)"
        elif not p["refusal"]:
            k = "refusal-vs-call wrong"
        elif not p["names"]:
            k = "tool names wrong"
        elif not p["struct"]:
            k = "#calls / key set wrong"
        else:
            k = "structure right, a value wrong"
        c[k] += 1
    short = [r for r in rows if r["L_b"] < r["true_len"]]
    ref_gold = [r for r in rows if not r["gold"]]
    print(f"{f}: n={len(rows)} " + "; ".join(f"{k}: {v}" for k, v in c.most_common()))
    print(f"   short-block rows: {len(short)}, of which gold refusal {sum(1 for r in short if not r['gold'])}, exact {sum(r['exact'] for r in short)}; "
          f"0-fwd rows (L_b=5 -> []) {sum(r['forwards']==0 for r in rows)}, of which gold is a call: {sum(1 for r in rows if r['forwards']==0 and r['gold'])}; "
          f"gold refusals {len(ref_gold)}, predicted [] on them {sum(1 for r in ref_gold if r['exact'])}")
