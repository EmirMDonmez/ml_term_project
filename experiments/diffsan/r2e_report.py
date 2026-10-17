"""Round 2 task E: corrected comparison tables (per-row eval JSONs -> markdown).

Adds (i) the constrained-AR arm (r2e_constrained_ar.py), (ii) accuracy on the gold rows whose
value-masked query template does NOT occur in train and whose best train-query difflib ratio
< 0.8 ("clean", from r2e_overlap.json), (iii) paired exact-match differences with a bootstrap CI."""
import json, os, random, glob
HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(os.path.join(HERE, p)))
ov = {o["id"]: o for o in J("r2e_overlap.json")["rows"]}
clean = {i for i, o in ov.items() if not o["masked_template_in_train"] and o["best_ratio"] < 0.8}
def load(f):
    if not os.path.exists(os.path.join(HERE, f)):
        return None
    d = J(f); return d["summary"], {r["id"]: r for r in d["rows"]}
def grp(rows, pred):
    xs = [r["exact"] for r in rows.values() if pred(r)]
    return sum(xs) / max(1, len(xs)), len(xs)
CAT = {"positive": lambda r: r["cat"] == "positive", "parallel": lambda r: r["cat"] == "parallel",
       "refusal": lambda r: r["cat"] not in ("positive", "parallel")}
arms = [("AR cached free (control, r2d)", "eval_r2d_r2_ar8_gold_SNone.json"),
        ("AR cached free (task E re-run, same loop as constrained)", "eval_r2e_far_r2_ar8_gold_SNone.json"),
        ("AR cached + grammar, forced tokens skipped", "eval_r2e_car_r2_ar8_gold_SNone.json"),
        ("AR s1000 cached free", "eval_r2d_r2_ar8_s1000_gold_SNone.json"),
        ("AR s1000 + grammar, forced skipped", "eval_r2e_car_r2_ar8s1000_gold_SNone.json")]
for S in (1, 2, 4, 8, 16, 32, 56):
    arms.append((f"diff grammar no-defer S={S}", f"eval_r2d_r2_diff8_gold_gramnodefer_S{S}.json"))
for S, B in ((0, 1), (1, 2), (3, 4), (7, 8), (15, 16)):
    arms.append((f"diff skeleton budget {B}", f"eval_r2d_r2_diff8_gold_skel_S{S}.json"))
for S in (1, 4, 16):
    arms.append((f"diff grammar (defer) S={S}", f"eval_r2d_r2_diff8_gold_gram_S{S}.json"))
for S in (1, 4, 16):
    arms.append((f"diff none S={S}", f"eval_r2d_diff8_gold_none_S{S}.json"))
ctl = load("eval_r2e_car_r2_ar8_gold_SNone.json")
print(f"clean subset: {len(clean)}/192 rows (value-masked template not in train AND best difflib ratio < 0.8)\n")
print("| arm | fwd/row | exact | names | positive | parallel | refusal | exact clean | paired diff vs constrained AR [95% CI] |")
print("|---|---|---|---|---|---|---|---|---|")
rng = random.Random(0)
for name, f in arms:
    x = load(f)
    if x is None:
        continue
    s, rows = x
    fw = s.get("forwards_row_mean")
    cats = [f"{grp(rows, CAT[c])[0]:.3f}" for c in ("positive", "parallel", "refusal")]
    ec, nc = grp(rows, lambda r: r["id"] in clean)
    diff = ""
    if ctl is not None and f != "eval_r2e_car_r2_ar8_gold_SNone.json":
        ids = sorted(rows)
        d = [int(rows[i]["exact"]) - int(ctl[1][i]["exact"]) for i in ids]
        bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
        diff = f"{sum(d)/len(d):+.3f} [{bs[50]:+.3f}, {bs[1949]:+.3f}]"
    print(f"| {name} | {fw:.2f} | {s['exact']:.3f} | {s['names']:.3f} | {' | '.join(cats)} | {ec:.3f} (n={nc}) | {diff} |")
