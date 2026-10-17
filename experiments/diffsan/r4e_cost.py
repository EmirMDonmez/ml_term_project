"""Round 4 task E engine-calibrated decode cost (r4_prereg.md secondary 7a; r3_cost / r4_cost conventions).

C(k) from engine_timing.json (r3_cost.c_of: interpolation between measured k <= 56, linear extrapolation above).
  diffusion row       = C(L_b) [plan forward] + (forwards-1) x C(L_fill) [fill forwards]; 0 for 0-forward rows
  constrained AR row  = C(chunk0 - prompt_len) [forced leading tokens] + sum C(chunk) over chunks after the prefill
  full-logits variant = C'(L) = C(L) + (L-1) h p, p = (C(56)-C(18))/38, h = 0.069 (20L head share) / 0.17 (8L)
Prefill excluded on both sides; grammar assumed native.  prompt_len = 1 (BOS) + prompt tokens, from the rows.
usage: r4e_cost.py --ar AR.json --rows ROWS(jsonl|split) DIFF.json ...   (prints a markdown table; --json OUT)
"""
import argparse, json, os
import data as D
from r3_cost import c_of, HERE

RUNS = (("t1b", "cpu"), ("t2", "wall_p10"), ("t4native", "wall"))


def prompt_lens(spec, tok):
    if spec.endswith(".jsonl"):
        out = {}
        for l in open(spec):
            r = json.loads(l)
            out[r["id"]] = 1 + len(tok.encode(D.render_prompt(r["tools"], r["query"], r.get("system"))))
        return out
    from common import build_examples
    return {r["id"]: 1 + len(r["prompt_ids"]) for r in build_examples(spec, tok)}


def costs(diff_file, ar_file, plen):
    ET = json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"]
    ar_rows = {r["id"]: r for r in json.load(open(ar_file))["rows"]}
    d = json.load(open(diff_file))
    rows = d["rows"]
    out = {"file": os.path.basename(diff_file), "ar_file": os.path.basename(ar_file), "S": d["summary"]["S"],
           "exact": d["summary"]["exact"], "fwd_row": d["summary"]["forwards_row_mean"],
           "pos_row": d["summary"]["positions_row_mean"], "n": len(rows)}
    for run, clock in RUNS:
        C = c_of(ET[run][clock]["costs"]["C_ms"])
        p = (C(56) - C(18)) / 38.0
        e = {}
        for h, name in ((0.0, "ms_row"), (0.069, "ms_row_fl20"), (0.17, "ms_row_fl8")):
            Cx = (lambda L, h=h: C(L) + (L - 1) * h * p) if h else C
            per = [(Cx(r["L_b"]) + (r["forwards"] - 1) * Cx(r.get("L_fill", r["L_b"]))) if r["forwards"] else 0.0
                   for r in rows]
            e[name] = sum(per) / len(per)
        arc = []
        for r in rows:
            a = ar_rows[r["id"]]
            ch = a["chunks"]
            lead = ch[0] - plen[r["id"]]
            arc.append((C(lead) if lead > 0 else 0.0) + sum(C(k) for k in ch[1:]))
        e["ar_ms_row"] = sum(arc) / len(arc)
        for k in ("ms_row", "ms_row_fl20", "ms_row_fl8"):
            e["speedup" + k[6:]] = e["ar_ms_row"] / e[k] if e[k] else None
        out[f"{run}/{clock}"] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    plen = prompt_lens(a.rows, D.Tokenizer())
    res = [costs(f, a.ar, plen) for f in a.files]
    print(f"AR file: {a.ar}")
    print("| file | S | exact | fwd/row | pos/row | t1b/cpu diff ms | AR ms | speedup (full-logits 20L / 8L) | t2/wall_p10 speedup | t4native/wall speedup |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for o in res:
        t1, t2, t4 = o["t1b/cpu"], o["t2/wall_p10"], o["t4native/wall"]
        print(f"| {o['file']} | {o['S']} | {o['exact']:.3f} | {o['fwd_row']:.2f} | {o['pos_row']:.1f} | {t1['ms_row']:.1f} | "
              f"{t1['ar_ms_row']:.1f} | {t1['speedup']:.2f}x ({t1['speedup_fl20']:.2f} / {t1['speedup_fl8']:.2f}) | "
              f"{t2['speedup']:.2f}x | {t4['speedup']:.2f}x |")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
