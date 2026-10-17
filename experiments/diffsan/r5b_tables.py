"""Round 5 task B: dev tables of the r5 decoder configurations (eval_r5_<tag>_<config>.json from r5_dev.py).

Per config: exact, ratio vs equally-constrained AR (copy+range, same split) [paired bootstrap 95% CI],
rounds (forwards)/row, batch rows/row, positions/row, error stages, string anatomy, grammar ms/row, and
an engine-calibrated CPU estimate (engine_timing.json t1b/cpu C(k), prefill excluded both sides,
grammar native): diffusion row = batch_rows x C(L_b) (every canvas of a row has length L_b), AR row as
r4e_cost (C(leading forced) + sum C(chunk)).  The engine estimate is a positions-dominated model; it
is NOT the MPS (forward-dominated) cost, for which rounds/row is the unit (task D measures both).
usage: r5b_tables.py --tag r5b_final [--configs a,b,...]
"""
import argparse
import glob
import json
import os

import data as D
from r3_cost import c_of, HERE
from r4e_cost import prompt_lens

AR = {"heldout_clean": "eval_r4b_car_hc_copy_range_SNone.json", "heldout_fresh": "eval_r4e_car_fresh_copy_range_SNone.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r5b_final")
    ap.add_argument("--configs", default="")
    a = ap.parse_args()
    ET = json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"]
    C = c_of(ET["t1b"]["cpu"]["costs"]["C_ms"])
    tok = D.Tokenizer()
    for sp in ("heldout_fresh", "heldout_clean"):
        files = sorted(glob.glob(os.path.join(HERE, f"eval_r5_{a.tag}_{sp}_*.json")), key=os.path.getmtime)
        if not files:
            continue
        plen = prompt_lens(sp, tok)
        ar_rows = {r["id"]: r for r in json.load(open(os.path.join(HERE, AR[sp])))["rows"]}
        arc = []
        for i, r in ar_rows.items():
            ch = r["chunks"]
            lead = ch[0] - plen[i]
            arc.append((C(lead) if lead > 0 else 0.0) + sum(C(k) for k in ch[1:]))
        ar_ms = sum(arc) / len(arc)
        ar_ex = sum(r["exact"] for r in ar_rows.values()) / len(ar_rows)
        print(f"\n### {sp} (300 rows; constrained AR copy+range {ar_ex:.3f}, {sum(r['forwards'] for r in ar_rows.values()) / len(ar_rows) - 1:.2f} "
              f"decode fwd/row, engine t1b/cpu {ar_ms:.1f} ms/row)\n")
        print("| config | exact | ratio vs AR [95% CI] (only diff / only AR) | rounds/row | batch rows/row | positions/row | "
              "engine t1b/cpu ms/row (speedup vs AR) | ref-vs-call / names / keys / value wrong | str trunc / longer / other, num | grammar ms/row |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        want = [x for x in a.configs.split(",") if x]
        for f in files:
            d = json.load(open(f))
            s = d["summary"]
            if want and s["config"] not in want:
                continue
            ms = sum(r["batch_rows"] * C(r["L_b"]) for r in d["rows"] if r["batch_rows"]) / len(d["rows"])
            pa, st, sa = s["vs_ar_copy_range"], s["stages"], s["str_anatomy"]
            print(f"| {s['config']} | {s['exact']:.3f} | {pa['ratio']:.3f} [{pa['ratio_ci'][0]:.3f}, {pa['ratio_ci'][1]:.3f}] "
                  f"({pa['only_diff']}/{pa['only_ar']}) | {s['forwards_row']:.2f} | {s['batch_rows_row']:.2f} | "
                  f"{s['positions_row']:.1f} | {ms:.1f} ({ar_ms / ms:.2f}x) | {st.get('refusal-vs-call wrong', 0)} / "
                  f"{st.get('tool names wrong', 0)} / {st.get('#calls / key set wrong', 0)} / "
                  f"{st.get('structure right, a value wrong', 0)} | {sa.get('str_trunc', 0)} / {sa.get('str_longer', 0)} / "
                  f"{sa.get('str_other', 0)}, {sa.get('num_or_other', 0)} | {s['grammar_ms_row']:.1f} |")


if __name__ == "__main__":
    main()
