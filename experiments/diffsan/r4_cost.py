"""Round 4: engine-calibrated decode cost of r4_eval outputs (r3_cost.py conventions: task B's C(k)
from engine_timing.json, prefill excluded on both sides, grammar assumed native).
  diffusion row = C(L_b) for the plan forward + (forwards-1) * C(L_fill) for the fill forwards
                  (L_fill = fill canvas; == L_b except the hybrid layout); 0 for 0-forward rows.
  constrained AR row = r3_cost (chunks after the prefill + forced leading tokens).
usage: r4_cost.py --run t1b --clock cpu --ar eval_r3a_car_r2_ar8_heldout_SNone.json eval_r4_<tag>_S1.json ..."""
import argparse, json, os
from r3_cost import c_of, HERE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="t1b")
    ap.add_argument("--clock", default="cpu")
    ap.add_argument("--ar", default=None)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    C = c_of(json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"][a.run][a.clock]["costs"]["C_ms"])
    ar = {}
    if a.ar:
        for r in json.load(open(a.ar))["rows"]:
            ch = r["chunks"]
            lead = ch[0] - r["prompt_len"]
            ar[r["id"]] = ((C(lead) if lead > 0 else 0.0) + sum(C(k) for k in ch[1:]), r["exact"])
    print(f"| file | S | exact | fwd/row | engine {a.run}/{a.clock} ms/row | constrained AR ms/row (same rows) | speedup | exact / AR exact (same rows) |")
    print("|---|---|---|---|---|---|---|---|")
    for f in a.files:
        d = json.load(open(f))
        s, rows = d["summary"], d["rows"]
        per = [(C(r["L_b"]) + (r["forwards"] - 1) * C(r.get("L_fill", r["L_b"]))) if r["forwards"] else 0.0 for r in rows]
        ms = sum(per) / len(per)
        pair = [r for r in rows if r["id"] in ar]
        if pair:
            am = sum(ar[r["id"]][0] for r in pair) / len(pair)
            ae = sum(ar[r["id"]][1] for r in pair) / len(pair)
            de = sum(r["exact"] for r in pair) / len(pair)
            extra = f"{am:.1f} | {am / ms:.2f} | {de / ae:.3f} ({de:.3f}/{ae:.3f}, n={len(pair)})"
        else:
            extra = "– | – | –"
        print(f"| {os.path.basename(f)} | {s['S']} | {s['exact']:.3f} | {s['forwards_row_mean']:.2f} | {ms:.1f} | {extra} |")


if __name__ == "__main__":
    main()
