"""Round 3: engine-calibrated decode cost per row for r3_eval outputs and constrained-AR outputs.

Uses task B's measured C(k) (engine_timing.json, runs[RUN][CLOCK]['costs']['C_ms'], k in
{1,2,4,8,16,18,24,32,56}; linear interpolation between measured k, linear extrapolation above 56
with the 32->56 slope).  Prompt prefill is shared and excluded on both sides; grammar cost assumed
native (~0) on both sides (the measured Python grammar ms/row is reported separately by r3_eval).

  diffusion row cost  = sum over the row's forwards of C(L_b)      (r3_eval rows: forwards, L_b)
  constrained AR row  = sum over its forward chunks after the prefill of C(chunk)  (r2e_constrained_ar
                        rows: 'chunks' list, first entry = prefill chunk incl. BOS+prompt -> excluded,
                        except its forced leading tokens, charged as C(chunk0 - prompt_len) when > 0)
usage: r3_cost.py --run t1b --clock cpu --ar eval_r3e_car_r2_ar8_heldout_SNone.json eval_r3_<tag>_S1.json ...
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def c_of(Cms):
    ks = sorted(int(k) for k in Cms)
    vs = [Cms[str(k)] for k in ks]

    def C(k):
        if k <= 0:
            return 0.0
        if k <= ks[0]:
            return vs[0]
        for (k0, v0), (k1, v1) in zip(zip(ks, vs), zip(ks[1:], vs[1:])):
            if k <= k1:
                return v0 + (v1 - v0) * (k - k0) / (k1 - k0)
        return vs[-1] + (vs[-1] - vs[-2]) * (k - ks[-1]) / (ks[-1] - ks[-2])
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="t1b")
    ap.add_argument("--clock", default="cpu")
    ap.add_argument("--ar", default=None, help="constrained-AR eval json (r2e_constrained_ar output)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    C = c_of(json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"][a.run][a.clock]["costs"]["C_ms"])
    ar_ms, ar_ids = None, None
    if a.ar:
        rows = json.load(open(a.ar))["rows"]
        per = []
        for r in rows:
            ch = r["chunks"]
            lead = ch[0] - r["prompt_len"]
            per.append((C(lead) if lead > 0 else 0.0) + sum(C(k) for k in ch[1:]))
        ar_ms = sum(per) / len(per)
        ar_exact = sum(r["exact"] for r in rows) / len(rows)
        ar_ids = {r["id"]: (p, r["exact"]) for r, p in zip(rows, per)}
        print(f"constrained AR {os.path.basename(a.ar)}: exact {ar_exact:.3f} engine {a.run}/{a.clock} {ar_ms:.1f} ms/row "
              f"(fwd/row {sum(r['forwards'] for r in rows) / len(rows):.2f})")
    print("| file | S | exact | fwd/row | pos/row | engine ms/row | speedup vs constrained AR | exact / AR exact | paired rows |")
    print("|---|---|---|---|---|---|---|---|---|")
    for f in a.files:
        d = json.load(open(f))
        s, rows = d["summary"], d["rows"]
        ms = sum(sum([C(r["L_b"])] * r["forwards"]) for r in rows) / len(rows)
        sp = f"{ar_ms / ms:.2f}" if ar_ms else "–"
        rel, npair = "–", "–"
        if ar_ids:
            pair = [r for r in rows if r["id"] in ar_ids]
            if pair:
                ae = sum(ar_ids[r["id"]][1] for r in pair) / len(pair)
                de = sum(r["exact"] for r in pair) / len(pair)
                rel, npair = (f"{de / ae:.3f}" if ae else "–"), str(len(pair))
        print(f"| {os.path.basename(f)} | {s['S']} | {s['exact']:.3f} | {s['forwards_row_mean']:.2f} | "
              f"{s['positions_row_mean']:.1f} | {ms:.1f} | {sp} | {rel} | {npair} |")


if __name__ == "__main__":
    main()
