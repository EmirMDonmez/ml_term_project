"""Round 5 primary statistics (r5_prereg.md): same tests as round 4 (r4e_stats.compare), per S, plus Holm.

  per S: diffusion exact, comparator exact, ratio of means, paired difference (95% paired percentile bootstrap,
  B=10,000, numpy default_rng seed 0), point-estimate bar pass (diffusion >= 0.9 x comparator), one-sided
  non-inferiority bootstrap p at 0.9 (x_i = d_i - 0.9 a_i), Holm over the S values, one-sided exact McNemar
  (H1: AR better).
usage: r5e_primary_stats.py --ar AR.json --diff S1=DIFF_S1.json --diff S2=DIFF_S2.json --out r5_primary.json
"""
import argparse
import hashlib
import json
import os

from r4e_stats import compare
from r3_common import HERE


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", required=True)
    ap.add_argument("--diff", action="append", required=True, help="NAME=EVAL_JSON")
    ap.add_argument("--prereg", default="r5_prereg.md")
    ap.add_argument("--out", default="r5_primary.json")
    a = ap.parse_args()
    os.chdir(HERE)
    res = {}
    for x in a.diff:
        n, f = x.split("=", 1)
        res[n] = compare(f, a.ar, bar=0.9)
    adj = holm([res[n]["noninf_p_one_sided"] for n in res])
    for n, p in zip(res, adj):
        res[n]["noninf_p_holm"] = p
        res[n]["verdict"] = "PASS" if res[n]["pass_point"] else "FAIL"
    out = {"results": res, "prereg": a.prereg,
           "prereg_sha256": hashlib.sha256(open(a.prereg, "rb").read()).hexdigest() if os.path.exists(a.prereg) else None}
    json.dump(out, open(a.out, "w"), indent=1)
    for n, r in res.items():
        print(f"{n}: diff {r['diff_exact']:.3f} {r['diff_exact_ci']} AR {r['ar_exact']:.3f} ratio {r['ratio']:.3f} "
              f"{r['ratio_ci']} paired {r['paired_diff']:+.3f} {r['paired_diff_ci']} ({r['only_diffusion_right']}/"
              f"{r['only_ar_right']}) noninf p {r['noninf_p_one_sided']:.4f} holm {r['noninf_p_holm']:.4f} "
              f"McNemar {r['mcnemar_p_one_sided_ar_better']:.2e} -> {r['verdict']}")


if __name__ == "__main__":
    main()
