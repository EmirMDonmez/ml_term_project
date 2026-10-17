"""Round 4 task E: paired statistics of a diffusion eval file vs a constrained-AR eval file (r4_prereg.md).

  exact CIs, ratio of means CI, paired difference CI (10,000 paired bootstrap resamples, numpy seed 0),
  one-sided non-inferiority bootstrap test at margin 0.9 (x_i = d_i - 0.9 a_i, p = P*(mean x* <= 0)),
  one-sided exact McNemar (H1: AR better).
usage: r4e_stats.py DIFF.json AR.json [more DIFF.json ...]   (prints one JSON line per diffusion file)
"""
import json
import math
import sys

import numpy as np


def load_exact(path):
    rows = json.load(open(path))["rows"]
    return {r["id"]: int(bool(r["exact"])) for r in rows}


def binom_sf_one_sided(k, n):
    """P(X >= k), X ~ Bin(n, 1/2)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def paired(d, a, bar=0.9, B=10000, seed=0):
    d, a = np.asarray(d, float), np.asarray(a, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    dm, am = d[idx].mean(1), a[idx].mean(1)
    ratio = dm / np.where(am > 0, am, np.nan)
    diff = dm - am
    x = d - bar * a
    xm = x[idx].mean(1)
    only_d = int(((d == 1) & (a == 0)).sum())
    only_a = int(((d == 0) & (a == 1)).sum())
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {
        "n": n, "diff_exact": float(d.mean()), "ar_exact": float(a.mean()),
        "ratio": float(d.mean() / a.mean()) if a.mean() else None, "bar": bar,
        "pass_point": bool(d.mean() >= bar * a.mean()),
        "diff_exact_ci": q(dm), "ar_exact_ci": q(am), "ratio_ci": q(ratio),
        "paired_diff": float(d.mean() - a.mean()), "paired_diff_ci": q(diff),
        "only_diffusion_right": only_d, "only_ar_right": only_a,
        "noninf_stat_mean": float(x.mean()), "noninf_stat_ci": q(xm),
        "noninf_p_one_sided": float((xm <= 0).mean()),
        "mcnemar_p_one_sided_ar_better": binom_sf_one_sided(only_a, only_a + only_d),
        "bootstrap": {"B": B, "seed": seed, "method": "paired percentile, numpy default_rng"},
    }


def compare(diff_path, ar_path, **kw):
    dx, ax = load_exact(diff_path), load_exact(ar_path)
    ids = sorted(set(dx) & set(ax))
    assert len(ids) == len(dx) == len(ax), (len(ids), len(dx), len(ax))
    out = paired([dx[i] for i in ids], [ax[i] for i in ids], **kw)
    out.update({"diff_file": diff_path, "ar_file": ar_path})
    return out


if __name__ == "__main__":
    ar = sys.argv[2]
    for f in [sys.argv[1]] + sys.argv[3:]:
        print(json.dumps(compare(f, ar)))
