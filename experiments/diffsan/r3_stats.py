"""Round 3 stats helpers: bootstrap CI of exact, paired (arm - control) exact difference with bootstrap CI,
McNemar counts.  Seeded (random.Random(0)), 10000 resamples, percentile intervals."""
import json, os, random
HERE = os.path.dirname(os.path.abspath(__file__))


def load_rows(f):
    d = json.load(open(os.path.join(HERE, f)))
    return d["summary"], {r["id"]: r for r in d["rows"]}


def boot_ci(xs, B=10000, seed=0):
    rng = random.Random(seed); n = len(xs)
    bs = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def exact_ci(rows, ids=None):
    ids = ids or sorted(rows)
    xs = [int(rows[i]["exact"]) for i in ids]
    return sum(xs) / len(xs), boot_ci(xs)


def paired(rows, ctl, ids=None):
    ids = ids or sorted(set(rows) & set(ctl))
    d = [int(rows[i]["exact"]) - int(ctl[i]["exact"]) for i in ids]
    b = sum(1 for i in ids if rows[i]["exact"] and not ctl[i]["exact"])
    c = sum(1 for i in ids if ctl[i]["exact"] and not rows[i]["exact"])
    return {"n": len(ids), "diff": sum(d) / len(d), "ci95": boot_ci(d), "arm_only": b, "ctl_only": c}


def ratio_ci(rows, ctl, ids=None, B=10000, seed=0):
    """paired bootstrap of exact(arm)/exact(ctl)."""
    ids = ids or sorted(set(rows) & set(ctl))
    a = [int(rows[i]["exact"]) for i in ids]; c = [int(ctl[i]["exact"]) for i in ids]
    rng = random.Random(seed); n = len(ids); rs = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        sc = sum(c[j] for j in idx)
        rs.append(sum(a[j] for j in idx) / sc if sc else 0.0)
    rs.sort()
    return sum(a) / sum(c), (rs[int(0.025 * B)], rs[int(0.975 * B) - 1])


# ---- numpy versions (used by r3_report.py tables; r3_primary.json used the pure-Python ones above, same
#      definitions, different random streams -> CIs may differ in the 3rd decimal) ----
import numpy as _np


def _idx(n, B=10000, seed=0):
    return _np.random.default_rng(seed).integers(0, n, size=(B, n))


def np_exact_ci(rows, ids=None):
    ids = ids or sorted(rows)
    x = _np.array([int(rows[i]["exact"]) for i in ids], float)
    bs = x[_idx(len(x))].mean(1)
    return x.mean(), (float(_np.percentile(bs, 2.5)), float(_np.percentile(bs, 97.5)))


def np_paired(rows, ctl, ids=None):
    ids = ids or sorted(set(rows) & set(ctl))
    a = _np.array([int(rows[i]["exact"]) for i in ids], float); c = _np.array([int(ctl[i]["exact"]) for i in ids], float)
    d = a - c; bs = d[_idx(len(d))].mean(1)
    return {"n": len(ids), "diff": float(d.mean()), "ci95": (float(_np.percentile(bs, 2.5)), float(_np.percentile(bs, 97.5))),
            "arm_only": int(((a == 1) & (c == 0)).sum()), "ctl_only": int(((a == 0) & (c == 1)).sum())}


def np_ratio_ci(rows, ctl, ids=None):
    ids = ids or sorted(set(rows) & set(ctl))
    a = _np.array([int(rows[i]["exact"]) for i in ids], float); c = _np.array([int(ctl[i]["exact"]) for i in ids], float)
    I = _idx(len(ids)); sc = c[I].sum(1); sa = a[I].sum(1)
    r = _np.where(sc > 0, sa / _np.maximum(sc, 1), 0.0)
    return float(a.sum() / c.sum()) if c.sum() else float("nan"), (float(_np.percentile(r, 2.5)), float(_np.percentile(r, 97.5)))
