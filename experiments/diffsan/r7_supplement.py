"""Round 7 supplement (r7_ar6e_rule.md and the audit of 2026-12-02).  Reads eval files only, loads no model.

  select    AR6e = the ckpt/r6_ar6e_sN.pt with the most rows right on heldout_clean + heldout_fresh (earlier step on a
            tie) -> r7_ar6e_selected.json
  verdict   on --tag (r7p = heldout_fresh4): A*+ and the H7 bars against it; H7c-5 (b) on call rows only; every arm
            with an empty output on a refusal row counted as a refusal -> r7_supplement.json
  selftest  the rules on synthetic rows
usage: r7_supplement.py select | verdict [--dir .] [--tag r7p] | selftest
"""
import argparse
import glob
import hashlib
import json
import os

import r4e_stats as ST

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = (250, 500, 1000, 1500, 2000)
DEV = ("heldout_clean", "heldout_fresh")
EMPTY = "<tool_call></tool_call>"                       # r6_decode.FAILED: a pointer arm's failed render
SLACK = 0.05                                            # r6_report.SLACK


def rows(d, tag, name):
    return {r["id"]: r for r in json.load(open(os.path.join(d, f"eval_r7_{tag}_{name}.json")))["rows"]}


def right(R, call=False):
    return sum(bool(r["exact"]) for r in R.values() if r["gold"] or not call)


def pick_step(counts):
    """{step: rows right} -> the step with the most rows right, the earlier one on a tie."""
    return min(counts, key=lambda s: (-counts[s], s))


def astar_plus(n6, n2, ne):
    """r7_selection_rule.md 5 (AR6 on a tie), then r7_ar6e_rule.md (A* on a tie) -> (A*, A*+)."""
    a = "ar6" if n6 >= n2 else "r2_ar8"
    return a, "ar6e" if ne > max(n6, n2) else a


def bar(arm, ar, call=False):
    """The registered integer rule (10 x right >= 9 x right of the AR) with the paired statistics of r4e_stats."""
    assert set(arm) == set(ar), "arm and AR cover different rows"
    ids = sorted(i for i in ar if ar[i]["gold"] or not call)
    d, a = [int(bool(arm[i]["exact"])) for i in ids], [int(bool(ar[i]["exact"])) for i in ids]
    s = ST.paired(d, a)
    return {"rows": len(ids), "arm_right": sum(d), "ar_right": sum(a), "pass": 10 * sum(d) >= 9 * sum(a),
            "ratio": s["ratio"], "ratio_ci": s["ratio_ci"], "noninf_p_one_sided_unadjusted": s["noninf_p_one_sided"]}


def h7c5b_call(m4, m4p):
    """H7c-5 (b) without the refusal rows (M4 and M4P are identical there, which shrinks the difference and its CI)."""
    ids = sorted(i for i, r in m4.items() if r["gold"] and r.get("m3_reachable", True) and not r.get("fmt_slot"))
    s = ST.paired([int(bool(m4[i]["exact"])) for i in ids], [int(bool(m4p[i]["exact"])) for i in ids])
    lo, hi = s["paired_diff_ci"]
    v = "holds" if s["paired_diff"] >= 0 and lo >= -SLACK else "fails" if hi < 0 else "inconclusive"
    return {"rows": len(ids), "diff": s["paired_diff"], "ci": [lo, hi], "verdict": v}


def empty_as_refusal(R):
    """Sensitivity: an empty output on a refusal row counted right (the upstream engine harness reads it as [])."""
    n = sum(r["text"].strip() == EMPTY and not r["gold"] and not r["exact"] for r in R.values())
    return {"right": right(R), "empty_on_refusal_rows": n, "right_if_counted": right(R) + n}


def select(d):
    dev = {s: [right(rows(d, f"r7z_{x}", f"ar6e_s{s}")) for x in DEV] for s in STEPS}
    step = pick_step({s: sum(v) for s, v in dev.items()})
    ck = f"ckpt/r6_ar6e_s{step}.pt"
    out = {"ckpt": ck, "step": step, "sha256": hashlib.sha256(open(os.path.join(HERE, ck), "rb").read()).hexdigest(),
           "dev_right_hc_hf": {str(s): v for s, v in dev.items()},
           "reference_dev_right_hc_hf": {n: [right(rows(d, f"r7z_{x}", n)) for x in DEV] for n in ("r2_ar8", "ar6")},
           "rule": "r7_ar6e_rule.md"}
    return out


def verdict(d, tag):
    R = {n: rows(d, tag, n) for n in ("ar6", "r2_ar8", "ar6e", "m4", "m5")}
    a, ap = astar_plus(right(R["ar6"]), right(R["r2_ar8"]), right(R["ar6e"]))
    out = {"tag": tag, "right": {n: [right(R[n]), right(R[n], True)] for n in R}, "A*": a, "A*+": ap,
           "bars": {f"{arm} vs {c}{' call rows' if call else ''}": bar(R[arm], R[c], call)
                    for arm in ("m4", "m5") for c in dict.fromkeys((a, ap, "ar6e")) for call in (False, True)}}
    out["headline_differs"] = sorted(k for k, v in out["bars"].items() if f"vs {ap}" in k and a != ap
                                     and v["pass"] != out["bars"][k.replace(f"vs {ap}", f"vs {a}")]["pass"])
    p = os.path.join(d, f"eval_r7_{tag}_m4p.json")
    out["H7c-5b call rows only"] = h7c5b_call(R["m4"], rows(d, tag, "m4p")) if os.path.exists(p) else "missing: m4p"
    n = len(R["ar6"])
    out["empty_as_refusal"] = {}
    for f in sorted(glob.glob(os.path.join(d, f"eval_r7_{tag}_*.json"))):
        X = json.load(open(f))["rows"]
        if len(X) == n and all("text" in r for r in X):
            out["empty_as_refusal"][os.path.basename(f)[len(f"eval_r7_{tag}_"):-5]] = empty_as_refusal({r["id"]: r for r in X})
    return out


def selftest():
    mk = lambda ex, gold=None: {i: {"exact": i < ex, "gold": (gold or (lambda j: [1]))(i), "text": ""} for i in range(300)}  # noqa: E731
    assert pick_step({250: 410, 500: 420, 1000: 420}) == 500
    assert astar_plus(150, 150, 150) == ("ar6", "ar6") and astar_plus(150, 151, 151) == ("r2_ar8", "r2_ar8")
    assert astar_plus(150, 151, 152) == ("r2_ar8", "ar6e")
    assert bar(mk(126), mk(140))["pass"] and not bar(mk(125), mk(140))["pass"]
    half = lambda j: [1] if j % 2 else []               # noqa: E731
    b = bar(mk(100, half), mk(100, half), call=True)
    assert b["rows"] == 150 and b["arm_right"] == 50 and b["pass"]
    assert raises_assert(lambda: bar({0: {"exact": 1, "gold": []}}, mk(3)))
    m4, m4p = mk(120), mk(100)
    assert h7c5b_call(m4, m4p)["verdict"] == "holds" and h7c5b_call(m4p, m4)["verdict"] == "fails"
    assert h7c5b_call(mk(120, half), mk(100, half))["rows"] == 150
    e = {0: {"exact": False, "gold": [], "text": EMPTY}, 1: {"exact": False, "gold": [1], "text": EMPTY},
         2: {"exact": True, "gold": [], "text": "[]"}}
    assert empty_as_refusal(e) == {"right": 1, "empty_on_refusal_rows": 1, "right_if_counted": 2}
    print("r7_supplement selftest ok")


def raises_assert(f):
    try:
        f()
    except AssertionError:
        return True
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("select", "verdict", "selftest"))
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--tag", default="r7p")
    a = ap.parse_args()
    if a.mode == "selftest":
        selftest()
    else:
        out = select(a.dir) if a.mode == "select" else verdict(a.dir, a.tag)
        path = os.path.join(a.dir, "r7_ar6e_selected.json" if a.mode == "select" else "r7_supplement.json")
        assert not os.path.exists(path), f"{path} exists: not overwritten"
        json.dump(out, open(path, "w"), indent=1)
        print(json.dumps(out, indent=1))
