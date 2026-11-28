"""Round 7 report (r7_design.md 1, 5.4-5.6; rules frozen in r7_selection_rule.md 5-6): tables and the H7a-e
verdicts, applied mechanically.  Reads eval files only; loads no model.  r6_report.py is imported, not changed.

Inputs: <dir>/eval_r7_<tag>_<name>.json (r7_eval.py; m1_S2 = m1_S2_rr4-align-l2-smix-fa), override or add with
--file NAME=PATH (m4p_star, ar6_vr / r2_ar8_vr = the copy_range+vr ARs of r7_guarded.py).  Names: ALL7 (all rows),
OS7 (OS subset), osws_unif.  Optional: --split (data only: tools for the per-kind tables), --overlap (terciles),
--pool-tag / --pool-os-tag (existing round-6 fresh3 eval files, read only), --bench r5_bench_<tag>.json ...,
--seed NAME=PATH (M4 replicate seeds).

Rules
  A*          the AR with the higher exact on all rows among ar6 / r2_ar8 (AR6 on a tie; r6_report.stronger_ar),
              chosen ONCE on all rows and used for every bar: all-row bars, call-row co-bars, struct_acc, OS ratios.
  H7a / H7b   PASS iff 10 x right(arm) >= 9 x right(A*) on all rows (integer counts); four-way label from the paired
              bootstrap CI of the ratio; Holm over {m4, m5}.  H7a-call / H7b-call: the same on the call rows, own Holm;
              co-reported, cannot change the point verdict, fixes the wording (claim()).
  H7c         three-way rule (r6_report.quantity / three_way); a ratio against an AR carries a verdict only with the
              same oracle on both sides.  H7e: lift rule (CI of the paired difference excludes 0).
  floor       always refuse = refusal rows / n; printed in every section; an arm below it is flagged.
  bound7      with <dir>/r7_selected.json present, every heldout_fresh4 eval file (in a dry-run directory: every file)
              must have been decoded from the selected checkpoint (sha256) with the selected knob, or the report stops.
Refuses to overwrite --out / --json.
usage: r7_report.py --dir . --tag r7p --split heldout_fresh4 [--file ar6_vr=...] [--bench r5_bench_r7b_m4_cpu1.json ...]
                    [--out RESULTS_r7_tables.md] [--json r7_verdicts.json]
"""
import argparse
import json
import os
import sys

import numpy as np

import data as D
import r6_report as RP
from r4e_report import parse, stage
from r4e_stats import paired
from r5e_primary_stats import holm

HERE = os.path.dirname(os.path.abspath(__file__))
BAR, SLACK = 0.9, 0.05
ALL7 = ["ar6", "r2_ar8", "ar6_vr", "r2_ar8_vr", "m1_S1", "m1_S2", "m2", "m2_oco", "m3", "m3pruned", "m2p", "m2ptr",
        "m4", "m4w", "m4p", "m4p_star", "m4p_pruned", "m4poe", "m4k2", "m5", "m5_2f", "m5f", "m5f_oco", "x_m3_pad",
        "x_m3_pad_oco"]
OS7 = ["os_ar6", "os_r2_ar8", "osw_ar6", "osw_r2_ar8", "os_m4", "osh_m4", "osw_m4", "osws_m4", "os_m4p", "osws_m4p",
       "os_m5", "os_m5_2f", "os_m5f", "os_m5f_canon", "os_m2", "os_m2_canon", "osw_m2", "osw_m2_canon", "osws_m2",
       "os_m2p", "osw_m2p", "osws_m2p", "os_m3", "osws_m3", "os_m1", "osw_m1"]
FILE_NAME = {"m1_S2": "m1_S2_rr4-align-l2-smix-fa"}
SECONDARY = ["m4w", "m4p", "m4poe", "m4k2", "m5f", "m5_2f", "x_m3_pad"]            # A* bar + call-row co-verdict
SENSITIVITY = ["m4p_star", "m4p_pruned", "m3pruned", "m2_oco", "m5f_oco", "x_m3_pad_oco", "m2p", "m2ptr"]
OCO = {"m5f": "m5f_oco", "x_m3_pad": "x_m3_pad_oco", "m2": "m2_oco"}
FRESH3_AT_ON = tuple(f"heldout_fresh3_{n}" for n in ("0107", "0108", "0113", "0130"))   # errata 18
DEC_M4 = [(("holds", "holds", "holds"), "values"), (("holds", "holds", "fails"), "width"),
          (("holds", "fails", "any"), "fill"), (("fails", "any", "any"), "structure")]
DEC_M5 = [(("holds", "holds", "any"), "enough"), (("holds", "fails", "any"), "boundary"),
          (("fails", "holds", "any"), "structure"), (("fails", "fails", "any"), "both")]
ANSWER = {
    "values": "With structure and widths decided outside the canvas, one diffusion pass writes the values at the AR's "
              "level. Read H7a, H7a-call, H7c-5 (b), L8 and L9 with it: if M4 - M4P is not 'up', the pointer that set the "
              "widths would have done as well alone.",
    "width": "The width decision is still the cause, with a pointer too. Read L1, L2 and H7c-3w; which of joint training "
             "and the count readout mattered is not separated.",
    "fill": "The fill is below the AR when both know the string widths. Read L3 and L9: if L3 fails, joint training cost "
            "the fill; if it holds, the fill was never at the AR's level at equal information.",
    "structure": "End-to-end training from the diffusion checkpoint did not bring structure to the AR's level. Init, "
                 "damping and loss competition are not separated by this design.",
    "enough": "Fixed-width slots plus heads are enough. Read H7b and H7b-call with it.",
    "boundary": "The in-slot PAD boundary is the remaining cause. Read L7 (a second forward), L4 and L5.",
    "both": "Both structure and the PAD fill fail.",
}


# ============================================================================ loading
def _rows(path):
    return {r["id"]: r for r in json.load(open(path))["rows"]}


def load7(a):
    files = {}
    for n in ALL7 + OS7 + ["osws_unif"]:
        p = os.path.join(a.dir, f"eval_r7_{a.tag}_{FILE_NAME.get(n, n)}.json")
        if os.path.exists(p):
            files[n] = p
    for x in a.file:
        n, p = x.split("=", 1)
        files[n] = p if os.path.isabs(p) or os.path.exists(p) else os.path.join(a.dir, p)
    R = {n: _rows(p) for n, p in files.items()}
    return R, files, R.pop("osws_unif", None)


def load_fresh3(d, tag, os_tag):
    """Existing round-6 fresh3 eval files (read only; no model runs on fresh3 in round 7): the registered 300-row
    files and, for the OS arms, the audit's corrected-order files where they exist."""
    R = {}
    for n in ("ar6", "r2_ar8", "m1_S2", "m2", "m3", "os_ar6", "os_r2_ar8", "os_m2", "osw_m2", "os_m3"):
        for t in ((os_tag, tag) if n.startswith("os") else (tag,)):
            p = os.path.join(d, f"eval_r6_{t}_{FILE_NAME.get(n, n)}.json")
            if os.path.exists(p):
                R[n] = _rows(p)
                break
    return R


def bound7(files, sel):
    """Which checkpoint and knob an arm NAME stands for (finding of the 2026-11-27 review: r7_eval's guard admits any
    checkpoint hashed in the prereg, e.g. M4P*'s under the name m4, and either knob).  `sel` = r7_selected.json, which
    the prereg hashes.  Checked on every heldout_fresh4 eval file; in a dry-run directory (sel["smoke"]) on every file.
    The summary fields are r7_eval.write7's: ckpt_sha256 {argument: sha256}, and wsrc / score / k2 = the knob the arm
    was decoded with (None: the arm has none).  -> the names checked; a mismatch raises."""
    done = []
    for n, p in files.items():
        s = json.load(open(p)).get("summary") or {}
        if not (sel.get("smoke") or "fresh4" in str(s.get("split")).casefold()):
            continue
        cs = s.get("ckpt_sha256") or {}
        assert n not in ("m4", "m5") or f"{n}_ckpt" in cs, f"{p}: no ckpt_sha256 of {n}_ckpt in the summary"
        want = [(f, k, cs[f], (sel.get(k) or {}).get("sha256")) for f, k in
                (("m4_ckpt", "m4p_star" if n == "m4p_star" else "m4"), ("m5_ckpt", "m5"), ("m5f_heads", "m5f")) if f in cs]
        want += [(k, a, s[k], (sel.get(a) or {}).get(k)) for k, a in (("wsrc", "m4"), ("k2", "m4k2"), ("score", "m5"))
                 if s.get(k) is not None and (k != "score" or "m5_ckpt" in cs)]
        bad = [f"{f} is {got}, r7_selected.json [{k}] has {exp}" for f, k, got, exp in want if got != exp]
        assert not bad, f"{p} ({n}) is not the selected configuration: {bad}"
        if want:
            done.append(n)
    return done


# ============================================================================ rules
def four_way(passed, lo, hi):
    if passed:
        return "pass-holds" if lo >= BAR - SLACK else "pass-inconclusive"
    return "fails" if hi < BAR else "fail-inconclusive"


def sentence(x, lab, r, lo, hi, where):
    return {"pass-holds": f"{x} reaches 0.9 x the AR {where} (ratio {r:.3f}, CI [{lo:.3f}, {hi:.3f}]).",
            "pass-inconclusive": f"{x}'s point estimate clears the bar {where} ({r:.3f}), but the interval [{lo:.3f}, "
                                 f"{hi:.3f}] does not exclude a ratio below 0.85. At this n this is not evidence of "
                                 "non-inferiority.",
            "fail-inconclusive": f"{x}'s point estimate is below the bar {where} ({r:.3f}). The interval [{lo:.3f}, "
                                 f"{hi:.3f}] includes 0.9, so the test does not show that {x} is worse than 0.9 x the AR.",
            "fails": f"{x} is below 0.9 x the AR {where} ({r:.3f}, CI upper bound {hi:.3f})."}[lab]


def floor_of(R):
    """(refusal rows, n) of the all-row set: an arm that outputs [] everywhere is right on exactly those rows."""
    rows = next((R[n] for n in ("ar6", "r2_ar8", "m4", "m5", "m3") if n in R), None)
    if rows is None:
        return None
    return sum(not r["gold"] for r in rows.values()), len(rows)


def bar(R, arm, comp, call=False, ids=None):
    """The 0.9 x comparator bar of one arm on one fixed row set (all rows, or the call rows): point verdict on
    integer counts, four-way label, descriptive statistics (r4e_stats.paired)."""
    if comp is None or arm not in R or comp not in R:
        return {"arm": arm, "comparator": comp, "verdict": "missing", "label": "missing"}
    assert set(R[arm]) == set(R[comp]), ("row sets differ", arm, comp, len(R[arm]), len(R[comp]))
    ids = sorted(R[comp]) if ids is None else ids
    if call:
        ids = [i for i in ids if R[comp][i]["gold"]]
    d, a = RP.vec(R[arm], ids), RP.vec(R[comp], ids)
    s = paired(d, a, bar=BAR)
    ok = 10 * sum(d) >= 9 * sum(a)
    lo, hi = s["ratio_ci"]
    lab = four_way(ok, lo, hi)
    where = f"on the {len(ids)} call rows" if call else f"on all {len(ids)} rows"
    return {"arm": arm, "comparator": comp, "rows": "call" if call else "all", "n": len(ids), "right": sum(d),
            "right_ar": sum(a), "exact": s["diff_exact"], "ar_exact": s["ar_exact"], "ratio": s["ratio"], "ci": [lo, hi],
            "pass": ok, "verdict": "PASS" if ok else "FAIL", "label": lab, "paired_diff": s["paired_diff"],
            "paired_diff_ci": s["paired_diff_ci"], "noninf_p": s["noninf_p_one_sided"],
            "mcnemar_p": s["mcnemar_p_one_sided_ar_better"],
            "sentence": sentence(arm, lab, s["ratio"], lo, hi, where) if s["ratio"] is not None else ""}


def bars(R, arm, comp, comps):
    """All-row bar and call-row co-bar against A*, the same against the other comparators, and the flags."""
    out = {"all": bar(R, arm, comp), "call": bar(R, arm, comp, call=True), "vs": {}, "flags": []}
    for c in comps:
        if c != comp and c in R and arm in R and set(R[c]) == set(R[arm]):
            out["vs"][c] = {"all": bar(R, arm, c), "call": bar(R, arm, c, call=True)}
    if any(v[k]["label"] != out[k]["label"] for v in out["vs"].values() for k in ("all", "call")):
        out["flags"].append("comparator-sensitive")
    fl = floor_of(R)
    if fl and out["all"]["verdict"] != "missing" and out["all"]["right"] < fl[0]:
        out["flags"].append("below always-refuse")
    o = OCO.get(arm)
    if o in R and out["all"]["verdict"] != "missing":
        ob = {"all": bar(R, o, comp), "call": bar(R, o, comp, call=True)}
        out["oco"] = ob
        if any(ob[k]["label"] != out[k]["label"] for k in ("all", "call")):
            out["flags"].append("order-sensitive")
    return out


def primary7(R):
    comp = RP.stronger_ar(R)
    comps = [c for c in ("ar6", "r2_ar8", "ar6_vr", "r2_ar8_vr") if c in R]
    out = {"comparator": comp, "other": None if comp is None else ("r2_ar8" if comp == "ar6" else "ar6"), "results": {}}
    if comp is None:
        out["missing"] = [n for n in ("ar6", "r2_ar8") if n not in R]
        return out
    res = {m: dict(bars(R, m, comp, comps), hypothesis=h) for h, m in (("H7a", "m4"), ("H7b", "m5")) if m in R}
    for k in ("all", "call"):                                   # Holm over {m4, m5}, once per row set
        for m, p in zip(res, holm([res[m][k]["noninf_p"] for m in res])):
            res[m][k]["noninf_p_holm"] = p
    for m, r in res.items():                                    # without the 'invalid' category (descriptive)
        ids = [i for i in sorted(R[comp]) if R[comp][i].get("cat") != "invalid"]
        r["no_invalid"] = bar(R, m, comp, ids=ids)
    out["results"] = res
    return out


def quantity(R, name, d, a, kind, bar_, f="exact", ids=None, call_only=False):
    """r6_report.quantity (three-way rule).  Two arms on different row sets (a gold-structure PAD arm whose OS rows
    are not all in the PAD language, design 5.4) are compared on the intersection, and the cell says so."""
    cut = ids is None and d in R and a in R and set(R[d]) != set(R[a])
    q = RP.quantity(R, name, d, a, kind, bar_, f, sorted(set(R[d]) & set(R[a])) if cut else ids, call_only)
    if cut:
        q["flag"] = f"row sets differ ({len(R[d])} / {len(R[a])}): read on the {q.get('n', 0)} common rows"
    return q


def lift(R, name, d, a, f="exact", ids=None, call_only=False):
    """Lift rule: paired difference d - a with bar 0 and no slack: up iff CI lower > 0, down iff CI upper < 0."""
    q = quantity(R, name, d, a, "diff", 0.0, f, ids, call_only)
    if q["verdict"] != "missing":
        q["verdict"] = "up" if q["ci"][0] > 0 else "down" if q["ci"][1] < 0 else "unresolved"
        q["two_call"] = two_call(R, d, a)
    return q


def two_call(R, d, a):
    """exact of d and a on the reordered and on the same-order two-call rows (design 5.4; no interval)."""
    out = {}
    for key, want in (("reordered", True), ("same_order", False)):
        ids = [i for i in sorted(set(R[d]) & set(R[a])) if len(R[a][i]["gold"]) == 2 and bool(R[d][i].get("reordered")) == want]
        out[key] = {"n": len(ids), "d": sum(RP.vec(R[d], ids)), "a": sum(RP.vec(R[a], ids))}
    return out


def trunc_row(r):
    """A structure-right row with a truncated free string (r5_dev.str_anatomy's str_trunc, per row)."""
    if stage(r) != "structure right, a value wrong":
        return False
    got = {x["name"]: x["arguments"] for x in parse(r["text"])}
    return any(isinstance(gv, str) and isinstance(got[g["name"]][k], str) and D._fold(got[g["name"]][k]) != D._fold(gv)
               and got[g["name"]][k].casefold() in gv.casefold() for g in r["gold"] for k, gv in g["arguments"].items())


def set_b(R):
    """H7c-5 row set (b): M3-reachable rows without a format-string slot (data-defined row fields of r7_eval)."""
    return sorted(i for i, r in R["m4"].items() if r.get("m3_reachable", True) and not r.get("fmt_slot"))


def h7c(R, comp):
    """-> (Q with verdicts, C continuity numbers without a verdict, X the same quantities against the other AR)."""
    def qs(c):
        q = {"H7c-1/M4": quantity(R, f"H7c-1 struct M4 - {c} >= -0.05", "m4", c, "diff", -0.05, "struct"),
             "H7c-1/M5": quantity(R, f"H7c-1 struct M5 - {c} >= -0.05", "m5", c, "diff", -0.05, "struct"),
             "H7c-2'": quantity(R, f"H7c-2' M4|OSWs >= 0.9 x {c}|OSW (gold string widths on both sides)", "osws_m4",
                                   f"osw_{c}", "ratio", BAR),
             "H7c-3": quantity(R, f"H7c-3 M4|OS (pointer widths) >= 0.9 x {c}|OS", "os_m4", f"os_{c}", "ratio", BAR),
             "H7c-3w": quantity(R, f"H7c-3w M4W|OS (width head) >= 0.9 x {c}|OS", "osh_m4", f"os_{c}", "ratio", BAR),
             "H7c-4": quantity(R, f"H7c-4 M5|OS >= 0.9 x {c}|OS", "os_m5", f"os_{c}", "ratio", BAR)}
        return q
    if comp is None:
        return {}, {}, {}
    Q = qs(comp)
    Q["H7c-5a"] = quantity(R, "H7c-5 (a) M4 - M4P >= 0, all rows", "m4", "m4p", "diff", 0.0)
    Q["H7c-5b"] = quantity(R, "H7c-5 (b) M4 - M4P >= 0, M3-reachable rows without a format slot", "m4", "m4p", "diff",
                              0.0, ids=set_b(R) if "m4" in R else None) if "m4" in R and "m4p" in R else \
        {"name": "H7c-5 (b)", "verdict": "missing", "need": [x for x in ("m4", "m4p") if x not in R]}
    C_ = {"osw_m4/os": quantity(R, f"M4|OSW / {comp}|OS (round 6's H6c-3; unequal oracle)", "osw_m4", f"os_{comp}",
                                   "ratio", BAR),
          "osw_m4/osw": quantity(R, f"M4|OSW / {comp}|OSW (errata post hoc; unequal oracle)", "osw_m4", f"osw_{comp}",
                                    "ratio", BAR)}
    for q in C_.values():
        if q["verdict"] != "missing":
            q["verdict"] = "no verdict (unequal oracle)"
    other = "r2_ar8" if comp == "ar6" else "ar6"
    X = qs(other)
    for k, q in X.items():
        if q["verdict"] not in ("missing", Q[k]["verdict"]) and Q[k]["verdict"] != "missing":
            Q[k]["flag"] = "; ".join(x for x in (Q[k].get("flag"), f"comparator-sensitive ({other}: {q['verdict']})") if x)
    return Q, C_, X


def lifts(R):
    L = {"L1": lift(R, "L1 osh_m4 - os_m2 (end-to-end width head with a count readout vs the frozen round-6 one)", "osh_m4", "os_m2"),
         "L2": lift(R, "L2 os_m4 - osh_m4 (pointer vs width head as the width source; two-sided)", "os_m4", "osh_m4"),
         "L3": quantity(R, "L3 osw_m4 - osw_m2 >= -0.05 (did joint training erode the fill?)", "osw_m4", "osw_m2", "diff", -0.05),
         "L4": lift(R, "L4 os_m5 - os_m5f (does joint training improve the PAD fill?)", "os_m5", "os_m5f"),
         "L6": lift(R, "L6 m4k2 - m4 (the fill chooses between two widths)", "m4k2", "m4"),
         "L7": lift(R, "L7 m5_2f - m5 (a second forward with the PAD boundary visible)", "m5_2f", "m5"),
         "L8a": lift(R, "L8 m4 - m4w (pointer widths vs width head; two-sided)", "m4", "m4w"),
         "L8b": lift(R, "L8 m4 - m3 (vs the best zero-forward model; includes the head change)", "m4", "m3"),
         "L9": lift(R, "L9 osws_m4 - osws_m4p (fill vs pointer at the same gold string widths; two-sided)", "osws_m4", "osws_m4p")}
    T = {n: {i: dict(r, exact=trunc_row(r)) for i, r in R[n].items()} for n in ("os_m5", "os_m5f") if n in R}
    L["L5"] = lift(T, "L5 truncated-string rows, os_m5 - os_m5f (expected sign: negative)", "os_m5", "os_m5f")
    if L["L3"]["verdict"] != "missing":
        L["L3"]["two_call"] = two_call(R, "osw_m4", "osw_m2")
    return dict(sorted(L.items()))


def decide7(table, cols):
    keep = RP.DECISION
    RP.DECISION = table
    try:
        ans, why = RP.decide(cols)
    finally:
        RP.DECISION = keep
    return {"answer": ans, "text": ANSWER.get(ans, "inconclusive"), "why": why, "cols": list(cols)}


def value_path(R, Q):
    """Value-path condition V (design 1.3): H7c-3 holds, OR exact(M4) - exact(M4P) on the call rows has a 95% CI
    lower bound > 0.  -> (True | False | None when neither input is available, detail)."""
    h3 = Q.get("H7c-3", {}).get("verdict", "missing")
    q = quantity(R, "M4 - M4P on call rows", "m4", "m4p", "diff", 0.0, call_only=True)
    lo = q["ci"][0] if q["verdict"] != "missing" else None
    if h3 == "holds" or (lo is not None and lo > 0):
        return True, {"H7c-3": h3, "m4_minus_m4p_call_ci_lower": lo}
    return (None if h3 == "missing" and lo is None else False), {"H7c-3": h3, "m4_minus_m4p_call_ci_lower": lo}


def claim(model, b, V=None, k=None):
    """The wording of design 1.3 (first matching row).  b = bars(...) of m4 / m5; V only for M4."""
    a, c = b["all"], b["call"]
    if a["verdict"] == "missing":
        return {"kind": "missing", "text": f"{model}: missing"}
    r = f"{c['ratio']:.3f} ([{c['ci'][0]:.3f}, {c['ci'][1]:.3f}])" if c.get("ratio") is not None else "undefined"
    hp = (f" {model} clears its bars through its head and pointer decisions; the diffusion pass changes "
          f"{'an unknown share' if k is None else f'{k:.1%}'} of slots and does not beat the pointer.")
    if "below always-refuse" in b["flags"]:
        return {"kind": "below-floor", "text": f"{model} scores below an arm that refuses every request."}
    if not a["pass"]:
        return {"kind": "fail", "text": f"{model} does not reach 0.9 x the AR ({a['label']}; ratio {f3(a['ratio'])}); on "
                                        f"call rows it is at {r} ({c['label']})."}
    if not c["pass"]:
        return {"kind": "refusal-row pass",
                "text": f"{model} clears the all-row bar ({a['label']}). On the {c['n']} call rows it is at {r} of the AR; "
                        "the pass is carried by refusal decisions." + (hp if model == "M4" and not V else "")}
    if model == "M4" and not V:
        return {"kind": "head/pointer pass", "text": f"{model} clears both bars ({a['label']}; call rows {c['label']})." + hp
                + (" (V could not be evaluated: inputs missing.)" if V is None else "")}
    what = "A diffusion SAN reaches" if model == "M4" else "Fixed-width slots with structure heads reach"
    return {"kind": "pass", "text": f"{what} 0.9 x the AR on all rows ({a['label']}) and on call rows ({c['label']})."}


# ============================================================================ named quantities
def disagreement(rows):
    """Share of pointer-width slots where the fill's value differs from the pointer's (row field `slots`)."""
    s = [x for r in rows.values() for x in r.get("slots") or [] if x["src"] == "ptr"]
    return {"n": len(s), "rate": (sum(not x["agree"] for x in s) / len(s)) if s else None}


def same_width(rows, kinds=None):
    """Fill accuracy among same-width candidates against uniform choice (mean 1 / n_same), on the pointer-width
    slots of struct_ok rows whose chosen width is the gold width.  kinds=None pools every slot kind (the formula of
    design 1.1).  1 / n_same is the fill's chance level only where its choice set IS the pointer's candidate list:
    kinds=("copy", "literal").  On a number or e-mail slot the fill is free over the grammar's language and a number
    slot has one pointer candidate (baseline 1.0), so the pooled baseline is too high."""
    acc, uni = [], []
    for r in rows.values():
        if not RP.struct_ok(r) or not r["gold"]:
            continue
        got = {c["name"]: c["arguments"] for c in parse(r["text"]) or []}
        gold = {f"{c['name']}.{k}": v for c in r["gold"] for k, v in c["arguments"].items()}
        for x in r.get("slots") or []:
            if x["src"] == "ptr" and x["n_same"] and x["w"] == (r.get("gold_widths") or {}).get(x["slot"]) and \
                    (kinds is None or x["kind"] in kinds):
                t, k = x["slot"].split(".", 1)
                acc.append(k in got.get(t, {}) and D._fold(got[t][k]) == D._fold(gold[x["slot"]]))
                uni.append(1 / x["n_same"])
    return {"n": len(acc), "fill_acc": float(np.mean(acc)) if acc else None, "uniform": float(np.mean(uni)) if uni else None}


def t_width(R, tools):
    """Width accuracy by source on struct_ok call rows, per slot kind (row fields widths / gold_widths)."""
    kinds = ("string", "enum", "number", "format")
    L = ["| arm (width source) | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    src = {"m4": "pointer, selected wsrc", "m4_top": "pointer top", "m4_marg": "pointer marg", "m4w": "M4 width head",
           "m2": "M2 frozen width head", "os_m4": "pointer, gold structure", "osh_m4": "M4 width head, gold structure",
           "os_m2": "M2 frozen width head, gold structure"}
    for n, lab in src.items():
        if n not in R:
            continue
        acc = {k: [0, 0] for k in kinds}
        for i, r in R[n].items():
            if not r["gold"] or not RP.struct_ok(r) or not r.get("widths") or not r.get("gold_widths"):
                continue
            tl = {t["name"]: t["parameters"]["properties"] for t in tools[i]}
            for s, w in r["gold_widths"].items():
                t, k = s.split(".", 1)
                a = acc[RP.slot_kind(tl[t][k] or {})]
                a[1] += 1
                a[0] += r["widths"].get(s) == w
        L.append(f"| {n} ({lab}) | " + " | ".join(f"{a[0]}/{a[1]} = {a[0] / a[1]:.2f}" if a[1] else "-" for a in acc.values()) + " |")
    return L


# ============================================================================ pooled fresh3 + fresh4 (design 5.5)
def pooled_ratio(pairs, B=10000, seed=0):
    """Ratio of pooled means with a paired bootstrap STRATIFIED by set: every set is resampled within itself."""
    rng = np.random.default_rng(seed)
    dn = an = 0.0
    for d, a in pairs:
        d, a = np.asarray(d, float), np.asarray(a, float)
        idx = rng.integers(0, len(d), size=(B, len(d)))
        dn, an = dn + d[idx].sum(1), an + a[idx].sum(1)
    rd, ra = int(sum(sum(d) for d, _ in pairs)), int(sum(sum(a) for _, a in pairs))
    ratio = dn / np.where(an > 0, an, np.nan)
    lo, hi = float(np.nanpercentile(ratio, 2.5)), float(np.nanpercentile(ratio, 97.5))
    ok = 10 * rd >= 9 * ra
    return {"n": sum(len(d) for d, _ in pairs), "right": rd, "right_ar": ra, "ratio": rd / ra if ra else None,
            "ci": [lo, hi], "pass": ok, "label": four_way(ok, lo, hi)}


def pooled(sets, drop=()):
    """sets = [R of fresh3 files, R of fresh4 files]; comparator = the stronger AR on the POOLED rows (AR6 on a tie).
    drop: row ids left out (fresh3's four leading at / on rows)."""
    keep = lambda i: i not in drop  # noqa: E731
    if not all("ar6" in R and "r2_ar8" in R for R in sets):
        return {"missing": "ar6 / r2_ar8 in a set"}
    tot = {c: sum(sum(RP.vec(R[c], [i for i in sorted(R[c]) if keep(i)])) for R in sets) for c in ("ar6", "r2_ar8")}
    comp = "r2_ar8" if tot["r2_ar8"] > tot["ar6"] else "ar6"
    out = {"comparator": comp, "right": tot, "quantities": {}}

    def q(name, d, a, call=False):
        pairs = []
        for R in sets:
            if d not in R or a not in R:
                return
            ids = [i for i in sorted(set(R[d]) & set(R[a])) if keep(i) and (not call or R[a][i]["gold"])]
            pairs.append((RP.vec(R[d], ids), RP.vec(R[a], ids)))
        out["quantities"][name] = pooled_ratio(pairs)
    for m in ("m3", "m2", "m1_S2"):
        q(f"{m} / {comp}, all rows", m, comp)
        q(f"{m} / {comp}, call rows", m, comp, True)
    q("ar6 / r2_ar8, all rows", "ar6", "r2_ar8")
    for m in ("os_m2", "osw_m2", "os_m3"):
        q(f"{m} / os_{comp}, OS rows", m, f"os_{comp}")
    k = f"osw_m2 / os_{comp}, OS rows"                           # gold widths on the fill side only (design 1.6 b)
    if k in out["quantities"]:
        out["quantities"][k]["label"] = "no verdict (unequal oracle)"
    fl = [(sum(not r["gold"] for i, r in R[comp].items() if keep(i)), sum(keep(i) for i in R[comp])) for R in sets]
    out["always_refuse"] = sum(x for x, _ in fl) / sum(n for _, n in fl)
    return out


# ============================================================================ speed (design 5.6)
def speed(paths):
    """S1 decode-only, S2 prefill + decode, S3 engine + measured head / host ms (t1b/cpu; ms, ms_fl20, ms_fl8) per
    bench file and arm, from the r5_bench_<tag>.json r7_bench.py wrote.  Claim: CI lower bound > 1 (S3: for the
    least favourable logits variant)."""
    from r5_bench import boot_ratio
    out = []
    for p in paths:
        j = json.load(open(p))
        s, rows = j["summary"], j["rows"]
        ars = [n for n, d in s["arms"].items() if d.get("kind") == "ar"]
        for n, d in s["arms"].items():
            if d.get("kind") == "ar" or not ars or "speedup_vs_" + ars[0] not in s[n]:
                continue
            sp, ar = s[n]["speedup_vs_" + ars[0]], ars[0]
            s3 = {}
            for v in ("ms", "ms_fl20", "ms_fl8"):
                num = [r[ar]["engine"]["t1b/cpu"]["ms"] + r[ar]["decode_ms"] - r[ar]["forward_ms"] for r in rows]
                den = [r[n]["engine"]["t1b/cpu"][v] + r[n]["decode_ms"] - r[n]["forward_ms"] for r in rows]
                s3[v] = {"ratio": sum(num) / sum(den), "ci95": boot_ratio(num, den)}
            worst = min(s3.values(), key=lambda x: x["ci95"][0])
            shapes = [b * L for r in rows for b, L in r[n]["fwd_shapes"]]
            cpu1 = s["device"] == "cpu" and s["threads"] == 1
            e = {"file": os.path.basename(p), "tag": s["tag"], "device": s["device"], "threads": s["threads"], "arm": n,
                 "ar": ar, "rows": s["rows"], "S1": sp["decode_ms"], "S2": sp["prefill_decode_ms"], "S3": s3,
                 "S3_stored": sp["engine_head"]["t1b/cpu"], "fwd_row": s[n]["fwd_row"],
                 "loadavg": [s["loadavg_start"][0], s["loadavg_end"][0]], "verification": s.get("verification", {}),
                 "extrapolated_share": (sum(x > 56 for x in shapes) / len(shapes)) if shapes else 0.0, "notes": []}
            if cpu1:
                e["claims"] = {"S1": sp["decode_ms"]["ci95"][0] > 1, "S2": sp["prefill_decode_ms"]["ci95"][0] > 1,
                               "S3": worst["ci95"][0] > 1}
            if s["loadavg_start"][0] > 2.0:
                e["notes"].append("REPEAT: 1-minute load average at start above 2.0")
            if s["device"] == "mps" and s[n]["fwd_row"] == 0:
                e["notes"].append("AR on MPS against heads on CPU: not a speed-up")
            if e["extrapolated_share"]:
                e["notes"].append(f"{e['extrapolated_share']:.0%} of forwards have more than 56 positions: engine cost extrapolated")
            out.append(e)
    return out


# ============================================================================ tables
def f3(x):
    return "-" if x is None else f"{x:.3f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def t_quant(Q):
    """r6_report.t_quant with the '|' of names like M4|OS escaped (a table cell)."""
    return RP.t_quant({k: dict(q, name=q["name"].replace("|", "\\|")) for k, q in Q.items()})


def fallback(R, d="m4", a="m4p"):
    """H7c-5: the rows where M4 took a width from the width head because the pointer had no feasible candidate
    (row field slots[].src == 'head'), printed separately: ids, and right counts of M4 and M4P there."""
    ids = sorted(i for i, r in R[d].items() if any(x["src"] == "head" for x in r.get("slots") or []))
    return {"n": len(ids), "ids": ids, "right": sum(RP.vec(R[d], ids)),
            "right_ptr": sum(RP.vec(R[a], ids)) if a in R and set(ids) <= set(R[a]) else None}


def with_lists(fn, *args):
    """A list-driven r6_report table with the round-7 arm lists."""
    keep = RP.ALL_ARMS, RP.OS_ARMS
    RP.ALL_ARMS, RP.OS_ARMS = ALL7, OS7
    try:
        return fn(*args)
    finally:
        RP.ALL_ARMS, RP.OS_ARMS = keep


def floor_text(R):
    fl = floor_of(R)
    return "always refuse: (no all-row file loaded)" if fl is None else \
        f"always refuse: {fl[0]}/{fl[1]} = {fl[0] / fl[1]:.3f} on all rows, 0.000 on call rows, 1.000 on refusal rows"


def t_bars(named, with_holm=False):
    L = ["| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p" + (" | Holm" if with_holm else "")
         + " | flags |", "|---|---|---|---|---|---|---|---|---|" + ("---|" if with_holm else "") + "---|"]
    for h, b in named:
        for k in ("all", "call"):
            x = b[k]
            if x["verdict"] == "missing":
                L.append(f"| {h} | {x['arm']} | {k} | missing | | | | | |" + (" |" if with_holm else "") + " |")
                continue
            L.append(f"| {h}{'-call' if k == 'call' else ''} | {x['arm']} | {k} | {x['right']} / {x['n']} | {x['right_ar']} | "
                     f"{f3(x['ratio'])} {ci(x['ci'])} | **{x['verdict']}** | {x['label']} | {x['noninf_p']:.4f}"
                     + (f" | {x.get('noninf_p_holm', float('nan')):.4f}" if with_holm else "") + f" | {', '.join(b['flags'])} |")
    return L


def t_vs(named):
    L = ["| arm | comparator | all rows: ratio, label | call rows: ratio, label |", "|---|---|---|---|"]
    for _, b in named:
        for c, v in list(b["vs"].items()) + ([("oracle call order vs A*", b["oco"])] if "oco" in b else []):
            L.append(f"| {v['all']['arm']} | {c} | {f3(v['all']['ratio'])} {v['all']['label']} | "
                     f"{f3(v['call']['ratio'])} {v['call']['label']} |")
    return L


def t_os7(R, comp, U):
    L = [f"| arm | n | right | exact | / {comp}\\|OS [CI] | / {comp}\\|OSW [CI] | reordered 2-call | same-order 2-call |",
         "|---|---|---|---|---|---|---|---|"]
    L.append("| always refuse | - | 0 | 0.000 | 0.000 | 0.000 | 0 | 0 |")
    for n in OS7:
        if n not in R:
            continue
        ids = sorted(R[n])
        e, cells = RP.vec(R[n], ids), []
        for ref in (f"os_{comp}", f"osw_{comp}"):
            s = paired(e, RP.vec(R[ref], ids)) if ref in R and set(R[ref]) == set(ids) else None
            cells.append(f"{f3(s['ratio'])} {ci(s['ratio_ci'])}" if s else "-")
        tc = two_call(R, n, n)
        L.append(f"| {n} | {len(ids)} | {sum(e)} | {np.mean(e):.3f} | {cells[0]} | {cells[1]} | "
                 f"{tc['reordered']['d']}/{tc['reordered']['n']} | {tc['same_order']['d']}/{tc['same_order']['n']} |")
    if U:
        p = [r["p"] for r in U.values()]
        L.append(f"| osws_unif (expected, no model) | {len(p)} | {sum(p):.1f} | {np.mean(p):.3f} | - | - | - | - |")
    return L


def t_two(R):
    L = ["| arm | reordered 2-call rows | same-order 2-call rows |", "|---|---|---|", "| always refuse | 0 | 0 |"]
    for n in ALL7:
        if n in R:
            tc = two_call(R, n, n)
            L.append(f"| {n} | {tc['reordered']['d']}/{tc['reordered']['n']} | {tc['same_order']['d']}/{tc['same_order']['n']} |")
    return L


def t_lifts(L_):
    L = ["| lift | n | d | a | d - a | 95% CI | verdict | reordered 2-call (d, a of n) | same-order 2-call |",
         "|---|---|---|---|---|---|---|---|---|"]
    for q in L_.values():
        if q["verdict"] == "missing":
            L.append(f"| {q['name']} | - | - | - | - | - | missing {q['need']} | | |")
            continue
        tc = q.get("two_call")
        t = [f"{tc[k]['d']}, {tc[k]['a']} of {tc[k]['n']}" for k in ("reordered", "same_order")] if tc else ["-", "-"]
        L.append(f"| {q['name']} | {q['n']} | {q['d_mean']:.3f} | {q['a_mean']:.3f} | {q['point']:+.3f} | {ci(q['ci'])} | "
                 f"**{q['verdict']}** | {t[0]} | {t[1]} |")
    return L


def t_speed(S):
    L = ["| file | device | arm vs AR | fwd/row | S1 decode-only [CI] | S2 prefill + decode [CI] | S3 engine + head: ms / fl20 / "
         "fl8 [CI of the least favourable] | claims S1 S2 S3 (cpu1) | load avg start -> end | verify text, forwards | notes |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    r = lambda x: f"{x['ratio']:.2f}x {ci(x['ci95'])}" if x.get("ratio") is not None else "undefined"  # noqa: E731
    for e in S:
        worst = min(e["S3"].values(), key=lambda x: x["ci95"][0])
        v = e["verification"].get(e["arm"], {})
        cl = " ".join("yes" if e["claims"][k] else "no" for k in ("S1", "S2", "S3")) if "claims" in e else "-"
        L.append(f"| {e['file']} | {e['device']}{e['threads']} | {e['arm']} vs {e['ar']} | {e['fwd_row']:.2f} | {r(e['S1'])} | "
                 f"{r(e['S2'])} | {e['S3']['ms']['ratio']:.2f} / {e['S3']['ms_fl20']['ratio']:.2f} / "
                 f"{e['S3']['ms_fl8']['ratio']:.2f} {ci(worst['ci95'])} | {cl} | {e['loadavg'][0]:.1f} -> {e['loadavg'][1]:.1f} | "
                 f"{v.get('text_equal', '-')}/{v.get('rows', '-')}, {v.get('forwards_equal', '-')}/{v.get('rows', '-')} | "
                 f"{'; '.join(e['notes'])} |")
    return L


def seeds(R, files, comp):
    """M4 seed 0 (primary) + replicate seeds: spread of exact and of the ratio; seed-robust iff every seed gives the
    same H7a point verdict.  The primary result is seed 0 whatever the replicates show."""
    Rs = dict(R, **{n: _rows(p) for n, p in files.items()})
    bs = {n: {"all": bar(Rs, n, comp), "call": bar(Rs, n, comp, call=True)} for n in ["m4"] + list(files)}
    bs = {n: b for n, b in bs.items() if b["all"]["verdict"] != "missing"}
    sp = {k: {m: [round(fn([b[k][m] or 0.0 for b in bs.values()]), 4) for fn in (min, lambda x: float(np.mean(x)), max)]
              for m in ("exact", "ratio")} for k in ("all", "call")} if bs else {}      # an undefined ratio (A* right on no row) counts 0
    return {"bars": bs, "spread_min_mean_max": sp, "seed_robust": len(bs) >= 3 and len({b["all"]["pass"] for b in bs.values()}) == 1}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--tag", default="r7p")
    ap.add_argument("--file", action="append", default=[], help="NAME=PATH (overrides / adds the file of NAME)")
    ap.add_argument("--split", default="", help="data only: tools for the per-kind tables (no model is loaded)")
    ap.add_argument("--overlap", default="", help="r3a_overlap_<split>.json for the tercile table")
    ap.add_argument("--pool-dir", default=HERE)
    ap.add_argument("--pool-tag", default="", help="round-6 fresh3 tag of the 300-row files (r6p); '' = no pooled analysis")
    ap.add_argument("--pool-os-tag", default="r6fix", help="round-6 fresh3 tag of the corrected-order OS files")
    ap.add_argument("--bench", action="append", default=[], help="r5_bench_<tag>.json written by r7_bench.py")
    ap.add_argument("--seed", action="append", default=[], help="NAME=PATH: M4 replicate-seed eval file")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    for p in (a.out, a.json):
        assert not (p and os.path.exists(p)), f"{p} exists: results files are never overwritten"
    R, files, U = load7(a)
    selp = os.path.join(a.dir, "r7_selected.json")
    Bd = bound7(files, json.load(open(selp))) if os.path.exists(selp) else None
    tools = None
    if a.split:
        import r6_common as C
        tools = {r["id"]: r["tools"] for r in C.load_rows(a.split, D.Tokenizer())}
    P = primary7(R)
    comp, res = P["comparator"], P["results"]
    comps = [c for c in ("ar6", "r2_ar8", "ar6_vr", "r2_ar8_vr") if c in R]
    Q, Cn, X = h7c(R, comp)
    L_ = lifts(R)
    v = lambda k: Q.get(k, {}).get("verdict", "missing")  # noqa: E731
    Dd = {"M4": decide7(DEC_M4, (v("H7c-1/M4"), v("H7c-2'"), v("H7c-3"))), "M5": decide7(DEC_M5, (v("H7c-1/M5"), v("H7c-4"), "any"))}
    V, Vd = value_path(R, Q)
    dis = disagreement(R["m4"]) if "m4" in R else {"n": 0, "rate": None}
    Cl = {m.upper(): claim(m.upper(), res[m], V if m == "m4" else None, dis["rate"]) for m in ("m4", "m5") if m in res}
    H6 = bars(R, "m3", comp, comps)
    Sec = {m: bars(R, m, comp, comps) for m in SECONDARY}
    Sen = {m: bars(R, m, comp, comps) for m in SENSITIVITY if m in R}
    fl, ft = floor_of(R), floor_text(R)
    overall = ""
    if all(m in res and not res[m]["all"]["pass"] for m in ("m4", "m5")) and H6["all"]["verdict"] != "missing":
        overall = ("H7a and H7b both fail and M3 passes H7c-6 on all rows: the round-6 conclusion stands with the errata's "
                   "qualification (the working model is the pointer, it clears the bar through refusal rows, a diffusion pass "
                   "adds nothing on this task)." if H6["all"]["pass"] else
                   "H7a and H7b both fail and M3 fails H7c-6 on this set: the pooled estimate is the number to report and "
                   "round 6's pass is read as a marginal single-set result.")
    ext = [f"{m}: extended 8000-step run ({json.load(open(files[m]))['summary'].get(f'{m}_ckpt')}), a budget the ARs did not get"
           for m in ("m4", "m5") if m in files and f"r7_{m}x" in str(json.load(open(files[m]))["summary"].get(f"{m}_ckpt"))]
    md = [f"# Round 7 tables (tag {a.tag})", "", "Files: " + ", ".join(f"{n}={os.path.basename(p)}" for n, p in files.items()), "",
          "Checkpoint and knob of these files equal r7_selected.json: " + (", ".join(Bd) if Bd else "not checked (no r7_selected.json "
          "in --dir, or no heldout_fresh4 file)"), ""]

    def sec(title, lines):
        md.extend([f"## {title}", f"({ft})", *lines, ""])
    sec("Comparator", [f"A* = **{comp}** (the stronger of r2_ar8 = step 0 and AR6 s2000 on all rows, AR6 on a tie; chosen once, "
                       "used for every bar)." if comp else f"A* missing (needs ar6 and r2_ar8; not loaded: {P.get('missing')}): "
                       "every bar is **missing**.",
                       "Taking the maximum of two ARs that are within noise raises the bar by about 0.01 exact. Whether an AR "
                       "checkpoint between step 0 and step 2000 would beat r2_ar8 is untested.", *ext])
    sec("Primary (all rows)", with_lists(RP.t_primary, R)[:2]
        + ([f"| always refuse | {fl[1]} | {fl[0] / fl[1]:.3f} | | | | 0 |"] if fl else []) + with_lists(RP.t_primary, R)[2:])
    sec("H7a / H7b with the call-row co-verdicts (A* chosen on all rows; Holm over {m4, m5} per row set)",
        t_bars([(r["hypothesis"], r) for r in res.values()], True)
        + [f"- {r[k]['sentence']}" for r in res.values() for k in ("all", "call") if r[k].get("sentence")]
        + [f"- without the 'invalid' category: {m} {r['no_invalid']['right']}/{r['no_invalid']['n']} vs "
           f"{r['no_invalid']['right_ar']} ({r['no_invalid']['verdict']})" for m, r in res.items()]
        + ["", "Against the other comparators (a differing label is flagged comparator-sensitive):"]
        + t_vs([(None, r) for r in res.values()]))
    sec("What may be claimed (design 1.3)",
        [f"- value-path condition V: **{'met' if V else 'not evaluated' if V is None else 'not met'}** ({Vd}); slot "
         f"disagreement rate {f3(dis['rate'])} over {dis['n']} pointer-width slots"]
        + [f"- **{m}** ({c['kind']}): {c['text']}" for m, c in Cl.items()] + ([f"- {overall}"] if overall else []))
    sec("H7c (three-way rule; A* on both sides of every ratio)", t_quant(Q)
        + [f"- {k}: {q['flag']}" for k, q in Q.items() if q.get("flag")]
        + ["", "Continuity numbers without a verdict (the fill gets enum and number widths the AR automaton does not):"]
        + t_quant(Cn) + ["", "The same quantities against the other AR:"] + t_quant(X)
        + ["", "H7c-6 (M3 against A*; reference replication outside the Holm family):"] + t_bars([("H7c-6", H6)]))
    sec("Decision tables (design 1.4; first matching row)",
        [f"- **{k}**: {d['answer']} -- {d['text']} ({d['why']}; cells {d['cols']})" for k, d in Dd.items()])
    sec("H7e paired lifts (lift rule; L3 three-way with bar -0.05)",
        t_lifts(L_) + [f"- {k}: {q['flag']}" for k, q in L_.items() if q.get("flag")])
    sec("Secondary arms (bar 0.9 x A*, with the call-row co-verdict)", t_bars([(m, b) for m, b in Sec.items()])
        + ["", "Sensitivity rows (no bar of record; cannot change a verdict):"] + t_bars([(m, b) for m, b in Sen.items()])
        + ["", "Other comparators and oracle-call-order upper bounds:"]
        + t_vs([(None, b) for b in list(Sec.values()) + [H6] if b["all"]["verdict"] != "missing"]))
    if comp:
        sec(f"Call rows / refusal rows vs {comp}", with_lists(RP.t_callsplit, R, comp))
    sec("Oracle structure (OS subset) and equal-information controls", t_os7(R, comp, U))
    sec("Two-call rows, reordered vs same order", t_two(R))
    sec("Named quantities (no bar)",
        [f"- pointer / fill disagreement (M4): {f3(dis['rate'])} of {dis['n']} pointer-width slots"]
        + [f"- fill accuracy among same-width candidates ({n}): {f3(s['fill_acc'])} vs uniform {f3(s['uniform'])} over {s['n']} "
           f"slots (all slot kinds, design 1.1); copy and enum slots only: {f3(c['fill_acc'])} vs uniform {f3(c['uniform'])} over "
           f"{c['n']} slots (number and e-mail slots left out: there the fill chooses in the grammar's free language, not among "
           "the pointer's candidates, and 1 / candidates is not its chance level)"
           for n in ("m4", "os_m4") if n in R for s, c in [(same_width(R[n]), same_width(R[n], ("copy", "literal")))]]
        + [f"- fallback rows ({n}; a slot whose width came from the width head): {fb['n']}; right there {fb['right']} "
           f"({p}: {fb['right_ptr']}); ids {fb['ids']}" for n, p in (("m4", "m4p"), ("os_m4", "os_m4p")) if n in R
           for fb in [fallback(R, n, p)]])
    sec("Decomposition (a failed render is a CALL decision)", with_lists(RP.t_decomp, R))
    if tools:
        sec("Value accuracy per slot kind, gold structure", with_lists(RP.t_kind, R, tools))
        sec("Width accuracy by source (struct_ok call rows)", t_width(R, tools))
    if a.overlap:
        sec("Terciles by r3a best_ratio", with_lists(RP.t_tercile, R, a.overlap))
    Pool = None
    if a.pool_tag:
        R3 = load_fresh3(a.pool_dir, a.pool_tag, a.pool_os_tag)
        Pool = {"as scored": pooled([R3, R]), "without fresh3's four leading at / on rows": pooled([R3, R], FRESH3_AT_ON)}
        lines = []
        for k, p in Pool.items():
            lines += [f"**{k}** (comparator on the pooled rows: {p.get('comparator')}; always refuse {f3(p.get('always_refuse'))}; "
                      f"{p.get('missing', '')})", "| quantity | n | right | AR right | ratio [stratified CI] | label |", "|---|---|---|---|---|---|"]
            lines += [f"| {n} | {q['n']} | {q['right']} | {q['right_ar']} | {f3(q['ratio'])} {ci(q['ci'])} | {q['label']} |"
                      for n, q in p.get("quantities", {}).items()] + [""]
        sec("Pooled fresh3 + fresh4, reference arms only (fresh4 alone is the one-shot verdict; this is the estimate)", lines)
    S = speed(a.bench) if a.bench else None
    if S:
        sec("Speed, three accountings side by side (H7d; S1 is never quoted alone)", t_speed(S))
    Sd = None
    if a.seed:
        Sd = seeds(R, dict(x.split("=", 1) for x in a.seed), comp)
        sec("M4 seeds (seed 0 is the primary; replicates trained after the primary run)",
            [f"- {n}: all rows {b['all']['right']}/{b['all']['n']} ratio {f3(b['all']['ratio'])} {b['all']['verdict']}; call rows "
             f"ratio {f3(b['call']['ratio'])} {b['call']['verdict']}" for n, b in Sd["bars"].items()]
            + [f"- spread (min / mean / max): {Sd['spread_min_mean_max']}", f"- seed-robust: {Sd['seed_robust']}"])
    text = "\n".join(md) + "\n"
    if a.out:
        open(a.out, "w").write(text)
    print(text)
    out = {"files": files, "selected_config_checked": Bd, "always_refuse": fl, "primary": P, "claims": Cl, "value_path": {"V": V, **Vd}, "h7c": Q,
           "continuity": Cn, "h7c_other_ar": X, "h7c6": H6, "lifts": L_, "decisions": Dd, "overall": overall,
           "secondaries": Sec, "sensitivity": Sen, "disagreement": dis,
           "same_width": {n: {"all": same_width(R[n]), "copy_enum": same_width(R[n], ("copy", "literal"))} for n in ("m4", "os_m4") if n in R},
           "fallback": fallback(R) if "m4" in R else None, "pooled": Pool, "speed": S, "seeds": Sd,
           "unif": None if U is None else float(np.mean([r["p"] for r in U.values()]))}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
