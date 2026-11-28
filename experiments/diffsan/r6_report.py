"""Round 6 report (r6_design.md 1, 5.3-5.5): tables + the H6a-d verdicts, applied mechanically.

Inputs are eval files in the round-5 row format (id, exact, text, gold, ...): r6_eval.py outputs
(<dir>/eval_r6_<tag>_<arm>.json) and r4_constrained_ar.py outputs, mapped to report names:
  ar6 r2_ar8                   full constrained AR (copy_range), all rows
  os_ar6 os_r2_ar8             AR|OS (r6_eval --arms os_ar --ar-name ar6 | r2_ar8), OS subset
  m1_S1 m1_S2 m2 m3 m2p m2ptr m2lang m3pruned cross      all rows
  os_m1 osw_m1 os_m2 osw_m2 os_m2p os_m3                  OS subset
  fact_<src>_<fill>            factorial cells;  ar6_copy_appear, ar6_copy_range_vr   language secondaries
Defaults: <dir>/eval_r6_<tag>_<name>.json (m1_S2 = m1_S2_rr4-align-l2-smix-fa); override with --file NAME=PATH.

Rules (pre-registered, design 1 and Decisions D1):
  H6a / H6b  point verdict: exact(M) >= 0.9 x max(exact(AR6), exact(r2_ar8)); the stronger AR (AR6 on a tie) is
             also the comparator of the descriptive statistics (r4e_stats.paired, Holm over {M2, M3}).
  H6c        three-way rule on the paired bootstrap CI (r4e_stats.paired): holds = point clears the bar AND the
             CI lower bound clears bar - 0.05; fails = CI upper bound < bar; else inconclusive.  AR6 / AR6|OS are
             the comparators.  The decision table is read top to bottom, first match wins; a row that cannot
             be decided because a cell it needs is inconclusive (or missing) gives "inconclusive".
usage: r6_report.py --dir . --tag r6p [--file ar6=eval_r6p_ar6_fresh3_copy_range_SNone.json ...]
                    [--split heldout_fresh3] [--overlap r3a_overlap_heldout_fresh3.json] [--out RESULTS_r6_tables.md]
                    [--json r6_verdicts.json]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

import data as D

from r4e_report import stage, parse
from r4e_stats import paired
from r5_dev import str_anatomy
from r5e_primary_stats import holm

HERE = os.path.dirname(os.path.abspath(__file__))
BAR, SLACK = 0.9, 0.05
ALL_ARMS = ["ar6", "r2_ar8", "m1_S1", "m1_S2", "m2", "m3", "m2p", "m2ptr", "m2lang", "m3pruned", "cross"]
OS_ARMS = ["os_ar6", "os_r2_ar8", "os_m1", "osw_m1", "os_m2", "osw_m2", "os_m2p", "os_m3",
           "osw_ar6", "osws_m2", "osw_m2p"]                       # last three: errata, post hoc (r6_ERRATA.md)
SRCS, FILLS = ("m1", "m2", "m2ptr", "m3", "gold"), ("fill", "m2ptr", "m3")
FILE_NAME = {"m1_S2": "m1_S2_rr4-align-l2-smix-fa"}
DECISION = [  # (H6c-2, H6c-3 column, H6c-3w column) -> answer key, first match wins (design 1)
    (("holds", "holds", "holds"), "representation"),
    (("holds", "holds", "fails"), "width"),
    (("holds", "fails", "any"), "fill"),
    (("fails", "holds", "any"), "trunk"),
    (("fails", "fails", "any"), "both"),
]
ANSWER = {
    "representation": "The deficit came from the representation: the model fills values in one pass once structure "
                      "is decided outside the canvas.",
    "width": "Structure was fixable and the fill is adequate given widths; the remaining cause is the length/width "
             "decision, not diffusion.",
    "fill": "Structure was fixable; the value fill is the remaining cause.",
    "trunk": "The frozen prompt state does not carry the structure decision.",
    "both": "Both structure and fill fail: read the factorial cell by cell.",
}


# ============================================================================ loading
def load_all(a):
    files = {}
    names = ALL_ARMS + OS_ARMS + [f"fact_{s}_{f}" for s in SRCS for f in FILLS] + ["ar6_copy_appear", "ar6_copy_range_vr"]
    for n in names:
        p = os.path.join(a.dir, f"eval_r6_{a.tag}_{FILE_NAME.get(n, n)}.json")
        if os.path.exists(p):
            files[n] = p
    for x in a.file:
        n, p = x.split("=", 1)
        files[n] = p if os.path.isabs(p) or os.path.exists(p) else os.path.join(a.dir, p)
    return {n: {r["id"]: r for r in json.load(open(p))["rows"]} for n, p in files.items()}, files


def struct_ok(r):
    """r6_eval rows carry struct_ok (r6_eval.struct_ok_of: a right decoded structure whose values failed to render
    counts); r4 / r5 files fall back to r4e_report.stage."""
    return r["struct_ok"] if "struct_ok" in r else stage(r) in ("exact", "structure right, a value wrong")


def decisions6(rows):
    """r4e_report.decisions (refusal-vs-call: correct, false refusals, false calls) with a failed render counted as
    the CALL decision it is (errata): the heads chose a non-empty structure whose values could not be rendered.
    Rows without a decoded structure (AR, M1, rounds 4-5) keep the text rule (parse fail = no call)."""
    ok = fr = fc = 0
    for r in rows:
        pc = bool(r.get("structure")) if r.get("render_failed") else bool(parse(r["text"]))
        gc = bool(r["gold"])
        ok += pc == gc
        fr += gc and not pc
        fc += pc and not gc
    return ok, fr, fc


def vec(rows, ids, f="exact"):
    return [int(struct_ok(rows[i])) if f == "struct" else int(bool(rows[i]["exact"])) for i in ids]


# ============================================================================ rules
def three_way(point_ok, lo, hi, bar):
    if point_ok and lo >= bar - SLACK:
        return "holds"
    if hi < bar:
        return "fails"
    return "inconclusive"


def quantity(R, name, d, a, kind, bar, f="exact", ids=None, call_only=False):
    """One pre-registered quantity: kind 'ratio' (mean d >= bar x mean a) or 'diff' (mean d - mean a >= bar)."""
    if d not in R or a not in R:
        return {"name": name, "verdict": "missing", "need": [x for x in (d, a) if x not in R]}
    given = ids is not None                        # explicit subset (H6c-4); otherwise both arms must share rows
    assert given or set(R[d]) == set(R[a]), ("row sets differ", name, d, a, len(R[d]), len(R[a]))
    ids = ids if given else sorted(R[d])
    if call_only:
        ids = [i for i in ids if R[a][i]["gold"]]
    if not ids:
        return {"name": name, "verdict": "missing", "need": ["rows"]}
    s = paired(vec(R[d], ids, f), vec(R[a], ids, f), bar=BAR)
    if kind == "ratio":
        point, ci = s["ratio"], s["ratio_ci"]
        ok = s["diff_exact"] >= bar * s["ar_exact"]
    else:
        point, ci = s["paired_diff"], s["paired_diff_ci"]
        ok = point >= bar - 1e-12
    v = three_way(ok, ci[0], ci[1], bar)
    return {"name": name, "d": d, "a": a, "metric": f, "kind": kind, "bar": bar, "n": len(ids),
            "d_mean": s["diff_exact"], "a_mean": s["ar_exact"], "point": point, "ci": ci, "verdict": v}


def decide(cols):
    """cols: three verdicts (holds / fails / inconclusive / missing / 'any') -> (answer key | 'inconclusive', why)."""
    for need, ans in DECISION:
        mismatch = unknown = False
        for want, got in zip(need, cols):
            if want == "any" or got == want or got == "any":
                continue
            if got in ("holds", "fails"):
                mismatch = True
            else:
                unknown = True
        if mismatch:
            continue
        if unknown:
            return "inconclusive", f"first undecided row {need} rests on an inconclusive/missing cell {cols}"
        return ans, f"row {need}"
    raise AssertionError(cols)


def stronger_ar(R):
    """Decisions D1: the AR with the higher exact over all rows, AR6 on a tie.  None unless BOTH ARs are loaded
    (D1 needs both; a missing r2_ar8 must not silently make AR6 the bar)."""
    if "ar6" not in R or "r2_ar8" not in R:
        return None
    assert set(R["ar6"]) == set(R["r2_ar8"]), ("AR6 and r2_ar8 cover different rows", len(R["ar6"]), len(R["r2_ar8"]))
    ex = {n: np.mean(vec(R[n], sorted(R[n]))) for n in ("ar6", "r2_ar8")}
    return "r2_ar8" if ex["r2_ar8"] > ex["ar6"] else "ar6"


def primary(R):
    comp = stronger_ar(R)
    out = {"comparator": comp, "results": {}}
    if comp is None:
        out["missing"] = [n for n in ("ar6", "r2_ar8") if n not in R]
        return out
    res = {}
    for h, m in (("H6a", "m2"), ("H6b", "m3")):
        if m not in R:
            continue
        ids = sorted(R[comp])
        assert set(R[m]) == set(ids), (m, comp)
        s = paired(vec(R[m], ids), vec(R[comp], ids), bar=BAR)
        s.update({"hypothesis": h, "model": m, "comparator": comp, "verdict": "PASS" if s["pass_point"] else "FAIL"})
        res[m] = s
    for m, p in zip(res, holm([res[m]["noninf_p_one_sided"] for m in res])):
        res[m]["noninf_p_holm"] = p
    out["results"] = res
    return out


def h6c(R):
    Q = {}
    Q["H6c-1"] = quantity(R, "H6c-1 struct AR6 - M1-S2 >= 0.10", "ar6", "m1_S2", "diff", 0.10, "struct")
    Q["H6c-2/M2"] = quantity(R, "H6c-2 struct M2 - AR6 >= -0.05", "m2", "ar6", "diff", -0.05, "struct")
    Q["H6c-2/M3"] = quantity(R, "H6c-2 struct M3 - AR6 >= -0.05", "m3", "ar6", "diff", -0.05, "struct")
    Q["H6c-3"] = quantity(R, "H6c-3 M2|OSW >= 0.9 x AR6|OS", "osw_m2", "os_ar6", "ratio", BAR)
    Q["H6c-3w"] = quantity(R, "H6c-3w M2|OS >= 0.9 x AR6|OS", "os_m2", "os_ar6", "ratio", BAR)
    reach = None
    if "os_m3" in R and "os_ar6" in R:
        reach = sorted(i for i in set(R["os_m3"]) & set(R["os_ar6"]) if R["os_m3"][i].get("m3_reachable", True))
    Q["H6c-4"] = quantity(R, "H6c-4 M3|OS >= 0.9 x AR6|OS on OS & M3-reachable", "os_m3", "os_ar6", "ratio", BAR,
                          ids=reach)
    Q["H6c-5"] = quantity(R, "H6c-5 M2P - M2 >= 0.05 (width head + fill vs pointer)", "m2p", "m2", "diff", 0.05)
    S = {}                                                           # referenced secondaries, explicit bars (design 1)
    for m in ("m2p", "cross", "m2ptr"):
        S[m] = quantity(R, f"{m} >= 0.9 x AR6", m, "ar6", "ratio", BAR)
    S["os_m3_full"] = quantity(R, "M3|OS >= 0.9 x AR6|OS (full OS subset)", "os_m3", "os_ar6", "ratio", BAR)
    return Q, S


def posthoc(R):
    """Errata 2026-11-26, NOT pre-registered: like-for-like versions of the oracle contrasts (r6_ERRATA.md)."""
    return {
        "H6c-3eq": quantity(R, "H6c-3 at equal information: M2|OSW >= 0.9 x AR6|OSW (AR copy spans at gold width)",
                            "osw_m2", "osw_ar6", "ratio", BAR),
        "H6c-3str": quantity(R, "M2 fill, gold widths for string slots only >= 0.9 x AR6|OS", "osws_m2", "os_ar6",
                             "ratio", BAR),
        "ptr|OS": quantity(R, "M2P|OS - M2|OS >= 0.05 (pointer vs width head + fill, gold structure)", "os_m2p",
                           "os_m2", "diff", 0.05),
        "ptr|OSW": quantity(R, "M2P|OSW - M2|OSW >= 0.05 (pointer vs fill, both at gold widths)", "osw_m2p", "osw_m2",
                            "diff", 0.05),
        "ptrOSW/AR": quantity(R, "M2P|OSW >= 0.9 x AR6|OSW", "osw_m2p", "osw_ar6", "ratio", BAR),
    }


def decisions_r6(Q, S, P):
    out = {}
    v = lambda k: Q[k]["verdict"]  # noqa: E731
    ans, why = decide((v("H6c-2/M2"), v("H6c-3"), v("H6c-3w")))
    note = ""
    if ans == "fill":
        h5 = v("H6c-5")
        note = {"holds": "H6c-5 holds: a pointer on the same frozen states does better than width head + fill (this "
                         "confounds the width decision with the fill; see the post-hoc matched-width contrast).",
                "fails": "H6c-5 fails: the cause is the frozen trunk's value information, not the width head + fill."
                }.get(h5, f"H6c-5 (pointer vs width head + fill) is {h5}.")
    if ans == "trunk":
        c = S["cross"]["verdict"]
        note = ("The cross arm 'M3 heads x diffusion fill' holds its bar: the fix needs a trained trunk, not a different "
                "value mechanism." if c == "holds" else f"Cross arm 'M3 heads x diffusion fill': {c}.")
    out["M2"] = {"answer": ans, "text": ANSWER.get(ans, "inconclusive"), "why": why, "note": note}
    ans, why = decide((v("H6c-2/M3"), v("H6c-4"), "any"))           # M3: H6c-4 in the H6c-3 column, no width column
    out["M3"] = {"answer": ans, "text": ANSWER.get(ans, "inconclusive"), "why": why,
                 "note": "M3 has no width decision: the H6c-3w column is not applicable (rows 1 and 2 coincide)."}
    res = P.get("results", {})
    if all(m in res and res[m]["verdict"] == "FAIL" for m in ("m2", "m3")) and v("H6c-3") == "holds" \
            and v("H6c-4") == "holds":
        out["overall"] = ("Both M2 and M3 fail H6a/H6b while their OS arms hold: the answer is one-pass structure "
                          "prediction without sequential conditioning, not diffusion.")
    return out


# ============================================================================ tables
def f3(x):
    return "-" if x is None else f"{x:.3f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def t_primary(R):
    L = ["| arm | n | exact [95% CI] | / AR6 [CI] | / r2_ar8 | struct_acc | fwd/row |", "|---|---|---|---|---|---|---|"]
    for n in ALL_ARMS:
        if n not in R:
            continue
        ids = sorted(R[n])
        e = vec(R[n], ids)
        s = paired(e, vec(R["ar6"], ids)) if "ar6" in R and set(R["ar6"]) == set(ids) else None
        r2 = paired(e, vec(R["r2_ar8"], ids)) if "r2_ar8" in R and set(R["r2_ar8"]) == set(ids) else None
        fw = [R[n][i].get("forwards") for i in ids]
        fw = np.mean([x for x in fw if x is not None]) if any(x is not None for x in fw) else None
        L.append(f"| {n} | {len(ids)} | {np.mean(e):.3f} {ci(s['diff_exact_ci']) if s else ''} | "
                 f"{f3(s and s['ratio'])} {ci(s['ratio_ci']) if s else ''} | {f3(r2 and r2['ratio'])} | "
                 f"{np.mean(vec(R[n], ids, 'struct')):.3f} | {f3(fw)} |")
    return L


def t_h6ab(P):
    if P["comparator"] is None:
        return [f"Comparator missing (D1 needs AR6 and r2_ar8; not loaded: {P.get('missing')}): H6a / H6b **missing**"]
    L = [f"Comparator (D1, stronger AR on this split): **{P['comparator']}**", "",
         "| H | model | exact | AR | bar 0.9 x AR | ratio [CI] | paired diff [CI] | noninf p | Holm | McNemar p | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in P.get("results", {}).items():
        L.append(f"| {s['hypothesis']} | {m} | {s['diff_exact']:.3f} | {s['ar_exact']:.3f} | {0.9 * s['ar_exact']:.3f} | "
                 f"{f3(s['ratio'])} {ci(s['ratio_ci'])} | {s['paired_diff']:+.3f} {ci(s['paired_diff_ci'])} | "
                 f"{s['noninf_p_one_sided']:.4f} | {s['noninf_p_holm']:.4f} | {s['mcnemar_p_one_sided_ar_better']:.2e} | "
                 f"**{s['verdict']}** |")
    return L


def t_quant(Q):
    L = ["| quantity | n | d | a | point | 95% CI | bar | verdict |", "|---|---|---|---|---|---|---|---|"]
    for q in Q.values():
        if q["verdict"] == "missing":
            L.append(f"| {q['name']} | - | - | - | - | - | - | missing {q['need']} |")
            continue
        L.append(f"| {q['name']} | {q['n']} | {q['d_mean']:.3f} | {q['a_mean']:.3f} | {q['point']:+.3f} | {ci(q['ci'])} | "
                 f"{q['bar']:+.2f} ({q['kind']}) | **{q['verdict']}** |")
    return L


def t_decomp(R):
    L = ["| arm | n | exact | parse fail | refusal-vs-call | tool names | #calls/keys | value wrong | refusal ok / false ref / "
         "false call | struct_acc | value acc given struct | str anatomy | excess call-row errors vs AR6 (struct, value) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    base = None
    if "ar6" in R:
        rs = [r for r in R["ar6"].values() if r["gold"]]
        base = (sum(not struct_ok(r) for r in rs), sum(struct_ok(r) and not r["exact"] for r in rs))
    for n in ALL_ARMS + OS_ARMS:
        if n not in R:
            continue
        rows = list(R[n].values())
        st = Counter(stage(r) for r in rows)
        ok, fr, fc = decisions6(rows)
        so = [r for r in rows if struct_ok(r) and r["gold"]]
        cr = [r for r in rows if r["gold"]]
        ex = (sum(not struct_ok(r) for r in cr), sum(struct_ok(r) and not r["exact"] for r in cr))
        exc = f"{ex[0] - base[0]:+d}, {ex[1] - base[1]:+d}" if base and n in ALL_ARMS else "-"
        L.append(f"| {n} | {len(rows)} | {st['exact']} | {st['parse fail']} | {st['refusal-vs-call wrong']} | "
                 f"{st['tool names wrong']} | {st['#calls / key set wrong']} | {st['structure right, a value wrong']} | "
                 f"{ok} / {fr} / {fc} | {np.mean([struct_ok(r) for r in rows]):.3f} | "
                 f"{f3(np.mean([bool(r['exact']) for r in so]) if so else None)} | {str_anatomy(rows)} | {exc} |")
    return L


def t_os(R):
    L = ["| arm | n | exact | / AR6\\|OS [CI] | n (OS & M3-reachable) | exact there |", "|---|---|---|---|---|---|"]
    reach = None
    if "os_m3" in R:
        reach = {i for i, r in R["os_m3"].items() if r.get("m3_reachable", True)}
    for n in OS_ARMS:
        if n not in R:
            continue
        ids = sorted(R[n])
        s = paired(vec(R[n], ids), vec(R["os_ar6"], ids)) if "os_ar6" in R and set(R["os_ar6"]) == set(ids) else None
        rid = [i for i in ids if reach is None or i in reach]
        L.append(f"| {n} | {len(ids)} | {np.mean(vec(R[n], ids)):.3f} | {f3(s and s['ratio'])} "
                 f"{ci(s['ratio_ci']) if s else ''} | {len(rid)} | {np.mean(vec(R[n], rid)):.3f} |")
    return L


def t_fact(R):
    L = ["| structure \\ filler | " + " | ".join(FILLS) + " |", "|---|" + "---|" * len(FILLS)]
    for s in SRCS:
        cells = []
        for f in FILLS:
            n = f"fact_{s}_{f}"
            cells.append(f"{np.mean(vec(R[n], sorted(R[n]))):.3f} (n {len(R[n])})" if n in R else "-")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    return L


def t_secondary(R, comp, meta):
    L = ["| arm | call-row exact | / AR6 | refusal-row exact | / AR6 | 2-call rows | value_not_in_query rows | no 'invalid' / "
         "stronger AR |", "|---|---|---|---|---|---|---|---|"]
    if "ar6" not in R:
        return L

    def ex(n, pred):
        ids = [i for i in sorted(R[n]) if pred(R[n][i], i)]
        return (np.mean(vec(R[n], ids)) if ids else None), len(ids)
    for n in ALL_ARMS:
        if n not in R:
            continue
        c, _ = ex(n, lambda r, i: bool(r["gold"]))
        c0, _ = ex("ar6", lambda r, i: bool(r["gold"]))
        f, _ = ex(n, lambda r, i: not r["gold"])
        f0, _ = ex("ar6", lambda r, i: not r["gold"])
        two, n2 = ex(n, lambda r, i: len(r["gold"]) == 2)
        vn, nv = ex(n, lambda r, i: bool(meta and meta.get(i, (0, 0, False))[2]))
        ni = "-"
        if comp in R:
            ids = [i for i in sorted(R[n]) if R[comp][i]["cat"] != "invalid"]
            s = paired(vec(R[n], ids), vec(R[comp], ids))
            ni = f"{s['diff_exact']:.3f} vs {s['ar_exact']:.3f} ({'PASS' if s['pass_point'] else 'FAIL'}, n {len(ids)})"
        L.append(f"| {n} | {f3(c)} | {f3(c / c0 if c is not None and c0 else None)} | {f3(f)} | "
                 f"{f3(f / f0 if f is not None and f0 else None)} | {f3(two)} (n {n2}) | {f3(vn)} (n {nv}) | {ni} |")
    for m, refs in (("m3", ("ar6_copy_appear",)), ("m3pruned", ("ar6_copy_appear", "ar6_copy_range_vr"))):
        for ref in refs:
            if m in R and ref in R:
                ids = sorted(R[m])
                s = paired(vec(R[m], ids), vec(R[ref], ids))
                L.append(f"| {m} vs {ref} | ratio {f3(s['ratio'])} {ci(s['ratio_ci'])} | | | | | | |")
    return L


def t_callsplit(R, comp):
    """Errata: call rows and refusal rows against the D1 comparator (paired CI, non-inferiority p at 0.9), the number
    of predicted-empty outputs, and the always-refuse floor."""
    if comp not in R:
        return ["(D1 comparator missing)"]
    ids = sorted(R[comp])
    call = [i for i in ids if R[comp][i]["gold"]]
    ref = [i for i in ids if not R[comp][i]["gold"]]
    L = [f"| arm | call rows (n {len(call)}) | / {comp} [CI] | noninf p | refusal rows (n {len(ref)}) | / {comp} [CI] | "
         "outputs `[]` |", "|---|---|---|---|---|---|---|"]
    a0 = np.mean(vec(R[comp], ids))
    L.append(f"| always refuse | 0.000 | 0.000 | - | 1.000 | {f3(1 / np.mean(vec(R[comp], ref)))} | {len(ids)} "
             f"(all rows: {len(ref) / len(ids):.3f}, / {comp} {len(ref) / len(ids) / a0:.3f}) |")
    for n in ALL_ARMS:
        if n not in R or set(R[n]) != set(ids):
            continue
        c, f = (paired(vec(R[n], x), vec(R[comp], x), bar=BAR) for x in (call, ref))
        empty = sum(parse(R[n][i]["text"]) == [] for i in ids)
        L.append(f"| {n} | {c['diff_exact']:.3f} | {f3(c['ratio'])} {ci(c['ratio_ci'])} | {c['noninf_p_one_sided']:.3f} | "
                 f"{f['diff_exact']:.3f} | {f3(f['ratio'])} {ci(f['ratio_ci'])} | {empty} |")
    return L


def slot_kind(schema):
    return "enum" if "enum" in schema else "number" if schema.get("type") in ("integer", "number") else \
        "format" if "format" in schema else "string"


def t_kind(R, tools):
    """Errata: value accuracy per slot kind over ALL gold slots of the OS arms (same slots for every arm; a failed
    render or a missing key counts wrong)."""
    kinds = ("enum", "number", "string", "format")
    L = ["| arm | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
    for n in OS_ARMS:
        if n not in R:
            continue
        acc = {k: [0, 0] for k in kinds}
        for i, r in R[n].items():
            got = {c["name"]: c["arguments"] for c in parse(r["text"]) or []}
            tl = {t["name"]: t["parameters"]["properties"] for t in tools[i]}
            for c in r["gold"]:
                for k, v in c["arguments"].items():
                    a = acc[slot_kind(tl[c["name"]][k] or {})]
                    a[1] += 1
                    a[0] += k in got.get(c["name"], {}) and D._fold(got[c["name"]][k]) == D._fold(v)
        L.append(f"| {n} | " + " | ".join(f"{a[0]}/{a[1]} = {a[0] / a[1]:.2f}" if a[1] else "-" for a in acc.values()) + " |")
    return L


def t_tercile(R, overlap):
    br = {r["id"]: r["best_ratio"] for r in json.load(open(overlap))["rows"]}
    ids = sorted(i for i in br if "ar6" in R and i in R["ar6"])
    if not ids:
        return ["(no rows of the overlap file in the AR6 eval)"]
    order = sorted(ids, key=lambda i: br[i])
    k = len(order)
    ters = [order[:k // 3], order[k // 3:2 * k // 3], order[2 * k // 3:]]
    L = ["| arm | " + " | ".join(f"T{j + 1} (best_ratio {br[t[0]]:.2f}-{br[t[-1]]:.2f}, n {len(t)})" for j, t in enumerate(ters))
         + " |", "|---|---|---|---|"]
    for n in ALL_ARMS:
        if n not in R or set(R[n]) != set(R["ar6"]):
            continue
        cells = []
        for t in ters:
            a = np.mean(vec(R["ar6"], t))
            d = np.mean(vec(R[n], t))
            cells.append(f"{d:.3f} (/AR6 {f3(d / a if a else None)})")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--tag", default="r6p")
    ap.add_argument("--file", action="append", default=[], help="NAME=PATH (overrides the default file of NAME)")
    ap.add_argument("--split", default="", help="split for value_not_in_query metadata (data only)")
    ap.add_argument("--overlap", default="", help="r3a_overlap_<split>.json for the tercile table")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    R, files = load_all(a)
    meta = tools = None
    if a.split:
        import r6_common as C
        rows = C.load_rows(a.split, D.Tokenizer())
        meta = {r["id"]: (None, None, bool(r.get("value_not_in_query", False))) for r in rows}
        tools = {r["id"]: r["tools"] for r in rows}
    P = primary(R)
    Q, S = h6c(R)
    PH = posthoc(R)
    Dd = decisions_r6(Q, S, P)
    md = [f"# Round 6 tables (tag {a.tag})", "", "Files: " + ", ".join(f"{n}={os.path.basename(p)}" for n, p in files.items()),
          "", "## Primary (all rows)", *t_primary(R), "", "## H6a / H6b (point verdicts, D1 comparator)", *t_h6ab(P),
          "", "## H6c (three-way rule)", *t_quant(Q), "", "## Referenced secondaries (explicit bars)", *t_quant(S), "",
          "## Decision table", *[f"- **{k}**: {v['answer']} -- {v['text']} ({v['why']}) {v.get('note', '')}"
                                 for k, v in Dd.items() if k != "overall"],
          *([f"- **overall**: {Dd['overall']}"] if "overall" in Dd else []),
          "", "## Post hoc, not pre-registered (errata 2026-11-26)", *t_quant(PH),
          "", "## Decomposition",
          "(refusal ok / false ref / false call: a failed render, the 'parse fail' column of a head arm, is a CALL "
          "decision here; AR / M1 truncations stay 'no call'.)", *t_decomp(R), "", "## Oracle structure (OS subset)", *t_os(R), "",
          "## Factorial (gold structure row: OS subset)", *t_fact(R), "", "## Secondaries", *t_secondary(R, P["comparator"], meta),
          "", "## Call rows / refusal rows vs the D1 comparator (errata)", *t_callsplit(R, P["comparator"])]
    if tools:
        md += ["", "## Value accuracy per slot kind, gold structure (errata)", *t_kind(R, tools)]
    if a.overlap:
        md += ["", "## Terciles by r3a best_ratio", *t_tercile(R, a.overlap)]
    text = "\n".join(md) + "\n"
    for p in (a.out, a.json):
        assert not (p and os.path.exists(p)), f"{p} exists: results files are never overwritten"
    if a.out:
        open(a.out, "w").write(text)
    print(text)
    out = {"files": files, "primary": P, "h6c": Q, "secondaries": S, "decisions": Dd, "posthoc": PH}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
