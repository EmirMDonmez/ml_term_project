"""Round 6 errata driver (r6_ERRATA.md, 2026-11-26).  Reads stored per-row files only (no model); CPU, seconds.

  1. r6_report on heldout_fresh3 / heldout_fresh2 with the corrected OS arms (tags r6fix / r6fix2, r6_errata_chain.sh)
     -> RESULTS_r6_tables_ERRATA.md, r6_verdicts_ERRATA.json, RESULTS_r6_tables_fresh2_SEEN_ERRATA.md,
        r6_verdicts_fresh2_SEEN_ERRATA.json
  2. label sensitivity: every verdict with the disputed rows dropped, and rescored with the alternate answer accepted
  3. H6b on each hand-written set and pooled; verdict differences fresh3 vs fresh2; oracle ceilings; zero-forward split
  4. speed from the six stored r5_bench_r6b_*.json: decode-only, AR lead forward removed (estimate), prefill + decode,
     engine, engine + head
  -> r6_errata_tables.md, r6_errata_numbers.json.  Existing outputs are never overwritten (pass a new --suffix).
usage: r6_errata.py [--suffix _ERRATA]
"""
import argparse
import copy
import itertools
import json
import os
import re
import sys

import numpy as np

import data as D
import r5_bench as B
import r6_bench as RB
import r6_report as RP
from r4e_report import parse
from r4e_stats import paired

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan")
FIX = ["os_m2", "osw_m2", "os_m1", "osw_m1", "fact_gold_fill", "fact_m1_fill", "osw_ar6", "osws_m2", "osw_m2p"]
SPLITS = {
    "heldout_fresh3": {"tag": "r6p", "fix": "r6fix", "out": "RESULTS_r6_tables{}.md", "json": "r6_verdicts{}.json",
                       "old": "r6_verdicts.json",
                       "file": {"ar6": "eval_r6_r6p_ar6.json", "r2_ar8": "eval_r6_r6p_r2_ar8.json",
                                "m1_S1": "eval_r6_r6p_m1_S1.json", "m1_S2": "eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json",
                                "ar6_copy_appear": "eval_r6_r6p_ar6_copy_appear.json",
                                "ar6_copy_range_vr": "eval_r6p_ar6_fresh3_copy_range+vr_SNone.json"}},
    "heldout_fresh2": {"tag": "r6s2", "fix": "r6fix2", "out": "RESULTS_r6_tables_fresh2_SEEN{}.md",
                       "json": "r6_verdicts_fresh2_SEEN{}.json", "old": "r6_verdicts_fresh2_SEEN.json",
                       "file": {"ar6": "eval_r6s2_ar6_fresh2_copy_range_SNone.json",
                                "r2_ar8": "eval_r5p_car_fresh2_copy_range_SNone.json",
                                "m1_S1": "eval_r5_r5p_primary_fresh2_S1.json",
                                "m1_S2": "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json",
                                "ar6_copy_appear": "eval_r6s2_ar6_fresh2_copy_appear_SNone.json",
                                "ar6_copy_range_vr": "eval_r6s2_ar6_fresh2_copy_range+vr_SNone.json"}}}
TIME_KEYS = ("time_human", "date_time_human", "start_time_human")
# finding "at/on": rows whose gold time phrase drops the leading at / on that train always keeps
AT_ON = {"heldout_fresh3": ["0107", "0108", "0113", "0130"], "heldout_fresh2": ["0105", "0111", "0112", "0116"]}
# finding "second defensible answer" (heldout_fresh3): (tool, key, alternate value) or a whole alternate call list
ALT = {"0000": [[]], "0053": [("play_music", "query", "Moana soundtrack")],
       "0103": [("set_timer", "time_human", "quarter hour")],
       "0107": [("create_reminder", "date_time_human", "3rd of August")],
       "0109": [("create_reminder", "date_time_human", "forty minutes")],
       "0130": [("add_task", "title", "fix the shed door")],
       "0131": [[{"name": "add_task", "arguments": {"title": "wax the skis"}}]],
       "0148": [[{"name": "create_reminder", "arguments": {"message": "paying the parking fine",
                                                             "date_time_human": "last Tuesday"}}]],
       "0149": [[{"name": "create_calendar_event", "arguments": {"title": "Audit",
                                                                   "start_time_human": "February 30th at 9am"}}]],
       "0254": [("create_contact", "phone", "(212) 555-0136"), ("create_contact", "phone", "212-555-0136")]}


def files_of(split, old=False):
    s = SPLITS[split]
    f = dict(s["file"])
    if not old:
        f.update({n: f"eval_r6_{s['fix']}_{n}.json" for n in FIX})
    return [f"{n}={p}" for n, p in f.items()]


def load(split, old=False):
    return RP.load_all(argparse.Namespace(dir=HERE, tag=SPLITS[split]["tag"], file=files_of(split, old)))[0]


# ============================================================================ label sensitivity
def at_on_alts(split):
    """{id: [(tool, key, 'at ' / 'on ' + gold)]}: the train-convention form of a gold time phrase."""
    src = {r["id"]: r for r in map(json.loads, open(os.path.join(DATA, split + ".jsonl")))}
    out = {}
    for n in AT_ON[split]:
        i = f"{split}_{n}"
        for c in src[i]["gold_calls"]:
            for k, v in c["arguments"].items():
                m = k in TIME_KEYS and re.search(r"\b(at|on) " + re.escape(v), src[i]["query"], re.I)
                if m:
                    out.setdefault(i, []).append((c["name"], k, f"{m.group(1).lower()} {v}"))
    assert len(out) == len(AT_ON[split]), out
    return out


def variants(gold, alts):
    """gold call list + every combination of the slot alternates + the whole-list alternates."""
    out, per = [gold], {}
    for a in alts:
        if isinstance(a, list):
            out.append(a)
        else:
            per.setdefault(a[:2], []).append(a[2])
    for combo in itertools.product(*[[None] + v for v in per.values()]):
        if any(c is not None for c in combo):
            g = copy.deepcopy(gold)
            for (t, k), v in zip(per, combo):
                for c in g:
                    if v is not None and c["name"] == t and k in c["arguments"]:
                        c["arguments"][k] = v
            out.append(g)
    return out


def rescore(R, alts=None, drop=()):
    """Copy of R with rows dropped, or re-scored exact (and struct_ok) when the text matches an alternate answer."""
    out, flips = {}, {}
    for n, rows in R.items():
        out[n] = {}
        for i, r in rows.items():
            if i in drop:
                continue
            if alts and i in alts and not r["exact"] and any(D.calls_match(parse(r["text"]), g)
                                                             for g in variants(r["gold"], alts[i])[1:]):
                r = dict(r, exact=True, struct_ok=True)
                flips.setdefault(n, []).append(i[-4:])
            out[n][i] = r
    return out, flips


def verdicts(R):
    P = RP.primary(R)
    Q, S = RP.h6c(R)
    Dd = RP.decisions_r6(Q, S, P)
    cnt = {n: int(sum(RP.vec(R[n], sorted(R[n])))) for n in ("r2_ar8", "ar6", "m2", "m3", "m1_S2", "os_ar6", "osw_m2")}
    res = P["results"]
    return {"n": len(R["ar6"]), "counts": cnt, "comparator": P["comparator"],
            "H6a": (res["m2"]["ratio"], res["m2"]["verdict"], cnt["m2"] - 0.9 * cnt[P["comparator"]]),
            "H6b": (res["m3"]["ratio"], res["m3"]["verdict"], cnt["m3"] - 0.9 * cnt[P["comparator"]],
                    res["m3"]["noninf_p_one_sided"]),
            "h6c": {k: (q["point"], q["verdict"]) for k, q in Q.items()},
            "decision": {k: Dd[k]["answer"] for k in ("M2", "M3")}}


def t_sens(S):
    ks = list(next(iter(S.values()))["v"]["h6c"])
    L = ["| scenario | n | r2_ar8 | AR6 | M2 | M3 | M1-S2 | H6a ratio | H6b ratio (margin rows, noninf p) | "
         + " | ".join(ks) + " | decision M2 / M3 | flipped rows |", "|---|" + "---|" * (10 + len(ks))]
    for name, s in S.items():
        v, c = s["v"], s["v"]["counts"]
        fl = "; ".join(f"{n}: {','.join(x)}" for n, x in s["flips"].items() if n in c) or "-"
        L.append(f"| {name} | {v['n']} | {c['r2_ar8']} | {c['ar6']} | {c['m2']} | {c['m3']} | {c['m1_S2']} | "
                 f"{v['H6a'][0]:.4f} **{v['H6a'][1]}** | {v['H6b'][0]:.4f} **{v['H6b'][1]}** ({v['H6b'][2]:+.1f}, "
                 f"p {v['H6b'][3]:.3f}) | " + " | ".join(f"{p:+.3f} {x}" for p, x in v["h6c"].values())
                 + f" | {v['decision']['M2']} / {v['decision']['M3']} | {fl} |")
    return L


def sensitivity(split, R):
    A = at_on_alts(split)
    S = {"as scored (errata tables)": rescore(R)}
    S["at/on rows: train form accepted"] = rescore(R, A)
    S[f"at/on rows dropped ({len(A)})"] = rescore(R, drop=set(A))
    if split == "heldout_fresh3":
        Bq = {f"{split}_{n}": v for n, v in ALT.items()}
        AB = {i: A.get(i, []) + Bq.get(i, []) for i in set(A) | set(Bq)}
        S["10 ambiguous rows: alternate accepted"] = rescore(R, Bq)
        S["10 ambiguous rows dropped"] = rescore(R, drop=set(Bq))
        S["both: accepted"] = rescore(R, AB)
        S[f"both: dropped ({len(AB)})"] = rescore(R, drop=set(AB))
        S["only 0149 accepted (worst case for H6b)"] = rescore(R, {k: v for k, v in Bq.items() if k.endswith("0149")})
        S["0149 + 0109 accepted, schema-invalid 0254 not"] = rescore(R, {k: v for k, v in Bq.items() if k[-4:] in ("0149", "0109")})
    return {k: {"v": verdicts(r), "flips": f} for k, (r, f) in S.items()}


# ============================================================================ H6b across sets, ceilings
def rows_of(f):
    return {r["id"]: int(bool(r["exact"])) for r in json.load(open(os.path.join(HERE, f)))["rows"]}


def t_pool():
    sets = {"heldout_clean (dev)": ("eval_r6_r6d_m3_4k_s4000_heldout_clean_m3.json", "eval_r5e_car_heldout_clean_copy_range_SNone.json",
                                    "eval_r6d_ar6_4k_s2000_heldout_clean_copy_range_SNone.json"),
            "heldout_fresh (dev)": ("eval_r6_r6d_m3_4k_s4000_heldout_fresh_m3.json", "eval_r5e_car_heldout_fresh_copy_range_SNone.json",
                                    "eval_r6d_ar6_4k_s2000_heldout_fresh_copy_range_SNone.json"),
            "heldout_fresh2 (seen)": ("eval_r6_r6s2_m3.json", "eval_r5p_car_fresh2_copy_range_SNone.json",
                                      "eval_r6s2_ar6_fresh2_copy_range_SNone.json"),
            "heldout_fresh3 (test)": ("eval_r6_r6p_m3.json", "eval_r6_r6p_r2_ar8.json", "eval_r6_r6p_ar6.json")}
    V = {k: [rows_of(f) for f in fs] for k, fs in sets.items()}
    V["dev (clean + fresh)"] = [{**V["heldout_clean (dev)"][j], **V["heldout_fresh (dev)"][j]} for j in range(3)]
    V["pooled (1200)"] = [{k: v for s in sets for k, v in V[s][j].items()} for j in range(3)]
    L = ["| rows | n | M3 | r2_ar8 | ratio [95% CI] | margin over 0.9 bar (rows) | noninf p | AR6 | ratio |", "|---|" + "---|" * 8]
    for k, (m, a, a6) in V.items():
        ids = sorted(m)
        assert set(a) == set(a6) == set(ids), k
        s, s6 = (paired([m[i] for i in ids], [x[i] for i in ids], bar=0.9) for x in (a, a6))
        nm, na = sum(m.values()), sum(a.values())
        L.append(f"| {k} | {len(ids)} | {nm} | {na} | {s['ratio']:.4f} {RP.ci(s['ratio_ci'])} | {nm - 0.9 * na:+.1f} | "
                 f"{s['noninf_p_one_sided']:.3f} | {sum(a6.values())} | {s6['ratio']:.3f} |")
    return L


def t_ceil(R):
    """Zero-forward split of M2|OSW and the oracle-width ceilings of the head structures (all rows)."""
    osw, ar = R["osw_m2"], R["os_ar6"]
    z = [i for i in osw if osw[i]["forwards"] == 0]
    nz = [i for i in osw if osw[i]["forwards"] > 0]
    L = [f"- M2|OSW rows that need no forward (structure + widths decide every token): {len(z)} of {len(osw)}, exact "
         f"{sum(osw[i]['exact'] for i in z)} (AR6|OS {sum(ar[i]['exact'] for i in z)}); "
         f"{sum(not any(k for _, k in osw[i]['structure']) for i in z)} of them have no argument slot.",
         f"- On the {len(nz)} rows that need the model: M2|OSW {sum(osw[i]['exact'] for i in nz)}, AR6|OS "
         f"{sum(ar[i]['exact'] for i in nz)}, ratio {sum(osw[i]['exact'] for i in nz) / sum(ar[i]['exact'] for i in nz):.3f}."]
    for m in ("m2", "m3"):
        rs = R[m]
        c = sum(r["struct_ok"] and (not r["gold"] or (i in osw and osw[i]["exact"])) for i, r in rs.items())
        L.append(f"- Ceiling of {m}'s structure with a gold-width fill (struct_ok and (refusal or M2|OSW exact)): {c} of "
                 f"{len(rs)} = {c / len(rs):.3f}.")
    return L


def t_vdiff(names):
    """Three-way / point verdicts that differ between two verdict files."""
    A, Bv = (json.load(open(os.path.join(HERE, n))) for n in names)
    L = ["| quantity | " + " | ".join(names) + " |", "|---|---|---|"]
    for grp in ("h6c", "secondaries", "posthoc"):
        for k in A.get(grp, {}):
            a, b = A[grp][k], Bv.get(grp, {}).get(k)
            if b and a["verdict"] != b["verdict"]:
                L.append(f"| {a['name']} | {a.get('point', float('nan')):+.3f} {a['verdict']} | "
                         f"{b.get('point', float('nan')):+.3f} {b['verdict']} |")
    for m in ("m2", "m3"):
        a, b = A["primary"]["results"][m], Bv["primary"]["results"][m]
        L.append(f"| {a['hypothesis']} ({m}) | {a['ratio']:.4f} {a['verdict']} | {b['ratio']:.4f} {b['verdict']} |")
    L.append("| decision table M2 / M3 | " + " | ".join(f"{x['decisions']['M2']['answer']} / {x['decisions']['M3']['answer']}"
                                                         for x in (A, Bv)) + " |")
    return L


# ============================================================================ speed
def speed():
    ET = json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"]
    ref = {x["id"]: x for x in json.load(open(os.path.join(HERE, "eval_r6_r6p_ar6.json")))["rows"]}
    L = ["| arm | device | AR fwd/row as run -> fused | decode-only [CI] | decode-only, AR lead removed (est.) | prefill + decode "
         "[CI] (AR vs arm ms) | same, AR lead removed | engine t1b/cpu [CI] | engine, lead removed | engine + head | "
         "engine + head, lead removed |", "|---|" + "---|" * 10]
    out = {}
    for arm in ("m3", "m2"):
        for dv in ("cpu1", "cpu4", "mps"):
            j = json.load(open(os.path.join(HERE, f"r5_bench_r6b_{arm}_{dv}.json")))
            rows, ar, an = j["rows"], "car_copy_range", arm + "_S1"
            x = np.array([[r[ar]["forwards"], r[ar]["positions"], r[ar]["forwards"] * r["prompt_len"]] for r in rows], float)
            co = np.linalg.lstsq(x, np.array([r[ar]["forward_ms"] for r in rows]), rcond=None)[0]   # ms ~ fwd, pos, fwd x prompt
            fused = copy.deepcopy(rows)
            for r in fused:
                lead = ref[r["id"]]["chunks"][0] - r["prompt_len"]
                if lead <= 0:
                    continue
                a = r[ar]
                assert a["fwd_shapes"][0] == [1, lead], r["id"]
                ms = min(float(co @ [1, lead, r["prompt_len"]]), a["forward_ms"])
                # the lead token becomes one more prefill position (cost not added: 1 of ~520 positions)
                a.update(forwards=a["forwards"] - 1, decode_ms=a["decode_ms"] - ms, forward_ms=a["forward_ms"] - ms)
                for run, clock in B.ENGINE_RUNS:
                    a["engine"][f"{run}/{clock}"]["ms"] -= B.c_of(ET[run][clock]["costs"]["C_ms"])(lead)

            def ratios(rs):
                dec = [[r[n]["decode_ms"] for r in rs] for n in (ar, an)]
                eng = [[r[n]["engine"]["t1b/cpu"]["ms"] for r in rs] for n in (ar, an)]
                return {"fwd_row": B.mean([r[ar]["forwards"] for r in rs]),
                        "decode": {"ratio": sum(dec[0]) / sum(dec[1]), "ci95": B.boot_ratio(*dec)},
                        "prefill_decode": RB.end_to_end(rs, ar, an),
                        "engine": {"ratio": sum(eng[0]) / sum(eng[1]), "ci95": B.boot_ratio(*eng)} if sum(eng[1]) else None,
                        "engine_head": RB.engine_head(rs, ar, an)["t1b/cpu"]}
            a, f = ratios(rows), ratios(fused)
            out[f"{arm}_{dv}"] = {"as_run": a, "ar_lead_removed": f}
            rc = lambda d: "undefined (0 forwards)" if d is None else f"{d['ratio']:.2f}x [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]"  # noqa: E731
            e = a["prefill_decode"]
            L.append(f"| {arm} | {dv}{'' if dv != 'mps' else ' (AR on MPS vs M3 heads on CPU)' if arm == 'm3' else ' (launch-bound)'} | {a['fwd_row']:.2f} -> "
                     f"{f['fwd_row']:.2f} | {rc(a['decode'])} | {rc(f['decode'])} | {rc(e)} ({e['ar_ms']:.0f} vs "
                     f"{e['arm_ms']:.0f}) | {rc(f['prefill_decode'])} | {rc(a['engine'])} | {rc(f['engine'])} | "
                     f"{rc(a['engine_head'])} | {rc(f['engine_head'])} |")
    return L, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_ERRATA")
    a = ap.parse_args(argv)
    md, num = ["# Round 6 errata tables (r6_errata.py; stored per-row files only)"], {}
    out_md, out_js = (os.path.join(HERE, f"r6_errata_{k}{'' if a.suffix == '_ERRATA' else a.suffix}.{e}")
                      for k, e in (("tables", "md"), ("numbers", "json")))
    for p in (out_md, out_js):
        assert not os.path.exists(p), f"{p} exists: results files are never overwritten"
    for split, s in SPLITS.items():
        fa = [x for f in files_of(split) for x in ("--file", f)]
        RP.main(["--tag", s["tag"], "--split", split, "--overlap", f"r3a_overlap_{split}.json", *fa,
                 "--out", os.path.join(HERE, s["out"].format(a.suffix)), "--json", os.path.join(HERE, s["json"].format(a.suffix))])
    sys.stdout.flush()
    for split, s in SPLITS.items():
        R = load(split)
        S = sensitivity(split, R)
        num[f"sensitivity_{split}"] = S
        md += ["", f"## Label sensitivity, {split} (corrected OS arms; every verdict recomputed by r6_report)", *t_sens(S)]
        md += ["", f"## Oracle-width arm, {split}", *t_ceil(R)]
        md += ["", f"## Verdicts that changed, {split}: as registered vs errata",
               *t_vdiff((s["old"], s["json"].format(a.suffix)))]
    md += ["", "## Verdicts that differ between fresh3 and fresh2 (errata files)",
           *t_vdiff(tuple(s["json"].format(a.suffix) for s in SPLITS.values()))[:-3]]
    md += ["", "## H6b (M3 vs the ARs) per hand-written set and pooled", *t_pool()]
    L, num["speed"] = speed()
    md += ["", "## Speed, recomputed from r5_bench_r6b_*.json (64 fresh3 rows; ratios AR / arm, paired bootstrap)", *L]
    text = "\n".join(md) + "\n"
    open(out_md, "w").write(text)
    json.dump(num, open(out_js, "w"), indent=1, default=float)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
