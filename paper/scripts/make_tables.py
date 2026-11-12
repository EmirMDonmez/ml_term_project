#!/usr/bin/env python3
"""Build every LaTeX table of the term paper from the frozen experiment files.

Reads only (never writes) experiments/, data_dl/; writes paper/tables/*.tex and
paper/tables/recompute_checks.txt (recomputed value vs the value quoted in PAPER_NUMBERS.md / RESULTS*.md).

Run:  python3 paper/scripts/make_tables.py        (stdlib + numpy; numpy 1.26.4 was used)

Statistics follow the experiment code exactly (re-implemented here, not imported, so that nothing is
written into experiments/):
  * accuracy: paired percentile bootstrap, 10,000 resamples, numpy default_rng(0) row indices
    (experiments/diffsan/r4e_stats.py::paired), one-sided exact McNemar;
  * speed: paired bootstrap of mean(AR)/mean(diffusion) over rows, random.Random(0), B=10,000
    (experiments/diffsan/r5_bench.py::boot_ratio).
Numbers that exist only in logs/markdown (round-2 pilots, the Dust track) are entered as constants
below with the exact source line in a comment, and are listed as "not recomputable" in SOURCES.md.
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import statistics

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "experiments", "diffsan")
DATA = os.path.join(ROOT, "data_dl", "diffsan")
OUT = os.path.join(ROOT, "paper", "tables")
CHECKS: list[str] = []
LEAD: dict = {}


# ----------------------------------------------------------------------------- io / formatting
def J(name, base=EXP):
    with open(os.path.join(base, name)) as f:
        return json.load(f)


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def rows_of(name):
    return J(name)["rows"]


def write(name, text):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(text.rstrip() + "\n")


def check(label, got, want, tol=6e-4):
    """Record recomputed `got` vs quoted `want` (both floats or tuples of floats)."""
    g = got if isinstance(got, (list, tuple)) else [got]
    w = want if isinstance(want, (list, tuple)) else [want]
    ok = all(abs(a - b) <= tol for a, b in zip(g, w)) and len(g) == len(w)
    CHECKS.append(f"{'OK  ' if ok else 'DIFF'} {label}: recomputed {fmtl(g)} vs quoted {fmtl(w)}")
    return ok


def fmtl(v):
    return "[" + ", ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in v) + "]"


def n(x, d=3):
    """0.330 -> '0.330'; negative uses a math minus."""
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def c(x, d=3):
    """compact CI end: 0.277 -> '.277', -0.343 -> '$-$.343', 1.033 -> '1.033'."""
    s = f"{abs(x):.{d}f}"
    if s.startswith("0."):
        s = s[1:]
    return ("$-$" if x < 0 and float(s) != 0 else "") + s


def ci(lo, hi, d=3):
    return f"\\ci{{{c(lo, d)}}}{{{c(hi, d)}}}"


def sgn(x, d=3):
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.{d}f}"


def pexp(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


# ----------------------------------------------------------------------------- statistics (copies of the experiment code)
def paired(d, a, bar=0.9, B=10000, seed=0):
    d, a = np.asarray(d, float), np.asarray(a, float)
    nn = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nn, size=(B, nn))
    dm, am = d[idx].mean(1), a[idx].mean(1)
    ratio = dm / np.where(am > 0, am, np.nan)
    diff = dm - am
    xm = (d - bar * a)[idx].mean(1)
    only_d = int(((d == 1) & (a == 0)).sum())
    only_a = int(((d == 0) & (a == 1)).sum())
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    k, m = only_a, only_a + only_d
    mcn = sum(math.comb(m, i) for i in range(k, m + 1)) / 2 ** m if m else 1.0
    return {"n": nn, "d": float(d.mean()), "a": float(a.mean()),
            "ratio": float(d.mean() / a.mean()) if a.mean() else float("nan"),
            "d_ci": q(dm), "a_ci": q(am), "ratio_ci": q(ratio),
            "diff": float(d.mean() - a.mean()), "diff_ci": q(diff),
            "only_d": only_d, "only_a": only_a, "noninf_p": float((xm <= 0).mean()), "mcnemar": mcn}


def exact_map(name):
    return {r["id"]: int(bool(r["exact"])) for r in rows_of(name)}


def compare(dname, aname, ids=None):
    dx, ax = exact_map(dname), exact_map(aname)
    common = sorted(set(dx) & set(ax))
    assert len(common) == len(dx) == len(ax), (dname, aname)
    if ids is not None:
        common = [i for i in common if i in ids]
    return paired([dx[i] for i in common], [ax[i] for i in common])


def boot_ratio(num, den, B=10000, seed=0):
    rng = random.Random(seed)
    nn = len(num)
    rs = []
    for _ in range(B):
        idx = [rng.randrange(nn) for _ in range(nn)]
        dd = sum(den[i] for i in idx)
        rs.append(sum(num[i] for i in idx) / dd if dd else float("inf"))
    rs.sort()
    return [rs[int(0.025 * B)], rs[int(0.975 * B) - 1]]


# ----------------------------------------------------------------------------- T1 datasets
CATS_REF = ("missing", "irrelevant", "negation", "invalid")


def overlap_summary(name):
    return J(name)["summary"]


def t1_datasets():
    gold_q = {r["query"].strip().lower() for r in jsonl(os.path.join(DATA, "gold_env_suite.jsonl"))}
    synth = jsonl(os.path.join(DATA, "synth_env_prompts.jsonl"))
    train = [r for r in synth if r["query"].strip().lower() not in gold_q]
    dev_ids = set(J("cache/r3_dev_ids.json"))
    tk = collections.Counter(r["meta"]["kind"] for r in train)
    n_ref_train = sum(tk[k] for k in CATS_REF)
    check("train rows after gold-query dedup", float(len(train)), 8984.0)
    check("train minus 256 dev rows (rounds 3-5)", float(len(train) - len(dev_ids & {r['id'] for r in train})), 8728.0)

    def evalset(fname):
        R = jsonl(os.path.join(DATA, fname))
        cat = collections.Counter(r["meta"].get("category", "call") for r in R)
        return R, cat

    info = {}
    for key, fname, ov, dec in [("gold_env_suite", "gold_env_suite.jsonl", "r3a_overlap_gold.json", "r2e_decisions_gold.json"),
                                ("heldout_clean", "heldout_clean.jsonl", "r3a_overlap_heldout_clean.json", "r2e_decisions_heldout_clean.json"),
                                ("heldout_fresh", "heldout_fresh.jsonl", "r3a_overlap_heldout_fresh.json", "r2e_decisions_heldout_fresh.json"),
                                ("heldout_fresh2", "heldout_fresh2.jsonl", "r3a_overlap_heldout_fresh2.json", "r2e_decisions_heldout_fresh2.json")]:
        R, cat = evalset(fname)
        s = overlap_summary(ov)
        dsum = J(dec).get("summary", J(dec))
        info[key] = dict(rows=len(R), pos=cat["positive"], par=cat["parallel"],
                         ref=sum(cat[k] for k in CATS_REF), envs=len({r["meta"]["env"] for r in R}),
                         tmpl=s["masked_template_in_train"], r08=s["ratio>=0.8"], rmax=s["ratio_quantiles"]["max"],
                         rmed=s["ratio_quantiles"]["median"], free=(s["free_values_seen_in_train_queries"], s["free_values"]),
                         exactq=s["exact_query_in_train"], tlen=dsum["target_tokens_mean_incl_eos"],
                         forced=dsum["forced_frac"], vniq=sum(bool(r.get("value_not_in_query")) for r in R))
    D = jsonl(os.path.join(DATA, "gold_droidcall.jsonl"))
    dd = J("r2e_decisions_gold_droidcall.json"); dd = dd.get("summary", dd)
    ncalls = collections.Counter(len(r["gold_calls"]) for r in D)
    info["gold_droidcall"] = dict(rows=len(D), single=ncalls[1], multi=sum(v for k, v in ncalls.items() if k >= 2),
                                  ref=ncalls[0], in_gram=dd["in_grammar"], tlen=dd["target_tokens_mean_incl_eos"],
                                  forced=dd["forced_frac"])
    # cross-set overlap for the fresh sets (r4c_overlap_*): masked-template share vs each earlier eval set
    cross = {k: J(f"r4c_overlap_heldout_fresh2_vs_{k}.json")["summary"]["masked_template_in_ref"]
             for k in ("gold_env_suite", "heldout_clean", "heldout_fresh", "teacher_synth_env")}
    cross_f = J("r4c_overlap_heldout_fresh_vs_heldout_clean.json")["summary"]["masked_template_in_ref"]
    # checks against quoted values
    check("gold_env_suite masked-template-in-train share", info["gold_env_suite"]["tmpl"], 0.140625)
    check("gold_env_suite difflib>=0.8 share", info["gold_env_suite"]["r08"], 0.3854166666666667)
    check("heldout_clean max difflib ratio to train", info["heldout_clean"]["rmax"], 0.784)
    check("fresh2 category mix pos/par/ref", (float(info["heldout_fresh2"]["pos"]), float(info["heldout_fresh2"]["par"]),
                                              float(info["heldout_fresh2"]["ref"])), (168.0, 18.0, 114.0))
    check("fresh2 value_not_in_query rows", float(info["heldout_fresh2"]["vniq"]), 20.0)

    I = info
    # forced share of the constrained-AR comparator's own outputs (forced / emitted tokens per row)
    car = [("gold\\_env\\_suite", "eval_r2e_car_r2_ar8_gold_SNone.json"), ("heldout\\_clean", "eval_r3a_car_r2_ar8_heldout_SNone.json"),
           ("heldout\\_fresh", "eval_r4e_car_fresh_copy_range_SNone.json"), ("heldout\\_fresh2", "eval_r5p_car_fresh2_copy_range_SNone.json")]
    carf = []
    for nm, f in car:
        R = rows_of(f)
        fo, em = statistics.mean(r["forced"] for r in R), statistics.mean(r["emitted"] for r in R)
        carf.append(f"{nm} {100 * fo / em:.1f}\\%")
        if f.startswith("eval_r2e"):
            check("constrained AR forced/emitted on gold_env_suite", (fo, em), (13.09, 18.52), tol=0.006)
    car_txt = " Share of the constrained-AR comparator's emitted tokens that were forced: " + ", ".join(carf) + "."
    def pct(x):
        return f"{100 * x:.1f}\\%"
    lines = [r"% Generated by paper/scripts/make_tables.py -- do not edit by hand (see tables/SOURCES.md, T1).",
             r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Data sets and splits}",
             r"\label{tab:datasets}",
             r"\begin{tabular}{@{}llrrrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Rows by gold} & \multicolumn{4}{c}{Overlap with training queries} & \multicolumn{2}{c}{Gold target} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(l){10-11}",
             r"Set & Role & Rows & 1 / 2 calls & \texttt{[]} & Tmpl. & Ratio$\ge$.8 & Max & Free val. & Tok. & Forced \\",
             r"\midrule",
             f"Training (synthetic) & train, r1--5 & {len(train):,} & {tk['single']:,}/{tk['parallel']:,} & {n_ref_train:,} & -- & -- & -- & -- & -- & -- \\\\",
             f"\\quad of which dev & health checks, r3--5 & {len(dev_ids)} & & & & & & & & \\\\"]
    for key, role in [("gold_env_suite", "eval r1--2"), ("heldout_clean", "test r3, dev r5"),
                      ("heldout_fresh", "test r4, dev r5"), ("heldout_fresh2", "\\textbf{test r5}")]:
        x = I[key]
        lines.append(f"\\texttt{{{key.replace('_', chr(92) + '_')}}} & {role} & {x['rows']} & {x['pos']}/{x['par']} & {x['ref']} & "
                     f"{pct(x['tmpl'])} & {pct(x['r08'])} & {x['rmax']:.3f} & {x['free'][0]}/{x['free'][1]} & "
                     f"{x['tlen']:.1f} & {pct(x['forced'])} \\\\")
    x = I["gold_droidcall"]
    lines += [f"DroidCall & out of domain & {x['rows']} & {x['single']}/{x['multi']}$^\\ast$ & {x['ref']} & "
              f"-- & -- & -- & -- & {x['tlen']:.1f}$^\\dagger$ & {pct(x['forced'])}$^\\dagger$ \\\\",
              r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\textwidth}{\scriptsize All evaluation sets except DroidCall use the six Needle environments "
              r"(5 tools each, same system prompts as training). Overlap columns compare each set's queries with the "
              r"8,984 training-pool queries: share whose value-masked template occurs in training, share with a difflib "
              r"ratio $\ge 0.8$ to some training query, the maximum ratio, and free-text gold values that occur verbatim in a "
              r"training query. Forced share: fraction of gold target tokens fixed by the JSON grammar and tool schema "
              r"(token automaton). Training refusals are " + f"{tk['missing']} missing, {tk['irrelevant']} irrelevant, "
              f"{tk['negation']} negation, {tk['invalid']} invalid; every evaluation set's refusal rows are 36/30/30/18 "
              r"(gold\_env\_suite: 24/18/18/12). Training targets are the template generator's own calls; the newly written "
              r"held-out sets were built after each previous round, have 0 exact-query overlap with training and with "
              r"gold\_env\_suite, and heldout\_fresh2 has 0\,\% masked-template overlap with every earlier set "
              f"(gold\\_env\\_suite, heldout\\_clean, heldout\\_fresh; heldout\\_fresh vs heldout\\_clean: {pct(cross_f)}). "
              f"{I['heldout_fresh']['vniq']} heldout\\_fresh and {I['heldout_fresh2']['vniq']} heldout\\_fresh2 rows have a gold value that is not a "
              r"query substring. $^\ast$2--4 calls. $^\dagger$Over the " + f"{x['in_gram']}" + r" of 200 DroidCall targets that fit the "
              r"56-token grammar. Templates shared with training make gold\_env\_suite partly in-distribution." + car_txt + "}",
              r"\end{table*}"]
    assert all(v == 0.0 for v in cross.values()), cross
    write("tab_datasets.tex", "\n".join(lines))
    return info


# ----------------------------------------------------------------------------- T2 main pre-registered results
PRIMARY = [
    # round, set, rows, AR file, {S: diffusion file}, quoted values (PAPER_NUMBERS.md) for the check
    (3, "heldout\\_clean", "eval_r3a_car_r2_ar8_heldout_SNone.json",
     {1: "eval_r3_primary_s12000_heldout_clean_skel_head90_S1.json", 2: "eval_r3_primary_s12000_heldout_clean_skel_head90_S2.json"},
     {1: (0.440, 0.626, (0.550, 0.705)), 2: (0.457, 0.649, (0.575, 0.726))}, "r3_primary.json"),
    (4, "heldout\\_fresh", "eval_r4e_car_fresh_copy_range_SNone.json",
     {1: "eval_r4_r4e_primary_fresh_S1.json", 2: "eval_r4_r4e_primary_fresh_S2.json"},
     {1: (0.463, 0.688, (0.616, 0.761)), 2: (0.527, 0.782, (0.713, 0.852))}, "r4_primary.json"),
    (5, "heldout\\_fresh2", "eval_r5p_car_fresh2_copy_range_SNone.json",
     {1: "eval_r5_r5p_primary_fresh2_S1.json", 2: "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json"},
     {1: (0.330, 0.538, (0.459, 0.619)), 2: (0.380, 0.620, (0.538, 0.702))}, "r5_primary.json"),
]


def t2_main():
    out = {}
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T2).",
             r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4.5pt}",
             r"\caption{Pre-registered primary comparisons, one new held-out set per round}",
             r"\label{tab:main}",
             ]
    NOTE_T2 = (r"300 rows per set. Exact = exact call-set match. Ratio = diffusion exact / AR exact on the same rows; the registered bar is "
             r"ratio $\ge 0.9$. Brackets: 95\% paired percentile bootstrap CIs (10{,}000 resamples, seed 0). "
             r"$\Delta$ = paired difference (diffusion $-$ AR) with the number of rows only diffusion / only AR got right. "
             r"McNemar: one-sided exact test, H$_1$: AR better. The AR comparator is the same 8-layer AR checkpoint in every "
             r"round, decoded under the same grammar (and, from round 4, the same prompt-derived value constraints) with "
             r"jump-forward over forced tokens. rr4 = plan reranking with $k{=}4$. ")
    lines += [r"\begin{tabular}{@{}lllcccccc@{}}", r"\toprule",
             r"Round & Diffusion model / decoder & $S$ & AR exact & Diffusion exact & Ratio & $\Delta$ (only D / only AR) & McNemar $p$ & Bar 0.9 \\",
             r"\midrule"]
    model = {3: ("r3: skeleton, len.\\ head", "round-3 ckpt, contiguous"), 4: ("r4: PAD-slot, copy+range", "round-4 ckpt"),
             5: ("r5: copy+range; $S{=}2$ rr4", "final ckpt, contiguous")}
    for rnd, setname, arf, dfs, quoted, src in PRIMARY:
        for S in (1, 2):
            st = compare(dfs[S], arf)
            out[(rnd, S)] = st
            qd, qr, qrci = quoted[S]
            check(f"round {rnd} S={S} diffusion exact", st["d"], qd)
            check(f"round {rnd} S={S} ratio", st["ratio"], qr, tol=6e-4)
            check(f"round {rnd} S={S} ratio CI (numpy bootstrap vs {src})", tuple(st["ratio_ci"]), qrci, tol=2.5e-3)
            mc = pexp(st["mcnemar"])
            if rnd in (4, 5):
                reg = J(src)["results"][f"S{S}"]
                check(f"round {rnd} S={S} McNemar p (rel.)", st["mcnemar"] / reg["mcnemar_p_one_sided_ar_better"], 1.0, tol=1e-6)
                check(f"round {rnd} S={S} non-inferiority p", st["noninf_p"], reg["noninf_p_one_sided"], tol=1e-9)
                check(f"round {rnd} S={S} only-D / only-AR", (float(st["only_d"]), float(st["only_a"])),
                      (float(reg["only_diffusion_right"]), float(reg["only_ar_right"])), tol=0)
                check(f"round {rnd} S={S} all CIs vs registered", tuple(st["d_ci"] + st["a_ci"] + st["ratio_ci"] + st["diff_ci"]),
                      tuple(reg["diff_exact_ci"] + reg["ar_exact_ci"] + reg["ratio_ci"] + reg["paired_diff_ci"]), tol=1e-9)
            if rnd == 3:
                # use the registered (pure-Python bootstrap) CIs of r3_primary.json; keep the numpy ones for the check log
                reg = J("r3_primary.json")["results"][f"S={S}"]
                check(f"round 3 S={S} exact CI numpy vs registered", tuple(st["d_ci"]), tuple(reg["exact_ci95"]), tol=2.5e-3)
                check(f"round 3 S={S} diff CI numpy vs registered", tuple(st["diff_ci"]),
                      tuple(reg["paired_diff_vs_constrained_AR"]["ci95"]), tol=2.5e-3)
                st = dict(st, d_ci=reg["exact_ci95"], ratio_ci=reg["ratio_ci95"], diff_ci=reg["paired_diff_vs_constrained_AR"]["ci95"])
                mc += "$^\\ddagger$"
            first = S == 1
            lab = (f"\\multirow{{2}}{{*}}{{{rnd}}}" if first else "")
            mdl = (f"\\multirow{{2}}{{*}}{{\\shortstack[l]{{{model[rnd][0]}\\\\[-1pt]\\scriptsize {model[rnd][1]}}}}}" if first else "")
            arcell = (f"\\multirow{{2}}{{*}}{{{n(st['a'])}\\,{ci(*st['a_ci'])}}}" if first else "")
            lines.append(f"{lab} & {mdl} & {S} & {arcell} & {n(st['d'])}\\,{ci(*st['d_ci'])} & "
                         f"{n(st['ratio'])}\\,{ci(*st['ratio_ci'])} & {n(st['diff'])}\\,{ci(*st['diff_ci'])} ({st['only_d']}/{st['only_a']}) & "
                         f"{mc} & \\textbf{{fail}} \\\\")
        lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\scriptsize\\quad set: \\texttt{{{setname}}}; source: \\texttt{{{src.replace('_', chr(92) + '_')}}}}} \\\\" +
                     ("" if rnd == 5 else r"[2pt]"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\textwidth}{\scriptsize " + NOTE_T2 + r"Not pre-registered and not in the table: round 1 (500 steps, gold\_env\_suite) "
              r"unconstrained diffusion scored 0.000 at $S\le16$ vs AR 0.615; round 2 (gold\_env\_suite, 192 rows, shares "
              r"templates with training) best one-forward diffusion 0.255 vs constrained AR 0.766 (ratio 0.33). "
              r"Round-3 CIs are the registered ones (pure-Python bootstrap; the numpy bootstrap of rounds 4--5 differs by "
              r"$\le$0.003); the round-3 AR CI and $^\ddagger$McNemar $p$ were computed here, post hoc, from the per-row files. The best non-oracle diffusion arm on heldout\_fresh2 (round-4 PAD model, not "
              r"eligible) reaches ratio 0.766 \ci{.684}{.853} (Table~\ref{tab:r5arms}).}",
              r"\end{table*}"]
    write("tab_main.tex", "\n".join(lines))
    return out


# ----------------------------------------------------------------------------- T3 round-5 arms on heldout_fresh2
AR5 = "eval_r5p_car_fresh2_copy_range_SNone.json"
R5_ARMS = [
    # label, group, file, quoted exact (r5f_tables.md)
    ("AR, grammar + copy/range (comparator)", "P", AR5, 0.613),
    ("AR, grammar only (no value constraints)", "pre", "eval_r5f_car_fresh2_base_SNone.json", 0.613),
    ("AR, copy/range + value refusal", "x", "eval_r5f_xcar_fresh2_copy_range+vr_SNone.json", 0.637),
    ("mid", None, None, None),
    ("Diffusion $S{=}1$ (primary)", "P", "eval_r5_r5p_primary_fresh2_S1.json", 0.330),
    ("Diffusion $S{=}2$, rerank $k{=}4$ (primary)", "P", "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json", 0.380),
    ("\\quad $S{=}2$ plain", "pre", "eval_r5_r5f_sec_s4000_S2.json", 0.337),
    ("\\quad $S{=}2$ + truncation fix (open)", "pre", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json", 0.350),
    ("\\quad $S{=}2$ + open + rerank $k{=}4$", "pre", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json", 0.400),
    ("\\quad $S{=}2$, rerank $k{=}8$", "x", "eval_r5_r5f_x_s4000_S2_rr8-align-l2-smix-fa.json", 0.397),
    ("\\quad $S{=}2$ rr4, numeric \\emph{appear}", "x", "eval_r5_r5f_x_appear_S2_rr4-align-l2-smix-fa.json", 0.410),
    ("\\quad $S{=}2$, no copy/range constraints", "x", "eval_r4_r5f_contig_noval_fresh2_S2.json", 0.313),
    ("Round-3 checkpoint, $S{=}2$ rr4", "pre", "eval_r5_r5f_sec_r3_S2_rr4-align-l2-smix-fa.json", 0.417),
    ("Round-4 PAD-slot model, $S{=}2$ (ineligible)", "pre", "eval_r4_r5f_pad_fresh2_S2.json", 0.470),
    ("mid", None, None, None),
    ("Oracle length, $S{=}2$ (upper bound)", "UB", "eval_r4_r5f_contig_oracle_fresh2_S2.json", 0.633),
]


def arm_cost(rows, is_ar):
    if is_ar:
        return statistics.mean(r["forwards"] - 1 for r in rows), None
    return statistics.mean(r["forwards"] for r in rows), statistics.mean(r.get("positions", 0) for r in rows)


def t3_r5():
    ar_rows = {r["id"]: r for r in rows_of(AR5)}
    call_ids = {i for i, r in ar_rows.items() if r["cat"] in ("positive", "parallel")}
    ref_ids = set(ar_rows) - call_ids
    check("fresh2 call/refusal row counts", (float(len(call_ids)), float(len(ref_ids))), (186.0, 114.0))
    q = J("r5f_tables.json")
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T3).",
             r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
             r"\caption{Round 5 on the final test set heldout\_fresh2, all arms}"]
    NOTE_T3 = (r"300 rows: 186 with a gold call, 114 refusals. All "
             r"arms are paired against the constrained AR comparator. Group: P = pre-registered primary, pre = listed in the "
             r"pre-registration, x = added after the primary was recorded (chosen with the test set visible), UB = uses the "
             r"gold length (not a valid decoder). Fwd/row: AR decode forwards (prefill excluded) or diffusion block forwards; "
             r"pos/row: block positions processed per row. Call / refusal: exact on the call rows / on the refusal rows, "
             r"with the paired difference to AR. rr4 = plan reranking with $k{=}4$. ")
    lines += [r"\label{tab:r5arms}",
             r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r"Arm & Grp & Exact & Ratio vs AR & Call rows & $\Delta$ call & Refusal rows & $\Delta$ refusal & Fwd / pos per row \\",
             r"\midrule"]
    res = {}
    for lab, grp, f, qexact in R5_ARMS:
        if lab == "mid":
            lines.append(r"\midrule")
            continue
        rows = rows_of(f)
        isar = f == AR5 or "car" in f
        ex = statistics.mean(int(bool(r["exact"])) for r in rows)
        check(f"r5 arm exact: {lab}", ex, qexact)
        if f == AR5:
            st = None
        else:
            st = compare(f, AR5)
        sc, sr = compare(f, AR5, call_ids), compare(f, AR5, ref_ids)
        fw, pos = arm_cost(rows, isar)
        res[lab] = dict(exact=ex, st=st, call=sc, ref=sr, fw=fw, pos=pos)
        exc = f"{n(ex)}\\,{ci(*(st['d_ci'] if st else sc['a_ci']))}" if st else \
            f"{n(ex)}\\,{ci(*paired([int(bool(r['exact'])) for r in rows], [int(bool(r['exact'])) for r in rows])['d_ci'])}"
        rat = f"{n(st['ratio'])}\\,{ci(*st['ratio_ci'])}" if st else "1"
        if st is None:
            dc = dr = "--"
        else:
            dc = f"{sgn(sc['diff'])}"
            dr = f"{sgn(sr['diff'])}"
        cost = f"{fw:.2f}" + (f" / {pos:.1f}" if pos is not None else "")
        bold = grp == "P"
        L = f"\\textbf{{{lab}}}" if bold else lab
        lines.append(f"{L} & {grp} & {exc} & {rat} & {n(sc['d'])} & {dc} & {n(sr['d'])} & {dr} & {cost} \\\\")
    P2 = res["Diffusion $S{=}2$, rerank $k{=}4$ (primary)"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\textwidth}{\scriptsize " + NOTE_T3 + r"Call-row deficit of the primary $S{=}2$ arm: "
              + sgn(P2["call"]["diff"]) + " " + ci(*P2["call"]["diff_ci"]) + "; refusal rows: "
              + sgn(P2["ref"]["diff"]) + " " + ci(*P2["ref"]["diff_ci"]) + ". "
              r"The oracle-length arm leaks the refusal decision through the length (all 114 refusal rows exact); on call rows "
              r"it stays at 0.68 of AR. Selection on the two dev sets chose the primary configuration by 2 rows out of 600; on "
              r"this test set the unselected round-3 checkpoint and the ineligible round-4 model are better.}",
              r"\end{table*}"]
    write("tab_r5_arms.tex", "\n".join(lines))
    # checks of the call/refusal split against RESULTS_r5.md section 3
    p2 = res["Diffusion $S{=}2$, rerank $k{=}4$ (primary)"]
    check("r5 S2 call-row exact", p2["call"]["d"], 0.237)
    check("r5 AR call-row exact", p2["call"]["a"], 0.602)
    check("r5 S2 refusal-row exact", p2["ref"]["d"], 0.614)
    check("r5 AR refusal-row exact", p2["ref"]["a"], 0.632)
    check("r5 S2 rr4 pos/row", p2["pos"], 125.6, tol=0.06)
    check("r5 S2 rr4 rounds/row", p2["fw"], 1.55, tol=0.006)
    check("r5 AR decode fwd/row", res["AR, grammar + copy/range (comparator)"]["fw"], 4.72, tol=0.006)
    ub = res["Oracle length, $S{=}2$ (upper bound)"]
    check("r5 UB oracle call-row exact", ub["call"]["d"], 0.409)
    check("r5 PAD S2 ratio", res["Round-4 PAD-slot model, $S{=}2$ (ineligible)"]["st"]["ratio"], 0.766)
    check("r5 PAD S2 ratio CI", tuple(res["Round-4 PAD-slot model, $S{=}2$ (ineligible)"]["st"]["ratio_ci"]), (0.684, 0.853), tol=6e-4)
    return res, call_ids, ref_ids


def t3b_categories():
    arms = [("AR", AR5), ("D $S{=}1$", "eval_r5_r5p_primary_fresh2_S1.json"),
            ("D $S{=}2$", "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json"),
            ("PAD $S{=}2$", "eval_r4_r5f_pad_fresh2_S2.json")]
    ar_rows = rows_of(AR5)
    cats = ["positive", "parallel", "missing", "irrelevant", "negation", "invalid"]
    q = J("r5f_tables.json")["per category"]
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T3b).",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
             r"\caption{heldout\_fresh2 exact by category. $\Delta$: primary $S{=}2$ minus AR, paired bootstrap 95\% CI "
             r"within the category. D1 / D2: primary diffusion at $S{=}1$ / $S{=}2$ (rr4); PAD: round-4 PAD-slot model at $S{=}2$ "
             r"(ineligible). Call rows = positive + parallel; the other four categories have gold \texttt{[]}.}",
             r"\label{tab:r5cat}", r"\begin{tabular}{@{}lrccccc@{}}", r"\toprule",
             r"Category & $n$ & AR & D1 & D2 & PAD & $\Delta$ D2 $-$ AR \\", r"\midrule"]
    groups = [("Call rows", ["positive", "parallel"]), ("Refusal rows", ["missing", "irrelevant", "negation", "invalid"])]
    for gname, gc in groups:
        for cat in gc:
            ids = {r["id"] for r in ar_rows if r["cat"] == cat}
            vals = []
            for a, f in arms:
                m = exact_map(f)
                vals.append(statistics.mean(m[i] for i in ids))
            st = compare(arms[2][1], AR5, ids)
            check(f"r5 category {cat}: AR exact", vals[0], q[cat]["AR copy_range"])
            check(f"r5 category {cat}: S2 exact", vals[2], q[cat]["diff S=2 (rr4)"])
            lines.append(f"\\quad {cat} & {len(ids)} & " + " & ".join(n(v) for v in vals) +
                         f" & {sgn(st['diff'])}\\,{ci(*st['diff_ci'])} \\\\")
            if cat == "positive":
                check("r5 positive paired diff CI", (st["diff"], *st["diff_ci"]), (-0.339, -0.423, -0.256), tol=6e-4)
            if cat == "parallel":
                check("r5 parallel paired diff CI", (st["diff"], *st["diff_ci"]), (-0.611, -0.833, -0.389), tol=6e-4)
        ids = {r["id"] for r in ar_rows if r["cat"] in gc}
        vals = [statistics.mean(exact_map(f)[i] for i in ids) for a, f in arms]
        st = compare(arms[2][1], AR5, ids)
        lines.append(f"\\textit{{{gname}}} & {len(ids)} & " + " & ".join(f"\\textit{{{n(v)}}}" for v in vals) +
                     f" & {sgn(st['diff'])}\\,{ci(*st['diff_ci'])} \\\\")
        if gname == "Call rows":
            lines.append(r"\midrule")
    allst = compare(arms[2][1], AR5)
    vals = [statistics.mean(exact_map(f).values()) for a, f in arms]
    lines += [r"\midrule", "All & 300 & " + " & ".join(n(v) for v in vals) + f" & {sgn(allst['diff'])}\\,{ci(*allst['diff_ci'])} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_r5_categories.tex", "\n".join(lines))


def t3c_errors():
    st = J("r5f_tables.json")["stages"]
    sel = [("AR", "AR copy_range (comparator)"), ("D1", "diff primary S=1"),
           ("D2", "diff primary S=2 (rr4)"), ("D2$^{-}$", "diff s4000 no copy/range S2"),
           ("PAD", "diff r4 PAD S2")]
    keys = [("exact", "Exact"), ("refusal-vs-call wrong", "Refusal vs call wrong"), ("tool names wrong", "Tool name wrong"),
            ("#calls / key set wrong", "\\#calls / keys wrong"), ("structure right, a value wrong", "Only a value wrong")]
    lines = [r"% Generated by paper/scripts/make_tables.py from r5f_tables.json (see tables/SOURCES.md, T3c).",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Where the 300 heldout\_fresh2 rows are lost}",
             r"\label{tab:r5errors}", r"\begin{tabular}{@{}l" + "c" * len(sel) + r"@{}}", r"\toprule",
             "Stage & " + " & ".join(s[0] for s in sel) + r" \\", r"\midrule"]
    for k, lab in keys:
        lines.append(lab + " & " + " & ".join(str(st[s[1]]["stages"].get(k, 0)) for s in sel) + r" \\")
    lines.append(r"\midrule")
    lines.append("Wrong values & " + " & ".join(f"{st[s[1]]['value_anatomy']['wrong']}" for s in sel) + r" \\")
    lines.append("\\quad with stutter & " + " & ".join(str(st[s[1]]["value_anatomy"]["repetition"]) for s in sel) + r" \\")
    lines.append("\\quad truncated strings & " + " & ".join(str(st[s[1]]["str_anatomy"]["str_trunc"]) for s in sel) + r" \\")
    lines.append("Refusal decision right & " + " & ".join(f"{st[s[1]]['decisions'][0]}" for s in sel) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\columnwidth}{\scriptsize Upper block: rows by the first failing stage of each output, same rule for "
              r"both decoders (sums to 300). Lower block: \emph{value} counts (a row can have several wrong values; AR has 36 "
              r"wrong values in 33 rows), except the last line (rows). D1 / D2: primary diffusion $S{=}1$ / $S{=}2$ with plan "
              r"reranking $k{=}4$; D2$^{-}$: plain $S{=}2$ without copy/range constraints (no reranking); PAD: round-4 model, "
              r"$S{=}2$. Stutter = wrong value with an adjacent repeated token span. Parse failures are 0 for every arm.}",
              r"\end{table}"]
    # cross-check stage sums = 300 and the two quoted stutter numbers
    for s in sel:
        tot = sum(st[s[1]]["stages"].values())
        check(f"stage counts sum to 300 ({s[1]})", float(tot), 300.0)
    check("stutter no copy/range vs with (S2)", (float(st["diff s4000 no copy/range S2"]["value_anatomy"]["repetition"]),
                                                float(st["diff primary S=2 (rr4)"]["value_anatomy"]["repetition"])), (72.0, 6.0))
    write("tab_r5_errors.tex", "\n".join(lines))


# ----------------------------------------------------------------------------- T4 speed
BENCH = {"mps": "r5_bench_r5e_bench_fresh2_mps.json", "cpu1": "r5_bench_r5e_bench_fresh2_cpu1.json",
         "cpu4": "r5_bench_r5e_bench_fresh2_cpu4.json", "cpu1r": "r5_bench_r5e_bench_fresh2_rep_cpu1.json",
         "cpu4r": "r5_bench_r5e_bench_fresh2_rep_cpu4.json"}
ARMS = ("car_copy_range", "diff_S1", "diff_S2")


def t4_speed():
    B = {k: J(v) for k, v in BENCH.items()}
    load = {k: B[k]["summary"]["loadavg_start"][0] for k in B}
    res = {}
    for k, b in B.items():
        rows = b["rows"]
        # per-row decode_ms is the median of the 5 reps: re-derive it
        for ro in rows:
            for a in ARMS:
                assert abs(statistics.median(ro[a]["decode_ms_reps"]) - ro[a]["decode_ms"]) < 2e-3, (k, a, ro["id"])
        r = {}
        for a in ARMS:
            r[a] = {m: statistics.mean(ro[a][m] for ro in rows) for m in ("decode_ms", "forward_ms", "grammar_ms", "forwards", "positions")}
            r[a]["exact"] = statistics.mean(int(bool(ro[a]["exact"])) for ro in rows)
            r[a]["engine_t1b"] = statistics.mean(ro[a]["engine"]["t1b/cpu"]["ms"] for ro in rows)
            r[a]["engine_t4"] = statistics.mean(ro[a]["engine"]["t4native/wall"]["ms"] for ro in rows)
        for a in ARMS[1:]:
            for m in ("decode_ms", "forward_ms"):
                num = [ro["car_copy_range"][m] for ro in rows]
                den = [ro[a][m] for ro in rows]
                r[a][m + "_ratio"] = (sum(num) / sum(den), boot_ratio(num, den))
            for e, key in (("engine_t1b", "t1b/cpu"), ("engine_t4", "t4native/wall")):
                num = [ro["car_copy_range"]["engine"][key]["ms"] for ro in rows]
                den = [ro[a]["engine"][key]["ms"] for ro in rows]
                r[a][e + "_ratio"] = (sum(num) / sum(den), boot_ratio(num, den))
            q = b["summary"][a]["speedup_vs_car_copy_range"]
            check(f"bench {k} {a} wall ratio + CI vs json", (r[a]["decode_ms_ratio"][0], *r[a]["decode_ms_ratio"][1]),
                  (q["decode_ms"]["ratio"], *q["decode_ms"]["ci95"]), tol=1e-6)
        res[k] = r
    # cross-device same-arm ratio (r5g_review): CPU1-repeat time / MPS time
    for a, want in (("car_copy_range", (0.25, 0.22, 0.29)), ("diff_S1", (0.39, 0.33, 0.46)), ("diff_S2", (0.60, 0.50, 0.73))):
        num = [ro[a]["decode_ms"] for ro in B["cpu1r"]["rows"]]
        den = [ro[a]["decode_ms"] for ro in B["mps"]["rows"]]
        assert [ro["id"] for ro in B["cpu1r"]["rows"]] == [ro["id"] for ro in B["mps"]["rows"]]
        got = (sum(num) / sum(den), *boot_ratio(num, den))
        check(f"r5g CPU1rep/MPS same-arm time ratio {a}", got, want, tol=0.006)
    m, c1, c1r, c4r = res["mps"], res["cpu1"], res["cpu1r"], res["cpu4r"]
    # Sensitivity (estimate, not a measurement): the bench feeds AR's forced lead token (chunk of length 1 on every
    # row) as its own forward after the prompt prefill, whereas the accuracy runs fuse it into the prefill chunk
    # (eval chunks[0] = prompt_len + 1). Remove one average-cost forward per row from AR (port) or C(1) (engine).
    C1 = J("engine_timing.json")["runs"]["t1b"]["cpu"]["costs"]["C_ms"]["1"]
    lead = {}
    for k in ("mps", "cpu1r"):
        rows = B[k]["rows"]
        assert all(ro["car_copy_range"]["chunks"][0] == 1 for ro in rows)
        adj = [ro["car_copy_range"]["decode_ms"] - ro["car_copy_range"]["forward_ms"] / ro["car_copy_range"]["forwards"] for ro in rows]
        for a in ARMS[1:]:
            den = [ro[a]["decode_ms"] for ro in rows]
            lead[(k, a)] = (sum(adj) / sum(den), boot_ratio(adj, den))
    rows = B["mps"]["rows"]
    adj = [ro["car_copy_range"]["engine"]["t1b/cpu"]["ms"] - C1 for ro in rows]
    for a in ARMS[1:]:
        den = [ro[a]["engine"]["t1b/cpu"]["ms"] for ro in rows]
        lead[("eng", a)] = (sum(adj) / sum(den), boot_ratio(adj, den))

    def lr(k):
        return f"{lead[(k, 'diff_S1')][0]:.2f}$\\times$ / {lead[(k, 'diff_S2')][0]:.2f}$\\times$"
    lead_txt = (r" The bench feeds AR's forced first token as a separate 1-token forward after the prefill (the accuracy runs "
                r"fuse it into the prefill); without that forward the speed-ups would be about " + lr("mps") + " (MPS), "
                + lr("cpu1r") + " (CPU 1-thread repeat) and " + lr("eng") + r" (engine, 1 thread) at $S{=}1$ / $S{=}2$ "
                r"(estimate, not measured); no verdict changes.")
    LEAD.update(lead)
    check("MPS S1/S2 wall ratio", (m["diff_S1"]["decode_ms_ratio"][0], m["diff_S2"]["decode_ms_ratio"][0]), (4.94, 1.92), tol=0.006)
    check("engine t1b S1/S2 ratio", (m["diff_S1"]["engine_t1b_ratio"][0], m["diff_S2"]["engine_t1b_ratio"][0]), (0.67, 0.13), tol=0.006)
    check("engine t1b ms AR/S1/S2", (m["car_copy_range"]["engine_t1b"], m["diff_S1"]["engine_t1b"], m["diff_S2"]["engine_t1b"]),
          (19.5, 28.9, 144.8), tol=0.06)

    def rowline(label, rr, key, msk="decode_ms", note=""):
        a, s1, s2 = rr["car_copy_range"], rr["diff_S1"], rr["diff_S2"]
        r1, r2 = s1[key], s2[key]
        return (f"{label}{note} & {a[msk]:.1f} & {s1[msk]:.1f} & {s2[msk]:.1f} & "
                f"{r1[0]:.2f}$\\times$\\,{ci(r1[1][0], r1[1][1], 2)} & {r2[0]:.2f}$\\times$\\,{ci(r2[1][0], r2[1][1], 2)} \\\\")

    lines = [r"% Generated by paper/scripts/make_tables.py from the r5 bench JSONs (see tables/SOURCES.md, T4).",
             r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
             r"\caption{Decode latency by hardware regime, round 5}",
             r"\label{tab:speed}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Decode ms / row} & \multicolumn{2}{c}{Speed-up of diffusion (AR / D)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
             r"Regime (implementation, device) & AR & D $S{=}1$ & D $S{=}2$ rr4 & $S{=}1$ & $S{=}2$ \\", r"\midrule",
             r"\multicolumn{6}{@{}l}{\emph{Per-forward cost roughly flat (launch-bound PyTorch port on the Apple M3 Max GPU)}} \\",
             rowline("MPS, measured wall (C1)", m, "decode_ms_ratio", note=f" (load {load['mps']:.1f})"),
             rowline("MPS, model forward time only", m, "forward_ms_ratio", msk="forward_ms"),
             r"\multicolumn{6}{@{}l}{\emph{Same PyTorch port on the CPU (fixed per-call overhead plus positions)}} \\",
             rowline("CPU 1 thread, wall (C2, registered run)", c1, "decode_ms_ratio", note=f" (load {load['cpu1']:.1f})"),
             rowline("CPU 1 thread, wall, repeat by load rule", c1r, "decode_ms_ratio", note=f" (load {load['cpu1r']:.1f})"),
             rowline("CPU 4 threads, wall, repeat", c4r, "decode_ms_ratio", note=f" (load {load['cpu4r']:.1f})"),
             r"\multicolumn{6}{@{}l}{\emph{Cost proportional to positions (2-bit C++ Needle engine, calibrated cost model)}} \\",
             rowline("Engine model, 1 thread (C3)", m, "engine_t1b_ratio", msk="engine_t1b"),
             rowline("Engine model, 4 threads", m, "engine_t4_ratio", msk="engine_t4"),
             r"\midrule",
             f"Decode forwards / row$^\\ast$ & {m['car_copy_range']['forwards'] - 0:.2f} & {m['diff_S1']['forwards']:.2f} & {m['diff_S2']['forwards']:.2f} & & \\\\",
             f"Positions / row & {m['car_copy_range']['positions']:.1f} & {m['diff_S1']['positions']:.1f} & {m['diff_S2']['positions']:.1f} & & \\\\",
             f"ms / forward, MPS & {B['mps']['summary']['car_copy_range']['ms_per_forward']:.1f} & {B['mps']['summary']['diff_S1']['ms_per_forward']:.1f} & {B['mps']['summary']['diff_S2']['ms_per_forward']:.1f} & & \\\\",
             f"ms / forward (mean over forwards), CPU 1 thread, repeat & {B['cpu1r']['summary']['car_copy_range']['ms_per_forward']:.1f} & {B['cpu1r']['summary']['diff_S1']['ms_per_forward']:.1f} & {B['cpu1r']['summary']['diff_S2']['ms_per_forward']:.1f} & & \\\\",
             f"Python grammar ms / row, MPS / CPU1 rep. & {m['car_copy_range']['grammar_ms']:.1f} / {c1r['car_copy_range']['grammar_ms']:.1f} & {m['diff_S1']['grammar_ms']:.1f} / {c1r['diff_S1']['grammar_ms']:.1f} & {m['diff_S2']['grammar_ms']:.1f} / {c1r['diff_S2']['grammar_ms']:.1f} & & \\\\",
             r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
             r"\parbox{\textwidth}{\scriptsize 64 heldout\_fresh2 rows, batch 1, fp32, 8 layers for both models; per-row "
             r"median of 5 repetitions, then the mean over rows; prompt prefill excluded on both sides. Speed-up = AR time / "
             r"diffusion time, so $>1$ means diffusion is faster; brackets: 95\% paired bootstrap over rows (timing "
             r"repetitions are not resampled). Accuracy on these rows differs a lot: AR " + f"{m['car_copy_range']['exact']:.3f}"
             + r", diffusion $S{=}1$ " + f"{m['diff_S1']['exact']:.3f}" + r", $S{=}2$ " + f"{m['diff_S2']['exact']:.3f}"
             + r". Decoded texts are identical across devices and equal to the accuracy runs on 64/64 rows. rr4 = plan "
             r"reranking with $k{=}4$. $^\ast$AR's 5.52 includes the forced first token fed as its own forward (4.52 on these "
             r"rows in the accuracy runs). The MPS port is the slowest device for every arm (CPU 1-thread repeat time / MPS "
             r"time: AR 0.25\ci{.22}{.29}, $S{=}1$ 0.39\ci{.33}{.46}, $S{=}2$ 0.60\ci{.50}{.73}); the CPU is the fastest device for "
             r"both models on this machine, so the MPS row illustrates a launch-bound regime, not a deployment choice. MPS "
             r"grammar time is inflated by machine load (about 2.5$\times$ the quiet CPU time for the same host code). Of the CPU "
             r"runs, only the 1-thread repeat started below the pre-registered load threshold (16 on 16 cores); the registered "
             r"C2 run started at 33.8 and was repeated as the rule prescribes (both runs: supported at $S{=}1$, not at "
             r"$S{=}2$). The MPS run started at 9.1 and ended at 31.8. The engine rows are a cost "
             r"model built from timings of the real 2-bit engine's AR-style $k$-token forwards ($C(k)$ roughly linear in $k$); "
             r"a bidirectional block forward was never run inside the engine. Engine cost on all 300 rows: 0.70$\times$ / "
             r"0.14$\times$." + lead_txt + "}",
             r"\end{table*}"]
    write("tab_speed.tex", "\n".join(lines))
    return res


# ----------------------------------------------------------------------------- T5 decoder ablation ladder
def t5_ablation():
    lad = J("r5f_tables.json")["ladder"]
    keep = ["value constraints (copy + range)", "truncation fix (open) alone", "plan reranking k=2", "plan reranking k=4 (selected)",
            "k=4 -> k=8", "rr4: struct-sig/chain-score -> align/mix/fa", "rr4: fwd-all off -> on", "open on top of rr4",
            "S=1 -> S=2 plain", "S=2 -> S=3 (plain)", "S=2 -> S=3 (rr4)", "range -> appear (rr4)",
            "retraining: r3 ckpt -> s4000 (rr4)", "layout: r4 PAD S2 -> s4000 contig S2_rr4", "AR: base -> copy_range"]
    pretty = {"value constraints (copy + range)": "Copy/range constraints$^{x}$",
              "truncation fix (open) alone": "+ truncation fix (\\emph{open})",
              "plan reranking k=2": "+ plan reranking, $k{=}2$$^{x}$",
              "plan reranking k=4 (selected)": "+ plan reranking, $k{=}4$ (sel.)",
              "k=4 -> k=8": "rerank $k{=}4 \\to 8$$^{x}$",
              "rr4: struct-sig/chain-score -> align/mix/fa": "rerank score chain$\\to$align$^{x}$",
              "rr4: fwd-all off -> on": "rerank: forward all cands.$^{x}$",
              "open on top of rr4": "\\emph{open} on top of rr4",
              "S=1 -> S=2 plain": "$S{=}1 \\to 2$ (plain)",
              "S=2 -> S=3 (plain)": "$S{=}2 \\to 3$ (plain)$^{x}$",
              "S=2 -> S=3 (rr4)": "$S{=}2 \\to 3$ (rr4)$^{x}$",
              "range -> appear (rr4)": "num.\\ range$\\to$\\emph{appear}$^{x}$",
              "retraining: r3 ckpt -> s4000 (rr4)": "Ckpt round 3$\\to$5 (rr4)",
              "layout: r4 PAD S2 -> s4000 contig S2_rr4": "Model r4 PAD$\\to$r5 (sel.)",
              "AR: base -> copy_range": "AR: + copy/range"}
    by = {x["step"]: x for x in lad}
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T5).",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Decoder ablation ladder}",
             r"\label{tab:ablation}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Step & Exact & $\Delta$ exact & $+$/$-$ \\", r"\midrule"]
    for k in keep:
        x = by[k]
        st = compare(x["to"], x["from"])
        q = x["stats"]
        check(f"ladder '{k}' diff + CI", (st["diff"], *st["diff_ci"]), (q["paired_diff"], *q["paired_diff_ci"]), tol=1e-9)
        if k in ("retraining: r3 ckpt -> s4000 (rr4)", "AR: base -> copy_range"):
            lines.append(r"\midrule")
        lines.append(f"{pretty[k]} & {st['d']:.3f} & {sgn(st['diff'])}\\,{ci(*st['diff_ci'])} & {st['only_d']}/{st['only_a']} \\\\")
    # earlier-round evidence for the decoder contributions
    r2 = [("Unconstrained", "eval_r2d_diff8_gold_none_S1.json"), ("Skeleton grammar", "eval_r2d_r2_diff8_gold_skel_S0.json"),
          ("Grammar, no deferral", "eval_r2d_r2_diff8_gold_gramnodefer_S1.json")]
    lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{Round 2, gold\_env\_suite, 1 forward: exact (parse failures)}} \\"]
    for lab, f in r2:
        s = J(f)["summary"]
        lines.append(f"\\quad {lab} & {s['exact']:.3f} & ({s['parse_fail']:.3f}) & \\\\")
    check("r2 unconstrained S=1 exact / parse_fail", (J(r2[0][1])["summary"]["exact"], J(r2[0][1])["summary"]["parse_fail"]), (0.052, 0.938), tol=6e-4)
    r4 = J("r4e_tables.json")["fresh"]
    a = r4["diff r4 pad, no copy/range S=2"]["file"]
    b = r4["**diff r4 primary S=2**"]["file"]
    st = compare(b, a)
    car_b = r4["constrained AR base (no new constraints)"]["file"]
    car_c = r4["**constrained AR copy_range (comparator)**"]["file"]
    st_ar = compare(car_c, car_b)
    lines += [r"\multicolumn{4}{@{}l}{\emph{Round 4, heldout\_fresh: + copy/range}} \\",
              f"\\quad Diffusion PAD $S{{=}}2$ & {st['d']:.3f} & {sgn(st['diff'])}\\,{ci(*st['diff_ci'])} & {st['only_d']}/{st['only_a']} \\\\",
              f"\\quad Constrained AR & {st_ar['d']:.3f} & {sgn(st_ar['diff'])}\\,{ci(*st_ar['diff_ci'])} & {st_ar['only_d']}/{st_ar['only_a']} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\columnwidth}{\scriptsize heldout\_fresh2, 300 rows, final round-5 checkpoint, $S{=}2$ unless noted. "
              r"Each step is paired on the same rows: exact after the step, change with 95\% bootstrap CI (descriptive, not "
              r"corrected for multiplicity), rows fixed / broken. Steps marked + start from plain $S{=}2$ with copy/range "
              r"(0.337); the first row ends there. rr4 = plan reranking with $k{=}4$. $^{x}$: the step involves an arm added "
              r"after the test set was seen. The round-4 rows compare two arms pre-listed in the round-4 registration.}",
              r"\end{table}"]
    check("r4 constraints effect on diffusion S=2 (0.480 -> 0.527)", (st["a"], st["d"]), (0.480, 0.527), tol=6e-4)
    write("tab_ablation.tex", "\n".join(lines))


# ----------------------------------------------------------------------------- T6 SAN adaptation facts
def t6_san():
    s20, s8, s4 = (J(f"sanity_loss_{d}L.json")["summary"] for d in (20, 8, 4))
    cfg = J("config.json", os.path.join(ROOT, "data_dl", "needle3"))
    cact = os.path.getsize(os.path.join(ROOT, "data_dl", "needle3_engine", "needle3.cact"))
    r5 = rows_of("eval_r5_r5p_primary_fresh2_S1.json")
    zero5 = sum(1 for r in r5 if r["forwards"] == 0)
    lb5 = statistics.mean(r["L_b"] for r in r5)
    gl = J("r2e_decisions_heldout_fresh2.json"); gold_len = gl.get("summary", gl)["target_tokens_mean_incl_eos"]
    r3p = J("r3_primary.json")["results"]["S=1"]
    check("r5 zero-forward rows", float(zero5), 68.0)
    check("r5 mean L_b", lb5, 26.3, tol=0.05)
    # Constants from logs (not recomputable from a results file); see SOURCES.md T6.
    P20, P8, P4, P8LEN = 120_948_784, 52_154_848, 29_223_536, 52_386_144   # progress.log lines 8/10/13; r3_train.log 'trainable='
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T6). Log-only values are constants in the script.",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{SAN-specific facts of the adaptation (8-layer ladder subnetwork of Needle 3).}",
             r"\label{tab:san}", r"\begin{tabular}{@{}p{0.36\columnwidth}p{0.6\columnwidth}@{}}", r"\toprule",
             r"Item & Value \\", r"\midrule",
             f"Base model & Needle 3 SAN, 20 layers, $d{{=}}{cfg['hidden_size']}$, {cfg['num_attention_heads']} heads / {cfg['num_key_value_heads']} KV, "
             f"vocab {cfg['vocab_size']:,}; engram sites 3,7,11,15,19 (2/3-grams, {cfg['extras']['engram']['slots']:,} slots); 4 hyper-connection lanes \\\\",
             f"Parameters (our port) & 20L {P20/1e6:.1f}M; 8L rung {P8/1e6:.1f}M (+{(P8LEN - P8)/1e6:.2f}M length head); 4L {P4/1e6:.1f}M \\\\",
             f"Shipped engine & 2-bit \\texttt{{needle3.cact}}, {cact/1e6:.1f}\\,MB (20 layers) \\\\",
             r"Ladder rung used & layers 0,4,6,9,11,14,16,19 (bisection order); hyper-connection lane offsets from sub-position \\",
             f"Zero-shot call NLL / token acc.\\ by depth (32 prompts) & 20L {s20['mean_call_nll_all']:.2f} / {s20['mean_argmax_acc_all']:.2f}; "
             f"8L {s8['mean_call_nll_all']:.2f} / {s8['mean_argmax_acc_all']:.2f}; 4L {s4['mean_call_nll_all']:.2f} / {s4['mean_argmax_acc_all']:.2f} \\\\",
             r"\midrule",
             r"\textsc{[mask]} token & id 22 (\texttt{<imagen>}), an untrained modality marker; embedding norm 1504.5 vs median 665.9; moved only 0.25 ($L_2$) in 500 steps \\",
             r"Symptom & non-pad acc.\ 0.87--1.00 when the left neighbour is visible, 0.33/0.21/0.08 when it is \textsc{[mask]} ($t{=}0.1/0.5/1$) \\",
             r"Fix: re-init to mean direction at median norm & 100-step A/B: non-pad acc.\ 0.340 vs 0.275, CE 3.83 vs 5.28, pad acc.\ 0.43 vs 0.00 \\",
             r"Engram under \textsc{[mask]} & \emph{hash\_mask} (mask id hashed as a token) vs \emph{zero\_masked} (n-grams containing a mask read zero); one 100-step pilot each, masked-token acc.\ (PAD included) 0.300 vs 0.468, loss 5.23 vs 5.08 $\Rightarrow$ zero\_masked \\",
             r"Output shift & position $r$ predicted from hidden state $r{-}1$ (keeps the AR head) \\",
             r"\midrule",
             f"Length head (r3--5) & MLP on the prompt's last hidden state, quantile $q{{=}}0.9$; coverage {r3p['len_coverage']:.3f} (r3), 0.903 (r5); "
             f"r5 mean block {lb5:.1f} vs gold {gold_len:.1f} tokens; {zero5}/300 rows decided as refusal with 0 forwards \\\\",
             r"Training lineage & AR fine-tune 2,000 steps $\to$ +12,000 diffusion (r3) $\to$ r4 PAD-slot +2,739, or r5 contiguous +4,000 \\",
             r"Port checks & KV/prefix-cache equivalence $\le 9.1{\times}10^{-13}$ (fp64); Flax parity $\approx 5{\times}10^{-6}$ (fp32) \\",
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_san.tex", "\n".join(lines))


# ----------------------------------------------------------------------------- T7 Dust appendix
def t7_dust():
    E = os.path.join(ROOT, "experiments")
    ste200 = {(r["bits"], r["sites"]): r for r in jsonl(os.path.join(E, "scan_ste_adam.jsonl"))}
    ste600 = {(r["bits"], r["sites"]): r for r in jsonl(os.path.join(E, "scan_ste_adam600.jsonl"))}
    ta = jsonl(os.path.join(E, "train_adam.jsonl"))
    dust_fp32 = min((r for r in ta if r["bits"] == 0 and r["step"] == 200), key=lambda r: r["val"])
    bp = ste200[(0, "none")]["best_val"]
    check("Dust fp32 val at 200 / backprop", (dust_fp32["val"], bp), (6.432, 5.789), tol=6e-4)
    ps = J("probe_sigma.json", E)["2bit"]["1.0"]
    ste_cos = (ps["ste_vs_oracle"]["attn_out"], ps["ste_vs_oracle"]["mlp"])
    bp_cos = (ps["bp32_vs_oracle"]["attn_out"], ps["bp32_vs_oracle"]["mlp"])
    # discrete bottleneck, copy K=32 (experiments/discrete/results.jsonl)
    D = jsonl(os.path.join(E, "discrete", "results.jsonl"))
    D = [r for r in D if not (r["method"] == "oracle" and r["task"] == "copy" and r["K"] == 32 and r["final_tok_acc"] < 0.5)]

    def sel(task, K, method, lr, **kw):
        rs = [r for r in D if r["task"] == task and r["K"] == K and r["method"] == method and r["lr"] == lr
              and (r.get("diversity") or 0) == 0 and all(r.get(k) == v for k, v in kw.items())]
        return rs

    def fe(r):
        return 3 + (r.get("population") or 0) + 3 * (r.get("dec_draws") or 0) if r["method"] in ("dust", "reinforce_loo") else 3

    def summ(rs):
        assert len(rs) == 3, (len(rs), rs[:1])
        vals = [r["steps_to_99tok"] if r["steps_to_99tok"] is not None else 10 ** 9 for r in rs]
        med = statistics.median(vals)
        solved = sum(1 for r in rs if r["steps_to_99tok"] is not None)
        feq = fe(rs[0])
        return solved, (None if med >= 10 ** 9 else int(med)), feq, statistics.mean(r["final_tok_acc"] for r in rs)

    copy_rows = [("STE ($\\tau{=}0.5$)", sel("copy", 32, "ste", 3e-3, tau=0.5)),
                 ("Gumbel-ST ($\\tau{=}2$)", sel("copy", 32, "gumbel", 3e-3, tau=2.0)),
                 ("Dust $P{=}64$, $\\sigma{=}2$ +pd8", sel("copy", 32, "dust", 3e-3, population=64, sigma=2.0, dec_draws=8)),
                 ("Dust $P{=}256$, $\\sigma{=}2$ +pd8", sel("copy", 32, "dust", 1e-3, population=256, sigma=2.0, dec_draws=8)),
                 ("Dust $P{=}256$, $\\sigma{=}4$", sel("copy", 32, "dust", 3e-3, population=256, sigma=4.0, dec_draws=0)),
                 ("RLOO $P{=}64$", sel("copy", 32, "reinforce_loo", 3e-3, population=64, dec_draws=0)),
                 ("REINFORCE", sel("copy", 32, "reinforce", 1e-3)),
                 ("Frozen enc.", sel("copy", 32, "frozen", 3e-3))]
    quoted = {"STE ($\\tau{=}0.5$)": (3, 50, 3), "Gumbel-ST ($\\tau{=}2$)": (3, 75, 3),
              "Dust $P{=}64$, $\\sigma{=}2$ +pd8": (2, 100, 91), "Dust $P{=}256$, $\\sigma{=}2$ +pd8": (3, 250, 283),
              "Dust $P{=}256$, $\\sigma{=}4$": (2, 375, 259)}
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T7).",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{The Dust track}",
             r"\label{tab:dust}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"\multicolumn{5}{@{}l}{\emph{(a) Low-bit activations: val.\ loss gap to fp32 backprop (nats)}} \\",
             r"Arm & 200 st. & 600 st. & & \\", r"\midrule"]
    NOTE_T7 = (r"(a) Activation quantization, 4-layer $d{=}256$ GPT, 200 AdamW steps, one "
             r"seed: held-out loss gap of STE fake-quantization to fp32 backprop, and the cost of Dust's estimator variance "
             r"alone (fp32, $P{=}256$); STE fake-quantizes block Linear outputs. Cosines: to a $P{=}4096$ Dust estimate of the "
             r"smoothed 2-bit gradient (jitter = 1 bin), attention-output and MLP groups. (b) Hard discrete bottleneck (copy, $K{=}32$ codes, $V{=}16$, 3 seeds): seeds reaching "
             r"99\% token accuracy, median steps, decoder forward-equivalents per step (backward $=2$ forwards) and to 99\%. "
             r"+pd8: the decoder is also trained on 8 perturbed code draws per step. RLOO: compute-matched REINFORCE with a "
             r"leave-one-out baseline. (c) Our Dust estimator for the SAN (\texttt{dust\_san.py}).")
    for bits in (4, 3, 2):
        g6 = ste600.get((bits, "blocks"))
        lines.append(f"STE, {bits}-bit & $+${ste200[(bits, 'blocks')]['gap']:.3f} & "
                     + (f"$+${g6['gap']:.3f}" if g6 else "--") + r" & & \\")
    lines.append(f"Dust, fp32, $P{{=}}256$ & $+${dust_fp32['val'] - bp:.3f} & -- & & \\\\")
    lines.append(f"cos to oracle (2-bit): STE & {min(ste_cos):.2f}--{max(ste_cos):.2f} & & & \\\\")
    lines.append(f"\\quad fp32 backprop & {min(bp_cos):.2f}--{max(bp_cos):.2f} & & & \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{(b) Discrete bottleneck, copy $K{=}32$}} \\",
              r"Estimator & Solved & Steps & Fwd/step & Fwd to 99\% \\", r"\midrule"]
    for lab, rs in copy_rows:
        s, med, feq, acc = summ(rs)
        if lab in quoted:
            check(f"discrete copy K=32 {lab}: solved/median/fwd-eq", (float(s), float(med or -1), float(feq)),
                  tuple(float(v) for v in quoted[lab]), tol=0)
        last = f"{med * feq:,}" if med is not None else "(acc.\\ " + f"{acc:.2f})"
        lines.append(f"{lab} & {s}/3 & {med if med is not None else 'never'} & {feq} & {last} \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{(c) Dust estimator for the SAN}} \\", r"\midrule",
              r"\multicolumn{5}{@{}p{0.95\columnwidth}@{}}{Exact gradient reassembly from true site errors: 116 tensors, worst relative error $2.6{\times}10^{-15}$ (fp64).} \\",
              r"\multicolumn{5}{@{}p{0.95\columnwidth}@{}}{Oracle targets ($K{=}1024$, fp64): local kinds cosine 0.95--0.999, $\beta$ 0.93--1.02; writer/hub/head sites cosine 0.85--0.95, $\beta$ 0.94--1.03; router sites past layer 0 cosine 0.97--0.997 (layer-0 routers noise-dominated).} \\",
              r"\multicolumn{5}{@{}p{0.95\columnwidth}@{}}{Full estimate vs backprop, tiny SAN: most groups cosine 0.3--0.6 at $P{=}1024$ (variance-limited).} \\",
              r"\multicolumn{5}{@{}p{0.95\columnwidth}@{}}{Cost at SAN-dev ($P{=}256$, MPS): 9.8\,s/step vs 0.19\,s backprop (53$\times$; 44$\times$ in an earlier run); 20-step loss 7.316 vs 7.234.} \\",
              r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\columnwidth}{\scriptsize " + NOTE_T7 + "}", r"\end{table}"]
    write("tab_dust.tex", "\n".join(lines))


# ----------------------------------------------------------------------------- T2b secondary sets
def t2b_secondary():
    sets = [("r3", "gold\\_env\\_suite", "eval_r2e_car_r2_ar8_gold_SNone.json",
             ["eval_r3_s12000_gold_skel_head90_S1.json", "eval_r3_s12000_gold_skel_head90_S2.json"]),
            ("r3", "DroidCall", "eval_r2e_car_r2_ar8_dc_SNone.json",
             ["eval_r3_s12000_gold_droidcall_skel_head90_S1.json", "eval_r3_s12000_gold_droidcall_skel_head90_S2.json"]),
            ("r4", "gold\\_env\\_suite", "eval_r4e_car_gold_copy_range_SNone.json",
             ["eval_r4_r4e_gold_head_S1.json", "eval_r4_r4e_gold_head_S2.json"]),
            ("r4", "DroidCall", "eval_r4e_car_dc_copy_range_SNone.json",
             ["eval_r4_r4e_gold_droidcall_head_S1.json", "eval_r4_r4e_gold_droidcall_head_S2.json"])]
    lines = [r"% Generated by paper/scripts/make_tables.py (see tables/SOURCES.md, T2b).",
             r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Secondary sets (not pre-registered)}",
             r"\label{tab:secondary}", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Round & Set & AR & D $S{=}1$ & D $S{=}2$ & Ratio $S{=}2$ \\", r"\midrule"]
    for rnd, nm, arf, dfs in sets:
        for f in [arf] + dfs:
            if not os.path.exists(os.path.join(EXP, f)):
                raise FileNotFoundError(f)
        s1, s2 = compare(dfs[0], arf), compare(dfs[1], arf)
        lines.append(f"{rnd} & {nm} & {n(s1['a'])} & {n(s1['d'])} & {n(s2['d'])} & {n(s2['ratio'])}\\,{ci(*s2['ratio_ci'])} \\\\")
    # reference: the released 20-layer engine (RESULTS.md 3a/3b; totals from data_dl/diffsan/stats.json)
    stx = json.load(open(os.path.join(ROOT, "data_dl", "diffsan", "stats.json")))
    eg, ed = stx["gold_env_suite"], stx["gold_droidcall"]
    check("released engine exact gold_env_suite / DroidCall (RESULTS.md 3a/3b)", (eg["acc_exact"], ed["acc_exact"]), (0.839, 0.465), tol=6e-4)
    lines += [r"\midrule",
              r"\multicolumn{6}{@{}l}{\emph{Reference: released 20-layer Needle~3 engine (2-bit), exact$^{\ast}$}} \\",
              f"ref & gold\\_env\\_suite & \\multicolumn{{4}}{{l}}{{{eg['acc_exact']:.3f} (before its confidence gate {eg['acc_exact_pregate']:.3f})}} \\\\",
              f"ref & DroidCall & \\multicolumn{{4}}{{l}}{{{ed['acc_exact']:.3f} (before its confidence gate {ed['acc_exact_pregate']:.3f})}} \\\\",
              r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\parbox{\columnwidth}{\scriptsize Round-3 and round-4 primary configurations; AR is the constrained AR "
              r"comparator of that round. gold\_env\_suite shares templates with training; DroidCall is out of domain (up to "
              r"4 calls). $^{\ast}$Not like-for-like: the released engine has 20 layers, writes a \texttt{<think>} trace before "
              r"the call, applies its own confidence gate, and was not fine-tuned on our data (source: \texttt{RESULTS.md} "
              r"\S3a/3b, totals in \texttt{data\_dl/diffsan/stats.json}).}",
              r"\end{table}"]
    write("tab_secondary.tex", "\n".join(lines))


def macros():
    write("macros.tex", "\n".join([
        r"% Shared macros for paper/tables/*.tex. \input{tables/macros} in the preamble (needs booktabs, multirow).",
        r"\providecommand{\ci}[2]{{\scriptsize[#1,\,#2]}}",
    ]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    macros()
    t1_datasets()
    t2_main()
    t2b_secondary()
    t3_r5()
    t3b_categories()
    t3c_errors()
    t4_speed()
    t5_ablation()
    t6_san()
    t7_dust()
    with open(os.path.join(OUT, "recompute_checks.txt"), "w") as f:
        f.write("# Generated by paper/scripts/make_tables.py: recomputed value vs value quoted in PAPER_NUMBERS.md / RESULTS*.md / result JSONs\n")
        f.write("\n".join(CHECKS) + "\n")
    bad = [l for l in CHECKS if l.startswith("DIFF")]
    print(f"{len(CHECKS)} checks, {len(bad)} differences")
    for l in bad:
        print(l)
