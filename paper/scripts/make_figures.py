#!/usr/bin/env python3
"""Figures F1-F6 for the term paper (Diffusion SAN for on-device tool calling).

Every plotted number is recomputed here from the RAW per-row result files in experiments/diffsan (eval_*.json,
r5_bench_*.json, engine_timing.json, r5e_mps_calib.json) and from the frozen data in data_dl/diffsan.  Nothing is
hand-typed.  The script then cross-checks its own numbers against the summary files the experiments wrote
(r3_primary.json, r4_primary.json, r5_primary.json, r5f_tables.json, the bench summaries) and prints every
mismatch.  It never writes anything under experiments/, needle/ or dust/ (bytecode writing is disabled before the
experiment helper module is imported).

Bootstraps reproduce the experiments' own procedures exactly, so the CIs match the cited ones:
  * rounds 4-5 accuracy, the ablation ladder, oracle bounds: r4e_stats.paired (numpy default_rng(0), B=10,000,
    paired percentile over rows, ids sorted);
  * round-3 primary: r3_stats.ratio_ci (random.Random(0), B=10,000) -- what r3_primary.json used;
  * speed: r5_bench.boot_ratio (random.Random(0), B=10,000, ratio of row sums).

usage: python3 paper/scripts/make_figures.py      (writes paper/figures/F*.pdf + figure_numbers.json)
"""
import importlib.util
import json
import os
import random
import sys
from collections import Counter

sys.dont_write_bytecode = True  # never drop __pycache__ into experiments/

import numpy as np
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.join(ROOT, "experiments", "diffsan")
DATA = os.path.join(ROOT, "data_dl", "diffsan")
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------------------------------------ style
C_AR, C_DIFF, C_3, C_4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"   # fixed categorical order
C_S1, C_S2 = C_DIFF, C_3          # diffusion S=1 = orange, diffusion S=2 = aqua (3rd slot) in every figure
INK, INK2 = "#0b0b0b", "#52514e"  # text tokens (never series colours)
GRID = "#e3e2de"                  # recessive value-axis grid
GRAYS = ["#d9d8d4", "#b9b7b1", "#8f8d87", "#62605b"]  # error segments (light -> dark)
COL, FULL = 3.5, 7.16             # IEEE column / page width (in)
LW = 1.2

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": LW, "lines.markersize": 4.5, "errorbar.capsize": 0,
    "hatch.linewidth": 0.5, "hatch.color": INK2,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embedded TrueType, no Type 3 fonts (IEEE PDF eXpress)
    "figure.constrained_layout.use": True, "savefig.bbox": None,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    "figure.dpi": 150,
})


def grid_on(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.grid(False, axis="x" if axis == "y" else "y")
    ax.set_axisbelow(True)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", os.path.relpath(p, ROOT))


# ------------------------------------------------------------------------------------------------ io + stats
def J(f):
    return os.path.join(EXP, f)


def load(f):
    with open(J(f)) as fh:
        return json.load(fh)


def exact_map(f):
    return {r["id"]: int(bool(r["exact"])) for r in load(f)["rows"]}


def np_paired(dmap, amap, B=10000, seed=0):
    """== experiments/diffsan/r4e_stats.paired (+compare's sorted id alignment)."""
    ids = sorted(set(dmap) & set(amap))
    assert len(ids) == len(dmap) == len(amap), (len(ids), len(dmap), len(amap))
    d = np.array([dmap[i] for i in ids], float)
    a = np.array([amap[i] for i in ids], float)
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    dm, am = d[idx].mean(1), a[idx].mean(1)
    ratio = dm / np.where(am > 0, am, np.nan)
    q = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"n": n, "d": float(d.mean()), "a": float(a.mean()), "ratio": float(d.mean() / a.mean()),
            "ratio_ci": q(ratio), "diff": float(d.mean() - a.mean()), "diff_ci": q(dm - am),
            "only_d": int(((d == 1) & (a == 0)).sum()), "only_a": int(((d == 0) & (a == 1)).sum())}


def py_ratio_ci(dmap, amap, B=10000, seed=0):
    """== experiments/diffsan/r3_stats.ratio_ci (used for r3_primary.json)."""
    ids = sorted(set(dmap) & set(amap))
    a = [dmap[i] for i in ids]
    c = [amap[i] for i in ids]
    rng = random.Random(seed)
    n, rs = len(ids), []
    for _ in range(B):
        ix = [rng.randrange(n) for _ in range(n)]
        sc = sum(c[j] for j in ix)
        rs.append(sum(a[j] for j in ix) / sc if sc else 0.0)
    rs.sort()
    return sum(a) / sum(c), [rs[int(0.025 * B)], rs[int(0.975 * B) - 1]]


def boot_ratio(num, den, B=10000, seed=0):
    """== experiments/diffsan/r5_bench.boot_ratio (paired over rows, ratio of sums)."""
    rng = random.Random(seed)
    n, rs = len(num), []
    for _ in range(B):
        ix = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in ix)
        rs.append(sum(num[i] for i in ix) / d if d else float("inf"))
    rs.sort()
    return [rs[int(0.025 * B)], rs[int(0.975 * B) - 1]]


def import_data_module():
    """experiments/diffsan/data.py (stdlib + sentencepiece only), imported read-only."""
    spec = importlib.util.spec_from_file_location("diffsan_data", J("data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = import_data_module()
NUM = {}            # everything plotted, written to figure_numbers.json
MISMATCH = []       # disagreements with the experiments' own summary files


def check(label, mine, ref, tol=5e-4):
    if ref is None:
        return
    mine_l = mine if isinstance(mine, (list, tuple)) else [mine]
    ref_l = ref if isinstance(ref, (list, tuple)) else [ref]
    bad = any(abs(float(x) - float(y)) > tol for x, y in zip(mine_l, ref_l))
    if bad:
        MISMATCH.append(f"{label}: computed {mine} vs summary {ref}")


# ================================================================================================ F1
F1_ROUNDS = [
    # (key, x label, AR comparator, S1, S2, oracle S1, oracle S2, primary-bootstrap, summary file)
    ("R3", "Round 3\nheldout_clean", "eval_r3a_car_r2_ar8_heldout_SNone.json",
     "eval_r3_primary_s12000_heldout_clean_skel_head90_S1.json",
     "eval_r3_primary_s12000_heldout_clean_skel_head90_S2.json",
     "eval_r3_s12000_heldout_clean_skel_oracle_S1.json", "eval_r3_s12000_heldout_clean_skel_oracle_S2.json",
     "py", "r3_primary.json"),
    ("R4", "Round 4\nheldout_fresh", "eval_r4e_car_fresh_copy_range_SNone.json",
     "eval_r4_r4e_primary_fresh_S1.json", "eval_r4_r4e_primary_fresh_S2.json",
     "eval_r4_r4e_fresh_posthoc_oracle_S1.json", "eval_r4_r4e_fresh_posthoc_oracle_S2.json",
     "np", "r4_primary.json"),
    ("R5", "Round 5 (final)\nheldout_fresh2", "eval_r5p_car_fresh2_copy_range_SNone.json",
     "eval_r5_r5p_primary_fresh2_S1.json", "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json",
     "eval_r4_r5f_contig_oracle_fresh2_S1.json", "eval_r4_r5f_contig_oracle_fresh2_S2.json",
     "np", "r5_primary.json"),
]
F1_EXTRA = ("R5", "eval_r4_r5f_pad_fresh2_S2.json")  # best non-oracle model on heldout_fresh2 (secondary)


def f1_numbers():
    res = {}
    for key, _lab, ar, s1, s2, u1, u2, meth, summ in F1_ROUNDS:
        A = exact_map(ar)
        r = {"ar_file": ar, "ar_exact": float(np.mean(list(A.values()))), "n": len(A)}
        for tag, f in (("S1", s1), ("S2", s2), ("UB_S1", u1), ("UB_S2", u2)):
            st = np_paired(exact_map(f), A)
            if meth == "py" and not tag.startswith("UB"):
                ratio, ci = py_ratio_ci(exact_map(f), A)
                st["ratio"], st["ratio_ci"] = ratio, ci
                st["boot"] = "random.Random(0) (r3_stats.ratio_ci)"
            else:
                st["boot"] = "numpy default_rng(0) (r4e_stats.paired)"
            st["file"] = f
            r[tag] = st
        res[key] = r
        # cross-check against the experiment's summary
        sm = load(summ)
        if key == "R3":
            for S in (1, 2):
                x = sm["results"][f"S={S}"]
                check(f"F1 {key} S={S} ratio", r[f"S{S}"]["ratio"], x["ratio_vs_constrained_AR"])
                check(f"F1 {key} S={S} ratio CI", r[f"S{S}"]["ratio_ci"], x["ratio_ci95"])
                check(f"F1 {key} S={S} exact", r[f"S{S}"]["d"], x["exact"])
            check(f"F1 {key} AR exact", r["ar_exact"], sm["baseline"]["exact"])
        else:
            for S in (1, 2):
                x = sm["results"][f"S{S}"]
                check(f"F1 {key} S={S} ratio", r[f"S{S}"]["ratio"], x["ratio"])
                check(f"F1 {key} S={S} ratio CI", r[f"S{S}"]["ratio_ci"], x["ratio_ci"])
                check(f"F1 {key} S={S} exact", r[f"S{S}"]["d"], x["diff_exact"])
                check(f"F1 {key} AR exact", r["ar_exact"], x["ar_exact"])
    k, f = F1_EXTRA
    st = np_paired(exact_map(f), exact_map(F1_ROUNDS[2][2]))
    st["file"] = f
    res[k]["PAD_S2"] = st
    # oracle bounds vs the generated tables (r5f_tables.json for round 5)
    t5 = load("r5f_tables.json")["arms"]
    for lab, rec in t5.items():
        if rec["file"] in (F1_ROUNDS[2][5], F1_ROUNDS[2][6], F1_EXTRA[1]) and rec.get("stats"):
            tag = {F1_ROUNDS[2][5]: "UB_S1", F1_ROUNDS[2][6]: "UB_S2", F1_EXTRA[1]: "PAD_S2"}[rec["file"]]
            check(f"F1 R5 {tag} ratio", res["R5"][tag]["ratio"], rec["stats"]["ratio"])
            check(f"F1 R5 {tag} ratio CI", res["R5"][tag]["ratio_ci"], rec["stats"]["ratio_ci"])
    return res


def fig1(res):
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    grid_on(ax)
    xs = np.arange(len(F1_ROUNDS))
    off = {"S1": -0.16, "S2": 0.16}
    ax.axhline(1.0, color=INK2, lw=0.6, zorder=1)
    ax.axhline(0.9, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(3.28, 0.893, "pre-registered\nbar 0.9", fontsize=7, color=INK, va="top", ha="right")
    ax.text(3.28, 1.007, "AR parity", fontsize=7, color=INK2, va="bottom", ha="right")
    for i, (key, *_r) in enumerate(F1_ROUNDS):
        r = res[key]
        for S, col, mk in (("S1", C_S1, "o"), ("S2", C_S2, "s")):
            x = xs[i] + off[S]
            p = r[S]
            ax.errorbar(x, p["ratio"], yerr=[[p["ratio"] - p["ratio_ci"][0]], [p["ratio_ci"][1] - p["ratio"]]],
                        fmt=mk, color=col, mfc=col, mec="white", mew=0.6, ms=5, elinewidth=LW, zorder=4)
            ha = "right" if S == "S1" else "left"
            dx = -0.06 if S == "S1" else 0.06
            ax.text(x + dx, p["ratio"], f"{p['ratio']:.2f}", fontsize=7, color=INK, ha=ha, va="center")
            u = r["UB_" + S]
            ax.errorbar(x, u["ratio"], yerr=[[u["ratio"] - u["ratio_ci"][0]], [u["ratio_ci"][1] - u["ratio"]]],
                        fmt=mk, color=col, mfc="white", mec=col, mew=1.0, ms=5, elinewidth=0.7, zorder=3)
    # best non-oracle model on heldout_fresh2 (round-4 PAD checkpoint, S=2)
    p = res["R5"]["PAD_S2"]
    xp = xs[2] + 0.45
    ax.errorbar(xp, p["ratio"], yerr=[[p["ratio"] - p["ratio_ci"][0]], [p["ratio_ci"][1] - p["ratio"]]],
                fmt="D", color=C_4, mfc=C_4, mec="white", mew=0.6, ms=4.5, elinewidth=LW, zorder=4)
    ax.text(xp + 0.07, p["ratio"], f"{p['ratio']:.2f}", fontsize=7, color=INK, ha="left", va="center")
    # direct label for the hollow markers
    u = res["R5"]["UB_S2"]
    # (the hollow markers are explained by the legend; no direct label, it collided with the CI bars at 7 pt)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[1] for r in F1_ROUNDS])
    ax.set_xlim(-0.5, 3.3)
    ax.set_ylim(0.4, 1.2)
    ax.set_yticks(np.arange(0.4, 1.21, 0.1))
    ax.set_ylabel("Exact-match ratio, diffusion / AR")
    h = [Line2D([], [], marker="o", color=C_S1, mec="white", ls="", ms=5, label="diffusion $S{=}1$"),
         Line2D([], [], marker="s", color=C_S2, mec="white", ls="", ms=5, label="diffusion $S{=}2$"),
         Line2D([], [], marker="o", color=INK2, mfc="white", ls="", ms=5, label="oracle length (upper bound)"),
         Line2D([], [], marker="D", color=C_4, mec="white", ls="", ms=4.5, label="round-4 PAD model, $S{=}2$")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, columnspacing=1.0,
              handletextpad=0.3, borderaxespad=0)
    save(fig, "F1_accuracy_ratio.pdf")


# ================================================================================================ F2
BENCH = {"mps": "r5_bench_r5e_bench_fresh2_mps.json",
         "cpu1": "r5_bench_r5e_bench_fresh2_rep_cpu1.json",          # quiet repeat (prereg load rule met)
         "cpu1_first": "r5_bench_r5e_bench_fresh2_cpu1.json"}
ARMS_B = ("car_copy_range", "diff_S1", "diff_S2")


def f2_numbers():
    res = {}
    for dev, f in BENCH.items():
        b = load(f)
        rows = b["rows"]
        ar = [ro["car_copy_range"]["decode_ms"] for ro in rows]
        r = {"file": f, "n_rows": len(rows), "loadavg_start": b["summary"]["loadavg_start"][0],
             "ar_ms_row": float(np.mean(ar))}
        for arm in ("diff_S1", "diff_S2"):
            dm = [ro[arm]["decode_ms"] for ro in rows]
            ratio = sum(ar) / sum(dm)
            r[arm] = {"ratio": ratio, "ci": boot_ratio(ar, dm), "ms_row": float(np.mean(dm))}
            sp = b["summary"][arm]["speedup_vs_car_copy_range"]["decode_ms"]
            check(f"F2 {dev} {arm} measured ratio", ratio, sp["ratio"], 5e-3)
            check(f"F2 {dev} {arm} measured CI", r[arm]["ci"], sp["ci95"], 5e-3)
            # engine-calibrated (t1b/cpu), from the same rows' decode traces
            ea = [ro["car_copy_range"]["engine"]["t1b/cpu"]["ms"] for ro in rows]
            ed = [ro[arm]["engine"]["t1b/cpu"]["ms"] for ro in rows]
            r[arm]["engine_t1b_cpu"] = {"ratio": sum(ea) / sum(ed), "ci": boot_ratio(ea, ed),
                                        "ar_ms_row": float(np.mean(ea)), "diff_ms_row": float(np.mean(ed))}
            se = b["summary"][arm]["speedup_vs_car_copy_range"]["engine"]["t1b/cpu"]
            check(f"F2 {dev} {arm} engine ratio", r[arm]["engine_t1b_cpu"]["ratio"], se["ratio"], 5e-3)
            check(f"F2 {dev} {arm} engine CI", r[arm]["engine_t1b_cpu"]["ci"], se["ci95"], 5e-3)
        res[dev] = r
    for arm in ("diff_S1", "diff_S2"):   # the engine model must not depend on which bench file it is read from
        check(f"F2 engine {arm} mps-vs-cpu1 file", res["mps"][arm]["engine_t1b_cpu"]["ratio"],
              res["cpu1"][arm]["engine_t1b_cpu"]["ratio"], 1e-9)
    return res


def fig2(res):
    groups = [("PyTorch port\nApple GPU (MPS)\nmeasured", lambda arm: res["mps"][arm]),
              ("PyTorch port\nCPU, 1 thread\nmeasured", lambda arm: res["cpu1"][arm]),
              ("C++ engine\nCPU, 1 thread\ncalibrated model", lambda arm: res["cpu1"][arm]["engine_t1b_cpu"])]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    grid_on(ax)
    ax.set_yscale("log")
    w = 0.3
    for gi, (_lab, get) in enumerate(groups):
        for arm, col, hatch, dx in (("diff_S1", C_S1, "////", -w / 2 - 0.02), ("diff_S2", C_S2, "....", w / 2 + 0.02)):
            v = get(arm)
            r, (lo, hi) = v["ratio"], v["ci"]
            x = gi + dx
            ax.bar(x, r - 1.0, bottom=1.0, width=w, color=col, edgecolor="white", linewidth=0.0,
                   hatch=hatch, zorder=3)
            ax.errorbar(x, r, yerr=[[r - lo], [hi - r]], fmt="none", ecolor=INK, elinewidth=0.8, zorder=4)
            if r >= 1:
                ax.text(x, hi * 1.06, f"{r:.2f}$\\times$", ha="center", va="bottom", fontsize=7, color=INK)
            else:
                ax.text(x, lo / 1.06, f"{r:.2f}$\\times$", ha="center", va="top", fontsize=7, color=INK)
    ax.axhline(1.0, color=INK, lw=0.9, zorder=5)
    # direction cues in the empty left margin
    ax.annotate("", xy=(-0.78, 2.6), xytext=(-0.78, 1.1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    ax.annotate("", xy=(-0.78, 0.385), xytext=(-0.78, 0.91), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.6))
    ax.text(-0.72, 1.55, "diffusion\nfaster", ha="left", va="center", fontsize=7, color=INK2)
    ax.text(-0.72, 0.62, "diffusion\nslower", ha="left", va="center", fontsize=7, color=INK2)
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_ylim(0.085, 10.5)
    ax.set_xlim(-0.85, 2.45)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("AR time / diffusion time (log scale)")
    h = [Patch(facecolor=C_S1, hatch="////", edgecolor="white", label="diffusion $S{=}1$"),
         Patch(facecolor=C_S2, hatch="....", edgecolor="white", label="diffusion $S{=}2$ (rerank $k{=}4$)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.4,
              columnspacing=1.2, borderaxespad=0.2)
    save(fig, "F2_speed_hardware.pdf")


# ================================================================================================ F3
F3_ARMS = [("AR, jump-forward\n(copy + range)", "eval_r5p_car_fresh2_copy_range_SNone.json", C_AR,
            "AR copy_range (comparator)"),
           ("diffusion $S{=}1$", "eval_r5_r5p_primary_fresh2_S1.json", C_S1, "diff primary S=1"),
           ("diffusion $S{=}2$\n(rerank $k{=}4$)", "eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json", C_S2,
            "diff primary S=2 (rr4)")]
STAGES = ["refusal-vs-call wrong", "tool names wrong", "#calls / key set wrong", "structure right, a value wrong"]
STAGE_LAB = ["refusal vs. call wrong", "tool name wrong", "#calls / key set wrong", "value wrong"]


def stage(r):
    """== experiments/diffsan/r4e_report.stage (first failing stage, output-based, same for both arms)."""
    if r["exact"]:
        return "exact"
    t = r["text"]
    got, gold = D.parse_call(t if D.TOOL_CALL_END in t else t + D.TOOL_CALL_END), r["gold"]
    if got is None:
        return "parse fail"
    if (len(got) == 0) != (len(gold) == 0):
        return "refusal-vs-call wrong"
    if sorted(c["name"] for c in got) != sorted(c["name"] for c in gold):
        return "tool names wrong"
    if sorted((c["name"], tuple(sorted(c["arguments"]))) for c in got) != \
       sorted((c["name"], tuple(sorted(c["arguments"]))) for c in gold):
        return "#calls / key set wrong"
    return "structure right, a value wrong"


def f3_numbers():
    ref = load("r5f_tables.json")["stages"]
    res = {}
    for lab, f, _c, reflab in F3_ARMS:
        rows = load(f)["rows"]
        c = Counter(stage(r) for r in rows)
        res[lab] = {"file": f, "n": len(rows), **{k: c.get(k, 0) for k in ["exact", "parse fail"] + STAGES}}
        for k in ["exact", "parse fail"] + STAGES:
            check(f"F3 {reflab} {k}", c.get(k, 0), ref[reflab]["stages"].get(k, 0), 0)
    return res


def fig3(res):
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    grid_on(ax, "x")
    hatches = ["", "////", "xxxx", "...."]
    ys = np.arange(len(F3_ARMS))[::-1]
    h = 0.56
    for y, (lab, _f, col, _r) in zip(ys, F3_ARMS):
        r = res[lab]
        left = 0
        segs = [("exact", r["exact"], col, "")] + [(s_, r[s_], g, hh) for s_, g, hh in zip(STAGES, GRAYS, hatches)]
        for nm, v, fc, hh in segs:
            ax.barh(y, v, left=left, height=h, color=fc, edgecolor="white", linewidth=0.8, hatch=hh, zorder=3)
            if v >= 14:
                dark = fc in (C_AR, GRAYS[3])
                lbl = f"{v} exact" if nm == "exact" else f"{v}"
                ax.text(left + v / 2, y, lbl, ha="center", va="center", fontsize=7,
                        color="white" if dark else INK, zorder=5,
                        bbox=None if nm == "exact" else dict(boxstyle="square,pad=0.08", fc=fc, ec="none"))
            elif v > 0:
                ax.text(left + v / 2, y + h / 2 + 0.03, f"{v}", ha="center", va="bottom", fontsize=7, color=INK2)
            left += v
    ax.set_yticks(ys)
    ax.set_yticklabels([a[0] for a in F3_ARMS])
    ax.set_xlim(0, 300)
    ax.set_xticks(range(0, 301, 50))
    ax.set_xlabel("Rows of heldout_fresh2 (of 300), by first failing stage")
    hd = [Patch(facecolor=g, hatch=hh, edgecolor="white", label=l) for g, hh, l in zip(GRAYS, hatches, STAGE_LAB)]
    ax.legend(handles=hd, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, columnspacing=0.9,
              handletextpad=0.3, handlelength=1.3, borderaxespad=0.15)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "F3_error_decomposition.pdf")

# ================================================================================================ F4
SEL2 = "S2_rr4-align-l2-smix-fa"
F4_STEPS = [
    # (section, label, from file, to file, colour)
    ("Diffusion decoder ($S{=}2$, final ckpt)", "+ copy/range constraints",
     "eval_r4_r5f_contig_noval_fresh2_S2.json", "eval_r5_r5f_sec_s4000_S2.json", C_S2),
    ("", "+ truncation fix (open)", "eval_r5_r5f_sec_s4000_S2.json",
     "eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json", C_S2),
    ("", "+ plan rerank $k{=}2$", "eval_r5_r5f_sec_s4000_S2.json",
     "eval_r5_r5f_x_s4000_S2_rr2-align-l2-smix-fa.json", C_S2),
    ("", "+ plan rerank $k{=}4$ (selected)", "eval_r5_r5f_sec_s4000_S2.json",
     f"eval_r5_r5p_primary_fresh2_{SEL2}.json", C_S2),
    ("", "rerank $k{=}4 \\rightarrow 8$", f"eval_r5_r5p_primary_fresh2_{SEL2}.json",
     "eval_r5_r5f_x_s4000_S2_rr8-align-l2-smix-fa.json", C_S2),
    ("", "+ open, on top of $k{=}4$", f"eval_r5_r5p_primary_fresh2_{SEL2}.json",
     "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json", C_S2),
    ("", "$S{=}1 \\rightarrow 2$ (no rerank)", "eval_r5_r5p_primary_fresh2_S1.json",
     "eval_r5_r5f_sec_s4000_S2.json", C_S2),
    ("", "$S{=}2 \\rightarrow 3$ ($k{=}4$)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json",
     "eval_r5_r5f_x_s4000_S3_rr4-align-l2-smix-fa.json", C_S2),
    ("AR comparator (jump-forward)", "+ copy/range constraints",
     "eval_r5f_car_fresh2_base_SNone.json", "eval_r5p_car_fresh2_copy_range_SNone.json", C_AR),
    ("", "+ value-refusal", "eval_r5p_car_fresh2_copy_range_SNone.json",
     "eval_r5f_xcar_fresh2_copy_range+vr_SNone.json", C_AR),
    ("Model, not decoder", "round-3 ckpt $\\rightarrow$ final ckpt",
     f"eval_r5_r5f_sec_r3_{SEL2}.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", C_S2),
    ("", "R4 PAD model $\\rightarrow$ final ckpt", "eval_r4_r5f_pad_fresh2_S2.json",
     f"eval_r5_r5p_primary_fresh2_{SEL2}.json", C_S2),
]


def f4_numbers():
    groups = {rec["file"]: rec["group"] for rec in load("r5f_tables.json")["arms"].values()}
    ladder = {(x["from"], x["to"]): x["stats"] for x in load("r5f_tables.json")["ladder"]}
    out = []
    for sec, lab, a, b, col in F4_STEPS:
        st = np_paired(exact_map(b), exact_map(a))
        ga, gb = groups.get(a, "?"), groups.get(b, "?")
        st.update({"section": sec, "label": lab, "from": a, "to": b, "group_from": ga, "group_to": gb, "color": col,
                   "posthoc": "x" in (ga, gb)})
        out.append(st)
        if (a, b) in ladder:
            ref = ladder[(a, b)]
            check(f"F4 {lab} diff", st["diff"], ref["paired_diff"])
            check(f"F4 {lab} CI", st["diff_ci"], ref["paired_diff_ci"])
        else:
            arms = {rec["file"]: rec for rec in load("r5f_tables.json")["arms"].values()}
            if a == "eval_r5p_car_fresh2_copy_range_SNone.json" and b in arms and arms[b].get("stats"):
                check(f"F4 {lab} diff", st["diff"], arms[b]["stats"]["paired_diff"])
                check(f"F4 {lab} CI", st["diff_ci"], arms[b]["stats"]["paired_diff_ci"])
    return out


def fig4(steps):
    fig, ax = plt.subplots(figsize=(COL, 3.3))
    grid_on(ax, "x")
    ys, y = [], 0.0
    for i, s_ in enumerate(steps):
        if s_["section"]:
            y += 1.0 if i else 0.0
        ys.append(y)
        y += 1.0
    ys = np.array(ys)
    ax.axvline(0, color=INK, lw=0.8, zorder=2)
    for yy, s_ in zip(ys, steps):
        d, (lo, hi) = 100 * s_["diff"], [100 * v for v in s_["diff_ci"]]
        col = s_["color"]
        ph = s_["posthoc"]
        ax.plot([lo, hi], [yy, yy], color=col, lw=LW, ls="-", solid_capstyle="butt", zorder=3)
        ax.plot(d, yy, marker="o", ms=5, color=col, mfc="white" if ph else col, mec=col,
                mew=1.0, ls="none", zorder=4)
        ax.text(max(hi, d + 0.45) + 0.45, yy, f"{d:+.1f} ({s_['only_d']}/{s_['only_a']})", va="center", ha="left",
                fontsize=7, color=INK)
        if s_["section"]:
            ax.text(-13.8, yy - 0.95, s_["section"], fontsize=7, color=INK, fontweight="bold", ha="left",
                    va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([s_["label"] for s_ in steps])
    ax.set_ylim(ys[-1] + 0.7, -1.6)
    ax.set_xlim(-14, 10.5)
    ax.set_xticks(range(-12, 9, 4))
    ax.set_xlabel("Paired change in exact match (pp; 300 rows)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    h = [Line2D([], [], marker="o", color=C_S2, ms=5, ls="none", label="diffusion"),
         Line2D([], [], marker="o", color=C_AR, ms=5, ls="none", label="AR"),
         Line2D([], [], marker="o", color=INK2, mfc="white", ms=5, ls="none", label="post hoc (not pre-listed)")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3, handletextpad=0.3,
              columnspacing=0.9, borderaxespad=0.15)
    save(fig, "F4_ablation_ladder.pdf")

# ================================================================================================ F5
CATS = ["marker", "structure", "name", "key", "value"]
CAT_LAB = {"marker": "Call markers", "structure": "JSON structure", "name": "Tool names", "key": "Argument keys",
           "value": "Argument values"}
ORDER = {c: i for i, c in enumerate(CATS)}


def char_categories(calls):
    """Per-character categories, identical to experiments/diffsan/data.span_categories."""
    cat, out = [], []

    def emit(s, c):
        out.extend(s)
        cat.extend([c] * len(s))

    emit("[", "structure")
    for i, call in enumerate(calls):
        if i:
            emit(",", "structure")
        emit('{"name":"', "structure")
        emit(str(call["name"]), "name")
        emit('","arguments":{', "structure")
        for j, (k, v) in enumerate((call.get("arguments") or {}).items()):
            if j:
                emit(",", "structure")
            emit('"', "structure")
            emit(k, "key")
            emit('":', "structure")
            emit(D.compact(v), "value")
        emit("}}", "structure")
    emit("]", "structure")
    assert "".join(out) == D.compact(calls)
    return cat


def forced_by_category(split, tok):
    tot = {c: 0 for c in CATS}
    frc = {c: 0 for c in CATS}
    n = 0
    with open(os.path.join(DATA, split + ".jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            calls, tools = r["gold_calls"], r["tools"]
            text, mask = D.forced_char_mask(calls, tools)
            cat = char_categories(calls)
            target = D.TOOL_CALL_START + text + D.TOOL_CALL_END + D.IM_END
            fm = [True] * len(D.TOOL_CALL_START) + mask + [True] * (len(D.TOOL_CALL_END) + len(D.IM_END))
            fc = ["marker"] * len(D.TOOL_CALL_START) + cat + ["marker"] * (len(D.TOOL_CALL_END) + len(D.IM_END))
            row_cnt = Counter()
            for _id, _s, b, e in tok.encode_with_spans(target):
                if b == e:
                    continue
                c = max(fc[b:e], key=lambda x: ORDER[x])
                tot[c] += 1
                row_cnt[c] += 1
                frc[c] += all(fm[b:e])
            ref = D.span_categories(calls, tools, tok)      # the experiment's own categoriser
            assert all(ref[c] == row_cnt.get(c, 0) for c in CATS), (r["id"], ref, row_cnt)
            n += 1
    T, F = sum(tot.values()), sum(frc.values())
    return {"split": split, "rows": n, "tokens": tot, "forced": frc, "tokens_all": T, "forced_all": F,
            "forced_share": F / T, "share_of_tokens": {c: tot[c] / T for c in CATS},
            "forced_share_by_cat": {c: (frc[c] / tot[c] if tot[c] else None) for c in CATS}}


def ar_forced(f):
    rows = load(f)["rows"]
    fo, em = sum(r["forced"] for r in rows), sum(r["emitted"] for r in rows)
    return {"file": f, "rows": len(rows), "forced_per_row": fo / len(rows), "emitted_per_row": em / len(rows),
            "forced_share": fo / em}


def make_tokenizer():
    """data.Tokenizer; on sentencepiece >= 0.2 out_type='proto' returns serialized bytes, so the span view is
    re-done with 'immutable_proto' (same pieces, same byte offsets) as an instance override (no file edits)."""
    tok = D.Tokenizer()
    probe = tok.sp.encode("ab", out_type="proto")
    if isinstance(probe, (bytes, bytearray)):
        def encode_with_spans(text):
            proto = tok.sp.encode(text, out_type="immutable_proto")
            raw = text.encode("utf-8")
            b2c, c = {}, 0
            for i, ch in enumerate(text):
                for k in range(len(ch.encode("utf-8"))):
                    b2c[c + k] = i
                c += len(ch.encode("utf-8"))
            b2c[len(raw)] = len(text)
            return [(p.id, p.surface, b2c[p.begin], b2c[p.end]) for p in proto.pieces]
        tok.encode_with_spans = encode_with_spans
    return tok


def f5_numbers():
    tok = make_tokenizer()
    res = {s: forced_by_category(s, tok) for s in ("heldout_fresh2", "gold_env_suite", "gold_droidcall")}
    stats = json.load(open(os.path.join(DATA, "stats.json")))
    for s in ("gold_env_suite", "gold_droidcall"):
        check(f"F5 {s} forced share (gold calls) vs stats.json", res[s]["forced_share"],
              stats[s]["forced_share_tokens_gold_calls"])
    res["ar_decode_fresh2"] = ar_forced("eval_r5p_car_fresh2_copy_range_SNone.json")
    res["ar_decode_env_suite"] = ar_forced("eval_r2e_car_r2_ar8_gold_SNone.json")
    res["stats_json_teacher_calls"] = {s: stats[s]["forced_share_tokens_all"] for s in ("gold_env_suite",
                                                                                         "gold_droidcall")}
    return res


def fig5(res):
    m = res["heldout_fresh2"]
    labels = [CAT_LAB[c] for c in CATS] + ["All call tokens", "Constrained-AR decode"]
    forced = [m["forced_share_by_cat"][c] for c in CATS] + [m["forced_share"], res["ar_decode_fresh2"]["forced_share"]]
    share = [m["share_of_tokens"][c] for c in CATS] + [1.0, None]
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    grid_on(ax, "x")
    ys = np.array([0, 1, 2, 3, 4, 5.35, 6.35])
    h = 0.62
    for y, f_ in zip(ys, forced):
        ax.barh(y, 100 * f_, height=h, color=C_3, edgecolor="white", linewidth=0.0, zorder=3)
        ax.barh(y, 100 * (1 - f_), left=100 * f_, height=h, color="#ecebe7", edgecolor=INK2, linewidth=0.0,
                hatch="////", zorder=3)
        ax.text(100 * f_ - 1.5, y, f"{100 * f_:.0f}%", ha="right", va="center", fontsize=7, color=INK, zorder=5)
    ax.axhline(4.68, color=INK2, lw=0.5, zorder=2)
    ax.text(102, -1.0, "share of\ntokens", ha="left", va="center", fontsize=7, color=INK2)
    for y, s_ in zip(ys, share):
        if s_ is not None:
            ax.text(102, y, f"{100 * s_:.0f}%", ha="left", va="center", fontsize=7, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(ys[-1] + 0.55, -1.6)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("Tokens forced by the grammar (heldout_fresh2 gold calls)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    hd = [Patch(facecolor=C_3, label="forced by grammar"),
          Patch(facecolor="#ecebe7", hatch="////", edgecolor=INK2, linewidth=0, label="free (model decides)")]
    ax.legend(handles=hd, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.15)
    save(fig, "F5_forced_tokens.pdf")

# ================================================================================================ F6
def f6_numbers():
    e = load("engine_timing.json")["runs"]
    out = {}
    for run in ("t1b", "t1"):
        a = e[run]["cpu"]["analysis"]
        d = a["decode_ms_per_token"]["median_of_round_slopes"]
        ks, med, lo, hi = [], [], [], []
        for m, v in sorted(((int(k), v) for k, v in a["marginal_ms"].items())):
            ks.append(m + 1)
            med.append(d + v["median"])
            lo.append(d + v["q25"])
            hi.append(d + v["q75"])
        Cms = e[run]["cpu"]["costs"]["C_ms"]
        for k in (18, 56):
            check(f"F6 engine {run} C({k}) from marginal", med[ks.index(k)], Cms[str(k)], 1e-6)
        out[run] = {"decode_ms_per_token": d, "k": ks, "C_median": med, "C_q25": lo, "C_q75": hi,
                    "C18": Cms["18"], "C56": Cms["56"], "C18_steps": Cms["18"] / d, "C56_steps": Cms["56"] / d}
    m = load("r5e_mps_calib.json")
    out["mps"] = {"t_diff_ms": {b: {int(L): v for L, v in m["t_diff_ms"][b].items()} for b in m["t_diff_ms"]},
                  "t_ar_ms": {int(k): v for k, v in m["t_ar_ms"].items()}, "loadavg_start": m["loadavg_start"][0],
                  "loadavg_end": m["loadavg_end"][0], "diff_ckpt": m["diff_ckpt"]}
    s1 = load("eval_r5_r5p_primary_fresh2_S1.json")["summary"]
    out["Lb_mean_fresh2"] = s1["L_b_mean"]
    car = load("eval_r5p_car_fresh2_copy_range_SNone.json")["summary"]
    out["ar_decode_forwards_row_fresh2"] = car["decode_forwards_row_mean"]
    return out


def fig6(res):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL, 2.05))
    Lb = res["Lb_mean_fresh2"]
    # (a) official C++ engine, 2-bit, CPU, 1 thread (run t1b, process CPU time)
    r = res["t1b"]
    k = np.array(r["k"])
    d = r["decode_ms_per_token"]
    grid_on(a1)
    kk = np.arange(1, 73)
    a1.plot(kk, kk * d, color=C_AR, lw=LW, ls=(0, (4, 2)), zorder=3)
    a1.fill_between(k, r["C_q25"], r["C_q75"], color=C_DIFF, alpha=0.15, lw=0, zorder=2)
    a1.plot(k, r["C_median"], color=C_DIFF, lw=LW, marker="o", ms=2.4, mec="white", mew=0.3, zorder=4)
    a1.axvspan(56, 72, color="#ecebe7", lw=0, zorder=0)
    a1.text(64, 24, "cost\nmodel\nextra-\npolates", fontsize=7, color=INK2, ha="center", va="center")
    a1.axvline(Lb, color=INK2, lw=0.5, ls=":", zorder=1)
    a1.text(Lb - 1.5, 120, f"mean $L_b$\n{Lb:.1f}", fontsize=7, color=INK2, ha="right", va="center")
    a1.text(34, 146, "$k$ one-token\ndecode steps", fontsize=7, color=INK, ha="left", va="top")
    a1.text(29, 12, "one forward\nover $k$", fontsize=7, color=INK, ha="left", va="center")
    a1.text(0.02, 1.0, "(a) C++ engine, CPU", transform=a1.transAxes, fontsize=7, color=INK, ha="left",
            va="bottom")
    a1.set_xlim(0, 72)
    a1.set_ylim(0, 150)
    a1.set_xticks([1, 18, 36, 56, 72])
    a1.set_xlabel("Positions $k$")
    a1.set_ylabel("Time (ms)")
    # (b) our PyTorch port on MPS (r5e_mps_calib.json)
    mp = res["mps"]
    grid_on(a2)
    t1 = mp["t_ar_ms"][1]
    kk2 = np.arange(1, 5)
    a2.plot(kk2, kk2 * t1, color=C_AR, lw=LW, ls=(0, (4, 2)), zorder=3)
    for b, mk, lw_ in (("1", "o", LW), ("4", "^", 0.8)):
        Ls = sorted(mp["t_diff_ms"][b])
        a2.plot(Ls, [mp["t_diff_ms"][b][L] for L in Ls], color=C_DIFF, lw=lw_, marker=mk, ms=2.6, mec="white",
                mew=0.3, zorder=4)
    ak = sorted(mp["t_ar_ms"])
    a2.plot(ak, [mp["t_ar_ms"][x] for x in ak], color=C_AR, lw=0, marker="s", ms=2.8, mec="white", mew=0.3,
            zorder=5)
    a2.axvline(Lb, color=INK2, lw=0.5, ls=":", zorder=1)
    a2.text(5.0, 238, "$k$ one-token\nsteps", fontsize=7, ha="left", va="top", color=INK)
    a2.text(57, 108, "forward over $L$\n(batch 1 and 4)", fontsize=7, ha="right", va="bottom", color=INK)
    a2.annotate("AR chunk of $k$", xy=(12, 80), xytext=(12, 40), fontsize=7, color=INK, ha="left",
                va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    a2.text(0.02, 1.0, "(b) PyTorch port, MPS", transform=a2.transAxes, fontsize=7, color=INK, ha="left",
            va="bottom")
    a2.set_xlim(0, 60)
    a2.set_ylim(0, 250)
    a2.set_xticks([1, 18, 36, 56])
    a2.set_xlabel("Positions $k$ or $L$")
    h = [Line2D([], [], color=C_DIFF, lw=LW, marker="o", ms=2.6, label="forward over $k$"),
         Line2D([], [], color=C_AR, lw=LW, ls=(0, (4, 2)), label="$k$ one-token steps"),
         Line2D([], [], color=C_AR, lw=0, marker="s", ms=2.8, label="AR chunk of $k$")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, handletextpad=0.3, columnspacing=0.8,
               handlelength=1.4)
    save(fig, "F6_cost_vs_positions.pdf")

# ================================================================================================ main
def main():
    NUM["F1"] = f1_numbers()
    fig1(NUM["F1"])
    NUM["F2"] = f2_numbers()
    fig2(NUM["F2"])
    NUM["F3"] = f3_numbers()
    fig3(NUM["F3"])
    NUM["F4"] = f4_numbers()
    fig4(NUM["F4"])
    NUM["F5"] = f5_numbers()
    fig5(NUM["F5"])
    NUM["F6"] = f6_numbers()
    fig6(NUM["F6"])
    NUM["mismatches_vs_experiment_summaries"] = MISMATCH
    with open(os.path.join(OUT, "figure_numbers.json"), "w") as fh:
        json.dump(NUM, fh, indent=1)
    print("wrote", os.path.relpath(os.path.join(OUT, "figure_numbers.json"), ROOT))
    print(f"{len(MISMATCH)} mismatch(es) against the experiments' summary files")
    for m in MISMATCH:
        print("  MISMATCH", m)


if __name__ == "__main__":
    main()
