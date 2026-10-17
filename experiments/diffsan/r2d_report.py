"""Round 2 task D: collect accuracy (eval_*.json) + speed (bench_*.json) into results_r2.jsonl,
markdown tables (r2d_tables.md) and the Pareto plot (pareto_r2.png).  Pure post-processing:
every number comes from a JSON written by evaluate.py / r2d_eval_ar.py / bench_speed.py.

usage: .venv-torch/bin/python r2d_report.py
"""
import glob
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
STATS = json.load(open(os.path.join(ROOT, "data_dl", "diffsan", "stats.json")))
REFUSAL_CATS = {"missing", "irrelevant", "negation", "invalid"}


def load(path):
    with open(path) as f:
        return json.load(f)


def meta_by_id(split):
    import torch
    rows = torch.load(os.path.join(HERE, "cache", f"{split}.pt"))
    return {r["id"]: {"meta": r["meta"], "n_target": len(r["target_ids"]), "n_calls": len(r["calls"])} for r in rows}


META = {"gold": meta_by_id("gold"), "gold_droidcall": meta_by_id("gold_droidcall")}


def groups(split, row):
    m = META[split][row["id"]]
    if split == "gold":
        c = m["meta"]["category"]
        g = {"positive": c == "positive", "parallel": c == "parallel", "refusal": c in REFUSAL_CATS}
        g[f"cat:{c}"] = True
        return g
    nc = m["n_calls"]
    return {"n_calls=1": nc == 1, "n_calls>=2": nc >= 2, "fits56": m["n_target"] + 1 <= 56,
            "has_ref": bool(m["meta"].get("has_ref"))}


def summarize(path, arm, rnd, ckpt_label, budget=None):
    d = load(path)
    s, rows = d["summary"], d["rows"]
    split = s.get("split", "gold")
    agg = defaultdict(lambda: [0, 0])
    for r in rows:
        for k, v in groups(split, r).items():
            if v:
                agg[k][0] += int(r["exact"]); agg[k][1] += 1
    fw = [r["forwards"] for r in rows if "forwards" in r]
    rec = {"kind": "r2d_acc", "round": rnd, "arm": arm, "ckpt": ckpt_label, "split": split,
           "S": s.get("S"), "budget": budget if budget is not None else s.get("S"), "n": s["n"],
           "exact": s["exact"], "names": s["names"], "parse_fail": s["parse_fail"],
           "forwards_row_mean": s.get("forwards_row_mean", (sum(fw) / len(fw)) if fw else None),
           "groups": {k: [v[0] / v[1], v[1]] for k, v in sorted(agg.items())},
           "token_acc": {k: v[0] for k, v in s.get("token_acc", {}).items()},
           "source": os.path.basename(path), "device": s.get("device"), "L": s.get("L"),
           "every": s.get("every", 1), "limit": s.get("limit", 0)}
    return rec


def collect():
    recs = []
    E = lambda p: os.path.join(HERE, p)  # noqa: E731
    # ---------------- round 1 (existing files, 192 gold rows, uncached batched decoders)
    if os.path.exists(E("eval_ar8_SNone.json")):
        recs.append(summarize(E("eval_ar8_SNone.json"), "AR (uncached batched)", 1, "ar8 (r1, 500 st)"))
    for S in (1, 2, 4, 8, 16, 32):
        p = E(f"eval_diff8_S{S}.json")
        if os.path.exists(p):
            recs.append(summarize(p, "diffusion none", 1, "diff8_zero_masked (r1, 500 st)"))
    for S in (2, 4, 8):
        p = E(f"eval_diff8_remask_S{S}.json")
        if os.path.exists(p):
            recs.append(summarize(p, "diffusion none+remask", 1, "diff8_zero_masked (r1, 500 st)"))
    # ---------------- round 2 (task D files)
    ck = {"r2_ar8": "r2_ar8 (2000 st)", "r2_ar8_s1000": "r2_ar8_s1000 (1000 st)", "ar8": "ar8 (r1, 500 st)",
          "r2_diff8": "r2_diff8 (2000 st)", "r2_diff8_s1000": "r2_diff8_s1000 (1000 st)",
          "diff8r1": "diff8_zero_masked (r1, 500 st)", "diff8": "r2_diff8 (2000 st)",
          "diff8s1000": "r2_diff8_s1000 (1000 st)"}
    for p in sorted(glob.glob(E("eval_r2d_*.json"))):
        b = os.path.basename(p)
        if "smoke" in b:
            continue
        m = re.match(r"eval_r2d_(.+)_(gold|dc)(_new192)?_SNone\.json$", b)
        if m:
            recs.append(summarize(p, "AR cached" + (" (max_new 192)" if m.group(3) else ""), 2, ck[m.group(1)]))
            continue
        m = re.match(r"eval_r2d_(.+)_(gold|dc)_(none|skel|skellocal|skeljoint|gram|gramnodefer)_S(\d+)\.json$", b)
        if not m:
            continue
        name, _, mode, S = m.group(1), m.group(2), m.group(3), int(m.group(4))
        arm = {"none": "diffusion none", "skel": "diffusion skeleton", "gram": "diffusion grammar",
               "skellocal": "diffusion skeleton (plan=local)", "skeljoint": "diffusion skeleton (plan=joint)", "gramnodefer": "diffusion grammar (no EOS/PAD deferral)"}[mode]
        budget = S + 1 if mode.startswith("skel") else S
        recs.append(summarize(p, arm, 2, ck[name], budget))
    # unconstrained file names are eval_r2d_<ck>_<split>_none_S*.json  (handled above)
    return recs


def teacher_recs():
    """20L official engine (teacher) numbers: totals from stats.json, groups recomputed from the per-row
    teacher files (match.exact = gated output vs gold, the same exact rule as data.calls_match)."""
    out = []
    for split, key in (("gold", "gold_env_suite"), ("gold_droidcall", "gold_droidcall")):
        s = STATS[key]
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "data_dl", "diffsan", f"teacher_{key}.jsonl"))]
        agg = defaultdict(lambda: [0, 0])
        for r in rows:
            for k, v in groups(split, r).items():
                if v:
                    agg[k][0] += int(r["match"]["exact"]); agg[k][1] += 1
        ex = sum(r["match"]["exact"] for r in rows) / len(rows)
        assert abs(ex - s["acc_exact"]) < 1e-9, (ex, s["acc_exact"])
        out.append({"kind": "r2d_acc", "round": 0, "arm": "teacher 20L engine (2-bit, think+call, gated)",
                    "ckpt": "needle3 official", "split": split, "S": None, "budget": None, "n": s["n"],
                    "exact": s["acc_exact"], "names": s["acc_names"], "exact_pregate": s["acc_exact_pregate"],
                    "parse_fail": None, "groups": {k: [v[0] / v[1], v[1]] for k, v in sorted(agg.items())},
                    "source": f"stats.json + teacher_{key}.jsonl"})
    return out


# ----------------------------------------------------------------------------- speed
def bench_summary(tag):
    p = os.path.join(HERE, f"bench_{tag}.json")
    if not os.path.exists(p):
        return None
    d = load(p)
    r = d["results"][0]
    out = {"tag": tag, "threads": d["meta"]["threads"], "depth": d["meta"]["depth"], "P": r["prompt_len"],
           "loadavg_at_start": d["meta"].get("loadavg_at_start"), "reps": d["meta"]["reps"],
           "prefill": {c: (r["prefill_ms"] if c == "wall" else r["prefill_ms"]["cpu"])["median"]
                       for c in ("wall", "cpu")}, "by_L": {}}
    for lr in r["by_L"]:
        L = lr["L"]
        e = {}
        for c in ("wall", "cpu"):
            ar = lr["ar_decode_ms"] if c == "wall" else lr["ar_decode_ms"]["cpu"]
            e[c] = {"ar_ms": ar["median"], "ar_ms_min": ar["min"], "ar_ms_per_fwd": ar["median"] / (L - 1),
                    "diff_ms": {}, "diff_ms_min": {}, "diff_ms_per_step": {}}
            for S, dd in lr["diffusion"].items():
                x = dd["diff_steps_ms"] if c == "wall" else dd["diff_steps_ms"]["cpu"]
                e[c]["diff_ms"][int(S)] = x["median"]
                e[c]["diff_ms_min"][int(S)] = x["min"]
                e[c]["diff_ms_per_step"][int(S)] = x["median"] / int(S)
        if "uncached_diffusion_forward_ms" in lr:
            e["uncached_diffusion_forward_ms"] = lr["uncached_diffusion_forward_ms"]["median"]
            e["uncached_prompt_forward_ms"] = lr["uncached_prompt_forward_ms"]["median"]
        out["by_L"][L] = e
    return out


BENCH_TAGS = ["r2d_cpu_t1_8L", "r2d_cpu_t2_8L", "r2d_cpu_t1_20L", "r2d_cpu_t2_20L"]


def per_step_costs(b, clock="cpu"):
    """AR ms per decode forward (from the L=18 run) and diffusion ms per step at each block L (mean over S)."""
    ar = b["by_L"][min(b["by_L"])][clock]["ar_ms_per_fwd"]
    df = {L: sum(v[clock]["diff_ms_per_step"].values()) / len(v[clock]["diff_ms_per_step"])
          for L, v in b["by_L"].items()}
    return ar, df


def fmt(x, n=3):
    return "–" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def acc_tables(recs):
    md = []
    for split, title in (("gold", "gold_env_suite (192 rows)"), ("gold_droidcall", "gold_droidcall (200 rows)")):
        if split == "gold":
            gcols = ["positive", "parallel", "refusal"]
            hdr = "| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | positive (108) | parallel (12) | refusal-type (72) |"
        else:
            gcols = ["n_calls=1", "n_calls>=2", "fits56"]
            hdr = "| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | 1 call (154) | 2-4 calls (46) | target fits L=56 (149) |"
        md += [f"\n### {title}\n", hdr, "|" + "---|" * (hdr.count("|") - 1)]
        rows = [r for r in recs if r["split"] == split]
        rows.sort(key=lambda r: (-r["round"] if r["round"] else -99, r["arm"], r["ckpt"], r["budget"] or 0))
        for r in rows:
            if r["round"] == 0:
                gv = [r["groups"].get(k, [None])[0] for k in gcols]
                md.append(f"| ref | {r['arm']} | {r['ckpt']} | – | – | {fmt(r['exact'])} (pre-gate {fmt(r['exact_pregate'])}) "
                          f"| {fmt(r['names'])} | – | " + " | ".join(fmt(x) for x in gv) + " |")
                continue
            gv = [r["groups"].get(k, [None])[0] for k in gcols]
            md.append(f"| {r['round']} | {r['arm']} | {r['ckpt']} | {fmt(r['budget'])} | {fmt(r['forwards_row_mean'], 2)} "
                      f"| {fmt(r['exact'])} | {fmt(r['names'])} | {fmt(r['parse_fail'])} | "
                      + " | ".join(fmt(x) for x in gv) + " |")
    return md


def speed_tables(benches):
    md = []
    for b in benches:
        md += [f"\n#### {b['tag']}: CPU, {b['threads']} thread(s), depth {b['depth']}, P={b['P']} prompt tokens, "
               f"load avg at start {[round(x) for x in b['loadavg_at_start']]}\n",
               f"prefill: CPU-time {b['prefill']['cpu']:.0f} ms, wall {b['prefill']['wall']:.0f} ms\n",
               "| block L | clock | AR decode L tok (ms) | AR ms/fwd | " + " | ".join(f"diff S={S} (ms)" for S in (1, 2, 4, 8, 16))
               + " | diff ms/step | " + " | ".join(f"speedup S={S}" for S in (1, 2, 4, 8, 16)) + " |",
               "|" + "---|" * 15]
        for L, e in sorted(b["by_L"].items()):
            for c in ("cpu", "wall"):
                x = e[c]
                Ss = (1, 2, 4, 8, 16)
                dps = sum(x["diff_ms_per_step"].values()) / len(x["diff_ms_per_step"])
                md.append(f"| {L} | {c} | {x['ar_ms']:.0f} | {x['ar_ms_per_fwd']:.1f} | "
                          + " | ".join(f"{x['diff_ms'][S]:.0f}" for S in Ss) + f" | {dps:.1f} | "
                          + " | ".join(f"{x['ar_ms'] / x['diff_ms'][S]:.2f}" for S in Ss) + " |")
        c = b["by_L"]
        if 18 in c and 56 in c:
            for clk in ("cpu", "wall"):
                md.append(f"\n{b['tag']} as deployed ({clk}): AR 18 tokens {c[18][clk]['ar_ms']:.0f} ms vs diffusion block L_b=56: "
                          + ", ".join(f"S={S} {c[18][clk]['ar_ms'] / c[56][clk]['diff_ms'][S]:.2f}x" for S in (1, 2, 4, 8, 16)))
    return md


def operating_points(recs, bench, Rp, Rd, Lb=56):
    """Per (arm, ckpt, budget) on a split: measured-cost-model and roofline decode latency.
    AR: decode forwards = fwd/row - 1 (the prefill emits token 1); diffusion: fwd/row block forwards of L_b."""
    c_ar, c_df = per_step_costs(bench, "cpu")
    out = []
    for r in recs:
        if r["round"] == 0 or r.get("forwards_row_mean") is None:
            continue
        ar = r["arm"].startswith("AR")
        f = r["forwards_row_mean"]
        meas = (f - 1) * c_ar if ar else f * c_df[Lb]
        roof = 1e3 * ((f - 1) / Rd if ar else f * Lb / Rp)
        out.append(dict(r, decode_ms_measured_model=meas, decode_ms_roofline=roof))
    return out


def pareto_plot(ops, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return False
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    styles = {}
    palette = [plt.cm.tab20(i) for i in range(20)]
    markers = "osD^v<>Pp*Xhd"
    for ax, key, xl in ((axs[0], "decode_ms_measured_model",
                         "decode latency (ms), our port, 8L, CPU 1 thread, CPU-time cost model"),
                        (axs[1], "decode_ms_roofline", "decode latency (ms), roofline from engine tps (env-suite medians)")):
        groups_ = defaultdict(list)
        for o in ops:
            if o["split"] != "gold":
                continue
            groups_[(o["arm"], o["ckpt"])].append(o)
        for (arm, ck), pts in sorted(groups_.items()):
            lab = f"{arm} | {ck}"
            if lab not in styles:
                styles[lab] = palette[(2 * len(styles)) % 20 if len(styles) < 10 else (2 * len(styles) + 1) % 20]
            pts.sort(key=lambda o: o[key])
            k = list(styles).index(lab)
            ax.plot([o[key] for o in pts], [o["exact"] for o in pts], ("-" if len(pts) > 1 else "") + markers[k % len(markers)],
                    color=styles[lab], label=lab, ms=5)
        ax.set_xscale("log")
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel("exact match, gold_env_suite (192)")
        ax.grid(alpha=0.3)
    ar_ctrl = [o for o in ops if o["split"] == "gold" and o["arm"] == "AR cached" and o["ckpt"].startswith("r2_ar8 (2000")]
    if ar_ctrl:
        for ax in axs:
            ax.axhline(0.9 * ar_ctrl[0]["exact"], ls="--", color="k", lw=0.8)
            ax.text(ax.get_xlim()[0], 0.9 * ar_ctrl[0]["exact"] + 0.01, "90% of AR control", fontsize=7)
    axs[0].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return True


if __name__ == "__main__":
    from r2d_roofline import roofline, tps_sources
    recs = collect() + teacher_recs()
    benches = [b for b in (bench_summary(t) for t in BENCH_TAGS + ["r2d_cpu_t1_8L_rep"]) if b]
    tps = tps_sources()
    Rp, Rd = tps["env_suite_median"]
    b18 = next(b for b in benches if b["tag"] == "r2d_cpu_t1_8L")
    ops = operating_points(recs, b18, Rp, Rd)
    md = ["## Accuracy"] + acc_tables(recs) + ["\n## Speed (bench_speed.py, batch 1)"] + speed_tables(benches)
    # roofline table
    f_forced = STATS["gold_env_suite"]["forced_share_tokens_all"]
    md += ["\n## Roofline (engine tps)\n",
           "| tps source | R_p | R_d | R_p/R_d | L | L_b | " + " | ".join(f"S={S}" for S in (1, 2, 4, 8, 16))
           + " | vs AR+jump-forward S=1 | S=2 | S=4 |", "|" + "---|" * 14]
    roof_recs = []
    for name, (rp, rd) in tps.items():
        for L, Lb in ((18, 18), (37, 37), (18, 56), (37, 56)):
            vals = {S: roofline(rp, rd, L, Lb, S, f_forced, P=b18["P"]) for S in (1, 2, 4, 8, 16)}
            md.append(f"| {name} | {rp:.0f} | {rd:.0f} | {rp / rd:.2f} | {L} | {Lb} | "
                      + " | ".join(f"{vals[S]['speedup_decode']:.2f}" for S in vals) + " | "
                      + " | ".join(f"{vals[S]['speedup_decode_vs_JF']:.2f}" for S in (1, 2, 4)) + " |")
            for S, v in vals.items():
                roof_recs.append({"kind": "r2d_roofline", "tps_source": name, "R_p": rp, "R_d": rd, "L": L, "L_b": Lb,
                                  "S": S, "forced_share": f_forced, "P": b18["P"], **v})
    # operating points
    ctrl = next(o for o in ops if o["split"] == "gold" and o["arm"] == "AR cached" and o["ckpt"].startswith("r2_ar8 (2000"))
    thr = 0.9 * ctrl["exact"]
    md += [f"\n## Operating points on gold_env_suite (AR control r2_ar8 cached: exact {ctrl['exact']:.3f}; "
           f"90% threshold {thr:.3f})\n",
           "| arm | ckpt | budget S | fwd/row | exact | >= 90% AR? | decode ms (port, 1 thr CPU-time model) | speedup vs AR control (port) | decode ms (roofline) | speedup vs AR control (roofline) |",
           "|" + "---|" * 10]
    for o in sorted([o for o in ops if o["split"] == "gold"], key=lambda o: (o["arm"], o["ckpt"], o["budget"] or 0)):
        md.append(f"| {o['arm']} | {o['ckpt']} | {fmt(o['budget'])} | {o['forwards_row_mean']:.2f} | {o['exact']:.3f} | "
                  f"{'yes' if o['exact'] >= thr else 'no'} | {o['decode_ms_measured_model']:.0f} | "
                  f"{ctrl['decode_ms_measured_model'] / o['decode_ms_measured_model']:.2f} | {o['decode_ms_roofline']:.1f} | "
                  f"{ctrl['decode_ms_roofline'] / o['decode_ms_roofline']:.2f} |")
    ok = [o for o in ops if o["split"] == "gold" and not o["arm"].startswith("AR") and o["exact"] >= thr]
    best = max((o for o in ops if o["split"] == "gold" and not o["arm"].startswith("AR")), key=lambda o: o["exact"])
    verdict = {"kind": "r2d_verdict", "ar_control_exact": ctrl["exact"], "threshold": thr,
               "smallest_S_meeting_threshold": (min(ok, key=lambda o: o["forwards_row_mean"])["budget"] if ok else None),
               "best_diffusion": {k: best[k] for k in ("arm", "ckpt", "budget", "forwards_row_mean", "exact",
                                                       "decode_ms_measured_model", "decode_ms_roofline")},
               "best_diffusion_fraction_of_ar": best["exact"] / ctrl["exact"],
               "c_ar_ms_per_fwd_port": per_step_costs(b18)[0], "c_diff_ms_per_step_port": per_step_costs(b18)[1]}
    md.append("\nverdict: " + json.dumps(verdict))
    ov = os.path.join(HERE, "r2d_grammar_overhead.json")
    if os.path.exists(ov):
        md += ["\n## Constrained-decoder bookkeeping (Python, CPU 1 thread)\n", "```", json.dumps(load(ov), indent=1), "```"]
    open(os.path.join(HERE, "r2d_tables.md"), "w").write("\n".join(md) + "\n")
    with open(os.path.join(HERE, "results_r2.jsonl"), "w") as f:
        for r in ops + [r for r in recs if r["round"] == 0 or r.get("forwards_row_mean") is None]:
            f.write(json.dumps(r) + "\n")
        for b in benches:
            f.write(json.dumps({"kind": "r2d_bench", **b}) + "\n")
        for r in roof_recs:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps(verdict) + "\n")
    print("pareto:", pareto_plot(ops, os.path.join(HERE, "pareto_r2.png")))
    print(json.dumps(verdict, indent=1))
