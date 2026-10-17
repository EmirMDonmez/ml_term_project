"""Round 4 task E: all tables for RESULTS_r4.md -> r4e_tables.md (+ r4e_tables.json).
Reads the eval files written by r4_eval.py / r4_constrained_ar.py (r4_prereg.md), r4_primary.json, r4_timing.json."""
import json, os
import numpy as np
import r4e_stats as ST
import r4e_report as RP
import r4e_cost as CO
import data as D

HERE = os.path.dirname(os.path.abspath(__file__))
FRESH = "../../data_dl/diffsan/heldout_fresh.jsonl"
J = lambda f: os.path.join(HERE, f)  # noqa: E731
ex = lambda f: os.path.exists(J(f))  # noqa: E731
out_md, out_js = [], {}


def P(s=""):
    out_md.append(s)


def ci(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}]"


def boot_ci(x, B=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def arm_table(title, arms, ref, meta, diff_cols=True):
    P(f"### {title}")
    P()
    P("| arm | exact [95% CI] | names | fwd/row | pos/row | L_b | len cov | 0-fwd | exact-len rows (fallback) | in-lang | viol | paired diff vs ref [95% CI] (only arm / only ref) | ratio vs ref [95% CI] | non-inf p (0.9) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for label, f in arms:
        if not ex(f):
            P(f"| {label} | (missing {f}) |||||||||||||")
            continue
        d = json.load(open(J(f)))
        s, rows = d["summary"], d["rows"]
        e = [int(bool(r["exact"])) for r in rows]
        isdiff = "positions_row_mean" in s
        fwd = s["forwards_row_mean"]
        fwd_s = f"{fwd:.2f}" if isdiff else f"{fwd:.2f} incl. prefill ({s.get('decode_forwards_row_mean', fwd - 1):.2f} decode)"
        st = ST.compare(J(f), J(ref)) if f != ref else None
        res[label] = {"file": f, "exact": s["exact"], "names": s["names"], "fwd_row": fwd, "stats": st}
        pd = (f"{st['paired_diff']:+.3f} {ci(st['paired_diff_ci'])} ({st['only_diffusion_right']}/{st['only_ar_right']})"
              if st else "–")
        ra = f"{st['ratio']:.3f} {ci(st['ratio_ci'])}" if st else "–"
        nip = f"{st['noninf_p_one_sided']:.3f}" if st else "–"
        if isdiff:
            le = s.get("len_exact_rows", 0)
            lf = s.get("len_exact_fallback_rows", 0)
            lecol = f"{le} ({lf})" if (le or lf) else "–"
            P(f"| {label} | {s['exact']:.3f} {ci(boot_ci(e))} | {s['names']:.3f} | {fwd_s} | {s['positions_row_mean']:.1f} | "
              f"{s['L_b_mean']:.1f} | {s['len_coverage']:.3f} | {s['zero_forward_rows']} | {lecol} | {s['in_language_rows']} | "
              f"{s['violation_rows']} | {pd} | {ra} | {nip} |")
        else:
            P(f"| {label} | {s['exact']:.3f} {ci(boot_ci(e))} | {s['names']:.3f} | {fwd_s} | – | – | – | – | – | – | "
              f"{sum(s.get('a_violations', {}).values())} | {pd} | {ra} | {nip} |")
    P()
    return res


def decomposition(title, arms, meta):
    P(f"### {title}")
    P()
    P("| arm | exact | parse fail | refusal-vs-call wrong | tool names wrong | #calls / key set wrong | structure right, value wrong | refusal decision correct (false refusals / false calls) | wrong values (str / num) | with repetition | gold value not a query substring |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for label, f in arms:
        if not ex(f):
            continue
        rows = json.load(open(J(f)))["rows"]
        c = {}
        for r in rows:
            k = RP.stage(r); c[k] = c.get(k, 0) + 1
        va = RP.value_anatomy(rows, meta)
        ok, fr, fc = RP.decisions(rows)
        P(f"| {label} | {c.get('exact', 0)} | {c.get('parse fail', 0)} | {c.get('refusal-vs-call wrong', 0)} | "
          f"{c.get('tool names wrong', 0)} | {c.get('#calls / key set wrong', 0)} | {c.get('structure right, a value wrong', 0)} | "
          f"{ok}/{len(rows)} ({fr} / {fc}) | {va.get('wrong', 0)} ({va.get('str', 0)} / {va.get('num', 0)}) | "
          f"{va.get('repetition', 0)} | {va.get('gold_not_in_query', 0)} |")
    P()


def grouped(title, arms, meta, idx, ref):
    P(f"### {title}")
    P()
    data = {}
    keys = None
    for label, f in arms:
        if not ex(f):
            continue
        rows = json.load(open(J(f)))["rows"]
        data[label] = (RP.by(rows, meta, idx), rows)
        keys = sorted(data[label][0]) if keys is None else keys
    labels = list(data)
    P("| group | n | " + " | ".join(labels) + f" | paired diff {labels[2] if len(labels) > 2 else ''} vs {labels[1] if len(labels) > 1 else ''} [95% CI] |")
    P("|---|---|" + "---|" * len(labels) + "---|")
    refr = {r["id"]: r for r in data[labels[1]][1]} if len(labels) > 1 else None
    for k in keys:
        n = data[labels[0]][0][k][1]
        cells = [f"{data[l][0].get(k, (0, 0))[0]:.3f}" for l in labels]
        extra = ""
        if refr and len(labels) > 2:
            rows = [r for r in data[labels[2]][1] if (meta[r["id"]][idx] if idx is not None else r.get("cat")) == k]
            dd = [int(bool(r["exact"])) - int(bool(refr[r["id"]]["exact"])) for r in rows]
            extra = f"{np.mean(dd):+.3f} {ci(boot_ci(dd))}"
        P(f"| {k} | {n} | " + " | ".join(cells) + f" | {extra} |")
    P()


def vniq(arms, meta):
    P("### heldout_fresh: rows whose gold value is not a verbatim query span (`value_not_in_query`, task C) vs the rest")
    P()
    P("| arm | flagged rows (20): exact | in-language (diffusion grammar) | other 280 rows: exact | all 300 |")
    P("|---|---|---|---|---|")
    for label, f in arms:
        if not ex(f):
            continue
        rows = json.load(open(J(f)))["rows"]
        fl = [r for r in rows if meta[r["id"]][2]]
        ot = [r for r in rows if not meta[r["id"]][2]]
        il = (f"{sum(r['in_language'] for r in fl)}/{len(fl)}" if "in_language" in rows[0] else "–")
        P(f"| {label} | {sum(r['exact'] for r in fl)}/{len(fl)} ({np.mean([r['exact'] for r in fl]):.3f}) | {il} | "
          f"{np.mean([r['exact'] for r in ot]):.3f} | {np.mean([r['exact'] for r in rows]):.3f} |")
    P()


def main():
    meta = RP.meta_of(FRESH)
    car = "eval_r4e_car_fresh_copy_range_SNone.json"
    prim = json.load(open(J("r4_primary.json")))
    P("## Primary (from r4_primary.json)")
    P()
    P("| S | diffusion exact [95% CI] | constrained AR copy_range exact [95% CI] | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inferiority p (one-sided, Holm) | McNemar p (AR better) | fwd/row | verdict |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for S in (1, 2):
        r = prim["results"][f"S{S}"]
        P(f"| {S} | **{r['diff_exact']:.3f}** {ci(r['diff_exact_ci'])} | {r['ar_exact']:.3f} {ci(r['ar_exact_ci'])} | {0.9 * r['ar_exact']:.3f} | "
          f"{r['ratio']:.3f} {ci(r['ratio_ci'])} | {r['paired_diff']:+.3f} {ci(r['paired_diff_ci'])} ({r['only_diffusion_right']}/{r['only_ar_right']}) | "
          f"{r['noninf_p_one_sided']:.4f} ({r['noninf_p_holm']:.4f}) | {r['mcnemar_p_one_sided_ar_better']:.1e} | {r['fwd_row']:.2f} | **{prim['verdict'][f'S{S}']}** |")
    P()
    fa = [("constrained AR base (no new constraints)", "eval_r4e_car_fresh2_base_SNone.json"),
          ("**constrained AR copy_range (comparator)**", car),
          ("constrained AR copy_appear", "eval_r4e_car_fresh2_copy_appear_SNone.json"),
          ("constrained AR copy_range+vr", "eval_r4e_car_fresh2_copy_range+vr_SNone.json"),
          ("constrained AR copy_appear+vr", "eval_r4e_car_fresh2_copy_appear+vr_SNone.json"),
          ("**diff r4 primary S=1** (pad, copy, range, head q.9; CPU)", "eval_r4_r4e_primary_fresh_S1.json"),
          ("**diff r4 primary S=2**", "eval_r4_r4e_primary_fresh_S2.json"),
          ("diff r4 primary flags S=4 (MPS)", "eval_r4_r4e_fresh_head_mps_S4.json"),
          ("diff r4 exact-length S=1", "eval_r4_r4e_fresh_exact_S1.json"),
          ("diff r4 exact-length S=2", "eval_r4_r4e_fresh_exact_S2.json"),
          ("diff r4 exact-length S=4", "eval_r4_r4e_fresh_exact_S4.json"),
          ("diff r4 copy+appear S=1", "eval_r4_r4e_fresh_appear_S1.json"),
          ("diff r4 copy+appear S=2", "eval_r4_r4e_fresh_appear_S2.json"),
          ("diff r4 copy+appear exact-length S=1", "eval_r4_r4e_fresh_appear_exact_S1.json"),
          ("diff r4 copy+appear exact-length S=2", "eval_r4_r4e_fresh_appear_exact_S2.json"),
          ("diff r4 pad, no copy/range S=1", "eval_r4_r4e_fresh_pad_noval_S1.json"),
          ("diff r4 pad, no copy/range S=2", "eval_r4_r4e_fresh_pad_noval_S2.json"),
          ("diff r4 pad, no copy/range, exact-length S=1", "eval_r4_r4e_fresh_pad_noval_exact_S1.json"),
          ("diff r4 pad, no copy/range, exact-length S=2", "eval_r4_r4e_fresh_pad_noval_exact_S2.json"),
          ("diff r4 ckpt, round-3 decoder S=1", "eval_r4_r4e_fresh_r3dec_r4ckpt_S1.json"),
          ("diff r4 ckpt, round-3 decoder S=2", "eval_r4_r4e_fresh_r3dec_r4ckpt_S2.json"),
          ("diff r3 ckpt, round-3 decoder S=1 (round-3 primary config)", "eval_r4_r4e_fresh_r3ckpt_r3dec_S1.json"),
          ("diff r3 ckpt, round-3 decoder S=2", "eval_r4_r4e_fresh_r3ckpt_r3dec_S2.json"),
          ("diff r3 ckpt, contig copy+range S=1", "eval_r4_r4e_fresh_r3ckpt_contig_copyrange_S1.json"),
          ("diff r3 ckpt, contig copy+range S=2", "eval_r4_r4e_fresh_r3ckpt_contig_copyrange_S2.json"),
          ("diff r3 ckpt, contig copy+appear S=1", "eval_r4_r4e_fresh_r3ckpt_contig_copyappear_S1.json"),
          ("diff r3 ckpt, contig copy+appear S=2", "eval_r4_r4e_fresh_r3ckpt_contig_copyappear_S2.json")]
    extra = [x for x in json.load(open(J("r4e_extra_arms.json")))] if ex("r4e_extra_arms.json") else []
    fa += [tuple(x) for x in extra]
    out_js["fresh"] = arm_table("heldout_fresh (300 rows): every arm, paired against constrained AR copy_range", fa, car, meta)
    # MPS == CPU check of the primary config
    for S in (1, 2):
        a, b = J(f"eval_r4_r4e_primary_fresh_S{S}.json"), J(f"eval_r4_r4e_fresh_head_mps_S{S}.json")
        if os.path.exists(b):
            ra, rb = json.load(open(a))["rows"], {r["id"]: r for r in json.load(open(b))["rows"]}
            same = sum(r["text"] == rb[r["id"]]["text"] and r["forwards"] == rb[r["id"]]["forwards"] for r in ra)
            P(f"- MPS vs CPU, primary config S={S}: identical text and forward count on {same}/{len(ra)} rows.")
            out_js[f"mps_cpu_same_S{S}"] = same
    P()
    dec = [("constrained AR base", "eval_r4e_car_fresh2_base_SNone.json"), ("constrained AR copy_range", car),
           ("diff primary S=1", "eval_r4_r4e_primary_fresh_S1.json"), ("diff primary S=2", "eval_r4_r4e_primary_fresh_S2.json"),
           ("diff exact-length S=1", "eval_r4_r4e_fresh_exact_S1.json"), ("diff exact-length S=2", "eval_r4_r4e_fresh_exact_S2.json"),
           ("diff pad no copy/range S=2", "eval_r4_r4e_fresh_pad_noval_S2.json"),
           ("diff r3 ckpt r3 decoder S=2", "eval_r4_r4e_fresh_r3ckpt_r3dec_S2.json"),
           ("diff r3 ckpt contig copy+range S=2", "eval_r4_r4e_fresh_r3ckpt_contig_copyrange_S2.json")]
    dec += [tuple(x) for x in extra]
    decomposition("heldout_fresh: where the rows are lost (output-based, first failing stage; same rule for both arms)", dec, meta)
    cmp_ = [("AR base", "eval_r4e_car_fresh2_base_SNone.json"), ("AR copy_range", car),
            ("diff S=2", "eval_r4_r4e_primary_fresh_S2.json"), ("diff S=1", "eval_r4_r4e_primary_fresh_S1.json"),
            ("diff exact-len S=2", "eval_r4_r4e_fresh_exact_S2.json"),
            ("r3 ckpt r3 dec S=2", "eval_r4_r4e_fresh_r3ckpt_r3dec_S2.json")]
    grouped("heldout_fresh per category (exact)", cmp_, meta, 1, car)
    grouped("heldout_fresh per environment (exact)", cmp_, meta, 0, car)
    vniq(cmp_ + [("AR copy_appear", "eval_r4e_car_fresh2_copy_appear_SNone.json"),
                 ("diff copy+appear S=2", "eval_r4_r4e_fresh_appear_S2.json"),
                 ("diff pad no copy/range S=2", "eval_r4_r4e_fresh_pad_noval_S2.json")], meta)
    # other splits
    for sp, ar_base, ar_cr in (("heldout_clean", "eval_r4b_car_hc_base_SNone.json", "eval_r4b_car_hc_copy_range_SNone.json"),
                               ("gold", "eval_r4e_car_gold_base_SNone.json", "eval_r4e_car_gold_copy_range_SNone.json"),
                               ("gold_droidcall", "eval_r4e_car_dc_base_SNone.json", "eval_r4e_car_dc_copy_range_SNone.json")):
        arms = [("constrained AR base", ar_base), ("constrained AR copy_range", ar_cr),
                ("diff r4 primary flags S=1", f"eval_r4_r4e_{sp}_head_S1.json"),
                ("diff r4 primary flags S=2", f"eval_r4_r4e_{sp}_head_S2.json"),
                ("diff r4 exact-length S=1", f"eval_r4_r4e_{sp}_exact_S1.json"),
                ("diff r4 exact-length S=2", f"eval_r4_r4e_{sp}_exact_S2.json")]
        if not ex(ar_cr):
            continue
        out_js[sp] = arm_table(f"{sp}: paired against constrained AR copy_range", arms, ar_cr, None)
    # engine cost
    P("### Engine-calibrated cost (engine_timing.json C(k); prefill excluded both sides; grammar native)")
    P()
    tokz = D.Tokenizer()
    plen = CO.prompt_lens(FRESH, tokz)
    P("| arm (heldout_fresh, 300 rows) | exact | fwd/row | pos/row | t1b/cpu ms/row | constrained AR copy_range ms/row | speedup t1b/cpu (full-logits 20L / 8L) | t2/wall_p10 | t4native/wall |")
    P("|---|---|---|---|---|---|---|---|---|")
    eng = []
    for label, f in [("primary S=1", "eval_r4_r4e_primary_fresh_S1.json"), ("primary S=2", "eval_r4_r4e_primary_fresh_S2.json"),
                     ("exact-length S=1", "eval_r4_r4e_fresh_exact_S1.json"), ("exact-length S=2", "eval_r4_r4e_fresh_exact_S2.json"),
                     ("r3 ckpt r3 decoder S=1", "eval_r4_r4e_fresh_r3ckpt_r3dec_S1.json"),
                     ("r3 ckpt r3 decoder S=2", "eval_r4_r4e_fresh_r3ckpt_r3dec_S2.json")]:
        if not ex(f):
            continue
        o = CO.costs(J(f), J(car), plen)
        o["label"] = label
        eng.append(o)
        t1, t2, t4 = o["t1b/cpu"], o["t2/wall_p10"], o["t4native/wall"]
        P(f"| {label} | {o['exact']:.3f} | {o['fwd_row']:.2f} | {o['pos_row']:.1f} | {t1['ms_row']:.1f} | {t1['ar_ms_row']:.1f} | "
          f"{t1['speedup']:.2f}x ({t1['speedup_fl20']:.2f} / {t1['speedup_fl8']:.2f}) | {t2['speedup']:.2f}x | {t4['speedup']:.2f}x |")
    # AR base cost relative to copy_range
    P()
    out_js["engine"] = eng
    if ex("r4_timing.json"):
        t = json.load(open(J("r4_timing.json")))["summary"]
        P("### Port timing (r4e_timing.py: CPU 1 thread, process time, batch 1, prompt KV cache, 64 heldout_fresh rows, one process, interleaved)")
        P()
        P("| arm | exact (64) | fwd/row | ms/forward | forward ms/row (prefill excluded) | grammar ms/row | build ms/row | fwd+grammar | fwd+grammar+build |")
        P("|---|---|---|---|---|---|---|---|---|")
        for S in (1, 2):
            s = t[f"diff_S{S}"]
            P(f"| diffusion primary S={S} | {s['exact']:.3f} | {s['fwd_row']:.2f} | {s['ms_per_forward']:.1f} (L {s['L_per_forward_mean']:.1f}) | "
              f"{s['fwd_ms_row']:.1f} | {s['grammar_ms_row']:.1f} | {s['build_ms_row']:.1f} | {s['total_ms_row']:.1f} | {s['total_incl_build_ms_row']:.1f} |")
        for k in ("car_copy_range", "car_base"):
            s = t[k]
            P(f"| constrained AR {k[4:]} | {s['exact']:.3f} | {s['fwd_row_incl_prefill']:.2f} incl. prefill ({s['decode_fwd_row']:.2f} decode) | "
              f"{s['ms_per_decode_chunk']:.1f} per decode chunk | {s['decode_ms_row_minus_prompt_prefill']:.1f} (excl. first chunk {s['decode_ms_row_excl_first_chunk']:.1f}) | "
              f"{s['grammar_ms_row']:.1f} | {s['build_ms_row']:.1f} | {s['total_ms_row']:.1f} | {s['total_incl_build_ms_row']:.1f} |")
        P()
        for S in (1, 2):
            s = t[f"diff_S{S}"]
            P(f"- diffusion S={S} vs constrained AR copy_range: forward-only {s['speedup_fwd_vs_car_copy_range']:.2f}x "
              f"(excl. first chunk {s['speedup_fwd_vs_car_copy_range_excl_first_chunk']:.2f}x), incl. grammar "
              f"{s['speedup_incl_grammar_vs_car_copy_range']:.2f}x, incl. grammar + build {s['speedup_incl_grammar_build_vs_car_copy_range']:.2f}x; "
              f"vs AR base forward-only {s['speedup_fwd_vs_car_base']:.2f}x.")
        P(f"- prompt prefill {t['prefill_ms_row']:.1f} ms/row (excluded); loadavg start {t['loadavg_start']} end {t['loadavg_end']}.")
        P()
    open(J("r4e_tables.md"), "w").write("\n".join(out_md) + "\n")
    json.dump(out_js, open(J("r4e_tables.json"), "w"), indent=1, default=str)
    print("\n".join(out_md))


if __name__ == "__main__":
    main()
