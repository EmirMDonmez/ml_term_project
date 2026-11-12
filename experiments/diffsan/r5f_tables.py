"""Round 5 task F: all accuracy / cost tables on heldout_fresh2 for RESULTS_r5.md -> r5f_tables.md (+ .json).

Reads the eval files of the pre-registered primary (r5_prereg.md), the pre-listed secondaries and the additional
(NOT pre-registered) task-F arms (r5f_secondary.sh).  Same scorer output for every arm (evaluate.score rows).
Cost columns (prefill excluded both sides):
  MPS forwards-equivalent (r5e_mps_calib.json, unit = one 1-token AR step; r5e_select.py conventions):
     diffusion row = sum over sequential rounds of t_diff(batch, L); AR row = sum over decode chunks of t_ar(chunk)
  engine-calibrated (engine_timing.json C(k), r3_cost.c_of; runs t1b/cpu, t2/wall_p10, t4native/wall):
     diffusion row = sum over rounds of C(batch x L); AR row = C(lead) + sum C(chunk)
  rounds of an r5 row: round 1 = (1, L_b); round 2 = (batch_rows - (forwards - 1), L_b) (the rerank round, if any);
  rounds >= 3 = (1, L_b).  r4_eval rows (PAD / contig via r4_eval): (1, L_b) + (forwards - 1) x (1, L_fill).
"""
import json
import os
import re
from collections import Counter

import numpy as np

import data as D
import r4e_report as RP
import r4e_stats as ST
from r3_cost import c_of
from r4e_cost import prompt_lens
from r5_dev import str_anatomy

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = os.path.join(HERE, "../../data_dl/diffsan/heldout_fresh2.jsonl")
J = lambda f: os.path.join(HERE, f)  # noqa: E731
ex = lambda f: os.path.exists(J(f))  # noqa: E731
CAR = "eval_r5p_car_fresh2_copy_range_SNone.json"
SEL2 = "S2_rr4-align-l2-smix-fa"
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


# (label, file, group)   group: P = primary, pre = pre-listed secondary, x = additional (not pre-registered),
#                                UB = upper bound (uses the gold length; not eligible)
ARMS = [
    ("constrained AR copy_range (comparator)", CAR, "P"),
    ("constrained AR base (no new constraints)", "eval_r5f_car_fresh2_base_SNone.json", "pre"),
    ("constrained AR copy_appear", "eval_r5f_xcar_fresh2_copy_appear_SNone.json", "x"),
    ("constrained AR copy_range+vr", "eval_r5f_xcar_fresh2_copy_range+vr_SNone.json", "x"),
    ("**diff s4000 S1 (primary S=1)**", "eval_r5_r5p_primary_fresh2_S1.json", "P"),
    ("**diff s4000 S2_rr4 (primary S=2)**", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", "P"),
    ("diff s4000 S1 (re-decode)", "eval_r5_r5f_sec_s4000_S1.json", "pre"),
    ("diff s4000 S2 (no rerank, no open)", "eval_r5_r5f_sec_s4000_S2.json", "pre"),
    ("diff s4000 S2_open (truncation fix only)", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json", "pre"),
    ("diff s4000 S2_open_rr4", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json", "pre"),
    ("diff r3 ckpt S1", "eval_r5_r5f_sec_r3_S1.json", "pre"),
    ("diff r3 ckpt S2_rr4", f"eval_r5_r5f_sec_r3_{SEL2}.json", "pre"),
    ("diff r4 PAD ref S=1 (round-4 primary flags)", "eval_r4_r5f_pad_fresh2_S1.json", "pre"),
    ("diff r4 PAD ref S=2", "eval_r4_r5f_pad_fresh2_S2.json", "pre"),
    ("diff s4000 S2_rr4 (re-decode)", f"eval_r5_r5f_x_s4000_{SEL2}.json", "x"),
    ("diff s4000 S2_rr2", "eval_r5_r5f_x_s4000_S2_rr2-align-l2-smix-fa.json", "x"),
    ("diff s4000 S2_rr8", "eval_r5_r5f_x_s4000_S2_rr8-align-l2-smix-fa.json", "x"),
    ("diff s4000 S2_rr4 struct-sig chain-score", "eval_r5_r5f_x_s4000_S2_rr4.json", "x"),
    ("diff s4000 S2_rr4 without fwd-all", "eval_r5_r5f_x_s4000_S2_rr4-align-l2-smix.json", "x"),
    ("diff s4000 S3", "eval_r5_r5f_x_s4000_S3.json", "x"),
    ("diff s4000 S3_rr4", "eval_r5_r5f_x_s4000_S3_rr4-align-l2-smix-fa.json", "x"),
    ("diff s4000 S3_open_rr4", "eval_r5_r5f_x_s4000_S3_open-copy-mmt_rr4-align-l2-smix-fa.json", "x"),
    ("diff s4000 copy+appear S1", "eval_r5_r5f_x_appear_S1.json", "x"),
    ("diff s4000 copy+appear S2", "eval_r5_r5f_x_appear_S2.json", "x"),
    ("diff s4000 copy+appear S2_rr4", f"eval_r5_r5f_x_appear_{SEL2}.json", "x"),
    ("diff s4000 contig copy+range via r4_eval S=1", "eval_r4_r5f_contig_cr_fresh2_S1.json", "x"),
    ("diff s4000 contig copy+range via r4_eval S=2", "eval_r4_r5f_contig_cr_fresh2_S2.json", "x"),
    ("diff s4000 contig NO copy/range S=1", "eval_r4_r5f_contig_noval_fresh2_S1.json", "x"),
    ("diff s4000 contig NO copy/range S=2", "eval_r4_r5f_contig_noval_fresh2_S2.json", "x"),
    ("UPPER BOUND s4000 contig ORACLE length S=1", "eval_r4_r5f_contig_oracle_fresh2_S1.json", "UB"),
    ("UPPER BOUND s4000 contig ORACLE length S=2", "eval_r4_r5f_contig_oracle_fresh2_S2.json", "UB"),
    ("UPPER BOUND r4 PAD ORACLE length S=1", "eval_r4_r5f_pad_oracle_fresh2_S1.json", "UB"),
    ("UPPER BOUND r4 PAD ORACLE length S=2", "eval_r4_r5f_pad_oracle_fresh2_S2.json", "UB"),
]


def load(f):
    return json.load(open(J(f)))


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1] + (ys[-1] - ys[-2]) * (x - xs[-1]) / (xs[-1] - xs[-2])


class Cost:
    def __init__(self):
        cal = json.load(open(J("r5e_mps_calib.json")))
        kk = sorted(int(k) for k in cal["t_ar_ms"])
        self.t1 = cal["t_ar_ms"]["1"]
        self.tar = lambda k: 0.0 if k <= 0 else interp(kk, [cal["t_ar_ms"][str(x)] for x in kk], k) / self.t1
        self.td = {int(B): (sorted(int(L) for L in d), d) for B, d in cal["t_diff_ms"].items()}
        ET = json.load(open(J("engine_timing.json")))["runs"]
        self.C = {f"{r}/{c}": c_of(ET[r][c]["costs"]["C_ms"]) for r, c in (("t1b", "cpu"), ("t2", "wall_p10"),
                                                                           ("t4native", "wall"))}
        C1 = self.C["t1b/cpu"]
        self.p = (C1(56) - C1(18)) / 38.0
        self.plen = prompt_lens(ROWS, D.Tokenizer())

    def tdiff(self, B, L):
        Bs = sorted(self.td)
        vals = []
        for b in Bs:
            Ls, d = self.td[b]
            vals.append(interp(Ls, [d[str(x)] for x in Ls], L))
        return interp(Bs, vals, B) / self.t1      # B > 5 (rr8) is a linear extrapolation in B

    @staticmethod
    def shapes(r):
        f = r["forwards"]
        if not f:
            return []
        if "batch_rows" in r:
            b2 = r["batch_rows"] - (f - 1)
            return [(1, r["L_b"])] + ([(b2, r["L_b"])] if f >= 2 else []) + [(1, r["L_b"])] * max(0, f - 2)
        return [(1, r["L_b"])] + [(1, r.get("L_fill", r["L_b"]))] * (f - 1)

    def ar_chunks(self, r):
        ch = r["chunks"]
        lead = ch[0] - self.plen[r["id"]]
        return ([lead] if lead > 0 else []) + list(ch[1:])

    def arm(self, rows, ar_rows):
        sh = [self.shapes(r) for r in rows]
        o = {"rounds": float(np.mean([len(s) for s in sh])), "batch_rows": float(np.mean([sum(b for b, _ in s) for s in sh])),
             "positions": float(np.mean([sum(b * L for b, L in s) for s in sh]))}
        ar = [self.ar_chunks(ar_rows[r["id"]]) for r in rows]
        mps_d = np.mean([sum(self.tdiff(b, L) for b, L in s) for s in sh])
        mps_a = np.mean([sum(self.tar(k) for k in c) for c in ar])
        o.update(mps_fe=float(mps_d), mps_fe_ar=float(mps_a), mps_adv=float(mps_a / mps_d) if mps_d else None)
        for name, C in self.C.items():
            d = np.mean([sum(C(b * L) for b, L in s) for s in sh])
            a = np.mean([sum(C(k) for k in c) for c in ar])
            o[name] = {"ms_row": float(d), "ar_ms_row": float(a), "speedup": float(a / d) if d else None}
            if name == "t1b/cpu":
                for h, nm in ((0.069, "fl20"), (0.17, "fl8")):
                    dd = np.mean([sum(C(b * L) + b * (L - 1) * h * self.p for b, L in s) for s in sh])
                    o[name][f"speedup_{nm}"] = float(a / dd) if dd else None
        return o


def exact_vec(rows):
    return {r["id"]: int(bool(r["exact"])) for r in rows}


def main():
    meta = RP.meta_of(ROWS)
    cost = Cost()
    car = load(CAR)
    car_rows = {r["id"]: r for r in car["rows"]}
    prim = load("r5_primary.json")
    present = [(l, f, g) for l, f, g in ARMS if ex(f)]
    missing = [f for l, f, g in ARMS if not ex(f)]

    # ---------------------------------------------------------------- primary
    P("### Primary (from `r5_primary.json`)")
    P()
    P("| S | diffusion exact [95% CI] | constrained AR copy_range exact [95% CI] | bar 0.9 x AR | ratio [95% CI] | paired diff [95% CI] (only diff / only AR) | non-inferiority p (one-sided; Holm) | McNemar p (AR better) | verdict |")
    P("|---|---|---|---|---|---|---|---|---|")
    for k in ("S1", "S2"):
        r = prim["results"][k]
        P(f"| {k[1]} | **{r['diff_exact']:.3f}** {ci(r['diff_exact_ci'])} | {r['ar_exact']:.3f} {ci(r['ar_exact_ci'])} | "
          f"{0.9 * r['ar_exact']:.3f} | {r['ratio']:.3f} {ci(r['ratio_ci'])} | {r['paired_diff']:+.3f} {ci(r['paired_diff_ci'])} "
          f"({r['only_diffusion_right']}/{r['only_ar_right']}) | {r['noninf_p_one_sided']:.4f} ({r['noninf_p_holm']:.4f}) | "
          f"{r['mcnemar_p_one_sided_ar_better']:.1e} | **{r['verdict']}** |")
    P()

    # ---------------------------------------------------------------- all arms
    P("### heldout_fresh2 (300 rows): every arm, paired against constrained AR copy_range")
    P()
    P("group: P = pre-registered primary, pre = pre-listed secondary, x = additional task-F arm (not pre-registered), "
      "UB = upper bound with the gold length (not eligible). MPS adv and engine columns are AR / diffusion (>1 = diffusion faster), "
      "cost models on the 300 rows' decode traces, prefill excluded.")
    P()
    P("| arm | group | exact [95% CI] | names | rounds/row | batch rows/row | pos/row | L_b | 0-fwd rows | viol | paired diff vs AR [95% CI] (only arm / only AR) | ratio vs AR [95% CI] | non-inf p (0.9) | MPS FE adv | engine t1b/cpu (full-logits 20L/8L) | t2/wall_p10 | t4native/wall |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for label, f, g in present:
        d = load(f)
        s, rows = d["summary"], d["rows"]
        e = [int(bool(r["exact"])) for r in rows]
        isar = "chunks" in rows[0]
        st = ST.compare(J(f), J(CAR)) if f != CAR else None
        pd = (f"{st['paired_diff']:+.3f} {ci(st['paired_diff_ci'])} ({st['only_diffusion_right']}/{st['only_ar_right']})"
              if st else "–")
        ra = f"{st['ratio']:.3f} {ci(st['ratio_ci'])}" if st else "–"
        nip = f"{st['noninf_p_one_sided']:.3f}" if st else "–"
        rec = {"file": f, "group": g, "exact": s["exact"], "exact_ci": boot_ci(e), "names": s["names"], "stats": st}
        if isar:
            fw = s["forwards_row_mean"]
            rec["decode_fwd_row"] = s.get("decode_forwards_row_mean", fw - 1)
            P(f"| {label} | {g} | {s['exact']:.3f} {ci(boot_ci(e))} | {s['names']:.3f} | {rec['decode_fwd_row']:.2f} decode chunks | – | – | – | – | "
              f"{sum(s.get('a_violations', {}).values()) if isinstance(s.get('a_violations'), dict) else s.get('a_violations', 0)} | {pd} | {ra} | {nip} | 1 | 1 | 1 | 1 |")
        else:
            c = cost.arm(rows, car_rows)
            rec["cost"] = c
            Lb = np.mean([r["L_b"] for r in rows])
            zf = sum(r["forwards"] == 0 for r in rows)
            viol = s.get("violation_rows", 0)
            t1 = c["t1b/cpu"]
            P(f"| {label} | {g} | {s['exact']:.3f} {ci(boot_ci(e))} | {s['names']:.3f} | {c['rounds']:.2f} | {c['batch_rows']:.2f} | "
              f"{c['positions']:.1f} | {Lb:.1f} | {zf} | {viol} | {pd} | {ra} | {nip} | {c['mps_adv']:.2f}x | "
              f"{t1['speedup']:.2f}x ({t1['speedup_fl20']:.2f} / {t1['speedup_fl8']:.2f}) | {c['t2/wall_p10']['speedup']:.2f}x | "
              f"{c['t4native/wall']['speedup']:.2f}x |")
        res[label] = rec
    P()
    ca = cost.arm(load("eval_r5_r5p_primary_fresh2_S1.json")["rows"], car_rows)   # AR-side numbers only
    P(f"Comparator cost per row: MPS FE {ca['mps_fe_ar']:.2f} AR-step units; engine t1b/cpu {ca['t1b/cpu']['ar_ms_row']:.1f} ms, "
      f"t2/wall_p10 {ca['t2/wall_p10']['ar_ms_row']:.1f} ms, t4native/wall {ca['t4native/wall']['ar_ms_row']:.1f} ms; "
      f"{car['summary'].get('decode_forwards_row_mean', 0):.2f} decode chunks/row.")
    if missing:
        P()
        P("Missing files (arm not run): " + ", ".join(f"`{m}`" for m in missing))
    P()
    out_js["arms"] = res

    # ---------------------------------------------------------------- determinism / cross-implementation checks
    P("### Determinism and cross-implementation checks (text identity, row by row)")
    P()
    P("| check | identical texts | identical forwards |")
    P("|---|---|---|")
    checks = [("primary S1 vs re-decode (pre-listed S1 in r5f_sec_s4000)", "eval_r5_r5p_primary_fresh2_S1.json", "eval_r5_r5f_sec_s4000_S1.json"),
              ("primary S2_rr4 vs re-decode (r5f_x_s4000)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", f"eval_r5_r5f_x_s4000_{SEL2}.json"),
              ("r5e_primary S1 vs r4_eval contig copy+range S=1", "eval_r5_r5f_sec_s4000_S1.json", "eval_r4_r5f_contig_cr_fresh2_S1.json"),
              ("r5e_primary S2 vs r4_eval contig copy+range S=2", "eval_r5_r5f_sec_s4000_S2.json", "eval_r4_r5f_contig_cr_fresh2_S2.json")]
    out_js["checks"] = {}
    for nm, a, b in checks:
        if ex(a) and ex(b):
            ra_, rb_ = load(a)["rows"], {r["id"]: r for r in load(b)["rows"]}
            st_ = sum(r["text"] == rb_[r["id"]]["text"] for r in ra_)
            sf_ = sum(r["forwards"] == rb_[r["id"]]["forwards"] for r in ra_)
            P(f"| {nm} | {st_}/{len(ra_)} | {sf_}/{len(ra_)} |")
            out_js["checks"][nm] = [st_, sf_, len(ra_)]
    P()

    # ---------------------------------------------------------------- ablation ladder
    P("### Ablation ladder at S=2 (selected checkpoint s4000; paired on the 300 rows)")
    P()
    P("| step | from | to | exact from -> to | paired diff [95% CI] (better / worse rows) |")
    P("|---|---|---|---|---|")
    ladder = [("value constraints (copy + range)", "eval_r4_r5f_contig_noval_fresh2_S2.json", "eval_r5_r5f_sec_s4000_S2.json"),
              ("truncation fix (open) alone", "eval_r5_r5f_sec_s4000_S2.json", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json"),
              ("plan reranking k=2", "eval_r5_r5f_sec_s4000_S2.json", "eval_r5_r5f_x_s4000_S2_rr2-align-l2-smix-fa.json"),
              ("plan reranking k=4 (selected)", "eval_r5_r5f_sec_s4000_S2.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
              ("k=4 -> k=8", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", "eval_r5_r5f_x_s4000_S2_rr8-align-l2-smix-fa.json"),
              ("rr4: struct-sig/chain-score -> align/mix/fa", "eval_r5_r5f_x_s4000_S2_rr4.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
              ("rr4: fwd-all off -> on", "eval_r5_r5f_x_s4000_S2_rr4-align-l2-smix.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
              ("open on top of rr4", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json"),
              ("S=2 -> S=3 (plain)", "eval_r5_r5f_sec_s4000_S2.json", "eval_r5_r5f_x_s4000_S3.json"),
              ("S=2 -> S=3 (rr4)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", "eval_r5_r5f_x_s4000_S3_rr4-align-l2-smix-fa.json"),
              ("S=1 -> S=2 plain", "eval_r5_r5p_primary_fresh2_S1.json", "eval_r5_r5f_sec_s4000_S2.json"),
              ("range -> appear (rr4)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json", f"eval_r5_r5f_x_appear_{SEL2}.json"),
              ("retraining: r3 ckpt -> s4000 (rr4)", f"eval_r5_r5f_sec_r3_{SEL2}.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
              ("retraining: r3 ckpt -> s4000 (S1)", "eval_r5_r5f_sec_r3_S1.json", "eval_r5_r5p_primary_fresh2_S1.json"),
              ("layout: r4 PAD S2 -> s4000 contig S2_rr4", "eval_r4_r5f_pad_fresh2_S2.json", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
              ("AR: base -> copy_range", "eval_r5f_car_fresh2_base_SNone.json", CAR)]
    out_js["ladder"] = []
    for nm, a, b in ladder:
        if not (ex(a) and ex(b)):
            continue
        st = ST.compare(J(b), J(a))
        P(f"| {nm} | `{a}` | `{b}` | {st['ar_exact']:.3f} -> {st['diff_exact']:.3f} | {st['paired_diff']:+.3f} {ci(st['paired_diff_ci'])} "
          f"({st['only_diffusion_right']} / {st['only_ar_right']}) |")
        out_js["ladder"].append({"step": nm, "from": a, "to": b, "stats": st})
    P()

    # ---------------------------------------------------------------- failure anatomy
    key = [("AR copy_range (comparator)", CAR), ("AR base", "eval_r5f_car_fresh2_base_SNone.json"),
           ("diff primary S=1", "eval_r5_r5p_primary_fresh2_S1.json"),
           ("diff primary S=2 (rr4)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
           ("diff s4000 S2 plain", "eval_r5_r5f_sec_s4000_S2.json"),
           ("diff s4000 S2_open", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt.json"),
           ("diff s4000 S2_open_rr4", "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json"),
           ("diff s4000 S3_rr4", "eval_r5_r5f_x_s4000_S3_rr4-align-l2-smix-fa.json"),
           ("diff s4000 no copy/range S2", "eval_r4_r5f_contig_noval_fresh2_S2.json"),
           ("diff r3 ckpt S2_rr4", f"eval_r5_r5f_sec_r3_{SEL2}.json"),
           ("diff r4 PAD S2", "eval_r4_r5f_pad_fresh2_S2.json"),
           ("UB contig oracle-length S2", "eval_r4_r5f_contig_oracle_fresh2_S2.json"),
           ("UB PAD oracle-length S2", "eval_r4_r5f_pad_oracle_fresh2_S2.json")]
    key = [(l, f) for l, f in key if ex(f)]
    P("### Where the rows are lost (output-based, first failing stage; same rule for both arms)")
    P()
    P("| arm | exact | parse fail | refusal-vs-call wrong | tool names wrong | #calls / key set wrong | structure right, value wrong | refusal decision correct (false refusals / false calls) | wrong values (str / num) | with repetition | gold value not a query substring | wrong strings: truncated / longer / other | parallel rows exact |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    out_js["stages"] = {}
    for label, f in key:
        rows = load(f)["rows"]
        c = Counter(RP.stage(r) for r in rows)
        va = RP.value_anatomy(rows, meta)
        ok, fr, fc = RP.decisions(rows)
        sa = str_anatomy(rows)
        par = [r for r in rows if meta[r["id"]][1] == "parallel"]
        P(f"| {label} | {c.get('exact', 0)} | {c.get('parse fail', 0)} | {c.get('refusal-vs-call wrong', 0)} | "
          f"{c.get('tool names wrong', 0)} | {c.get('#calls / key set wrong', 0)} | {c.get('structure right, a value wrong', 0)} | "
          f"{ok}/{len(rows)} ({fr} / {fc}) | {va.get('wrong', 0)} ({va.get('str', 0)} / {va.get('num', 0)}) | "
          f"{va.get('repetition', 0)} | {va.get('gold_not_in_query', 0)} | {sa.get('str_trunc', 0)} / {sa.get('str_longer', 0)} / "
          f"{sa.get('str_other', 0)} | {sum(r['exact'] for r in par)}/{len(par)} |")
        out_js["stages"][label] = {"stages": dict(c), "value_anatomy": va, "decisions": [ok, fr, fc], "str_anatomy": sa}
    P()

    # ---------------------------------------------------------------- per category / environment
    grp = [("AR base", "eval_r5f_car_fresh2_base_SNone.json"), ("AR copy_range", CAR),
           ("diff S=2 (rr4)", f"eval_r5_r5p_primary_fresh2_{SEL2}.json"), ("diff S=1", "eval_r5_r5p_primary_fresh2_S1.json"),
           ("diff S2 plain", "eval_r5_r5f_sec_s4000_S2.json"), ("r3 ckpt S2_rr4", f"eval_r5_r5f_sec_r3_{SEL2}.json"),
           ("r4 PAD S2", "eval_r4_r5f_pad_fresh2_S2.json")]
    grp = [(l, f) for l, f in grp if ex(f)]
    for title, idx in (("per category", 1), ("per environment", 0)):
        P(f"### heldout_fresh2 {title} (exact)")
        P()
        data = {l: {r["id"]: r for r in load(f)["rows"]} for l, f in grp}
        labels = list(data)
        keys = sorted({meta[i][idx] for i in meta})
        P("| group | n | " + " | ".join(labels) + " | paired diff diff S=2 (rr4) vs AR copy_range [95% CI] | paired diff diff S=1 vs AR copy_range [95% CI] |")
        P("|---|---|" + "---|" * len(labels) + "---|---|")
        out_js[title] = {}
        for k in keys:
            ids = [i for i in meta if meta[i][idx] == k]
            cells = [f"{np.mean([data[l][i]['exact'] for i in ids]):.3f}" for l in labels]
            extra = []
            for dl in ("diff S=2 (rr4)", "diff S=1"):
                dd = [int(bool(data[dl][i]["exact"])) - int(bool(data["AR copy_range"][i]["exact"])) for i in ids]
                extra.append(f"{np.mean(dd):+.3f} {ci(boot_ci(dd))}")
            P(f"| {k} | {len(ids)} | " + " | ".join(cells) + " | " + " | ".join(extra) + " |")
            out_js[title][k] = {l: float(np.mean([data[l][i]["exact"] for i in ids])) for l in labels}
        P()

    # ---------------------------------------------------------------- value_not_in_query
    rej = set()
    if ex("r5c_checkgold_heldout_fresh2.out"):
        for line in open(J("r5c_checkgold_heldout_fresh2.out")):
            m = re.match(r"REJECT copy_range (\S+)", line)
            if m:
                rej.add(m.group(1))
    flagged = [i for i in meta if meta[i][2]]
    P(f"### value_not_in_query rows ({len(flagged)}, task C) vs the other {300 - len(flagged)}; "
      f"{len(rej)} of the flagged golds are outside the copy + range language (task C check-gold)")
    P()
    P("| arm | flagged rows: exact | of which out-of-language rows: exact | other rows: exact | all 300 | ratio vs AR copy_range on the other rows |")
    P("|---|---|---|---|---|---|")
    ar_ex = exact_vec(car["rows"])
    ar_other = np.mean([ar_ex[i] for i in meta if not meta[i][2]])
    out_js["vniq"] = {}
    for label, f in grp + [(l, f) for l, f in key if l.startswith("UB")]:
        e = exact_vec(load(f)["rows"])
        fl = sum(e[i] for i in flagged)
        oo = sum(e[i] for i in rej)
        ot = np.mean([e[i] for i in meta if not meta[i][2]])
        P(f"| {label} | {fl}/{len(flagged)} | {oo}/{len(rej)} | {ot:.3f} | {np.mean(list(e.values())):.3f} | {ot / ar_other:.3f} |")
        out_js["vniq"][label] = {"flagged": fl, "out_of_lang": oo, "other": float(ot)}
    P()

    # ---------------------------------------------------------------- dev vs fresh2
    sel = json.load(open(J("r5e_select.json")))
    P("### Dev sets vs heldout_fresh2 (same configuration, same comparator)")
    P()
    P("| arm | heldout_fresh (dev) | heldout_clean (dev) | heldout_fresh2 (primary set) |")
    P("|---|---|---|---|")
    P(f"| constrained AR copy_range | {sel['ar']['heldout_fresh']['exact']:.3f} | {sel['ar']['heldout_clean']['exact']:.3f} | {car['summary']['exact']:.3f} |")
    for lab, ck, cfg, f in (("diff s4000 S1", "r5_s4000", "S1", "eval_r5_r5p_primary_fresh2_S1.json"),
                            ("diff s4000 S2_rr4 (selected)", "r5_s4000", SEL2, f"eval_r5_r5p_primary_fresh2_{SEL2}.json"),
                            ("diff s4000 S2 plain", "r5_s4000", "S2", "eval_r5_r5f_sec_s4000_S2.json"),
                            ("diff s4000 S2_open_rr4", "r5_s4000", "S2_open-copy-mmt_rr4-align-l2-smix-fa",
                             "eval_r5_r5f_sec_s4000_S2_open-copy-mmt_rr4-align-l2-smix-fa.json"),
                            ("diff r3 ckpt S2_rr4", "r3_s12000", SEL2, f"eval_r5_r5f_sec_r3_{SEL2}.json"),
                            ("diff r4 PAD S2 (reference)", "r4_pad_s2739 (REFERENCE)", "r4 pad primary S2", "eval_r4_r5f_pad_fresh2_S2.json")):
        c = next((c for c in sel["candidates"] if c["ckpt_name"] == ck and c["config"] == cfg), None)
        if c is None or not ex(f):
            continue
        st = ST.compare(J(f), J(CAR))
        rf, rc = c["res"]["heldout_fresh"], c["res"]["heldout_clean"]
        P(f"| {lab} | {rf['exact']:.3f} (ratio {rf['ratio']:.3f}) | {rc['exact']:.3f} (ratio {rc['ratio']:.3f}) | "
          f"{st['diff_exact']:.3f} (ratio {st['ratio']:.3f} {ci(st['ratio_ci'])}) |")
    P()
    open(J("r5f_tables.md"), "w").write("\n".join(out_md) + "\n")
    json.dump(out_js, open(J("r5f_tables.json"), "w"), indent=1, default=float)
    print("\n".join(out_md))


if __name__ == "__main__":
    main()
