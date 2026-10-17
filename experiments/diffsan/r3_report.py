"""Round 3 tables (per-row eval JSONs -> markdown on stdout).  Bootstrap: r3_stats (seed 0, 10000 resamples,
percentile 95% CI); paired differences on the common ids vs constrained AR r2_ar8 of the same split."""
import json, os, re, glob
from collections import defaultdict
from r3_stats import load_rows, np_exact_ci as exact_ci, np_paired as paired, np_ratio_ci as ratio_ci

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../../data_dl/diffsan")
FS = 12000
SPL = {"heldout_clean": ("heldout_clean.jsonl", "eval_r3a_car_r2_ar8_heldout_SNone.json", "eval_r3a_far_r2_ar8_heldout_SNone.json"),
       "gold": ("gold_env_suite.jsonl", "eval_r2e_car_r2_ar8_gold_SNone.json", "eval_r2e_far_r2_ar8_gold_SNone.json"),
       "gold_droidcall": ("gold_droidcall.jsonl", "eval_r2e_car_r2_ar8_dc_SNone.json", "eval_r2d_r2_ar8_dc_SNone.json")}
ENV = {}
for f, _, _ in SPL.values():
    for l in open(os.path.join(DATA, f)):
        r = json.loads(l)
        ENV[r["id"]] = (r.get("meta") or {}).get("env", "?")
CTL = {s: load_rows(v[1]) for s, v in SPL.items()}
FAR = {s: load_rows(v[2]) for s, v in SPL.items()}
ex = lambda p: os.path.exists(os.path.join(HERE, p))  # noqa: E731
f3 = lambda x: f"{x:.3f}"  # noqa: E731


def ci_s(rows):
    e, (lo, hi) = exact_ci(rows)
    return f"{e:.3f} [{lo:.3f}, {hi:.3f}]"


def pd_s(rows, ctl):
    p = paired(rows, ctl)
    return f"{p['diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] ({p['arm_only']}/{p['ctl_only']})"


def ratio_s(rows, ctl):
    r, (lo, hi) = ratio_ci(rows, ctl)
    return f"{r:.3f} [{lo:.3f}, {hi:.3f}]"


def arm_line(label, f, split, extra=True):
    s, rows = load_rows(f)
    ctl = CTL[split][1]
    pdec = s.get("plan_decisions", {})
    cells = [label, ci_s(rows), f3(s["names"]), f3(s["parse_fail"]), f"{s['forwards_row_mean']:.2f}"]
    if extra:
        cells += [f"{s['positions_row_mean']:.1f}", str(s["zero_forward_rows"]),
                  f"{s['L_b_mean']:.1f} / {s['true_len_mean']:.1f}", f3(s["len_coverage"]),
                  " / ".join(f"{pdec.get(k, 0):.3f}" for k in ("refusal", "names", "struct")),
                  f"{s['grammar_ms_row_mean']:.1f}"]
    cells += [pd_s(rows, ctl), ratio_s(rows, ctl)]
    return "| " + " | ".join(cells) + " |"


HDR = ("| arm | exact [95% CI] | names | parse_fail | fwd/row | pos/row | 0-fwd rows | L_b / true len | len cov | "
       "plan refusal / names / struct | grammar ms/row | paired diff vs constrained AR [95% CI] (arm-only/AR-only) | "
       "exact ratio vs constrained AR [95% CI] |")
SEP = "|" + "---|" * 13


def ar_lines(split):
    out = []
    for lab, (s, rows) in (("constrained AR r2_ar8 (baseline)", CTL[split]), ("free AR r2_ar8", FAR[split])):
        out.append(f"| {lab} | {ci_s(rows)} | {f3(s['names'])} | {f3(s['parse_fail'])} | {s['forwards_row_mean']:.2f} (incl. prefill) | "
                   f"– | – | – | – | – | {s.get('cpu_grammar_ms_row_mean', 0) or 0:.1f} | "
                   + ("–" if lab.startswith("constrained") else pd_s(rows, CTL[split][1])) + " | "
                   + ("1" if lab.startswith("constrained") else ratio_s(rows, CTL[split][1])) + " |")
    return out


def main_grid(split):
    print(f"\n### {split} (n={len(CTL[split][1])}; baseline constrained AR exact {CTL[split][0]['exact']:.3f} @ "
          f"{CTL[split][0]['forwards_row_mean']:.2f} fwd/row)\n")
    print(HDR); print(SEP)
    for l in ar_lines(split):
        print(l)
    for dec in ("skel", "gram"):
        for S in (1, 2, 3, 4):
            f = f"eval_r3_s{FS}_{split}_{dec}_head90_S{S}.json"
            if ex(f):
                print(arm_line(f"{dec} head q.9 S={S}" + (" **(primary)**" if split == "heldout_clean" and dec == "skel" and S <= 2 else ""), f, split))
    for S in (1, 2, 4):
        f = f"eval_r3_s{FS}_{split}_skel_oracle_S{S}.json"
        if ex(f):
            print(arm_line(f"skel ORACLE length S={S} (upper bound, not eligible)", f, split))
    for S in (1, 2, 4):
        f = f"eval_r3_s{FS}_{split}_skel_L56_S{S}.json"
        if ex(f):
            print(arm_line(f"skel fixed 56 S={S}", f, split))


def quant(split):
    print(f"\n### {split}\n")
    print("| q | S | exact [95% CI] | fwd/row | pos/row | L_b / true | len cov | 0-fwd rows | plan refusal | paired diff vs constrained AR [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for q in ("0.5", "0.7", "0.8", "0.9", "0.95", "0.99"):
        for S in (1, 2):
            f = (f"eval_r3_s{FS}_{split}_skel_head90_S{S}.json" if q == "0.9" else f"eval_r3_s{FS}_{split}_skel_head{q}_S{S}.json")
            if not ex(f):
                continue
            s, rows = load_rows(f)
            print(f"| {q} | {S} | {ci_s(rows)} | {s['forwards_row_mean']:.2f} | {s['positions_row_mean']:.1f} | "
                  f"{s['L_b_mean']:.1f} / {s['true_len_mean']:.1f} | {s['len_coverage']:.3f} | {s['zero_forward_rows']} | "
                  f"{s['plan_decisions']['refusal']:.3f} | {pd_s(rows, CTL[split][1])} |")


def curve():
    dev = {}
    for l in open(os.path.join(HERE, "progress.log")):
        m = re.search(r"\[r3:train\] dev64 step (\d+)(?: \(final\))?: plan-acc ([\d.]+).*?skel-val-acc ([\d.]+).*?len-acc ([\d.]+) len-cov@.9 ([\d.]+) len-over@.9 ([\d.]+)", l)
        if m:
            dev[int(m.group(1))] = m.groups()[1:]
    print("| step | heldout S=1 | heldout S=2 | heldout fwd/row S=1 / S=2 | heldout plan refusal / struct | heldout L_b / cov | gold S=1 | gold S=2 | dev64 plan-acc / skel-val-acc / len-acc / len-cov / len-over (train log) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for st in (2000, 4000, 6000, 8000, 10000, 12000):
        c = []
        for sp in ("heldout_clean", "gold"):
            for S in (1, 2):
                f = f"eval_r3_curve_s{st}_{sp}_S{S}.json"
                c.append(load_rows(f) if ex(f) else None)
        if c[0] is None:
            continue
        h1, h2, g1, g2 = c
        dv = dev.get(st)
        print(f"| {st} | {ci_s(h1[1])} | {ci_s(h2[1])} | {h1[0]['forwards_row_mean']:.2f} / {h2[0]['forwards_row_mean']:.2f} | "
              f"{h1[0]['plan_decisions']['refusal']:.3f} / {h1[0]['plan_decisions']['struct']:.3f} | {h1[0]['L_b_mean']:.1f} / {h1[0]['len_coverage']:.3f} | "
              f"{f3(g1[0]['exact']) if g1 else '–'} | {f3(g2[0]['exact']) if g2 else '–'} | {' / '.join(dv) if dv else '–'} |")


def group_table(split, key, arms):
    """key: 'cat' or 'env'.  arms: [(label, file or ('ctl'|'far'))]."""
    loaded = []
    for lab, f in arms:
        if f == "ctl":
            loaded.append((lab, CTL[split][1]))
        elif f == "far":
            loaded.append((lab, FAR[split][1]))
        elif ex(f):
            loaded.append((lab, load_rows(f)[1]))
    ids = sorted(CTL[split][1])
    kf = (lambda i: CTL[split][1][i]["cat"]) if key == "cat" else (lambda i: ENV.get(i, "?"))
    groups = defaultdict(list)
    for i in ids:
        groups[kf(i)].append(i)
    print("| " + key + " | n | " + " | ".join(l for l, _ in loaded) + " | paired diff skel head S=1 vs constrained AR [95% CI] |")
    print("|---|---|" + "---|" * len(loaded) + "---|")
    for g in sorted(groups):
        gi = groups[g]
        cells = []
        for _, rows in loaded:
            xs = [int(rows[i]["exact"]) for i in gi if i in rows]
            cells.append(f"{sum(xs) / len(xs):.3f}" if xs else "–")
        p = paired(loaded[1][1], CTL[split][1], gi) if len(loaded) > 1 else None
        print(f"| {g} | {len(gi)} | " + " | ".join(cells) + " | "
              + (f"{p['diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]" if p else "–") + " |")


def ablate():
    print("| ckpt | split | len | S | exact [95% CI] | fwd/row | pos/row | plan refusal / names / struct | paired diff vs constrained AR |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sp in ("heldout_clean", "gold"):
        for ck, pre in (("r2_diff8 (round 2, 2000 steps)", "r2diff8"), (f"r3 s{FS}", f"s{FS}")):
            for lm, lab in (("skel_oracle", "oracle (UB)"), ("skel_L56", "fixed 56")):
                for S in (1, 2, 4):
                    f = f"eval_r3_{pre}_{sp}_{lm}_S{S}.json"
                    if not ex(f):
                        continue
                    s, rows = load_rows(f)
                    pdc = s["plan_decisions"]
                    print(f"| {ck} | {sp} | {lab} | {S} | {ci_s(rows)} | {s['forwards_row_mean']:.2f} | {s['positions_row_mean']:.1f} | "
                          f"{pdc['refusal']:.3f} / {pdc['names']:.3f} / {pdc['struct']:.3f} | {pd_s(rows, CTL[sp][1])} |")


if __name__ == "__main__":
    print("## A. Main grid, final checkpoint s12000 (MPS batched decode; constrained/free AR on CPU 1 thread from earlier runs)")
    print("\nCI = 95% percentile bootstrap over rows (10000 resamples, seed 0). Paired diff on the common ids; "
          "(a/b) = rows only the diffusion arm got right / rows only constrained AR got right.")
    for sp in SPL:
        main_grid(sp)
    print("\n## B. Length-quantile sensitivity (skel decoder, length head)")
    for sp in SPL:
        quant(sp)
    print("\n## C. Learning curve at the primary setting (skel, head q=0.9)\n")
    curve()
    for sp in ("heldout_clean", "gold"):
        arms = [("constrained AR", "ctl"), (f"skel head q.9 S=1", f"eval_r3_s{FS}_{sp}_skel_head90_S1.json"),
                ("skel head q.9 S=2", f"eval_r3_s{FS}_{sp}_skel_head90_S2.json"),
                ("skel head q.9 S=4", f"eval_r3_s{FS}_{sp}_skel_head90_S4.json"),
                ("skel oracle S=1 (UB)", f"eval_r3_s{FS}_{sp}_skel_oracle_S1.json"), ("free AR", "far")]
        print(f"\n## D. Per-category exact, {sp}\n")
        group_table(sp, "cat", arms)
        print(f"\n## E. Per-environment exact, {sp}\n")
        group_table(sp, "env", arms)
    print("\n## F. Decoder vs training: round-2 r2_diff8 under the round-3 decoder\n")
    ablate()
