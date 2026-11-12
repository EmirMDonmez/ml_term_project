"""Round 5 task E: dev table + selection by the pre-stated rule (r5e_selection_rule.md). Dev sets only.

Per (checkpoint, config) on heldout_fresh and heldout_clean (300 rows each):
  exact, ratio vs constrained AR copy_range on the same split [paired bootstrap 95% CI] (r5_dev.paired),
  rounds/row, batch rows/row, positions/row,
  MPS forwards-equivalent cost (r5e_mps_calib.json; unit = one 1-token AR step t_ar(1)):
      diffusion row = sum over sequential rounds of t_diff(batch, L_b)  [S<=2: round 1 = (1, L_b),
                      round 2 = (batch_rows - 1, L_b)]; PAD r4 reference: t(1, L_b) + (fwd-1) t(1, L_fill)
      AR row        = sum over decode chunks of t_ar(chunk)  [forced lead = chunk0 - prompt_len, then chunks[1:]]
      advantage     = mean AR / mean diffusion
  engine t1b/cpu speedup (r5b_tables / r4e_cost conventions: diffusion = batch_rows x C(L_b); PAD = C(L_b) +
  (fwd-1) C(L_fill); AR = C(lead) + sum C(chunk)).
Rule: eligible iff MPS advantage > 1.0 on BOTH dev sets; maximise mean S=2 exact over the two sets; tie-breaks
as in the rule file.
usage: r5e_select.py [--ar-tag r5e_car] [--json r5e_select.json] > r5e_select.md
"""
import argparse
import json
import os

import numpy as np

import data as D
from r3_cost import c_of, HERE
from r4e_cost import prompt_lens
from r5_dev import paired

SPLITS = ("heldout_fresh", "heldout_clean")
CKPTS = [("r3_s12000", "ckpt/r3_diff8_s12000.pt", "eval_r5_r5b_final_{sp}_{cfg}.json"),
         ("r5_s2000", "ckpt/r5_diff8_s2000.pt", "eval_r5_r5e_s2000_{sp}_{cfg}.json"),
         ("r5_s4000", "ckpt/r5_diff8_s4000.pt", "eval_r5_r5e_s4000_{sp}_{cfg}.json"),
         ("r5_s4617", "ckpt/r5_diff8_s4617.pt", "eval_r5_r5e_s4617_{sp}_{cfg}.json"),
         ("r5_p2aug_s4000", "ckpt/r5_diff8_p2aug_s4000.pt", "eval_r5_r5e_p2aug_{sp}_{cfg}.json")]
CFG2 = ["S2", "S2_open-copy-mmt", "S2_rr2-align-l2-smix-fa", "S2_rr4-align-l2-smix-fa",
        "S2_open-copy-mmt_rr2-align-l2-smix-fa", "S2_open-copy-mmt_rr4-align-l2-smix-fa"]
NFLAGS = {"S2": 0, "S2_open-copy-mmt": 1, "S2_rr2-align-l2-smix-fa": 1, "S2_rr4-align-l2-smix-fa": 1,
          "S2_open-copy-mmt_rr2-align-l2-smix-fa": 2, "S2_open-copy-mmt_rr4-align-l2-smix-fa": 2}
PAD = {"heldout_fresh": "eval_r4_r4e_primary_fresh_S{S}.json", "heldout_clean": "eval_r4_r4e_heldout_clean_head_S{S}.json"}


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1] + (ys[-1] - ys[-2]) * (x - xs[-1]) / (xs[-1] - xs[-2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar-tag", default="r5e_car")
    ap.add_argument("--calib", default="r5e_mps_calib.json")
    ap.add_argument("--json", default="r5e_select.json")
    a = ap.parse_args()
    os.chdir(HERE)
    cal = json.load(open(a.calib))
    kk = sorted(int(k) for k in cal["t_ar_ms"])
    t_ar1 = cal["t_ar_ms"]["1"]
    tar = lambda k: 0.0 if k <= 0 else interp(kk, [cal["t_ar_ms"][str(x)] for x in kk], k) / t_ar1  # noqa: E731
    td = {int(B): (sorted(int(L) for L in d), d) for B, d in cal["t_diff_ms"].items()}

    def tdiff(B, L):
        Ls, d = td[B]
        return interp(Ls, [d[str(x)] for x in Ls], L) / t_ar1
    ET = json.load(open("engine_timing.json"))["runs"]
    C = c_of(ET["t1b"]["cpu"]["costs"]["C_ms"])
    tok = D.Tokenizer()
    AR = {}
    for sp in SPLITS:
        f = f"eval_{a.ar_tag}_{sp}_copy_range_SNone.json"
        rows = {r["id"]: r for r in json.load(open(f))["rows"]}
        plen = prompt_lens(sp, tok)
        mps, eng = {}, {}
        for i, r in rows.items():
            ch = r["chunks"]
            lead = ch[0] - plen[i]
            dc = ([lead] if lead > 0 else []) + list(ch[1:])
            mps[i] = sum(tar(k) for k in dc)
            eng[i] = sum(C(k) for k in dc)
        AR[sp] = {"file": f, "exact": {i: int(bool(r["exact"])) for i, r in rows.items()}, "mps": mps, "eng": eng,
                  "dec_fwd": sum(r["forwards"] - 1 for r in rows.values()) / len(rows)}

    def evaluate(files, pad=False):
        out = {}
        for sp in SPLITS:
            if not os.path.exists(files[sp]):
                return None
            d = json.load(open(files[sp]))
            rows = d["rows"]
            ex = [int(bool(r["exact"])) for r in sorted(rows, key=lambda r: r["id"])]
            ar = [AR[sp]["exact"][r["id"]] for r in sorted(rows, key=lambda r: r["id"])]
            mps, eng, rounds, brows, pos = [], [], [], [], []
            for r in rows:
                f = r["forwards"]
                if pad:
                    sh = ([(1, r["L_b"])] if f else []) + [(1, r["L_fill"])] * max(0, f - 1)
                else:
                    br = r["batch_rows"]
                    assert f <= 2 and (f < 2 or br >= 2), r
                    sh = ([(1, r["L_b"])] if f else []) + ([(br - 1, r["L_b"])] if f == 2 else [])
                mps.append(sum(tdiff(B, L) for B, L in sh))
                eng.append(sum(C(B * L) for B, L in sh))
                rounds.append(len(sh))
                brows.append(sum(B for B, _ in sh))
                pos.append(sum(B * L for B, L in sh))
            pa = paired(ex, ar)
            m_ar = np.mean(list(AR[sp]["mps"].values()))
            e_ar = np.mean(list(AR[sp]["eng"].values()))
            out[sp] = {"file": files[sp], "exact": float(np.mean(ex)), "n_exact": int(sum(ex)), "ratio": pa["ratio"],
                       "ratio_ci": pa["ratio_ci"], "only_diff": pa["only_diff"], "only_ar": pa["only_ar"],
                       "rounds": float(np.mean(rounds)), "batch_rows": float(np.mean(brows)),
                       "positions": float(np.mean(pos)), "mps_fe": float(np.mean(mps)), "mps_fe_ar": float(m_ar),
                       "mps_adv": float(m_ar / np.mean(mps)), "eng_ms": float(np.mean(eng)), "eng_ms_ar": float(e_ar),
                       "eng_speedup": float(e_ar / np.mean(eng))}
        return out
    cands = []
    for nm, ck, pat in CKPTS:
        for cfg in ["S1"] + CFG2:
            r = evaluate({sp: pat.format(sp=sp, cfg=cfg) for sp in SPLITS})
            if r is None:
                print(f"<!-- missing {nm} {cfg} -->")
                continue
            cands.append({"ckpt_name": nm, "ckpt": ck, "config": cfg, "S": int(cfg[1]), "ref": False, "res": r})
    for S in (1, 2):
        r = evaluate({sp: PAD[sp].format(S=S) for sp in SPLITS}, pad=True)
        cands.append({"ckpt_name": "r4_pad_s2739 (REFERENCE)", "ckpt": "ckpt/r4_diff8_pad_s2739.pt",
                      "config": f"r4 pad primary S{S}", "S": S, "ref": True, "res": r})
    for c in cands:
        r = c["res"]
        c["mean_exact"] = (r["heldout_fresh"]["exact"] + r["heldout_clean"]["exact"]) / 2
        c["n_exact600"] = r["heldout_fresh"]["n_exact"] + r["heldout_clean"]["n_exact"]
        c["pooled_ratio"] = c["n_exact600"] / (sum(AR["heldout_fresh"]["exact"].values()) +
                                               sum(AR["heldout_clean"]["exact"].values()))
        c["mps_adv_min"] = min(r[sp]["mps_adv"] for sp in SPLITS)
        c["mps_adv_mean"] = sum(r[sp]["mps_adv"] for sp in SPLITS) / 2
        c["eng_speedup_mean"] = sum(r[sp]["eng_speedup"] for sp in SPLITS) / 2
        c["eligible"] = (not c["ref"]) and c["S"] == 2 and c["mps_adv_min"] > 1.0
        c["eng_ok"] = all(r[sp]["eng_speedup"] >= 1.0 for sp in SPLITS)
    order = [x[0] for x in CKPTS]
    el = [c for c in cands if c["eligible"]]
    el.sort(key=lambda c: (-c["n_exact600"], -round(c["mps_adv_mean"], 6), -round(c["eng_speedup_mean"], 6),
                           NFLAGS[c["config"]], order.index(c["ckpt_name"])))
    sel = el[0]
    s1 = next(c for c in cands if c["ckpt_name"] == sel["ckpt_name"] and c["config"] == "S1")
    pad2 = next(c for c in cands if c["ref"] and c["S"] == 2)
    arx = {sp: sum(AR[sp]["exact"].values()) / 300 for sp in SPLITS}
    print(f"AR copy_range (r2_ar8, re-run in task E): heldout_fresh {arx['heldout_fresh']:.3f} "
          f"({AR['heldout_fresh']['dec_fwd']:.2f} decode fwd/row, MPS FE {np.mean(list(AR['heldout_fresh']['mps'].values())):.2f}, "
          f"engine {np.mean(list(AR['heldout_fresh']['eng'].values())):.1f} ms/row); heldout_clean {arx['heldout_clean']:.3f} "
          f"({AR['heldout_clean']['dec_fwd']:.2f}, MPS FE {np.mean(list(AR['heldout_clean']['mps'].values())):.2f}, "
          f"engine {np.mean(list(AR['heldout_clean']['eng'].values())):.1f} ms/row)\n")
    print("| checkpoint | config | fresh exact | fresh ratio [95% CI] | clean exact | clean ratio [95% CI] | mean exact (S=2 objective) | pooled ratio (600) | rounds/row f/c | batch rows/row f/c | pos/row f/c | MPS FE adv f/c | engine t1b/cpu speedup f/c | eligible |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cands:
        f, k = c["res"]["heldout_fresh"], c["res"]["heldout_clean"]
        mark = "**" if c is sel or c is s1 else ""
        print(f"| {mark}{c['ckpt_name']}{mark} | {mark}{c['config']}{mark} | {f['exact']:.3f} | {f['ratio']:.3f} [{f['ratio_ci'][0]:.3f}, {f['ratio_ci'][1]:.3f}] "
              f"| {k['exact']:.3f} | {k['ratio']:.3f} [{k['ratio_ci'][0]:.3f}, {k['ratio_ci'][1]:.3f}] | {c['mean_exact']:.3f} | "
              f"{c['pooled_ratio']:.3f} | {f['rounds']:.2f} / {k['rounds']:.2f} | {f['batch_rows']:.2f} / {k['batch_rows']:.2f} | "
              f"{f['positions']:.1f} / {k['positions']:.1f} | {f['mps_adv']:.2f}x / {k['mps_adv']:.2f}x | "
              f"{f['eng_speedup']:.2f}x / {k['eng_speedup']:.2f}x | "
              f"{'yes' if c['eligible'] else ('ref' if c['ref'] else ('S=1 (reported)' if c['S'] == 1 else 'no'))} |")
    print(f"\nSELECTED (rule): {sel['ckpt_name']} {sel['config']}: mean exact {sel['mean_exact']:.3f} "
          f"({sel['n_exact600']}/600), MPS adv {sel['mps_adv_mean']:.2f}x, engine {sel['eng_speedup_mean']:.2f}x; "
          f"S=1 arm: {s1['config']} mean exact {s1['mean_exact']:.3f}")
    ru = el[1] if len(el) > 1 else None
    if ru:
        print(f"runner-up: {ru['ckpt_name']} {ru['config']} mean exact {ru['mean_exact']:.3f} ({ru['n_exact600']}/600)")
    print(f"PAD r4 reference S=2: mean exact {pad2['mean_exact']:.3f} ({pad2['n_exact600']}/600), MPS adv "
          f"{pad2['mps_adv_mean']:.2f}x -> {'WOULD have won' if pad2['n_exact600'] > sel['n_exact600'] else 'would not have won'} if it were eligible")
    print(f"CPU-engine gate (<= 1.0x AR cost on both sets): S=2 candidates passing: "
          f"{sum(c['eng_ok'] for c in cands if c['S'] == 2 and not c['ref'])}; S=1 passing: "
          f"{sum(c['eng_ok'] for c in cands if c['S'] == 1 and not c['ref'])}")
    json.dump({"ar": {sp: {"file": AR[sp]["file"], "exact": arx[sp], "dec_fwd": AR[sp]["dec_fwd"]} for sp in SPLITS},
               "calib": a.calib, "candidates": cands, "selected": sel, "selected_S1": s1},
              open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
