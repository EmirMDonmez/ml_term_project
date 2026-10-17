"""Round 5 task B dev runner: many r5 decoder configurations on one DEV split in one CPU process.

Per row: ONE prompt prefill (prefix KV cache; its final hidden state feeds the length head,
q=0.9 as in rounds 3/4), then every configuration is decoded against that cache.  Forwards are
memoised per canvas within the row (prefix-cached, batch 1, deterministic), so configurations
that share a canvas (e.g. every plan forward) share its logits; the ACCOUNTING per configuration
is unchanged (rounds, batch rows, positions are counted by the decoder as if it ran alone).
A round with k canvases is computed as k batch-1 forwards here (identical logits for every
configuration); r5_decode.cached_forward / decode_batch5 run them as one batch (equivalence
checked with --check-batch).

usage: r5_dev.py --ckpt ckpt/r3_diff8_s12000.pt --split heldout_fresh --configs PRESET|name,name --tag T
config names = r5_decode.Dec5.name(): S2, S2_open-copy-cm, S3_rr4, S2_open-copy+num-mm_rr2, S2_rr4-l0.5 ...
Writes eval_r5_<tag>_<config>.json (summary + rows, same row format as r4_eval), results.jsonl kind
r5_dev, progress.log [r5:<log-tag>].
"""
import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np
import torch

import data as D
import r4_decode as R4
import r5_decode as R5
from r3_common import add_seg, load_r3, choose_len, HERE
from r3_eval import plan_decisions
from common import append_result, build_examples
from evaluate import score
from diffusion import EOS_ID, log_progress
from r4e_report import stage, decisions

AR_REF = {"heldout_clean": "eval_r4b_car_hc_copy_range_SNone.json",
          "heldout_fresh": "eval_r4e_car_fresh_copy_range_SNone.json"}

PRESETS = {
    "base": ["S1", "S2", "S3"],
    "open": [f"S{S}_open-{o}-{st}{pv}" for S in (2, 3) for o in ("copy", "copy+num") for st in "cm" for pv in "mc"],
    "rr": [f"S{S}_rr{k}{sg}" for S in (2, 3) for k in (2, 4) for sg in ("", "-align")],
    "where": [f"S{S}_open-{o}-{st}m{w}" for S in (2, 3) for o in ("copy", "copy+num") for st in "cm" for w in "tb"],
    "combo": [f"S{S}_open-{o}-{st}m_rr{k}" for S in (2, 3) for o in ("copy", "copy+num") for st in "cm" for k in (2, 4)],
}


def parse_name(name):
    parts = name.split("_")
    m = re.fullmatch(r"S(\d+)", parts[0])
    kw = {"S": int(m.group(1))}
    for p in parts[1:]:
        if p.startswith("open-"):
            body, fl = p[5:].rsplit("-", 1)
            kw.update(open=body, open_start={"c": "commit", "m": "mask"}[fl[0]],
                      open_prev={"c": "commit", "m": "mask"}[fl[1]])
            if len(fl) > 2:
                kw["open_where"] = {"t": "tail", "b": "both"}[fl[2]]
        elif p.startswith("rr"):
            m = re.fullmatch(r"rr(\d+)((?:-[a-z0-9.]+)*)", p)
            kw["rerank"] = int(m.group(1))
            for x in filter(None, m.group(2).split("-")):
                if x == "align":
                    kw["rr_sig"] = "align"
                elif x == "fa":
                    kw["rr_fwd_all"] = True
                elif x.startswith("s"):
                    kw["rr_score"] = x[1:]
                elif x.startswith("l"):
                    kw["rr_lam"] = float(x[1:])
                else:
                    raise ValueError(p)
        else:
            raise ValueError(p)
    d = R5.Dec5(**kw)
    assert d.name() == name, (d.name(), name)
    return d


def str_anatomy(per_row):
    """wrong free-string values on structure-right rows: truncated (proper sub-span of gold), longer
    (gold is a sub-span of it), other; wrong numbers."""
    c = Counter()
    for r in per_row:
        if stage(r) != "structure right, a value wrong":
            continue
        got = {x["name"]: x["arguments"] for x in D.parse_call(r["text"] if D.TOOL_CALL_END in r["text"]
                                                                else r["text"] + D.TOOL_CALL_END)}
        for g in r["gold"]:
            for k, gv in g["arguments"].items():
                xv = got[g["name"]][k]
                if D._fold(xv) == D._fold(gv):
                    continue
                if isinstance(gv, str) and isinstance(xv, str):
                    a, b = xv.casefold(), gv.casefold()
                    c["str_trunc" if a in b else "str_longer" if b in a else "str_other"] += 1
                else:
                    c["num_or_other"] += 1
    return dict(c)


def paired(d, a, B=10000, seed=0, bar=0.9):
    d, a = np.asarray(d, float), np.asarray(a, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    ratio = d[idx].mean(1) / a[idx].mean(1)
    x = (d - bar * a)[idx].mean(1)
    return {"ratio": float(d.mean() / a.mean()), "ratio_ci": [float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))],
            "diff": float(d.mean() - a.mean()), "only_diff": int(((d == 1) & (a == 0)).sum()),
            "only_ar": int(((d == 0) & (a == 1)).sum()), "noninf_p": float((x <= 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/r3_diff8_s12000.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--split", required=True, choices=["heldout_clean", "heldout_fresh"])
    ap.add_argument("--configs", default="base")
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--len-mode", default="head", choices=["head", "oracle"])
    ap.add_argument("--num-mode", default="range", choices=["range", "appear", "free"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-batch", type=int, default=0, help="rows on which batched == batch-1 forwards is checked")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="B")
    a = ap.parse_args()
    L_ = lambda m: print(log_progress(m, tag=f"r5:{a.log_tag}"), flush=True)  # noqa: E731
    torch.set_num_threads(a.threads)
    names = []
    for x in a.configs.split(","):
        names += PRESETS.get(x, [x])
    names = list(dict.fromkeys(names))
    decs = [parse_name(n) for n in names]
    tok = D.Tokenizer()
    model, lh, _ = load_r3(a.ckpt, torch.device("cpu"), a.engram_mode)
    rows = sorted(build_examples(a.split, tok), key=lambda r: r["id"])
    if a.limit:
        rows = rows[:a.limit]
    add_seg(rows, tok)
    opts = R4.Opts(layout="contig", num_mode=a.num_mode)
    L_(f"[{a.tag}] r5 dev ckpt={a.ckpt} split={a.split} rows={len(rows)} len_mode={a.len_mode} q={a.len_q} "
       f"opts=contig copy num={a.num_mode} configs={len(decs)}: {' '.join(names)} threads={a.threads}")
    outs = {n: [] for n in names}
    t_start = time.time()
    n_fw = n_fw_check = 0
    maxdiff = 0.0
    for ri, r in enumerate(rows):
        cache, h = R5.prefill_row(model, r)
        if a.len_mode == "head":
            L = int(choose_len(lh(h).float(), a.len_q)[0])
        else:
            L = max(5, R4.oracle_len(r, tok, opts, "contig"))
        memo = {}
        for n, dec in zip(names, decs):
            t0 = time.process_time()
            d = R5.make_decoder5(r, L, dec, tok, opts)
            b = time.process_time() - t0
            while not d.done:
                cv = d.pending()
                miss = [x for x in dict.fromkeys(map(tuple, cv)) if x not in memo]
                for x in miss:
                    memo[x] = R5.cached_forward(model, cache, [list(x)])[0]
                    n_fw += 1
                if a.check_batch and ri < a.check_batch and len(cv) > 1:
                    bl = R5.cached_forward(model, cache, cv)
                    n_fw_check += 1
                    maxdiff = max(maxdiff, max(float((bl[i] - memo[tuple(x)]).abs().max()) for i, x in enumerate(cv)))
                d.update([memo[tuple(x)] for x in cv])
            outs[n].append(R5.out_dict(d, b))
        if (ri + 1) % 50 == 0:
            print(f"  {ri + 1}/{len(rows)} rows, {n_fw} forwards, {time.time() - t_start:.0f}s", flush=True)
    wall = time.time() - t_start
    ar = {x["id"]: int(bool(x["exact"])) for x in json.load(open(os.path.join(HERE, AR_REF[a.split])))["rows"]}
    table = []
    for n, dec in zip(names, decs):
        o = outs[n]
        res, per_row = score(rows, [(x["response"], tok.encode(x["text"] + D.IM_END) + [EOS_ID]) for x in o], tok, 56)
        N = len(rows)
        pd, sd = defaultdict(int), defaultdict(int)
        nviol = 0
        for pr, x, r in zip(per_row, o, rows):
            for k, v in plan_decisions(x["plan_text"], r["calls"]).items():
                pd[k] += v
            for k, v in plan_decisions(x["struct_text"], r["calls"]).items():
                sd[k] += v
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            v = R4.violations(x["text"], r["tools"], q, opts, tok)
            nviol += bool(v)
            pr.update({k: x[k] for k in ("forwards", "batch_rows", "positions", "L_b", "plan_text", "struct_text",
                                         "n_cands", "rr_changed", "open_rounds", "gram_ms", "build_ms")})
            pr["violations"] = v
        st = Counter(stage(pr) for pr in per_row)
        ok, fr, fc = decisions(per_row)
        pa = paired([int(pr["exact"]) for pr in per_row], [ar[pr["id"]] for pr in per_row])
        rec = {"kind": "r5_dev", "tag": a.tag, "config": n, "dec": vars(dec) if hasattr(dec, "__dict__") else str(dec),
               "ckpt": a.ckpt, "split": a.split, "len_mode": a.len_mode, "len_q": a.len_q, "num_mode": a.num_mode,
               "n": N, "exact": res["exact"], "names": res["names"], "parse_fail": res["parse_fail"],
               "by_category": res["by_category"],
               "forwards_row": sum(x["forwards"] for x in o) / N, "batch_rows_row": sum(x["batch_rows"] for x in o) / N,
               "positions_row": sum(x["positions"] for x in o) / N, "L_b_mean": sum(x["L_b"] for x in o) / N,
               "zero_forward_rows": sum(x["forwards"] == 0 for x in o),
               "rr_changed_rows": sum(x["rr_changed"] for x in o), "open_rounds_row": sum(x["open_rounds"] for x in o) / N,
               "plan_decisions": {k: v / N for k, v in pd.items()}, "struct_decisions": {k: v / N for k, v in sd.items()},
               "stages": dict(st), "refusal_decision": [ok, fr, fc], "str_anatomy": str_anatomy(per_row),
               "grammar_ms_row": sum(x["gram_ms"] for x in o) / N, "build_ms_row": sum(x["build_ms"] for x in o) / N,
               "violation_rows": nviol, "vs_ar_copy_range": pa, "ar_exact": sum(ar.values()) / len(ar)}
        append_result(rec)
        with open(os.path.join(HERE, f"eval_r5_{a.tag}_{n}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)
        sa = rec["str_anatomy"]
        L_(f"[{a.tag}] {n}: exact {res['exact']:.3f} ratio {pa['ratio']:.3f} [{pa['ratio_ci'][0]:.3f},{pa['ratio_ci'][1]:.3f}] "
           f"({pa['only_diff']}/{pa['only_ar']}) names {res['names']:.3f} viol {nviol} pf {res['parse_fail']:.3f} "
           f"fwd {rec['forwards_row']:.2f} bfw {rec['batch_rows_row']:.2f} pos {rec['positions_row']:.1f} "
           f"rr_chg {rec['rr_changed_rows']} stages ref {st['refusal-vs-call wrong']} names {st['tool names wrong']} "
           f"keys {st['#calls / key set wrong']} val {st['structure right, a value wrong']} "
           f"str trunc/long/other {sa.get('str_trunc', 0)}/{sa.get('str_longer', 0)}/{sa.get('str_other', 0)} "
           f"num {sa.get('num_or_other', 0)} gram {rec['grammar_ms_row']:.1f}ms")
        table.append((n, rec))
    if a.check_batch:
        L_(f"[{a.tag}] batched-vs-batch1 forward check: {n_fw_check} batched rounds on the first {a.check_batch} rows, "
           f"max |dlogp| {maxdiff:.2e}")
    L_(f"[{a.tag}] done: {len(rows)} rows x {len(decs)} configs, {n_fw} unique forwards, wall {wall:.0f}s")


if __name__ == "__main__":
    main()
