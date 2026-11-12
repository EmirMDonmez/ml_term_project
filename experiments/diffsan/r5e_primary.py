"""Round 5 task E: accuracy runner for the pre-registered round-5 primary (r5_prereg.md).

Same computation as r5_dev.py, the dev runner the selection was made with:
  CPU; per row ONE prompt prefill (prefix KV cache) whose final hidden state feeds the length head (q from
  --len-q); the r5 decoder (r5_decode.make_decoder5, contiguous, Opts(layout='contig', num_mode)) run with
  prefix-cached batch-1 forwards, memoised per canvas within the row
r5_dev.py is a fixed Task B file whose --split choices are limited to the two dev sets, so this runner exists
to accept any split or rows file. On a dev split it must reproduce r5_dev.py texts and accounting row for
row; that was checked on heldout_fresh before the prereg was written (r5e_verify.out).
The decoder sees only id / tools / prompt_ids. Gold is used only by the scorer after decoding.

usage: r5e_primary.py --ckpt CKPT --split heldout_fresh2 --configs S1,S2_... --tag T [--ar-ref AR_EVAL.json]
writes eval_r5_<tag>_<config>.json (summary + rows; same row fields as r5_dev.py), results.jsonl kind r5_eval,
progress.log [r5:<log-tag>].
"""
import argparse
import json
import os
import time
from collections import Counter

import torch

import data as D
import r4_decode as R4
import r5_decode as R5
from common import append_result, build_examples
from diffusion import EOS_ID, log_progress
from evaluate import score
from r3_common import add_seg, load_r3, choose_len, HERE
from r4e_report import stage, decisions
from r5_dev import parse_name, str_anatomy, paired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--split", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--num-mode", default="range", choices=["range", "appear", "free"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ar-ref", default="", help="constrained-AR eval json on the same split (paired stats)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="E-primary")
    a = ap.parse_args()
    L_ = lambda m: print(log_progress(m, tag=f"r5:{a.log_tag}"), flush=True)  # noqa: E731
    torch.set_num_threads(a.threads)
    names = list(dict.fromkeys(x for x in a.configs.split(",") if x))
    decs = [parse_name(n) for n in names]
    tok = D.Tokenizer()
    model, lh, _ = load_r3(a.ckpt, torch.device("cpu"), a.engram_mode)
    rows = sorted(build_examples(a.split, tok), key=lambda r: r["id"])
    if a.limit:
        rows = rows[:a.limit]
    add_seg(rows, tok)
    opts = R4.Opts(layout="contig", num_mode=a.num_mode)
    L_(f"[{a.tag}] r5 eval ckpt={a.ckpt} split={a.split} rows={len(rows)} len_mode=head q={a.len_q} "
       f"opts=contig copy num={a.num_mode} configs={' '.join(names)} threads={a.threads} device=cpu")
    outs = {n: [] for n in names}
    t_start = time.time()
    for ri, r in enumerate(rows):
        rv = {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}       # prompt view only
        cache, h = R5.prefill_row(model, rv)
        L = int(choose_len(lh(h).float(), a.len_q)[0])
        memo = {}
        for n, dec in zip(names, decs):
            t0 = time.process_time()
            d = R5.make_decoder5(rv, L, dec, tok, opts)
            b = time.process_time() - t0
            while not d.done:
                cv = d.pending()
                for x in dict.fromkeys(map(tuple, cv)):
                    if x not in memo:
                        memo[x] = R5.cached_forward(model, cache, [list(x)])[0]
                d.update([memo[tuple(x)] for x in cv])
            outs[n].append(R5.out_dict(d, b))
        if (ri + 1) % 50 == 0:
            print(f"  {ri + 1}/{len(rows)} rows, {time.time() - t_start:.0f}s", flush=True)
    ar = None
    if a.ar_ref:
        ar = {x["id"]: int(bool(x["exact"])) for x in json.load(open(os.path.join(HERE, a.ar_ref)))["rows"]}
    for n, dec in zip(names, decs):
        o = outs[n]
        res, per_row = score(rows, [(x["response"], tok.encode(x["text"] + D.IM_END) + [EOS_ID]) for x in o], tok, 56)
        N = len(rows)
        nviol = 0
        for pr, x, r in zip(per_row, o, rows):
            v = R4.violations(x["text"], r["tools"], R4.query_of_prompt(r["prompt_ids"], tok), opts, tok)
            nviol += bool(v)
            pr.update({k: x[k] for k in ("forwards", "batch_rows", "positions", "L_b", "plan_text", "struct_text",
                                         "n_cands", "rr_changed", "open_rounds", "gram_ms", "build_ms")})
            pr["violations"] = v
        st = Counter(stage(pr) for pr in per_row)
        ok, fr, fc = decisions(per_row)
        rec = {"kind": "r5_eval", "tag": a.tag, "config": n, "dec": dict(dec.__dict__), "ckpt": a.ckpt,
               "split": a.split, "len_q": a.len_q, "num_mode": a.num_mode, "n": N, "S": dec.S,
               "exact": res["exact"], "names": res["names"], "parse_fail": res["parse_fail"],
               "by_category": res["by_category"],
               "forwards_row": sum(x["forwards"] for x in o) / N, "batch_rows_row": sum(x["batch_rows"] for x in o) / N,
               "positions_row": sum(x["positions"] for x in o) / N, "L_b_mean": sum(x["L_b"] for x in o) / N,
               "zero_forward_rows": sum(x["forwards"] == 0 for x in o),
               "rr_changed_rows": sum(x["rr_changed"] for x in o),
               "stages": dict(st), "refusal_decision": [ok, fr, fc], "str_anatomy": str_anatomy(per_row),
               "grammar_ms_row": sum(x["gram_ms"] for x in o) / N, "build_ms_row": sum(x["build_ms"] for x in o) / N,
               "violation_rows": nviol}
        if ar is not None:
            rec["vs_ar"] = paired([int(pr["exact"]) for pr in per_row], [ar[pr["id"]] for pr in per_row])
            rec["ar_ref"] = a.ar_ref
        append_result(rec)
        with open(os.path.join(HERE, f"eval_r5_{a.tag}_{n}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)
        L_(f"[{a.tag}] {n}: exact {res['exact']:.3f} names {res['names']:.3f} viol {nviol} pf {res['parse_fail']:.3f} "
           f"rounds {rec['forwards_row']:.2f} batch rows {rec['batch_rows_row']:.2f} pos {rec['positions_row']:.1f}"
           + (f" ratio vs AR {rec['vs_ar']['ratio']:.3f}" if ar is not None else ""))
    L_(f"[{a.tag}] done: {len(rows)} rows x {len(decs)} configs, wall {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
