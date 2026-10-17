"""Round 4 evaluation of the value-constrained diffusion decoders (r4_decode.py).

usage:
  r4_eval.py --ckpt CKPT --split heldout_clean --layout pad|contig|hybrid --num-mode range|appear|free \
             [--no-copy] [--fill slot|iter|token] [--score sum|norm] --steps 1,2 --len-mode head --tag NAME
  r4_eval.py ... --r3            exact r3 decoder (r3_decode.decode_batch) on the same rows, for reference
  r4_eval.py ... --timing --device cpu --threads 1   batch-1 prefix-KV-cached path, CPU process time
Defaults: CPU (the GPU belongs to the training job), batch 16, max_calls 2 (4 on gold_droidcall),
--str-cap auto = the checkpoint's args['str_cap'] if it has one, else '16'.
Metrics per S (same scorer as rounds 1-3, evaluate.score): exact / names / parse_fail, by category and
env, fwd/row, positions/row, L_b (plan canvas) and L_fill (fill canvas) means, 0-forward rows, length
coverage (L_b >= this layout's gold block length), plan-decision accuracy, grammar ms/row (decode) and
build ms/row (automaton construction per query), constraint violations (independent validator), rows
whose gold is in the language (the constraint ceiling) and exact on them, value-error anatomy
(r3_audit criterion).  Records -> results.jsonl (kind r4_eval), eval_r4_<tag>_S<S>.json, progress.log [r4:<log-tag>].
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch

import data as D
import r4_decode as R
from r3_common import load_split, add_seg, load_r3, HERE
from r3_eval import plan_decisions
from r3_decode import decode_batch, decode_row_cached
from common import append_result
from evaluate import score
from diffusion import EOS_ID, log_progress


def env_of(r):
    return r["meta"].get("env", r["id"].split("_")[1] if "_" in r["id"] else "?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--split", default="heldout_clean")
    ap.add_argument("--rows-file", default=None, help="jsonl in heldout_clean format (fresh held-out set)")
    ap.add_argument("--steps", default="1,2")
    ap.add_argument("--r3", action="store_true", help="run the unchanged r3 skel decoder instead")
    ap.add_argument("--layout", choices=["contig", "pad", "hybrid"], default="pad")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--copy-formats", action="store_true")
    ap.add_argument("--no-trim-punct", action="store_true")
    ap.add_argument("--num-mode", choices=["free", "range", "appear"], default="range")
    ap.add_argument("--num-words", action="store_true")
    ap.add_argument("--str-cap", default="auto", help="16 | query | auto")
    ap.add_argument("--fill", choices=["slot", "iter", "token"], default="slot")
    ap.add_argument("--score", choices=["sum", "norm"], default="sum")
    ap.add_argument("--len-mode", choices=["head", "oracle", "fixed", "exact"], default="head")
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--len-margin", type=int, default=0)
    ap.add_argument("--L-fixed", type=int, default=56)
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--even", type=int, default=0, help="N rows evenly spaced by id (r3_timing convention)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="A")
    a = ap.parse_args()
    L = lambda m: print(log_progress(m, tag=f"r4:{a.log_tag}"), flush=True)  # noqa: E731
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model, lh, targs = load_r3(a.ckpt, dev, a.engram_mode)
    if a.len_mode in ("head", "exact"):
        assert lh is not None, "checkpoint has no length head"
    str_cap = a.str_cap if a.str_cap != "auto" else str((targs or {}).get("str_cap", "16"))
    max_calls = a.max_calls or (4 if a.split == "gold_droidcall" else 2)
    if a.rows_file:
        from common import _rows
        raw = _rows(a.rows_file)
        rows = []
        for r in raw:
            prompt = D.render_prompt(r["tools"], r["query"], r.get("system"))
            target = D.render_target(r["gold_calls"])
            rows.append({"id": r["id"], "meta": r.get("meta", {}), "calls": r["gold_calls"], "tools": r["tools"],
                         "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target), "target": target})
        src = a.rows_file
    else:
        rows, src = load_split(a.split, tok)
    rows = sorted(rows, key=lambda r: r["id"])
    if a.even:
        n = len(rows)
        rows = [rows[round(i * n / a.even)] for i in range(a.even)]
    if a.limit:
        rows = rows[:a.limit]
    add_seg(rows, tok, max_calls)
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))
    depth = None if a.depth >= 20 else a.depth
    opts = R.Opts(layout="contig" if a.layout == "hybrid" else a.layout, copy=not a.no_copy, copy_formats=a.copy_formats,
                  trim_punct=not a.no_trim_punct, num_mode=a.num_mode, num_words=a.num_words, str_cap=str_cap,
                  max_calls=max_calls)
    dec_desc = "r3 skel (r3_decode)" if a.r3 else (f"r4 layout={a.layout} copy={opts.copy} copy_formats={opts.copy_formats} "
                                                  f"trim_punct={opts.trim_punct} num={opts.num_mode} words={opts.num_words} "
                                                  f"str_cap={str_cap} fill={a.fill} score={a.score}")
    L(f"[{a.tag}] r4 eval ckpt={a.ckpt} split={a.split} ({src}) rows={len(rows)} decoder={dec_desc} steps={a.steps} "
      f"len_mode={a.len_mode} q={a.len_q} L_fixed={a.L_fixed} max_calls={max_calls} device={a.device} "
      f"threads={torch.get_num_threads()} timing={a.timing}")
    # constraint ceiling: gold block in this option set's language (both grammars for hybrid)
    rep, gold_len = {}, {}
    for r in rows:
        q = R.query_of_prompt(r["prompt_ids"], tok)
        gp, gf = R.grammars_for(r["tools"], q, tok, opts, "contig" if a.r3 else a.layout)
        if a.r3:
            gp = gf = R.get_grammar4(r["tools"], q, tok, R.R3_OPTS.with_(max_calls=max_calls))
        try:
            bp = gp.target_block(r["calls"])
            rep[r["id"]] = bool(gp.in_language(bp) and gf.in_language(gf.target_block(r["calls"])))
            gold_len[r["id"]] = len(bp)
        except Exception:                                    # noqa: BLE001
            rep[r["id"]], gold_len[r["id"]] = False, r["seg_len"]
    kw = dict(exit_depth=depth, len_mode=a.len_mode, len_q=a.len_q, len_margin=a.len_margin, L_fixed=a.L_fixed,
              max_calls=max_calls)
    for S in [int(s) for s in a.steps.split(",")]:
        t0 = time.time()
        timer = {"forward": 0.0, "grammar": 0.0, "build": 0.0, "fwd_list": []}
        if a.r3:
            if a.timing:
                outs = [decode_row_cached(model, lh, r, "skel", S, tok, timer=timer, **kw) for r in rows]
            else:
                outs = []
                for i in range(0, len(rows), a.batch):
                    outs += decode_batch(model, lh, rows[i:i + a.batch], "skel", S, tok, dev, **kw)
            for o in outs:
                o.setdefault("L_fill", o["L_b"]); o.setdefault("build_ms", 0.0)
        elif a.timing:
            for r in rows[:a.warmup]:
                R.decode_row_cached4(model, lh, r, S, tok, opts, a.layout, a.fill, a.score, **kw)
            outs = [R.decode_row_cached4(model, lh, r, S, tok, opts, a.layout, a.fill, a.score, timer=timer, **kw)
                    for r in rows]
        else:
            outs = []
            for i in range(0, len(rows), a.batch):
                outs += R.decode_batch4(model, lh, rows[i:i + a.batch], S, tok, dev, opts, a.layout, a.fill, a.score, **kw)
                if a.device == "mps":
                    torch.mps.empty_cache()
        wall = time.time() - t0
        res, per_row = score(rows, [(o["response"], tok.encode(o["text"] + D.IM_END) + [EOS_ID]) for o in outs], tok, 56)
        n = len(rows)
        pd = defaultdict(int)
        by_env = defaultdict(lambda: [0, 0])
        nviol, viol_kinds = 0, defaultdict(int)
        for pr, o, r in zip(per_row, outs, rows):
            dec = plan_decisions(o["plan_text"], r["calls"])
            for k, v in dec.items():
                pd[k] += v
            q = R.query_of_prompt(r["prompt_ids"], tok)
            v = R.violations(o["text"], r["tools"], q, R.R3_OPTS if a.r3 else opts, tok)
            nviol += bool(v)
            for x in v:
                viol_kinds[x.split(":")[0]] += 1
            e = env_of(r)
            by_env[e][0] += pr["exact"]; by_env[e][1] += 1
            pr.update({k: o.get(k) for k in ("forwards", "positions", "L_b", "L_fill", "plan_text", "gram_ms", "build_ms",
                                              "len_exact")})
            pr.update({"gold_len": gold_len[r["id"]], "in_language": rep[r["id"]], "plan_ok": dec, "violations": v,
                       "env": e})
        n_rep = sum(rep.values())
        rec = {"kind": "r4_eval", "tag": a.tag, "ckpt": a.ckpt, "split": a.split, "split_source": src,
               "decoder": "r3" if a.r3 else "r4", "layout": a.layout, "opts": vars(opts) if not a.r3 else None,
               "fill": a.fill, "score": a.score, "S": S, "len_mode": a.len_mode, "len_q": a.len_q,
               "L_fixed": a.L_fixed, "max_calls": max_calls, "device": a.device, "timing": a.timing,
               "threads": torch.get_num_threads(), "even": a.even, "limit": a.limit, "wall_s": wall,
               "forwards_row_mean": sum(o["forwards"] for o in outs) / n,
               "positions_row_mean": sum(o["positions"] for o in outs) / n,
               "zero_forward_rows": sum(o["forwards"] == 0 for o in outs),
               "len_exact_rows": sum(o.get("len_exact") is True for o in outs),
               "len_exact_fallback_rows": sum(o.get("len_exact") is False for o in outs),
               "L_b_mean": sum(o["L_b"] for o in outs) / n,
               "L_fill_mean": sum(o["L_fill"] for o in outs) / n,
               "gold_len_mean": sum(gold_len.values()) / n,
               "len_coverage": sum(o["L_b"] >= gold_len[r["id"]] for o, r in zip(outs, rows)) / n,
               "plan_decisions": {k: v / n for k, v in pd.items()},
               "grammar_ms_row_mean": sum(o["gram_ms"] for o in outs) / n,
               "build_ms_row_mean": sum(o["build_ms"] for o in outs) / n,
               "violation_rows": nviol, "violation_kinds": dict(viol_kinds),
               "in_language_rows": n_rep,
               "exact_on_in_language": sum(p["exact"] for p in per_row if p["in_language"]) / max(1, n_rep),
               "by_env": {k: [v[0] / v[1], v[1]] for k, v in sorted(by_env.items())},
               "value_errors": R.value_errors(per_row, tok), **res}
        if a.timing:
            fl = timer["fwd_list"]
            rec["forward_cpu_ms_row_mean"] = 1e3 * timer["forward"] / n
            rec["forward_cpu_ms_per_forward_mean"] = 1e3 * sum(t for _, t in fl) / max(1, len(fl))
        append_result(rec)
        ve = rec["value_errors"]
        L(f"[{a.tag}] S={S}: exact {res['exact']:.3f} names {res['names']:.3f} parse_fail {res['parse_fail']:.3f} "
          f"viol {nviol} in_lang {n_rep}/{n} fwd/row {rec['forwards_row_mean']:.2f} pos/row {rec['positions_row_mean']:.1f} "
          f"(L_b {rec['L_b_mean']:.1f} L_fill {rec['L_fill_mean']:.1f} gold {rec['gold_len_mean']:.1f} cov {rec['len_coverage']:.3f} "
          f"0-fwd {rec['zero_forward_rows']}) plan {{{', '.join(f'{k}:{v:.3f}' for k, v in rec['plan_decisions'].items())}}} "
          f"valerr {ve.get('wrong_values', 0)} (rep {ve.get('pred_repetition', 0)}, eq-len {ve.get('len_equal', 0)}) "
          f"grammar {rec['grammar_ms_row_mean']:.1f} build {rec['build_ms_row_mean']:.1f} ms/row"
          + (f" fwd {rec['forward_cpu_ms_row_mean']:.1f} ms/row" if a.timing else "")
          + f" wall {wall:.0f}s cats {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['by_category'].items())}}}")
        with open(os.path.join(HERE, f"eval_r4_{a.tag}_S{S}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
