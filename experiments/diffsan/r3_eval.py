"""Round 3 evaluation of the length-matched grammar-safe diffusion decoders (r3_decode.py).

usage:
  r3_eval.py --ckpt ckpt/r3_diff8_s12000.pt --split heldout_clean --decoder skel --steps 1,2,3,4 \
             --len-mode head --len-q 0.9 --tag NAME            (MPS, batched, uncached forwards)
  r3_eval.py ... --timing --device cpu --threads 1               (batch 1, prefix KV cache, CPU
             process time per forward and per grammar step; same decoder, same outputs)
Metrics per S: exact / names / parse_fail (evaluate.score, same scorer as rounds 1-2), by category,
fwd/row, positions/row (sum of L_b over forwards = roofline cost unit), zero-forward rows,
length coverage (L_b >= true segment length incl. EOS), mean L_b, PLAN-DECISION accuracy of the
first forward's Viterbi path (refusal-vs-call, tool-name multiset, #calls, name+key-set
structure), grammar CPU ms/row; timing mode adds forward CPU ms/row and ms per forward.
Records -> results.jsonl (kind r3_eval) and eval_r3_<tag>_S<S>.json.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch

import data as D
from r3_common import load_split, add_seg, load_r3, log, HERE
from common import append_result
from evaluate import score
from diffusion import EOS_ID
from r3_decode import decode_batch, decode_row_cached


def struct_of(calls):
    return sorted((c["name"], tuple(sorted((c.get("arguments") or {}).keys()))) for c in calls)


def plan_decisions(plan_text, gold):
    calls = D.parse_call(plan_text)
    if calls is None:
        return {"refusal": False, "names": False, "ncalls": False, "struct": False}
    return {"refusal": (len(calls) == 0) == (len(gold) == 0),
            "names": sorted(c["name"] for c in calls) == sorted(c["name"] for c in gold),
            "ncalls": len(calls) == len(gold),
            "struct": struct_of(calls) == struct_of(gold)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--split", default="gold")
    ap.add_argument("--decoder", choices=["skel", "gram"], default="skel")
    ap.add_argument("--steps", default="1,2")
    ap.add_argument("--len-mode", choices=["head", "oracle", "fixed"], default="head")
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--len-margin", type=int, default=0)
    ap.add_argument("--L-fixed", type=int, default=56)
    ap.add_argument("--max-calls", type=int, default=0, help="0 = 4 on gold_droidcall, else 2")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="eval")
    a = ap.parse_args()
    L = lambda m: log(m, a.log_tag)  # noqa: E731
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model, lh, targs = load_r3(a.ckpt, dev, a.engram_mode)
    if a.len_mode == "head":
        assert lh is not None, "checkpoint has no length head; use --len-mode oracle|fixed"
    max_calls = a.max_calls or (4 if a.split == "gold_droidcall" else 2)
    rows, src = load_split(a.split, tok)
    if a.every > 1:
        rows = rows[::a.every]
    if a.limit:
        rows = rows[:a.limit]
    add_seg(rows, tok, max_calls)
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))
    depth = None if a.depth >= 20 else a.depth
    L(f"[{a.tag}] r3 eval ckpt={a.ckpt} split={a.split} ({src}) rows={len(rows)} decoder={a.decoder} steps={a.steps} "
      f"len_mode={a.len_mode} q={a.len_q} margin={a.len_margin} L_fixed={a.L_fixed} max_calls={max_calls} "
      f"device={a.device} threads={torch.get_num_threads()} timing={a.timing}")
    kw = dict(exit_depth=depth, len_mode=a.len_mode, len_q=a.len_q, len_margin=a.len_margin, L_fixed=a.L_fixed,
              max_calls=max_calls)
    for S in [int(s) for s in a.steps.split(",")]:
        t0 = time.time()
        timer = {"forward": 0.0, "grammar": 0.0, "fwd_list": []}
        if a.timing:
            for r in rows[:a.warmup]:
                decode_row_cached(model, lh, r, a.decoder, S, tok, **kw)
            outs = [decode_row_cached(model, lh, r, a.decoder, S, tok, timer=timer, **kw) for r in rows]
        else:
            outs = []
            for i in range(0, len(rows), a.batch):
                outs += decode_batch(model, lh, rows[i:i + a.batch], a.decoder, S, tok, dev, **kw)
                if a.device == "mps":
                    torch.mps.empty_cache()
        wall = time.time() - t0
        res, per_row = score(rows, [(o["response"], tok.encode(o["text"] + D.IM_END) + [EOS_ID]) for o in outs], tok, 56)
        n = len(rows)
        pd = defaultdict(int)
        for pr, o, r in zip(per_row, outs, rows):
            dec = plan_decisions(o["plan_text"], r["calls"])
            for k, v in dec.items():
                pd[k] += v
            pr.update({k: o[k] for k in ("forwards", "positions", "L_b", "plan_text", "gram_ms")})
            pr.update({"true_len": r["seg_len"], "plan_" + "ok": dec})
        rec = {"kind": "r3_eval", "tag": a.tag, "ckpt": a.ckpt, "split": a.split, "split_source": src,
               "decoder": a.decoder, "S": S, "len_mode": a.len_mode, "len_q": a.len_q, "len_margin": a.len_margin,
               "L_fixed": a.L_fixed, "max_calls": max_calls, "device": a.device, "timing": a.timing,
               "threads": torch.get_num_threads(), "every": a.every, "limit": a.limit, "wall_s": wall,
               "forwards_row_mean": sum(o["forwards"] for o in outs) / n,
               "positions_row_mean": sum(o["positions"] for o in outs) / n,
               "zero_forward_rows": sum(o["forwards"] == 0 for o in outs),
               "L_b_mean": sum(o["L_b"] for o in outs) / n,
               "true_len_mean": sum(r["seg_len"] for r in rows) / n,
               "len_coverage": sum(o["L_b"] >= r["seg_len"] for o, r in zip(outs, rows)) / n,
               "plan_decisions": {k: v / n for k, v in pd.items()},
               "grammar_ms_row_mean": sum(o["gram_ms"] for o in outs) / n, **res}
        if a.timing:
            rec["forward_cpu_ms_row_mean"] = 1e3 * timer["forward"] / n
            fl = timer["fwd_list"]
            rec["forward_cpu_ms_per_forward_mean"] = 1e3 * sum(t for _, t in fl) / max(1, len(fl))
            rec["forward_cpu_ms_per_position"] = 1e3 * sum(t for _, t in fl) / max(1, sum(l for l, _ in fl))
        append_result(rec)
        L(f"[{a.tag}] {a.decoder} S={S}: exact {res['exact']:.3f} names {res['names']:.3f} parse_fail {res['parse_fail']:.3f} "
          f"fwd/row {rec['forwards_row_mean']:.2f} pos/row {rec['positions_row_mean']:.1f} (L_b {rec['L_b_mean']:.1f} vs true "
          f"{rec['true_len_mean']:.1f}, cov {rec['len_coverage']:.3f}, 0-fwd rows {rec['zero_forward_rows']}) "
          f"plan {{{', '.join(f'{k}:{v:.3f}' for k, v in rec['plan_decisions'].items())}}} "
          f"grammar {rec['grammar_ms_row_mean']:.1f} ms/row"
          + (f" fwd {rec['forward_cpu_ms_row_mean']:.1f} ms/row ({rec['forward_cpu_ms_per_forward_mean']:.1f} ms/fwd)" if a.timing else "")
          + f" wall {wall:.0f}s cats {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['by_category'].items())}}}")
        with open(os.path.join(HERE, f"eval_r3_{a.tag}_S{S}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
