"""Round 2 task D: greedy AR accuracy with the KV cache (kvcache.generate_ar_cached, batch 1),
scored with evaluate.score (same parser / exact-match rule as every other arm).

usage: r2d_eval_ar.py --ckpt ckpt/r2_ar8.pt --split gold --tag NAME [--device cpu --threads 4] [--max-new 56]
"""
import argparse
import json
import os
import time

import torch

import data as D
from common import load_model, build_examples, HERE, append_result
from diffusion import log_progress, EOS_ID
from evaluate import score
from kvcache import generate_ar_cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--split", default="gold")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="r2:taskD")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    log = lambda m: print(log_progress(m, tag=a.log_tag), flush=True)  # noqa: E731
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    rows = build_examples(a.split, tok)
    if a.limit:
        rows = rows[:a.limit]
    log(f"[{a.tag}] eval mode=ar_cached ckpt={a.ckpt} depth={a.depth} split={a.split} rows={len(rows)} "
        f"max_new={a.max_new} device={a.device} threads={torch.get_num_threads()} engram={a.engram_mode}")
    t0 = time.time()
    outputs, fwd = [], []
    for r in rows:
        g = generate_ar_cached(model, [r["prompt_ids"]], a.max_new, exit_depth=depth, device=dev)
        resp = g.response[0]
        outputs.append((resp, resp + [EOS_ID]))
        fwd.append(g.forward_passes)          # 1 prefill + 1 per decoded position
    wall = time.time() - t0
    res, per_row = score(rows, outputs, tok, a.max_new)
    for pr, f in zip(per_row, fwd):
        pr["forwards"] = f
    rec = {"kind": "eval", "tag": a.tag, "mode": "ar_cached", "S": None, "L": a.max_new, "depth": a.depth,
           "ckpt": a.ckpt, "split": a.split, "wall_s": wall, "forward_passes": sum(fwd),
           "forwards_row_mean": sum(fwd) / len(fwd), "device": a.device, "constrained": "none",
           "engram_mode": a.engram_mode, "limit": a.limit, **res}
    append_result(rec)
    log(f"[{a.tag}] ar_cached: exact {res['exact']:.3f} names {res['names']:.3f} parse_fail {res['parse_fail']:.3f} "
        f"wall {wall:.0f}s fwd/row {rec['forwards_row_mean']:.2f} "
        f"cats {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['by_category'].items())}}}")
    with open(os.path.join(HERE, f"eval_{a.tag}_SNone.json"), "w") as f:
        json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
