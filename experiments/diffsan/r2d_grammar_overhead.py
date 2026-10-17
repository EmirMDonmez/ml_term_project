"""Round 2 task D: CPU cost of the constrained decoder's Python bookkeeping (masks / commits),
separated from the model forwards.  CPU, 1 thread, batch 1, process CPU time (robust to load).
Grammars are compiled before timing (a deployment would precompile per tool list).

usage: r2d_grammar_overhead.py [--every 8]
"""
import argparse
import json
import os
import time

import torch

import constrained as CD
import data as D
from common import load_model, build_examples, HERE
from kvcache import log_r2

ap = argparse.ArgumentParser()
ap.add_argument("--every", type=int, default=8)
ap.add_argument("--ckpt", default="ckpt/r2_diff8.pt")
a = ap.parse_args()
torch.set_num_threads(1)
tok = D.Tokenizer()
model = load_model("zero_masked", "cpu", os.path.join(HERE, a.ckpt))
rows = build_examples("gold", tok)[::a.every]
fw = {"t": 0.0, "n": 0}
orig = CD._block_logp


def timed(*args, **kw):
    c0 = time.process_time()
    out = orig(*args, **kw)
    fw["t"] += time.process_time() - c0
    fw["n"] += len(args[1])
    return out


CD._block_logp = timed
res = {}
for mode, S in (("skeleton", 0), ("skeleton", 3), ("grammar", 1), ("grammar", 4)):
    for r in rows:   # precompile grammars (same kwargs as generate_constrained)
        CD.get_grammar(r["tools"], tok, max_calls=2, m_str=16, m_num=6, distinct=True, slot_pad=False,
                       merges=(mode == "grammar"))
    fw.update(t=0.0, n=0)
    c0 = time.process_time()
    nfill = 0
    for r in rows:
        g = CD.generate_constrained(model, [r["prompt_ids"]], [r["tools"]], 56, S, mode, "plan", exit_depth=8,
                                    device=torch.device("cpu"), tok=tok)
    tot = time.process_time() - c0
    book = tot - fw["t"]
    res[f"{mode}_S{S}"] = {"rows": len(rows), "total_cpu_s": tot, "forward_cpu_s": fw["t"], "forwards": fw["n"],
                           "bookkeeping_cpu_s": book, "bookkeeping_ms_per_row": 1e3 * book / len(rows),
                           "forward_ms_per_forward_uncached": 1e3 * fw["t"] / max(1, fw["n"])}
    log_r2("r2d_grammar_overhead", f"{mode} S={S}: {len(rows)} rows, bookkeeping {1e3 * book / len(rows):.0f} ms/row "
           f"(CPU), forwards {fw['n']} ({1e3 * fw['t'] / max(1, fw['n']):.0f} ms each, uncached P+L)")
json.dump(res, open(os.path.join(HERE, "r2d_grammar_overhead.json"), "w"), indent=1)
