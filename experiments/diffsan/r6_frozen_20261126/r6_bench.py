"""Round 6 speed harness (r6_design.md 5.6) = r5_bench.main with exactly two patches:
  1. r5_bench.prompt_prefill -> r6_common.prefill_states (same KV cache and last logits; the prompt states are
     kept as cache.h_all), so the heads read the ONE prefill every arm pays (excluded from decode latency);
  2. r5_bench.DiffArm -> R6Arm, whose decode hands cache.h_all to the factory before DiffArm.decode.
The AR arm, row list, warm-up, rep rotation, clocks, engine costs (M3: fwd_shapes [] -> 0) and stats are r5_bench's.

Factories (--diff-decoder r6_bench:m2_factory | r6_bench:m3_factory, --diff-cfg JSON):
  m2  {"heads": M2 heads ckpt, "tail": 0}     structure + widths from the heads, ONE fill forward of the
      --diff-ckpt trunk (must be the heads' trunk); a request of the skeleton canvas (none for refusal rows)
  m3  {"ckpt": the r6_m3 ckpt (= --diff-ckpt)}  structure + pointer values, no request (0 decode forwards)
Heads run on CPU (the prompt states are copied to the host inside the timed decode).  S (--steps) is ignored; use
--steps 1.  Extra flag: --out-dir D writes r5_bench_<tag>.json into D (smoke runs; D gets a link to
engine_timing.json).
usage: r6_bench.py --device cpu --threads 1 --tag r6s_cpu1 --rows-file data_dl/diffsan/heldout_fresh3.jsonl \
         --ar-ckpt ckpt/r6_ar6_sNNNN.pt --diff-ckpt ckpt/r5_diff8_s4000.pt --diff-decoder r6_bench:m2_factory \
         --diff-cfg '{"heads": "ckpt/r6_m2_heads_sNNNN.pt", "tail": 0}' --diff-name m2 --steps 1
"""
import os
import sys

import torch

import r5_bench as B
import r6_common as C
import r6_decode as X
import r6_eval as E

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def prompt_prefill(model, prompt_ids, depth, dev):
    cache, h_all = C.prefill_states(model, {"prompt_ids": prompt_ids}, depth, B.CAP_EXTRA)
    cache.h_all = h_all
    return cache, h_all[:, -1]


class R6Arm(B.DiffArm):
    def decode(self, rv, built, cache, h_last, clk):
        self.make.h_all = getattr(cache, "h_all", None)
        return super().decode(rv, built, cache, h_last, clk)


def _path(p):
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def _feats(make, rv, tok):
    lay = C.prompt_layout(rv, tok)
    return lay, C.row_feats(make.h_all.float().cpu(), lay)


def m2_factory(model, lh, tok, cfg, S):
    sd = torch.load(_path(cfg["heads"]), map_location="cpu")
    head, tail = C.load_head(sd), int(cfg.get("tail", 0))
    assert head.cfg["widths"]

    def build(rv):
        X.R4._G4.clear()
        X.grammar(rv, tok)

    @torch.no_grad()
    def make(rv, h_last):
        lay, f = _feats(make, rv, tok)
        g = X.grammar(rv, tok)
        st, sl = X.head_structure(head, f, rv["tools"], C.admissible_fast(rv["tools"], lay["query"], tok))
        return X.fill_decoder(g, st, X.head_widths(head, f, sl["u"], g, st, rv["tools"]), tail, tok)
    make.build, make.h_all = build, None
    make.describe = {"decoder": "r6 M2", "heads": cfg["heads"], "trunk": sd.get("trunk"), "tail": tail}
    return make


def m3_factory(model, lh, tok, cfg, S):
    head = C.load_head(torch.load(_path(cfg["ckpt"]), map_location="cpu"))
    assert head.cfg["values"]

    @torch.no_grad()
    def make(rv, h_last):
        h = head
        lay, f = _feats(make, rv, tok)
        st, sl = X.head_structure(h, f, rv["tools"], C.admissible_fast(rv["tools"], lay["query"], tok))
        return X.ptr_decoder(st, X.ptr_values(h, f, sl["u"], st, C.row_cands(rv, tok, lay)), tok)
    make.h_all = None
    make.describe = {"decoder": "r6 M3", "ckpt": cfg["ckpt"]}
    return make


def main(argv):
    out_dir = None
    if "--out-dir" in argv:
        i = argv.index("--out-dir")
        out_dir = os.path.abspath(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if "--rows-file" not in argv:                                    # r5_bench's default, fixed before HERE moves
        argv += ["--rows-file", os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan",
                                             "heldout_fresh.jsonl")]
    E.fresh3_guard("", argv[argv.index("--rows-file") + 1], "r6_prereg.md", False)   # timing runs models: r6_eval's guard
    os.chdir(HERE)                                                   # r5_bench resolves relative paths from here
    B.prompt_prefill, B.DiffArm = prompt_prefill, R6Arm
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        link = os.path.join(out_dir, "engine_timing.json")
        if not os.path.exists(link):
            os.symlink(os.path.join(HERE, "engine_timing.json"), link)
        B.HERE = out_dir
    sys.argv = ["r5_bench.py"] + argv
    return B.main()


if __name__ == "__main__":
    main(sys.argv[1:])
