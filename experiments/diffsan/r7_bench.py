"""Round 7 speed harness (r7_design.md 5.6) = r6_bench.main, as it is after the round-6 audit, behind the round-7
guards and with six decoder factories.  The protocol is r6_bench's and is not changed here: 64 rows = i*N//64 of
--rows-file, 5 reps with rotated arm order, median per row, AR / arm ratios with a bootstrap CI, the AR's forced lead
token fed BEFORE the decode clock (its time is booked to the prefill), strict JSON, an existing bench file is never
overwritten.  The three accountings of H7d are in the summary of every run with an AR arm:
  S1 decode-only        summary[arm]["speedup_vs_<ar>"]["decode_ms"]
  S2 prefill + decode   ...["prefill_decode_ms"]            (r6_bench.end_to_end)
  S3 engine + head/host ...["engine_head"]["t1b/cpu"]       (r6_bench.engine_head; r7_report adds the fl20 / fl8 variants)

Factories (--diff-decoder r7_bench:<name>_factory, --diff-cfg JSON; --diff-ckpt must be the SAME checkpoint, it
supplies the trunk):
  m4 m4w m4p m4k2   {"ckpt": r7_m4 ckpt, "wsrc": "top" | "marg", "k2": "sum" | "mean"}     r7_decode.m4_decoder
  m5 m5_2f          {"ckpt": r7_m5 ckpt, "score": "sum" | "norm"}                         r7_decode.m5_from_states
Host work is inside the timed decode: structure MAP, candidate enumeration and tokenisation, pointer scoring, Viterbi.
The grammar cache is cleared per row in build() (R4._G4.clear()); nothing is precomputed across rows.
GUARDS: heldout_fresh4 needs the frozen r7_prereg.md (r7_eval.fresh4_guard); heldout_fresh3 is refused always.
The first --rows-file is checked at once; the file r5_bench really opens (its argparse takes the LAST --rows-file,
--rows-file=PATH and abbreviations) is checked again in its loader, by name / path / sha256 and by content, before a
model is loaded.  On heldout_fresh4 every checkpoint the run loads (AR, trunk, head) must be hashed in r7_prereg.md
(r7_eval.prereg_binds, at the three places a file is opened).
Log lines carry r6_bench's / r5_bench's prefixes and the file is named r5_bench_<tag>.json (r6_bench is unchanged).
S (--steps) is ignored; use --steps 1.  --out-dir D (smoke) as r6_bench.

usage: r7_bench.py --device cpu --threads 1 --tag r7b_m4_cpu1 --rows-file data_dl/diffsan/heldout_fresh4.jsonl \
         --ar-ckpt <A* ckpt> --diff-ckpt ckpt/r7_m4_sNNNN.pt --diff-decoder r7_bench:m4_factory \
         --diff-cfg '{"ckpt": "ckpt/r7_m4_sNNNN.pt", "wsrc": "top"}' --diff-name m4 --steps 1 \
         --ref m4_S1=eval_r7_r7p_m4.json --ref car_copy_range=eval_r7_r7p_<A*>.json
"""
import json
import os
import sys

import torch

import r4_decode as R4
import r6_bench as RB
import r6_decode as X
import r7_common as K
import r7_decode as Y
import r7_eval as E7

HERE = RB.HERE
_F4 = []                                                   # [prereg] while the rows of the running bench are fresh4


def _bind(path):
    if _F4:
        E7.prereg_binds({path: E7.E.sha256(RB._path(path))}, _F4[0])


def _head(cfg, r7):
    _bind(cfg["ckpt"])
    head = K.load_head7(torch.load(RB._path(cfg["ckpt"]), map_location="cpu"))
    assert isinstance(head, K.SchemaHead7) == r7, (cfg["ckpt"], type(head).__name__)
    return head


def _m4(arm):
    def factory(model, lh, tok, cfg, S):
        K.assert_installed()
        head, wsrc, k2 = _head(cfg, True), cfg.get("wsrc", "top"), cfg.get("k2", "sum")

        def build(rv):
            R4._G4.clear()
            X.grammar(rv, tok)

        @torch.no_grad()
        def make(rv, h_last):
            lay, f = RB._feats(make, rv, tok)
            return Y.m4_decoder(head, f, rv, lay, tok, arm, wsrc, k2)
        make.h_all = None
        if arm != "m4p":                                   # the pointer arm builds no grammar (as r6_bench.m3_factory)
            make.build = build
        make.describe = {"decoder": f"r7 {arm}", "ckpt": cfg["ckpt"], "wsrc": wsrc, "k2": k2}
        return make
    return factory


def _m5(two):
    def factory(model, lh, tok, cfg, S):
        head, score = _head(cfg, False), cfg.get("score", "sum")
        assert not head.cfg["widths"] and not head.cfg["values"], head.cfg

        def build(rv):
            R4._G4.clear()
            K.grammar_pad(rv, tok)

        @torch.no_grad()
        def make(rv, h_last):
            lay, f = RB._feats(make, rv, tok)
            return Y.m5_from_states(head, f, rv, lay, tok, score, two)
        make.build, make.h_all = build, None
        make.describe = {"decoder": "r7 m5_2f" if two else "r7 m5", "ckpt": cfg["ckpt"], "score": score}
        return make
    return factory


m4_factory, m4w_factory, m4p_factory, m4k2_factory = (_m4(a) for a in ("m4", "m4w", "m4p", "m4k2"))
m5_factory, m5_2f_factory = _m5(False), _m5(True)


def main(argv, prereg="r7_prereg.md"):
    argv = list(argv)
    if "--rows-file" not in argv:                          # round 7 times fresh4 (design 5.6); no silent default
        argv += ["--rows-file", os.path.join(os.path.dirname(os.path.dirname(HERE)), "data_dl", "diffsan",
                                             "heldout_fresh4.jsonl")]
    i = argv.index("--rows-file") + 1
    argv[i] = E7.abs_rows(argv[i])                         # r6_bench chdirs before r5_bench opens the file
    E7.guard("", argv[i], prereg)                          # timing runs models
    assert R4.get_grammar4.__module__ == "r4_decode", "r5_train's cached get_grammar4 would survive R4._G4.clear()"
    if "--diff-ckpt" in argv and "--diff-cfg" in argv:     # the factory reads the head from cfg, r5_bench the trunk
        c = json.loads(argv[argv.index("--diff-cfg") + 1]).get("ckpt")
        t = argv[argv.index("--diff-ckpt") + 1]
        assert c is None or os.path.realpath(RB._path(c)) == os.path.realpath(RB._path(t)), \
            f"--diff-cfg ckpt ({c}) and --diff-ckpt ({t}) must be the same checkpoint: head and trunk of one model"
    if "--log-tag" not in argv:
        argv += ["--log-tag", "r7:bench"]
    keep = RB.B.load_rows, RB.B.load_model, RB.B.load_r3

    def rows(path, tok):                                   # r5_bench.main: load_rows, then the models
        path = E7.abs_rows(path)
        E7.guard("", path, prereg)
        out = keep[0](path, tok)
        if "heldout_fresh4" in E7.guard_rows(out, tok, prereg):
            _F4.append(prereg)
        return out

    def bound(load, i):                                    # the checkpoint path is positional argument i
        def f(*x, **kw):
            _bind(x[i])
            return load(*x, **kw)
        return f
    RB.B.load_rows, RB.B.load_model, RB.B.load_r3 = rows, bound(keep[1], 2), bound(keep[2], 0)
    try:
        return RB.main(argv)
    finally:
        RB.B.load_rows, RB.B.load_model, RB.B.load_r3 = keep
        _F4.clear()


if __name__ == "__main__":
    main(sys.argv[1:])
