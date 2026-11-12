"""Round 5 task E: r5_bench.py plug-in for the round-5 decoder (r5_decode.RowDecoder5), and the shared
row-decoding entry used by the pre-registered accuracy run (r5e_primary.py).

  --diff-decoder r5e_plugin:make_bench_decoder --diff-cfg JSON
  JSON keys: any r5_decode.Dec5 field except S (open, open_start, open_prev, open_where, rerank, rr_sig, rr_lam,
             rr_score, rr_fwd_all), plus len_q (default 0.9), len_margin (0), num_mode ('range'), max_calls (2).
  S comes from the harness (--steps).  At S=1 the decoder is plain Dec5(S=1): open is a no-op at S=1 and
  reranking needs a second round (r5_decode docstring), so the S=1 arm of a config == 'S1'.
Options are r4_decode.Opts(layout='contig', num_mode=num_mode) (copy on, trim_punct on: the Opts defaults),
exactly as r5_dev.py.  Only the prompt view (id, tools, prompt_ids) is read: no gold.
"""
from __future__ import annotations

import time

import r4_decode as R4
import r5_decode as R5
from r3_common import choose_len

DEC_KEYS = set(R5.Dec5.__dataclass_fields__) - {"S"}


def dec_for(cfg: dict, S: int) -> R5.Dec5:
    if S == 1:
        return R5.Dec5(S=1)
    return R5.Dec5(S=S, **{k: v for k, v in cfg.items() if k in DEC_KEYS})


def opts_for(cfg: dict) -> R4.Opts:
    return R4.Opts(layout="contig", num_mode=cfg.get("num_mode", "range"))


class _Bench:
    """RowDecoder5 seen through the r5_bench protocol (.requests() / .update(list))."""

    def __init__(self, d):
        self.d = d

    def __getattr__(self, k):
        return getattr(self.d, k)

    @property
    def done(self):
        return self.d.done

    def requests(self):
        return self.d.pending()

    def update(self, lps):
        self.d.update(lps)

    def result(self):
        return self.d.result()


def make_bench_decoder(model, lh, tok, cfg, S):
    cfg = dict(cfg or {})
    unknown = set(cfg) - DEC_KEYS - {"len_q", "len_margin", "num_mode", "max_calls"}
    assert not unknown, f"unknown r5e_plugin cfg keys {unknown}"
    dec, opts = dec_for(cfg, S), opts_for(cfg)
    q, margin, max_calls = cfg.get("len_q", 0.9), cfg.get("len_margin", 0), cfg.get("max_calls", 2)

    def build(rv):
        R4._G4.clear()
        R4.get_grammar4(rv["tools"], R4.query_of_prompt(rv["prompt_ids"], tok), tok,
                        opts.with_(layout="contig", max_calls=max_calls))

    def make(rv, h_last):
        L = int(choose_len(lh(h_last).float().cpu(), q, margin=margin)[0])
        return _Bench(R5.make_decoder5(rv, L, dec, tok, opts, max_calls))
    make.build = build
    make.describe = {"decoder": "r5e_plugin", "dec": dec.name(), "dec_fields": dict(dec.__dict__),
                     "len_q": q, "len_margin": margin, "max_calls": max_calls, "opts": dict(opts.__dict__)}
    return make
