"""Round 6 speed harness (r6_design.md 5.6) = r5_bench.main with exactly two patches:
  1. r5_bench.prompt_prefill -> r6_common.prefill_states (same KV cache and last logits; the prompt states are
     kept as cache.h_all), so the heads read the ONE prefill every arm pays (excluded from decode latency);
  2. r5_bench.DiffArm -> R6Arm, whose decode hands cache.h_all to the factory before DiffArm.decode.
The AR arm, row list, warm-up, rep rotation, clocks, engine costs (M3: fwd_shapes [] -> 0) and stats are r5_bench's.

Factories (--diff-decoder r6_bench:m2_factory | r6_bench:m3_factory, --diff-cfg JSON):
  m2  {"heads": M2 heads ckpt, "tail": 0}     structure + widths from the heads, ONE fill forward of the
      --diff-ckpt trunk (must be the heads' trunk); a request of the skeleton canvas (none for refusal rows)
  m3  {"ckpt": the r6_m3 ckpt (= --diff-ckpt)}  structure + pointer values, no request (0 decode forwards)
ERRATA 2026-11-26 (r6_ERRATA.md), three more patches, none of them in r5_bench.py (hashed in r6_prereg.md):
  3. AR lead forward: r5_bench.ARArm.decode feeds the forced first token as its own decode forward, while the
     accuracy decoder (r4_constrained_ar.decode_row) carries it in the prefill chunk.  ARArm.decode is wrapped so the
     forced lead is fed BEFORE the decode clock (its time is booked to the prefill); AR forwards == the eval's.
  4. r5_bench's ratio log line cannot format an undefined ratio (M3: 0 forwards) and raised after writing its JSON:
     the TypeError is caught, the JSON is rewritten as strict JSON (no Infinity) and the lines are logged here.
  5. Design 5.6 engine cost of a head arm = engine forward cost + measured non-forward decode ms (engine_head; the
     same addition for AR's grammar ms).  Also logged: the prefill + decode (cold prompt) ratio.
  AR --ref files are verified here (fused chunks), not by r5_bench.  An existing r5_bench_<tag>.json is never overwritten.
Heads run on CPU (the prompt states are copied to the host inside the timed decode).  S (--steps) is ignored; use
--steps 1.  Extra flag: --out-dir D writes r5_bench_<tag>.json into D (smoke runs; D gets a link to
engine_timing.json).
usage: r6_bench.py --device cpu --threads 1 --tag r6s_cpu1 --rows-file data_dl/diffsan/heldout_fresh3.jsonl \
         --ar-ckpt ckpt/r6_ar6_sNNNN.pt --diff-ckpt ckpt/r5_diff8_s4000.pt --diff-decoder r6_bench:m2_factory \
         --diff-cfg '{"heads": "ckpt/r6_m2_heads_sNNNN.pt", "tail": 0}' --diff-name m2 --steps 1
"""
import json
import math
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


class _From:
    """An automaton that starts where the forced lead left off (r5_bench.ARArm.decode starts at cn.start)."""

    def __init__(self, cn, nodes, st):
        self.cn, self.start, self.at = cn, "lead", (nodes, st)

    def allowed(self, nodes, st):
        return self.cn.allowed(*(self.at if nodes == {"lead"} else (nodes, st)))

    def step(self, nodes, st, t):
        return self.cn.step(*(self.at if nodes == {"lead"} else (nodes, st)), t)


_AR_DECODE, _RUN_ONCE = B.ARArm.decode, B.run_once


@torch.no_grad()
def ar_decode(self, rv, built, cache, h_last, clk):
    """ARArm.decode with the forced lead tokens fed before the decode clock (patch 3)."""
    clk.sync()
    w0, c0 = clk.now()
    nodes, st, lead = {built.start}, {}, []
    while len(lead) < self.max_new:
        al = built.allowed(nodes, st)
        if int(al.sum()) != 1 or int(al.nonzero()[0]) == B.EOS_ID:
            break
        lead.append(int(al.nonzero()[0]))
        nodes, st = built.step(nodes, st, lead[-1])
    if not lead:
        return _AR_DECODE(self, rv, built, cache, h_last, clk)
    cache.last_logits = B.K.forward_chunk(self.model, cache, torch.tensor([lead], device=self.dev), "causal", True, "last")
    clk.sync()
    w1, c1 = clk.now()
    self.max_new -= len(lead)
    try:
        o = _AR_DECODE(self, rv, _From(built, nodes, st), cache, h_last, clk)
    finally:
        self.max_new += len(lead)
    resp = lead + o["response"]
    o.update({"response": resp, "text": self.tok.decode(resp), "forced": o["forced"] + len(lead),
              "_lead": (w1 - w0, c1 - c0)})
    return o


def run_once(arm, r, clk, timed=True):
    o = _RUN_ONCE(arm, r, clk, timed)
    ls, lc = o.pop("_lead", (0.0, 0.0))
    for k, d in (("decode_s", -ls), ("decode_cpu_s", -lc), ("prefill_s", ls), ("prefill_cpu_s", lc)):
        o[k] += d
    return o


def engine_head(rows, ar, arm):
    """{clock: AR / arm ratio of (engine forward cost + measured non-forward decode ms)} (patch 5).  The non-forward
    ms are PyTorch / Python times, so for a native port this is a lower bound of the head arm's advantage."""
    out = {}
    for k in rows[0][arm]["engine"]:
        num, den = ([r[n]["engine"][k]["ms"] + r[n]["decode_ms"] - r[n]["forward_ms"] for r in rows] for n in (ar, arm))
        out[k] = {"ratio": sum(num) / sum(den), "ci95": B.boot_ratio(num, den), "ar_ms": B.mean(num), "arm_ms": B.mean(den)}
    return out


def end_to_end(rows, ar, arm):
    """AR / arm ratio of prefill + decode ms per row (cold prompt: the whole prompt is prefilled per request)."""
    num, den = ([r[n]["prefill_ms"] + r[n]["decode_ms"] for r in rows] for n in (ar, arm))
    return {"ratio": sum(num) / sum(den), "ci95": B.boot_ratio(num, den), "ar_ms": B.mean(num), "arm_ms": B.mean(den)}


def _finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return {k: _finite(v) for k, v in x.items()} if isinstance(x, dict) else [_finite(v) for v in x] \
        if isinstance(x, list) else x


def finish(out, ar_refs, log):
    """Patches 3-5 on the JSON r5_bench wrote: AR verification on fused chunks, engine + head and end-to-end ratios,
    strict JSON."""
    j = json.load(open(out))
    summ, rows = j["summary"], j["rows"]
    kinds = {n: d.get("kind", "diff") for n, d in summ["arms"].items()}
    ars = [n for n, k in kinds.items() if k == "ar"]
    summ["ar_lead_fused"] = True
    for nm, f in ar_refs:
        ref = {x["id"]: x for x in json.load(open(f if os.path.isabs(f) else os.path.join(HERE, f)))["rows"]}
        v = {"file": f, "rows": 0, "text_equal": 0, "forwards_equal": 0, "chunks_equal": 0, "mismatch_ids": []}
        for ro in rows:
            x, rr = ro[nm], ref.get(ro["id"])
            if rr is None:
                continue
            v["rows"] += 1
            v["text_equal"] += x["text"] == rr["text"]
            v["chunks_equal"] += rr["chunks"][1:] == x["chunks"]          # chunks[0] = the prefill (+ forced lead)
            v["forwards_equal"] += len(rr["chunks"]) - 1 == x["forwards"]
            v["mismatch_ids"] += [ro["id"]] * (x["text"] != rr["text"])
        summ["verification"][nm] = v
    for n, k in kinds.items():
        if k == "ar" or not ars:
            continue
        sp = summ[n].setdefault("speedup_vs_" + ars[0], {})
        sp["engine_head"], sp["prefill_decode_ms"] = engine_head(rows, ars[0], n), end_to_end(rows, ars[0], n)
        d, e, h = sp.get("decode_ms", {}), sp["prefill_decode_ms"], sp["engine_head"]["t1b/cpu"]
        log(f"[{summ['tag']}] {n} vs {ars[0]} (AR lead fused): decode {d.get('ratio', float('nan')):.2f}x; prefill + decode "
            f"{e['ratio']:.2f}x [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}] ({e['ar_ms']:.1f} vs {e['arm_ms']:.1f} ms); engine + "
            f"head t1b/cpu {h['ratio']:.2f}x [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}] ({h['ar_ms']:.1f} vs {h['arm_ms']:.1f} ms)")
    for nm, v in summ["verification"].items():
        log(f"[{summ['tag']}] verify {nm}: text {v['text_equal']}/{v['rows']} forwards {v['forwards_equal']}/{v['rows']}")
    json.dump(_finite(j), open(out, "w"), indent=1, ensure_ascii=False, allow_nan=False)
    return j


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
    B.prompt_prefill, B.DiffArm, B.ARArm.decode, B.run_once = prompt_prefill, R6Arm, ar_decode, run_once
    ar_refs = []                                                     # AR refs: verified in finish() on fused chunks
    for i in [i for i, x in enumerate(argv) if x == "--ref"][::-1]:
        if argv[i + 1].startswith("car_"):
            ar_refs.append(tuple(argv[i + 1].split("=", 1)))
            del argv[i:i + 2]
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        link = os.path.join(out_dir, "engine_timing.json")
        if not os.path.exists(link):
            os.symlink(os.path.join(HERE, "engine_timing.json"), link)
        B.HERE = out_dir
    out = tag and os.path.join(B.HERE, f"r5_bench_{tag}.json")
    assert not (out and os.path.exists(out)), f"{out} exists: bench files are never overwritten, use a new --tag"
    sys.argv = ["r5_bench.py"] + argv
    try:
        B.main()
    except TypeError:                              # patch 4: the JSON is written before the line that cannot format None
        if not (out and os.path.exists(out)):
            raise
    if out and os.path.exists(out):
        from diffusion import log_progress
        log = (lambda m: print(m, flush=True)) if "--no-log" in argv else (lambda m: print(log_progress(m, tag="r6:bench"), flush=True))
        return finish(out, ar_refs, log)


if __name__ == "__main__":
    main(sys.argv[1:])
