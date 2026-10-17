"""Round 5 task D: FAIR, HARDWARE-DEPENDENT per-row decode-latency harness (constrained AR vs diffusion).

One process, one device per run (--device mps | cpu, --threads N), fp32, both models at the same depth (8 of the
needle3 ladder), batch 1 per row, torch.compile off unless --compile (recorded).  Rows: a FIXED list (default 64
rows evenly spaced by id over --rows-file: idx = i*N//n after sorting by id; the r3/r4 timing convention), or
--ids-file.  Decoders only ever see a PROMPT VIEW of a row (id, tools, prompt_ids): no gold reaches them.

Per row, per arm, per rep (arm order rotated every rep, interleaved on the same row):
  build    per-row automaton / constraint construction (AR: RowConstraints + CNFA over the per-environment GInfo;
           diffusion: Grammar4(s) for (tools, query, opts), cache cleared first).  Timed, reported separately.
  prefill  IDENTICAL code for both arms: one causal forward over BOS+prompt into a fresh KVCache (capacity
           prompt+200, logits at the last position, final hidden of the last position kept for the length head),
           device-synchronised.  Reported separately (it is the same work for both arms; models differ only in
           weights).  NOT part of the decode latency.
  decode   timed from after the prefill to the final token ids on the host (device-synchronised):
    AR   (r4_constrained_ar semantics, cfg copy_range by default): token NFA with the copy + range constraints;
         a position with exactly one allowed token costs no forward (forced); forced tokens are appended to the
         pending chunk and the whole chunk (forced run + previously decided token) is fed in ONE forward
         (jump-forward), logits at the last position only; the first decision uses the prefill logits when no
         forced token precedes it.  Forward = forward_chunk + logits->host; grammar = cn.allowed/cn.step.
    diff length head on the prefill hidden (diffusion-only work, inside decode), decoder construction (pinned
         forced positions), then while not done: the decoder's requested canvases (1 = plain plan / fill forward;
         k > 1 = BATCHED reranking forward of k candidate canvases, same length) run as ONE prefix-cached block
         forward (kvcache.diffusion_step_cached, bidirectional block, commit=False; the prompt cache is replicated
         to batch k once per row, timed inside decode and reported as expand ms), MASK logit -> -inf,
         log_softmax on the device, -> host; then decoder.update (Viterbi / commits = grammar ms).
  Clocks: wall (perf_counter, the latency) and process CPU time (all threads summed; at 1 thread the contention-
  robust view).  Per-row latency = median over reps; summary = mean over rows of the per-row medians, with a
  paired bootstrap 95% CI (rows resampled, seed 0, B=10000) of AR / diffusion.
  Warm-up: one untimed pass over ALL rows and arms (every canvas/chunk shape seen once; on MPS this absorbs
  kernel/graph compilation) + --warmup-rows extra untimed rows; never timed.  Texts must be identical across reps
  (checked, reported as rep_mismatch).

Engine-calibrated column (r3_cost.c_of over engine_timing.json C(k), runs t1b/cpu, t2/wall_p10, t4native/wall), on
the SAME rows and the decode traces of this run:  AR = sum over its decode chunks of C(chunk);  diffusion = sum
over forwards of C(batch x L) (a batched rerank forward is costed as its total positions: the engine cost is
~linear in positions), plus the full-logits variants C'(L) = C(L) + (L-1) h p (h = 0.069 / 0.17, p = (C(56)-C(18))/38)
for the diffusion forwards.  Prefill excluded both sides, grammar native (~0) both sides.

Diffusion decoder plug-in (for r5_decode.py): --diff-decoder MODULE:FUNC with --diff-cfg JSON.
    FUNC(model, lh, tok, cfg: dict, S: int) -> make(row_view: dict, h_last: Tensor (1, d) on device) -> decoder
  decoder:  .done (bool)   .L_b (int, plan canvas length)   .forwards / .positions (ints, its own accounting)
            .requests() -> list[list[int]]  canvases for the next forward (all the same length; len > 1 = batched)
                       (or .canvas() -> list[int] for a single canvas)
            .update(lps)  lps = list of (L, V) float32 CPU log-prob tensors in request order (MASK = -inf)
                       (if the decoder has .canvas and not .requests, update receives the single tensor)
            .result() -> (response_ids, text)
  Built-in: --diff-decoder r4 (r4_decode.make_decoder; --diff-cfg keys: layout, fill, score, len_mode, len_q,
  len_margin, L_fixed, max_calls, and any r4_decode.Opts field; default = the round-4 primary flags).

Verification: --ref ARM=EVAL_JSON (repeatable) compares, per row of the fixed list, the decoded text (and the forward
count; for AR also the decode chunk list = eval chunks[1:] plus the forced lead chunk0 - prompt_len) with the
accuracy-eval file.

usage (CPU verification on the round-4 primary files):
  .venv-torch/bin/python experiments/diffsan/r5_bench.py --device cpu --threads 1 --tag r5d_verify_cpu1 \
      --rows-file data_dl/diffsan/heldout_fresh.jsonl --steps 1,2 \
      --ref car_copy_range=eval_r4e_car_fresh_copy_range_SNone.json \
      --ref diff_S1=eval_r4_r4e_primary_fresh_S1.json --ref diff_S2=eval_r4_r4e_primary_fresh_S2.json
Writes r5_bench_<tag>.json (summary + per row), results.jsonl (kind r5_bench), progress.log [r5:<log-tag>].
  r5_bench.py --report r5_bench_A.json r5_bench_B.json ...   markdown table + cross-run text identity (first file =
                                                           reference, e.g. the CPU run vs the MPS run)
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import random
import statistics
import subprocess
import time

import torch
from torch.nn import functional as F

import data as D
import constrained as CD
import kvcache as K
import r4_constrained_ar as RA
import r4_constraints as RC
import r4_decode as R4
from common import load_model, append_result, HERE
from diffusion import log_progress, EOS_ID, BOS_ID, IM_END_ID, MASK_ID
from evaluate import score
from r2e_constrained_ar import NFA
from r3_common import load_r3, choose_len
from r3_cost import c_of

NEG = float("-inf")
ENGINE_RUNS = (("t1b", "cpu"), ("t2", "wall_p10"), ("t4native", "wall"))
CAP_EXTRA = 200                              # KV capacity beyond the prompt (both arms)


# ----------------------------------------------------------------------------- device / clocks
class Clock:
    def __init__(self, dev):
        self.dev = dev

    def sync(self):
        if self.dev.type == "mps":
            torch.mps.synchronize()
        elif self.dev.type == "cuda":
            torch.cuda.synchronize()

    def now(self):
        return time.perf_counter(), time.process_time()


def host_info(dev):
    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "device": str(dev), "threads": torch.get_num_threads()}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                     text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return info


# ----------------------------------------------------------------------------- rows
def load_rows(path, tok):
    out = []
    for line in open(path):
        r = json.loads(line)
        key = "gold_calls" if "gold_calls" in r else "calls"
        prompt = D.render_prompt(r["tools"], r["query"], r.get("system"))
        target = D.render_target(r[key])
        out.append({"id": r["id"], "meta": r.get("meta", {}), "calls": r[key], "tools": r["tools"],
                    "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target), "target": target})
    return out


def select_rows(rows, n, ids_file=None):
    if ids_file:
        ids = json.load(open(ids_file))
        ids = ids["ids"] if isinstance(ids, dict) else ids
        by = {r["id"]: r for r in rows}
        return [by[i] for i in ids]
    rows = sorted(rows, key=lambda r: r["id"])
    N = len(rows)
    n = min(n, N)
    return [rows[i * N // n] for i in range(n)]


def prompt_view(r):
    """What a decoder may see: no gold."""
    return {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}


# ----------------------------------------------------------------------------- shared prefill
@torch.no_grad()
def prompt_prefill(model, prompt_ids, depth, dev):
    """BOS+prompt, causal, fresh cache; returns (cache, h_last (1, d) final-norm input of the last position)."""
    cap, orig = {}, model.unembed

    def grab(h):
        cap["h"] = h
        return orig(h)
    seq = torch.tensor([[BOS_ID] + list(prompt_ids)], device=dev)
    model.unembed = grab
    try:
        cache, _ = K.prefill(model, seq, depth, seq.shape[1] + CAP_EXTRA, logits="last")
    finally:
        model.unembed = orig
    return cache, cap["h"][:, -1]


def expand_cache(cache, B):
    """Replicate a batch-1 prompt cache to batch B (real copies: the block forward scratch-writes K/V)."""
    c = object.__new__(K.KVCache)
    c.__dict__.update(cache.__dict__)
    c.B = B
    c.K = {l: t.repeat(B, 1, 1, 1) for l, t in cache.K.items()}
    c.V = {l: t.repeat(B, 1, 1, 1) for l, t in cache.V.items()}
    c.raw_tail = {l: [t.repeat(B, 1, 1) for t in ts] for l, ts in cache.raw_tail.items()}
    c.tok_tail = cache.tok_tail.repeat(B, 1)
    c.eng_tail = {s: t.repeat(B, 1, 1) for s, t in cache.eng_tail.items()}
    c.last_logits = cache.last_logits.repeat(B, 1)
    return c


# ----------------------------------------------------------------------------- AR arm
class ARArm:
    kind = "ar"

    def __init__(self, name, model, tok, vocab, cfg, dev, depth, max_new=56, max_calls=2, m_str=16, m_num=6):
        self.name, self.model, self.tok, self.vocab, self.cfg, self.dev = name, model, tok, vocab, cfg, dev
        self.depth, self.max_new, self.max_calls, self.m_str, self.m_num = depth, max_new, max_calls, m_str, m_num
        self.opts, vr = RA.parse_cfg(cfg)
        assert not vr, "violation-refusal (+vr) is a decision rule, not part of the timing comparator"
        self.gis = {}

    def describe(self):
        return {"kind": "ar", "cfg": self.cfg, "opts": dict(self.opts.__dict__), "max_new": self.max_new,
                "max_calls": self.max_calls, "m_str": self.m_str, "m_num": self.m_num, "jump_forward": True}

    def gi_of(self, tools):
        """Per tool list (= per environment) automaton: precomputed once, not charged to rows (as in r4e_timing)."""
        k = json.dumps(tools, sort_keys=True)
        if k not in self.gis:
            self.gis[k] = RA.GInfo(NFA(CD.get_grammar(tools, self.tok, max_calls=self.max_calls, m_str=self.m_str,
                                                      m_num=self.m_num, distinct=True, slot_pad=False, merges=True)))
        return self.gis[k]

    def build(self, rv):
        rc = None
        if self.cfg != "base":
            rc = RC.RowConstraints(rv["tools"], RC.query_of_prompt(rv["prompt_ids"], self.tok), self.tok, self.vocab,
                                   self.opts, m_str=self.m_str, m_num=self.m_num)
        return RA.CNFA(self.gi_of(rv["tools"]), rc)

    @torch.no_grad()
    def decode(self, rv, built, cache, h_last, clk):
        """r4_constrained_ar.decode_row (vr=None) with the prompt prefill split off and device-aware forwards."""
        cn, model, dev = built, self.model, self.dev
        tm = {"forward": 0.0, "grammar": 0.0, "fwd_shapes": []}
        pending, out = [], []
        nodes, st = {cn.start}, {}
        lg = None
        n_forced = 0
        while len(out) < self.max_new:
            t0 = time.perf_counter()
            allowed = cn.allowed(nodes, st)
            n_allowed = int(allowed.sum())
            tm["grammar"] += time.perf_counter() - t0
            assert n_allowed > 0
            if n_allowed == 1:
                t = int(allowed.nonzero()[0])
                n_forced += 1
            else:
                t0 = time.perf_counter()
                if pending:
                    lgd = K.forward_chunk(model, cache, torch.tensor([pending], device=dev), "causal", True, "last")[0]
                    tm["fwd_shapes"].append([1, len(pending)])
                    pending = []
                else:                                    # first decision straight after the prefill
                    lgd = cache.last_logits[0]
                lg = lgd.float().cpu()
                tm["forward"] += time.perf_counter() - t0
                t1 = time.perf_counter()
                t = int(lg.masked_fill(~allowed, NEG).argmax())
                tm["grammar"] += time.perf_counter() - t1
            t0 = time.perf_counter()
            nodes, st = cn.step(nodes, st, t)
            tm["grammar"] += time.perf_counter() - t0
            if t == EOS_ID:
                break
            out.append(t)
            pending.append(t)
        resp = []
        for t in out:
            if t in (EOS_ID, IM_END_ID):
                break
            resp.append(t)
        return {"response": resp, "text": self.tok.decode(resp), "forwards": len(tm["fwd_shapes"]),
                "positions": sum(b * L for b, L in tm["fwd_shapes"]), "forced": n_forced,
                "chunks": [L for _, L in tm["fwd_shapes"]], "fwd_shapes": tm["fwd_shapes"],
                "forward_s": tm["forward"], "grammar_s": tm["grammar"], "expand_s": 0.0}

    def block(self, o):
        return o["response"] + [EOS_ID]


# ----------------------------------------------------------------------------- diffusion arm
class _Single:
    """Adapter: a decoder with .canvas()/.update(lp) seen through the requests()/update(list) protocol."""

    def __init__(self, d):
        self.d = d

    def __getattr__(self, k):
        return getattr(self.d, k)

    @property
    def done(self):
        return self.d.done

    def requests(self):
        return [self.d.canvas()]

    def update(self, lps):
        assert len(lps) == 1
        self.d.update(lps[0])


R4_DEFAULT = {"layout": "pad", "fill": "slot", "score": "sum", "len_mode": "head", "len_q": 0.9, "len_margin": 0,
              "L_fixed": 56, "max_calls": 2}


def r4_factory(model, lh, tok, cfg, S):
    """Built-in: the round-4 decoder (r4_decode.make_decoder), default = the round-4 primary flags."""
    c = dict(R4_DEFAULT, **(cfg or {}))
    opt_fields = set(R4.Opts.__dataclass_fields__)
    opts = R4.Opts(**{k: v for k, v in c.items() if k in opt_fields and k != "layout"},
                   layout="contig" if c["layout"] == "hybrid" else c["layout"])
    assert c["len_mode"] in ("head", "exact", "fixed"), "oracle length uses gold: not allowed in the timing harness"

    def build(rv):
        R4._G4.clear()
        q = R4.query_of_prompt(rv["prompt_ids"], tok)
        return R4.grammars_for(rv["tools"], q, tok, opts.with_(max_calls=c["max_calls"]), c["layout"])

    def make(rv, h_last):
        if c["len_mode"] in ("head", "exact"):
            ll = lh(h_last).float().cpu()
            L = int(choose_len(ll, c["len_q"], margin=c["len_margin"])[0])
            if c["len_mode"] == "exact":
                L = (int(ll.argmax(-1).clamp(5, ll.shape[-1] - 1)[0]), L)
        else:
            L = c["L_fixed"]
        return _Single(R4.make_decoder(rv, L, S, tok, opts, c["layout"], c["fill"], c["score"], c["max_calls"]))
    make.build = build
    make.describe = {"decoder": "r4", **c, "opts": dict(opts.__dict__)}
    return make


class DiffArm:
    kind = "diff"

    def __init__(self, name, model, lh, tok, factory_spec, cfg, S, dev, depth):
        self.name, self.model, self.lh, self.tok, self.S, self.dev, self.depth = name, model, lh, tok, S, dev, depth
        if factory_spec == "r4":
            fac = r4_factory
        else:
            mod, fn = factory_spec.split(":")
            fac = getattr(importlib.import_module(mod), fn)
        self.spec = factory_spec
        self.make = fac(model, lh, tok, cfg, S)
        self.cfg = cfg

    def describe(self):
        d = getattr(self.make, "describe", None)
        return {"kind": "diff", "decoder": self.spec, "S": self.S, "cfg": self.cfg,
                **({"resolved": d} if d else {})}

    def build(self, rv):
        b = getattr(self.make, "build", None)
        return b(rv) if b else None

    @torch.no_grad()
    def decode(self, rv, built, cache, h_last, clk):
        model, dev = self.model, self.dev
        tm = {"forward": 0.0, "grammar": 0.0, "expand": 0.0, "fwd_shapes": []}
        caches = {1: cache}
        t0 = time.perf_counter()
        d = self.make(rv, h_last)
        if not hasattr(d, "requests"):
            d = _Single(d)
        tm["grammar"] += time.perf_counter() - t0
        while not d.done:
            t0 = time.perf_counter()
            reqs = d.requests()
            tm["grammar"] += time.perf_counter() - t0
            assert reqs and len({len(c) for c in reqs}) == 1, "one forward = canvases of one length"
            B, L = len(reqs), len(reqs[0])
            t0 = time.perf_counter()
            if B not in caches:
                caches[B] = expand_cache(cache, B)
                clk.sync()
                tm["expand"] += time.perf_counter() - t0
                t0 = time.perf_counter()
            pred = K.diffusion_step_cached(model, caches[B], torch.tensor(reqs, device=dev))
            pred[..., MASK_ID] = NEG
            lp = F.log_softmax(pred, -1).cpu()
            tm["forward"] += time.perf_counter() - t0
            tm["fwd_shapes"].append([B, L])
            t0 = time.perf_counter()
            d.update([lp[i] for i in range(B)])
            tm["grammar"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        resp, text = d.result()
        tm["grammar"] += time.perf_counter() - t0
        return {"response": resp, "text": text, "forwards": len(tm["fwd_shapes"]),
                "positions": sum(b * L for b, L in tm["fwd_shapes"]), "fwd_shapes": tm["fwd_shapes"],
                "dec_forwards": getattr(d, "forwards", None), "dec_positions": getattr(d, "positions", None),
                "L_b": getattr(d, "L_b", None), "L_fill": getattr(d, "L", None),
                "forward_s": tm["forward"], "grammar_s": tm["grammar"], "expand_s": tm["expand"]}

    def block(self, o):
        return self.tok.encode(o["text"] + D.IM_END) + [EOS_ID]


# ----------------------------------------------------------------------------- one timed call
def run_once(arm, r, clk, timed=True):
    rv = prompt_view(r)
    w0, c0 = clk.now()
    built = arm.build(rv)
    w1, c1 = clk.now()
    clk.sync()
    p0w, p0c = clk.now()
    cache, h_last = prompt_prefill(arm.model, rv["prompt_ids"], arm.depth, arm.dev)
    clk.sync()
    p1w, p1c = clk.now()
    o = arm.decode(rv, built, cache, h_last, clk)
    clk.sync()
    d1w, d1c = clk.now()
    o.update({"build_s": w1 - w0, "build_cpu_s": c1 - c0, "prefill_s": p1w - p0w, "prefill_cpu_s": p1c - p0c,
              "decode_s": d1w - p1w, "decode_cpu_s": d1c - p1c})
    return o


# ----------------------------------------------------------------------------- engine cost
def engine_costs(o, kind):
    ET = json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"]
    out = {}
    for run, clock in ENGINE_RUNS:
        C = c_of(ET[run][clock]["costs"]["C_ms"])
        p = (C(56) - C(18)) / 38.0
        e = {"ms": sum(C(b * L) for b, L in o["fwd_shapes"])}
        if kind == "diff":
            for h, nm in ((0.069, "ms_fl20"), (0.17, "ms_fl8")):
                e[nm] = sum(C(b * L) + b * (L - 1) * h * p for b, L in o["fwd_shapes"])
        out[f"{run}/{clock}"] = e
    return out


# ----------------------------------------------------------------------------- stats
def boot_ratio(num, den, B=10000, seed=0):
    """paired bootstrap over rows of mean(num)/mean(den)."""
    rng = random.Random(seed)
    n = len(num)
    rs = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        rs.append(sum(num[i] for i in idx) / d if d else float("inf"))
    rs.sort()
    return [rs[int(0.025 * B)], rs[int(0.975 * B) - 1]]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


# ----------------------------------------------------------------------------- report
def report(files):
    """Markdown table over several r5_bench_*.json runs + cross-run text identity per arm."""
    runs = [json.load(open(f if os.path.isabs(f) else os.path.join(HERE, f))) for f in files]
    print("| run | device / threads | compile | arm | exact | fwd/row | pos/row | decode ms/row (p50 / p90) | forward | "
          "grammar | expand | build | prefill | measured speedup vs AR [95% CI] | engine t1b/cpu | t2/wall_p10 | "
          "t4native/wall |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in runs:
        s = d["summary"]
        arms = list(s["arms"])
        ar = next((n for n in arms if s["arms"][n]["kind"] == "ar"), None)
        for n in arms:
            x = s[n]
            sp = x.get(f"speedup_vs_{ar}") if ar else None
            ms = f"{sp['decode_ms']['ratio']:.2f}x [{sp['decode_ms']['ci95'][0]:.2f}, {sp['decode_ms']['ci95'][1]:.2f}]" \
                if sp else "–"
            eng = []
            for k in ("t1b/cpu", "t2/wall_p10", "t4native/wall"):
                e = x["engine"][k]
                eng.append(f"{e['ms']:.1f} ms" + (f" ({sp['engine'][k]['ratio']:.2f}x)" if sp else ""))
            print(f"| {s['tag']} | {s['device']} / {s['threads']} | {s['compile']} | {n} | {x['exact']:.3f} | "
                  f"{x['fwd_row']:.2f} | {x['pos_row']:.1f} | {x['decode_ms_row']:.1f} ({x['decode_ms_p50']:.1f} / "
                  f"{x['decode_ms_p90']:.1f}) | {x['forward_ms_row']:.1f} | {x['grammar_ms_row']:.1f} | "
                  f"{x['expand_ms_row']:.1f} | {x['build_ms_row']:.1f} | {x['prefill_ms_row']:.1f} | {ms} | "
                  + " | ".join(eng) + " |")
    if len(runs) > 1:
        base = runs[0]
        bt = {n: {r["id"]: r[n]["text"] for r in base["rows"]} for n in base["summary"]["arms"]}
        for d in runs[1:]:
            for n in d["summary"]["arms"]:
                if n not in bt:
                    continue
                same = sum(bt[n].get(r["id"]) == r[n]["text"] for r in d["rows"])
                print(f"texts {n}: {d['summary']['tag']} vs {base['summary']['tag']}: {same}/{len(d['rows'])} identical")
    for d in runs:
        for n, v in d["summary"].get("verification", {}).items():
            print(f"verify {d['summary']['tag']} {n} vs {os.path.basename(v['file'])}: text {v['text_equal']}/{v['rows']}"
                  f" forwards {v['forwards_equal']}/{v['rows']}" +
                  (f" chunks {v['chunks_equal']}/{v['rows']}" if "chunks_equal" in v else ""))


# ----------------------------------------------------------------------------- main
def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        return report(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rows-file", default=os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                                        "data_dl", "diffsan", "heldout_fresh.jsonl"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ids-file", default=None, help="json list of row ids (or {'ids': [...]}) = the fixed row list")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--ar-cfg", default="copy_range", help="r4_constrained_ar cfg; '' = no AR arm")
    ap.add_argument("--diff-ckpt", default="ckpt/r4_diff8_pad_s2739.pt")
    ap.add_argument("--diff-decoder", default="r4", help="'r4' or MODULE:FUNC (module doc)")
    ap.add_argument("--diff-cfg", default="{}", help="JSON dict passed to the decoder factory")
    ap.add_argument("--diff-name", default="diff", help="arm name prefix: <name>_S<S>")
    ap.add_argument("--steps", default="1,2", help="diffusion S values ('' = no diffusion arm)")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--max-calls", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup-pass", type=int, default=1, help="untimed passes over all rows x arms")
    ap.add_argument("--warmup-rows", type=int, default=2, help="extra untimed rows before timing")
    ap.add_argument("--compile", action="store_true", help="torch.compile kvcache.forward_chunk (both arms)")
    ap.add_argument("--ref", action="append", default=[], help="ARM=EVAL_JSON accuracy-eval file to reproduce")
    ap.add_argument("--limit", type=int, default=0, help="first K rows of the fixed list (smoke)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="r5:D-bench")
    ap.add_argument("--no-log", action="store_true", help="smoke: no progress.log / results.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    clk = Clock(dev)
    log = (lambda m: print(m, flush=True)) if a.no_log else \
        (lambda m: print(log_progress(m, tag=a.log_tag), flush=True))  # noqa: E731
    def res(p):                                 # relative paths: cwd first, then the experiment directory
        return p if not p or os.path.isabs(p) or not os.path.exists(p) else os.path.abspath(p)
    a.rows_file, a.ids_file, a.ar_ckpt, a.diff_ckpt = map(res, (a.rows_file, a.ids_file, a.ar_ckpt, a.diff_ckpt))
    a.ref = [n + "=" + res(f) for n, f in (x.split("=", 1) for x in a.ref)]
    os.chdir(HERE)
    if a.compile:
        K.forward_chunk = torch.compile(K.forward_chunk, dynamic=True)
    tok = D.Tokenizer()
    vocab = CD.get_vocab(tok)
    rows_all = load_rows(a.rows_file, tok)
    rows = select_rows(rows_all, a.n, a.ids_file)
    if a.limit:
        rows = rows[:a.limit]
    depth = None if a.depth >= 20 else a.depth

    arms = []
    if a.ar_cfg:
        am = load_model(a.engram_mode, dev, a.ar_ckpt)
        am.eval()
        arms.append(ARArm(f"car_{a.ar_cfg}", am, tok, vocab, a.ar_cfg, dev, depth, a.max_new, a.max_calls))
    if a.steps:
        dm, lh, _ = load_r3(a.diff_ckpt, dev, a.engram_mode)
        dm.eval()
        cfg = json.loads(a.diff_cfg)
        for S in [int(s) for s in a.steps.split(",")]:
            arms.append(DiffArm(f"{a.diff_name}_S{S}", dm, lh, tok, a.diff_decoder, cfg, S, dev, depth))
    names = [x.name for x in arms]
    load0 = os.getloadavg()
    log(f"[{a.tag}] r5 bench device={a.device} threads={torch.get_num_threads()} compile={a.compile} rows={len(rows)} "
        f"of {os.path.basename(a.rows_file)} reps={a.reps} warmup_pass={a.warmup_pass} arms={names} "
        f"ar={a.ar_ckpt} diff={a.diff_ckpt} decoder={a.diff_decoder} cfg={a.diff_cfg} depth={a.depth} fp32 "
        f"loadavg {tuple(round(x, 1) for x in load0)}")

    # warm-up (untimed): all rows x arms, plus extra rows
    w0 = time.time()
    for _ in range(a.warmup_pass):
        for r in rows:
            for arm in arms:
                run_once(arm, r, clk)
    for r in rows[:a.warmup_rows]:
        for arm in arms:
            run_once(arm, r, clk)
    warm_s = time.time() - w0
    if dev.type == "mps":
        torch.mps.empty_cache()

    per = []
    t_start = time.time()
    for ri, r in enumerate(rows):
        d = {"id": r["id"], "prompt_len": len(r["prompt_ids"]) + 1, "arms": {n: [] for n in names}}
        for rep in range(a.reps):
            k = rep % len(arms)
            for arm in arms[k:] + arms[:k]:
                d["arms"][arm.name].append(run_once(arm, r, clk))
        per.append(d)
    time_s = time.time() - t_start
    load1 = os.getloadavg()

    # per row / arm aggregation
    rowout = []
    for r, d in zip(rows, per):
        ro = {"id": r["id"], "prompt_len": d["prompt_len"]}
        for arm in arms:
            reps = d["arms"][arm.name]
            o0 = reps[0]
            texts = {o["text"] for o in reps}
            med = lambda k: statistics.median(o[k] for o in reps)  # noqa: E731
            x = {"text": o0["text"], "response": o0["response"], "forwards": o0["forwards"],
                 "positions": o0["positions"], "fwd_shapes": o0["fwd_shapes"], "rep_mismatch": len(texts) > 1,
                 "decode_ms": 1e3 * med("decode_s"), "decode_ms_min": 1e3 * min(o["decode_s"] for o in reps),
                 "decode_cpu_ms": 1e3 * med("decode_cpu_s"), "forward_ms": 1e3 * med("forward_s"),
                 "grammar_ms": 1e3 * med("grammar_s"), "expand_ms": 1e3 * med("expand_s"),
                 "other_ms": 1e3 * statistics.median(o["decode_s"] - o["forward_s"] - o["grammar_s"] - o["expand_s"]
                                                     for o in reps),
                 "prefill_ms": 1e3 * med("prefill_s"), "prefill_cpu_ms": 1e3 * med("prefill_cpu_s"),
                 "build_ms": 1e3 * med("build_s"),
                 "decode_ms_reps": [round(1e3 * o["decode_s"], 3) for o in reps],
                 "engine": engine_costs(o0, arm.kind)}
            for k in ("chunks", "forced", "L_b", "L_fill", "dec_forwards", "dec_positions"):
                if k in o0:
                    x[k] = o0[k]
            ro[arm.name] = x
        rowout.append(ro)

    summ = {"tag": a.tag, "device": a.device, "threads": torch.get_num_threads(), "compile": a.compile,
            "dtype": "float32", "depth": a.depth, "rows": len(rows), "rows_file": a.rows_file,
            "row_ids": [r["id"] for r in rows], "reps": a.reps, "warmup_pass": a.warmup_pass,
            "warmup_rows": a.warmup_rows, "warmup_s": warm_s, "timed_s": time_s, "loadavg_start": load0,
            "loadavg_end": load1, "host": host_info(dev), "ar_ckpt": a.ar_ckpt, "diff_ckpt": a.diff_ckpt,
            "arms": {arm.name: arm.describe() for arm in arms}}
    for arm in arms:
        xs = [ro[arm.name] for ro in rowout]
        res, pr = score(rows, [(x["response"], arm.block(x)) for x in xs], tok, 56)
        for x, p in zip(xs, pr):
            x["exact"] = bool(p["exact"])
        s = {"exact": res["exact"], "names": res["names"], "parse_fail": res["parse_fail"],
             "fwd_row": mean([x["forwards"] for x in xs]), "pos_row": mean([x["positions"] for x in xs]),
             "zero_fwd_rows": sum(x["forwards"] == 0 for x in xs),
             "rep_mismatch_rows": sum(x["rep_mismatch"] for x in xs)}
        for k in ("decode_ms", "decode_ms_min", "decode_cpu_ms", "forward_ms", "grammar_ms", "expand_ms", "other_ms",
                  "prefill_ms", "prefill_cpu_ms", "build_ms"):
            s[k + "_row"] = mean([x[k] for x in xs])
        s["decode_ms_p50"] = pct([x["decode_ms"] for x in xs], 0.5)
        s["decode_ms_p90"] = pct([x["decode_ms"] for x in xs], 0.9)
        s["ms_per_forward"] = (sum(x["forward_ms"] for x in xs) / max(1, sum(x["forwards"] for x in xs)))
        s["decode_incl_build_ms_row"] = s["decode_ms_row"] + s["build_ms_row"]
        s["engine"] = {k: {m: mean([x["engine"][k][m] for x in xs]) for m in xs[0]["engine"][k]}
                       for k in xs[0]["engine"]}
        if arm.kind == "diff":
            s["L_b_mean"] = mean([x.get("L_b") or 0 for x in xs])
        summ[arm.name] = s
    ars = [x for x in arms if x.kind == "ar"]
    if ars:
        ar = ars[0].name
        for arm in arms:
            if arm.kind != "diff":
                continue
            s, A = summ[arm.name], summ[ar]
            num = lambda k: [ro[ar][k] for ro in rowout]  # noqa: E731
            den = lambda k: [ro[arm.name][k] for ro in rowout]  # noqa: E731
            sp = {}
            for k in ("decode_ms", "decode_cpu_ms", "forward_ms"):
                sp[k] = {"ratio": A[k + "_row"] / s[k + "_row"] if s[k + "_row"] else None,
                         "ci95": boot_ratio(num(k), den(k))}
            nb = [ro[ar]["decode_ms"] + ro[ar]["build_ms"] for ro in rowout]
            db = [ro[arm.name]["decode_ms"] + ro[arm.name]["build_ms"] for ro in rowout]
            sp["decode_incl_build_ms"] = {"ratio": sum(nb) / sum(db), "ci95": boot_ratio(nb, db)}
            pos = [ro[arm.name]["decode_ms"] for ro in rowout if ro[arm.name]["forwards"] > 0]
            sp["rows_with_forward"] = len(pos)
            sp["engine"] = {}
            for k in s["engine"]:
                e = {"ratio": A["engine"][k]["ms"] / s["engine"][k]["ms"] if s["engine"][k]["ms"] else None,
                     "ci95": boot_ratio([ro[ar]["engine"][k]["ms"] for ro in rowout],
                                        [ro[arm.name]["engine"][k]["ms"] for ro in rowout])}
                for fl in ("ms_fl20", "ms_fl8"):
                    e["ratio_" + fl[3:]] = A["engine"][k]["ms"] / s["engine"][k][fl] if s["engine"][k][fl] else None
                sp["engine"][k] = e
            s["speedup_vs_" + ar] = sp

    # verification against accuracy-eval files
    ver = {}
    for spec in a.ref:
        nm, f = spec.split("=", 1)
        assert nm in names, (nm, names)
        ref = {x["id"]: x for x in json.load(open(f if os.path.isabs(f) else os.path.join(HERE, f)))["rows"]}
        v = {"file": f, "rows": 0, "text_equal": 0, "forwards_equal": 0, "mismatch_ids": []}
        is_ar = next(x for x in arms if x.name == nm).kind == "ar"
        if is_ar:
            v["chunks_equal"] = 0
        for ro in rowout:
            x, rr = ro[nm], ref.get(ro["id"])
            if rr is None:
                continue
            v["rows"] += 1
            te = x["text"] == rr["text"]
            v["text_equal"] += te
            if is_ar:
                lead = rr["chunks"][0] - ro["prompt_len"]
                ref_ch = ([lead] if lead > 0 else []) + rr["chunks"][1:]
                v["chunks_equal"] += ref_ch == x["chunks"]
                v["forwards_equal"] += len(ref_ch) == x["forwards"]
            else:
                v["forwards_equal"] += rr["forwards"] == x["forwards"]
            if not te:
                v["mismatch_ids"].append(ro["id"])
        ver[nm] = v
    summ["verification"] = ver

    out = os.path.join(HERE, f"r5_bench_{a.tag}.json")
    json.dump({"summary": summ, "rows": rowout}, open(out, "w"), indent=1, ensure_ascii=False)
    if not a.no_log:
        append_result({"kind": "r5_bench", **{k: v for k, v in summ.items() if k != "row_ids"}})
    for arm in arms:
        s = summ[arm.name]
        e = s["engine"]["t1b/cpu"]["ms"]
        log(f"[{a.tag}] {arm.name}: exact {s['exact']:.3f} fwd/row {s['fwd_row']:.2f} pos/row {s['pos_row']:.1f} decode "
            f"{s['decode_ms_row']:.1f} ms/row (p50 {s['decode_ms_p50']:.1f} p90 {s['decode_ms_p90']:.1f}; cpu "
            f"{s['decode_cpu_ms_row']:.1f}) = fwd {s['forward_ms_row']:.1f} ({s['ms_per_forward']:.1f}/fwd) + grammar "
            f"{s['grammar_ms_row']:.1f} + expand {s['expand_ms_row']:.1f} + other {s['other_ms_row']:.1f}; build "
            f"{s['build_ms_row']:.1f}; prefill {s['prefill_ms_row']:.1f} ms; engine t1b/cpu {e:.1f} ms/row; "
            f"rep-mismatch {s['rep_mismatch_rows']}")
        sp = s.get("speedup_vs_" + (ars[0].name if ars else ""))
        if sp:
            log(f"[{a.tag}] {arm.name} vs {ars[0].name}: measured decode {sp['decode_ms']['ratio']:.2f}x "
                f"[{sp['decode_ms']['ci95'][0]:.2f}, {sp['decode_ms']['ci95'][1]:.2f}] (cpu-time "
                f"{sp['decode_cpu_ms']['ratio']:.2f}x, forward-only {sp['forward_ms']['ratio']:.2f}x, incl build "
                f"{sp['decode_incl_build_ms']['ratio']:.2f}x); engine " +
                ", ".join(f"{k} {v['ratio']:.2f}x [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] (fl {v['ratio_fl20']:.2f}/"
                          f"{v['ratio_fl8']:.2f})" for k, v in sp["engine"].items()))
    for nm, v in ver.items():
        log(f"[{a.tag}] verify {nm} vs {os.path.basename(v['file'])}: text {v['text_equal']}/{v['rows']} forwards "
            f"{v['forwards_equal']}/{v['rows']}" + (f" chunks {v['chunks_equal']}/{v['rows']}" if "chunks_equal" in v
                                                     else "") + (f" MISMATCH {v['mismatch_ids'][:8]}"
                                                                 if v["mismatch_ids"] else ""))
    log(f"[{a.tag}] wrote {os.path.basename(out)}; timed {time_s:.0f}s warm-up {warm_s:.0f}s loadavg "
        f"{tuple(round(x, 1) for x in load0)} -> {tuple(round(x, 1) for x in load1)}")


if __name__ == "__main__":
    main()
