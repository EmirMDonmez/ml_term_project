"""Fair AR-vs-block-diffusion timing harness (round 2, task B), batch 1, same engine (san_torch port).

Both decoders use a KV cache (kvcache.py), i.e. the comparison the round-1 speed.py lacked:

  prefill        prefill(BOS+prompt) -> cache + last-position logits           (shared by both)
  AR             greedy, L tokens: token 1 from the prefill logits, then L-1 decode_step()s
                 (1 position per forward vs the cached K/V); forced exactly L tokens (no stop)
  diffusion      S prefix-cached denoising forwards over the L response positions only
                 (bidirectional within the block, attending to the cached prompt), with the exact
                 confidence-unmask rule of diffusion.generate_diffusion (remask None | low_conf)

Every measurement: `--warmup` untimed runs, then `--reps` timed runs (perf_counter, device sync
before/after); reported as median / mean / std / min / max plus the raw list.  Measured units:
  prefill_ms                 prefill alone (fresh cache each rep)
  ar_decode_ms               the L-1 decode steps + L argmaxes, prefill done outside the timer
  ar_e2e_ms                  prefill + L-1 decode steps as one timed unit (fresh cache)
  diff_steps_ms[S]           S denoising steps (forward + selection), prefill outside the timer
  diff_e2e_ms[S]             prefill + S steps as one timed unit (fresh cache)
Derived (ratios of medians): speedup_e2e[S] = ar_e2e / diff_e2e ; speedup_decode[S] = ar_decode / diff_steps.
Optional --uncached: one full uncached diffusion forward over P+L (the round-1 per-step cost) and
one full forward over P (round-1 uncached AR step cost at this context), for reference only.

usage:
  .venv-torch/bin/python experiments/diffsan/bench_speed.py --device cpu --threads 2 --depth 8 \
      --ckpt-ar experiments/diffsan/ckpt/ar8.pt --ckpt-diff experiments/diffsan/ckpt/diff8_zero_masked.pt \
      --L 20,56 --steps 1,2,4,8,16,32 --reps 10 --warmup 3 --quantiles 0.1,0.5,0.9 --tag cpu_t2_8L
  (--check verifies, before timing, that the timed diffusion loop gives exactly the ids of
   kvcache.generate_diffusion_cached and that the timed AR loop gives the tokens of generate_ar_cached.)

Weights only change the VALUES, not the cost (same graph, dense ops, fixed L, no early stop),
so timing the base checkpoint is valid; --ckpt-ar/--ckpt-diff are accepted to time the exact models.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import load_model, build_examples  # noqa: E402
from diffusion import layout, build_attention_mask, _unmask_schedule, BOS_ID  # noqa: E402
from kvcache import (prefill, decode_step, diffusion_step_cached, generate_diffusion_cached,  # noqa: E402
                     generate_ar_cached, log_r2)


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


def stats(ts):
    ms = [t * 1e3 for t in ts]
    return {"median": statistics.median(ms), "mean": statistics.fmean(ms),
            "std": statistics.pstdev(ms) if len(ms) > 1 else 0.0, "min": min(ms), "max": max(ms),
            "n": len(ms), "raw": [round(x, 4) for x in ms]}


def timeit(fn, dev, warmup, reps, setup=None):
    """setup() runs untimed before every call and its result is passed to fn."""
    for _ in range(warmup):
        arg = setup() if setup else None
        sync(dev)
        fn(arg)
        sync(dev)
    ts, cs = [], []
    for _ in range(reps):
        arg = setup() if setup else None
        sync(dev)
        t0, c0 = time.perf_counter(), time.process_time()
        fn(arg)
        sync(dev)
        ts.append(time.perf_counter() - t0)
        cs.append(time.process_time() - c0)
    out = stats(ts)
    # r2 task D: process CPU time of the same reps (all threads summed).  With --threads 1 on a
    # loaded machine this is the contention-robust cost (wall time also counts time spent descheduled).
    out["cpu"] = stats(cs)
    return out


# ----------------------------------------------------------------------------- timed loops
@torch.no_grad()
def ar_decode(model, cache, lg, L):
    """L greedy tokens given the prefill logits: L argmaxes, L-1 decode steps (no host sync)."""
    toks = []
    tok = lg.argmax(-1)
    toks.append(tok)
    for _ in range(L - 1):
        lg = decode_step(model, cache, tok)
        tok = lg.argmax(-1)
        toks.append(tok)
    return torch.stack(toks, 1)


@torch.no_grad()
def diff_denoise(model, cache, x, resp, P, L, steps, remask=None):
    """generate_diffusion_cached's inner loop (identical rule, no trace / host syncs)."""
    cum = _unmask_schedule(L, steps)
    neg = torch.finfo(torch.float32).min
    mid = model.mask_id
    for s in range(steps):
        pred = diffusion_step_cached(model, cache, x[:, P:P + L], True)
        pred[..., mid] = neg
        c, t = torch.softmax(pred, dim=-1).max(-1)
        conf = torch.zeros(x.shape, dtype=c.dtype, device=x.device)
        tok = torch.zeros_like(x)
        conf[:, P:P + L], tok[:, P:P + L] = c, t
        if remask is None:
            cand = resp & (x == mid)
            k = cum[s] - (cum[s - 1] if s else 0)
            score = torch.where(cand, conf, torch.full_like(conf, -1.0))
            pick = torch.zeros_like(cand).scatter_(1, score.topk(k, dim=1).indices, True) & cand
            x = torch.where(pick, tok, x)
        else:
            score = torch.where(resp, conf, torch.full_like(conf, -1.0))
            keep = torch.zeros_like(resp).scatter_(1, score.topk(cum[s], dim=1).indices, True) & resp
            x = torch.where(keep, tok, torch.where(resp, torch.full_like(x, mid), x))
    return x


def host_info():
    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__}
    try:
        info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                     text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    try:
        info["loadavg_at_start"] = os.getloadavg()
    except OSError:
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--depth", type=int, default=8, help="ladder exit depth (>=20 = full 20L)")
    ap.add_argument("--ckpt-ar", default=None, help="checkpoint for the AR model (default: base needle3)")
    ap.add_argument("--ckpt-diff", default=None, help="checkpoint for the diffusion model (default: base)")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--L", default="20,56")
    ap.add_argument("--steps", default="1,2,4,8,16,32")
    ap.add_argument("--remask", default=None, choices=[None, "low_conf"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--quantiles", default="0.5", help="gold prompt-length quantiles to time")
    ap.add_argument("--split", default="gold")
    ap.add_argument("--uncached", action="store_true", help="also time round-1 style uncached forwards")
    ap.add_argument("--check", action="store_true", help="verify timed loops == generators first")
    ap.add_argument("--no-e2e", action="store_true", help="skip the prefill+decode end-to-end units")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.reps < 10 and not a.tag.startswith("dry"):
        print("WARNING: --reps < 10; tag it dry* if this is not a real measurement", flush=True)
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    depth = None if a.depth >= 20 else a.depth
    Ls = [int(x) for x in a.L.split(",")]
    Ss = [int(x) for x in a.steps.split(",")]
    out_path = a.out or os.path.join(HERE, f"bench_{a.tag}.json")

    m_ar = load_model(a.engram_mode, dev, a.ckpt_ar)
    m_df = m_ar if a.ckpt_diff == a.ckpt_ar else load_model(a.engram_mode, dev, a.ckpt_diff)
    rows = sorted(build_examples(a.split), key=lambda r: len(r["prompt_ids"]))
    qs = [float(q) for q in a.quantiles.split(",")]
    prompts = [rows[min(len(rows) - 1, int(round(q * (len(rows) - 1))))] for q in qs]
    meta = {"tag": a.tag, "device": a.device, "threads": a.threads if a.device == "cpu" else None,
            "depth": a.depth, "dtype": str(next(m_ar.parameters()).dtype), "attn_impl": m_ar.config.attn_impl,
            "ckpt_ar": a.ckpt_ar, "ckpt_diff": a.ckpt_diff, "engram_mode": a.engram_mode, "L": Ls, "S": Ss,
            "remask": a.remask, "reps": a.reps, "warmup": a.warmup, "split": a.split, "quantiles": qs,
            "batch": 1, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **host_info()}
    log_r2(a.tag, "bench " + json.dumps({k: meta[k] for k in ("device", "threads", "depth", "L", "S", "reps",
                                                                "warmup", "quantiles", "loadavg_at_start")}))
    results = []
    for q, r in zip(qs, prompts):
        seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])], device=dev)
        P = seq.shape[1]
        cap = P + max(Ls) + 1
        pre = timeit(lambda _: prefill(m_ar, seq, depth, cap), dev, a.warmup, a.reps)
        rec = {"quantile": q, "prompt_id": r["id"], "prompt_len": P, "prefill_ms": pre, "by_L": []}
        log_r2(a.tag, f"P={P} (q{q}) prefill median {pre['median']:.2f} ms (min {pre['min']:.2f})")
        for L in Ls:
            capL = P + L + 1
            lr = {"L": L}
            if a.check:
                ar_ref = generate_ar_cached(m_ar, [r["prompt_ids"]], L, exit_depth=depth, stop_ids=(),
                                            eos_id=-1, pad_id=-1)
                c, lg = prefill(m_ar, seq, depth, capL)
                assert ar_decode(m_ar, c, lg, L)[0].tolist() == ar_ref.response[0], "AR loop != generator"
            lr["ar_decode_ms"] = timeit(lambda st: ar_decode(m_ar, st[0], st[1], L), dev, a.warmup, a.reps,
                                        setup=lambda: prefill(m_ar, seq, depth, capL))
            lr["ar_decode_ms_per_token"] = lr["ar_decode_ms"]["median"] / max(1, L - 1)
            if not a.no_e2e:
                lr["ar_e2e_ms"] = timeit(lambda _: ar_decode(m_ar, *prefill(m_ar, seq, depth, capL), L),
                                         dev, a.warmup, a.reps)
            ids, resp, valid, _, _ = layout([r["prompt_ids"]], None, L, mask_id=m_df.mask_id, device=dev)
            lr["diffusion"] = {}
            for S in [s for s in Ss if s <= L]:
                if a.check:
                    g = generate_diffusion_cached(m_df, [r["prompt_ids"]], L, S, remask=a.remask, exit_depth=depth)
                    c, _ = prefill(m_df, seq, depth, capL)
                    x = diff_denoise(m_df, c, ids.clone(), resp, P, L, S, a.remask)
                    assert torch.equal(x, g.ids), "diffusion loop != generate_diffusion_cached"
                d = {"diff_steps_ms": timeit(lambda c: diff_denoise(m_df, c[0], ids.clone(), resp, P, L, S, a.remask),
                                             dev, a.warmup, a.reps, setup=lambda: prefill(m_df, seq, depth, capL))}
                d["diff_ms_per_step"] = d["diff_steps_ms"]["median"] / S
                d["speedup_decode"] = lr["ar_decode_ms"]["median"] / d["diff_steps_ms"]["median"]
                if not a.no_e2e:
                    d["diff_e2e_ms"] = timeit(
                        lambda _: diff_denoise(m_df, prefill(m_df, seq, depth, capL)[0], ids.clone(), resp, P, L,
                                               S, a.remask), dev, a.warmup, a.reps)
                    d["speedup_e2e"] = lr["ar_e2e_ms"]["median"] / d["diff_e2e_ms"]["median"]
                lr["diffusion"][S] = d
                log_r2(a.tag, f"P={P} L={L} S={S}: diff steps {d['diff_steps_ms']['median']:.1f} ms "
                       f"({d['diff_ms_per_step']:.2f} ms/step) vs AR decode {lr['ar_decode_ms']['median']:.1f} ms "
                       f"({lr['ar_decode_ms_per_token']:.2f} ms/tok) -> decode speedup {d['speedup_decode']:.2f}x"
                       + (f" | e2e {d['diff_e2e_ms']['median']:.1f} vs {lr['ar_e2e_ms']['median']:.1f} ms -> "
                          f"{d['speedup_e2e']:.2f}x" if not a.no_e2e else ""))
            if a.uncached:
                attn = build_attention_mask(resp, valid)
                lr["uncached_diffusion_forward_ms"] = timeit(
                    lambda _: m_df(ids, attn_mask=attn, exit_depth=depth), dev, a.warmup, a.reps)
                lr["uncached_prompt_forward_ms"] = timeit(lambda _: m_ar(seq, exit_depth=depth), dev, a.warmup, a.reps)
            rec["by_L"].append(lr)
        results.append(rec)
    json.dump({"meta": meta, "results": results}, open(out_path, "w"), indent=1)
    log_r2(a.tag, f"bench done -> {out_path}")


if __name__ == "__main__":
    main()
