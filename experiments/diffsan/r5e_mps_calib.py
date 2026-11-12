"""Round 5 task E: MPS cost calibration for the selection gate (r5e_selection_rule.md).

Times the SAME kernels r5_bench uses, on MPS, fp32, 8 layers, prefix = real DEV prompts (heldout_clean):
  diffusion round   expand_cache(B) [B>1] + kvcache.diffusion_step_cached over a (B, L) canvas + MASK->-inf
                    + log_softmax + .cpu()                                  -> t_diff[B][L] (ms, median)
  AR chunk          kvcache.forward_chunk(causal, commit, logits 'last') of k tokens + .float().cpu() -> t_ar[k]
Medians over prompts x reps after warm-up; torch.mps.synchronize around every timed call.
usage: r5e_mps_calib.py [--device mps] [--out r5e_mps_calib.json]
"""
import argparse
import json
import os
import statistics
import time

import torch
from torch.nn import functional as F

import data as D
import kvcache as K
from common import load_model, build_examples, HERE
from diffusion import MASK_ID, log_progress
from r3_common import load_r3
from r5_bench import prompt_prefill, expand_cache

NEG = float("-inf")
BS = (1, 2, 3, 4, 5)
LS = (5, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56)
KS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--diff-ckpt", default="ckpt/r5_diff8_s4617.pt")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--out", default="r5e_mps_calib.json")
    a = ap.parse_args()
    os.chdir(HERE)
    dev = torch.device(a.device)
    sync = (lambda: torch.mps.synchronize()) if dev.type == "mps" else (lambda: None)  # noqa: E731
    log = lambda m: print(log_progress(m, tag="r5:E-mpscal"), flush=True)  # noqa: E731
    tok = D.Tokenizer()
    rows = sorted(build_examples("heldout_clean", tok), key=lambda r: r["id"])
    rows = [rows[i * len(rows) // a.prompts] for i in range(a.prompts)]
    dm, _, _ = load_r3(a.diff_ckpt, dev, "zero_masked")
    dm.eval()
    am = load_model("zero_masked", dev, a.ar_ckpt)
    am.eval()
    load0 = os.getloadavg()
    log(f"MPS calibration device={dev} prompts={len(rows)} (heldout_clean, dev) reps={a.reps} B={BS} L={LS} k={KS} "
        f"loadavg {tuple(round(x, 1) for x in load0)}")
    g = torch.Generator().manual_seed(0)

    @torch.no_grad()
    def diff_round(cache, B, L):
        canv = torch.randint(10, 8000, (B, L), generator=g)
        canv[:, ::2] = MASK_ID
        sync()
        t0 = time.perf_counter()
        cc = expand_cache(cache, B) if B > 1 else cache
        pred = K.diffusion_step_cached(dm, cc, canv.to(dev))
        pred[..., MASK_ID] = NEG
        lp = F.log_softmax(pred, -1).cpu()
        sync()
        assert lp.shape[:2] == (B, L)
        return 1e3 * (time.perf_counter() - t0)

    @torch.no_grad()
    def ar_chunks(prompt_ids, k, n):
        cache, _ = prompt_prefill(am, prompt_ids, 8, dev)
        out = []
        for i in range(n):
            x = torch.randint(10, 8000, (1, k), generator=g).to(dev)
            sync()
            t0 = time.perf_counter()
            lg = K.forward_chunk(am, cache, x, "causal", True, "last")[0]
            _ = lg.float().cpu()
            sync()
            out.append(1e3 * (time.perf_counter() - t0))
        return out[1:]                                    # first chunk after a fresh prefill discarded

    # warm-up
    for r in rows[:2]:
        cache, _ = prompt_prefill(dm, r["prompt_ids"], 8, dev)
        for B in BS:
            for L in LS:
                diff_round(cache, B, L)
        for k in KS:
            ar_chunks(r["prompt_ids"], k, 3)
    t_diff = {B: {L: [] for L in LS} for B in BS}
    t_ar = {k: [] for k in KS}
    for rep in range(a.reps):
        for r in rows:
            cache, _ = prompt_prefill(dm, r["prompt_ids"], 8, dev)
            for B in BS:
                for L in LS:
                    t_diff[B][L].append(diff_round(cache, B, L))
            for k in KS:
                t_ar[k] += ar_chunks(r["prompt_ids"], k, 4)
    med = lambda v: statistics.median(v)  # noqa: E731
    res = {"device": str(dev), "torch": torch.__version__, "diff_ckpt": a.diff_ckpt, "ar_ckpt": a.ar_ckpt,
           "prompts": [r["id"] for r in rows], "reps": a.reps, "loadavg_start": load0, "loadavg_end": os.getloadavg(),
           "t_diff_ms": {str(B): {str(L): med(v) for L, v in d.items()} for B, d in t_diff.items()},
           "t_diff_p10_ms": {str(B): {str(L): sorted(v)[len(v) // 10] for L, v in d.items()} for B, d in t_diff.items()},
           "t_ar_ms": {str(k): med(v) for k, v in t_ar.items()},
           "t_ar_p10_ms": {str(k): sorted(v)[len(v) // 10] for k, v in t_ar.items()},
           "n_diff": len(t_diff[1][LS[0]]), "n_ar": len(t_ar[1])}
    json.dump(res, open(os.path.join(HERE, a.out), "w"), indent=1)
    td, ta = res["t_diff_ms"], res["t_ar_ms"]
    log("MPS calibration done: t_ar(1) %.2f ms, t_ar(4) %.2f, t_ar(8) %.2f; t_diff(1,24) %.2f, (1,40) %.2f, (2,24) %.2f, "
        "(4,24) %.2f, (5,40) %.2f ms; loadavg end %s -> %s" % (ta["1"], ta["4"], ta["8"], td["1"]["24"], td["1"]["40"],
                                                            td["2"]["24"], td["4"]["24"], td["5"]["40"],
                                                            tuple(round(x, 1) for x in res["loadavg_end"]), a.out))
    print(json.dumps({"t_ar_ms": ta, "t_diff_ms": td}, indent=0))


if __name__ == "__main__":
    main()
