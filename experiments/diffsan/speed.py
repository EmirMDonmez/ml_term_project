"""Wall-clock of diffusion decoding (S forwards over prompt+L block) vs greedy AR decoding
(L forwards, no KV cache => upper bound) in the SAME engine (san_torch port via DiffSAN), batch 1.

usage: speed.py --device mps|cpu --threads 2 --depth 8 --L 20,56 --steps 1,2,4,8,16,32 --reps 3 --tag NAME
"""
import argparse
import statistics
import time

import torch

import data as D
from common import load_model, build_examples, log, append_result
from diffusion import generate_diffusion, layout, build_attention_mask, BOS_ID


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def ar_fixed(model, prompt, L, depth, dev):
    """Greedy AR for exactly L tokens, full re-forward each step (no KV cache)."""
    seq = [BOS_ID] + list(prompt)
    for _ in range(L):
        x = torch.tensor([seq], device=dev)
        logits = model(x, exit_depth=depth)
        seq.append(int(logits[0, -1].argmax()))
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--L", default="20,56")
    ap.add_argument("--steps", default="1,2,4,8,16,32")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.device == "cpu":
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    model = load_model("hash_mask", dev, a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    rows = sorted(build_examples("gold"), key=lambda r: len(r["prompt_ids"]))
    prompt = rows[len(rows) // 2]["prompt_ids"]          # median-length gold prompt
    plen = len(prompt) + 1
    log(f"[{a.tag}] speed device={a.device} threads={a.threads if a.device=='cpu' else '-'} depth={a.depth} "
        f"prompt_len={plen} (median gold prompt) L={a.L} S={a.steps} reps={a.reps}")
    # warmup
    generate_diffusion(model, [prompt], 8, 1, exit_depth=depth, device=dev); sync(dev)
    ar_fixed(model, prompt, 2, depth, dev); sync(dev)
    out = {"device": a.device, "threads": a.threads, "depth": a.depth, "prompt_len": plen, "rows": []}
    for L in [int(x) for x in a.L.split(",")]:
        # single forwards: full block (diffusion step cost) and 1-token (uncached AR step cost at this ctx)
        ids, resp, valid, _, _ = layout([prompt], None, L, device=dev)
        attn = build_attention_mask(resp, valid)
        ts = []
        for _ in range(a.reps):
            sync(dev); t = time.perf_counter(); model(ids, attn_mask=attn, exit_depth=depth); sync(dev)
            ts.append(time.perf_counter() - t)
        fwd_block = statistics.median(ts)
        x1 = torch.tensor([[BOS_ID] + list(prompt)], device=dev)
        ts = []
        for _ in range(a.reps):
            sync(dev); t = time.perf_counter(); model(x1, exit_depth=depth); sync(dev)
            ts.append(time.perf_counter() - t)
        fwd_prompt = statistics.median(ts)
        ts = []
        for _ in range(a.reps):
            sync(dev); t = time.perf_counter(); ar_fixed(model, prompt, L, depth, dev); sync(dev)
            ts.append(time.perf_counter() - t)
        ar = statistics.median(ts)
        row = {"L": L, "forward_block_ms": fwd_block * 1e3, "forward_prompt_only_ms": fwd_prompt * 1e3,
               "ar_greedy_s": ar, "ar_forwards": L, "diffusion": {}}
        log(f"[{a.tag}] L={L}: one forward T={plen+L} {fwd_block*1e3:.0f} ms | T={plen} {fwd_prompt*1e3:.0f} ms | "
            f"AR greedy {L} tok (no cache) {ar:.2f} s = {L/ar:.1f} tok/s")
        for S in [int(s) for s in a.steps.split(",") if int(s) <= L]:
            ts = []
            for _ in range(a.reps):
                sync(dev); t = time.perf_counter()
                generate_diffusion(model, [prompt], L, S, exit_depth=depth, device=dev)
                sync(dev); ts.append(time.perf_counter() - t)
            d = statistics.median(ts)
            row["diffusion"][S] = {"s": d, "speedup_vs_ar": ar / d}
            log(f"[{a.tag}] L={L} S={S}: diffusion {d:.3f} s ({S} forwards) -> {ar/d:.2f}x vs AR greedy")
        out["rows"].append(row)
    append_result({"kind": "speed", "tag": a.tag, **out})


if __name__ == "__main__":
    main()
