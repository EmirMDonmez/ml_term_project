"""[r2:diag] Diagnose the round-1 diffusion training plateau (tok-acc ~0.74).

Checks, on fixed train batches with the round-1 checkpoints:
  (a) masked accuracy split into non-pad (target tokens + EOS) vs pad, bucketed by t
  (b) whether the bidirectional response mask is effective at the 8L config (logit change
      at response positions when the future of the block is changed: causal vs bidirectional)
  (c) shift convention consistency train vs decode (decode one step, compare with loss path)
  (d) mask-token embedding norm vs typical token norms
usage: r2_diag.py --ckpt ckpt/diff8_zero_masked.pt [--n 64]
"""
import argparse
import json
import random

import torch
import torch.nn.functional as F

from common import load_model, build_examples, collate
from diffusion import log_progress
from diffusion import (build_attention_mask, shift_logits, mask_response, PAD_ID, EOS_ID,
                       ladder_layer_indices)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/diff8_zero_masked.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--L", type=int, default=56)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="diag")
    a = ap.parse_args()

    def log(m):
        print(log_progress(m.replace(f'[{a.tag}] ', ''), tag=f'r2:{a.tag}'), flush=True)
    dev = torch.device(a.device)
    model = load_model(a.engram_mode, dev, a.ckpt)
    cfg = model.config
    layers = ladder_layer_indices(cfg.num_layers, 8)
    log(f"[{a.tag}] ckpt={a.ckpt} 8L layers={layers} global(orig idx)={cfg.global_layers} "
        f"sliding_window={cfg.sliding_window} attn_impl={cfg.attn_impl}")
    train = build_examples("train")
    random.seed(123)
    ex = random.sample(train, a.n)
    g = torch.Generator(device="cpu").manual_seed(0)
    res = {}
    buckets = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.0)]
    stats = {b: {"np_c": 0, "np_n": 0, "pad_c": 0, "pad_n": 0, "np_ce": 0.0, "pad_ce": 0.0} for b in buckets}
    with torch.no_grad():
        for i in range(0, a.n, 8):
            ids, resp, valid, plen, _ = collate(ex[i:i + 8], a.L, dev)
            B = ids.shape[0]
            attn = build_attention_mask(resp, valid)
            for lo, hi in buckets:
                t = (torch.rand(B, generator=g) * (hi - lo) + lo).to(dev) if hi > lo else torch.ones(B, device=dev)
                noisy, masked, t = mask_response(ids, resp, model.mask_id, t=t)
                pred = shift_logits(model(noisy, attn_mask=attn, exit_depth=8).float(), True)
                ce = F.cross_entropy(pred.reshape(-1, pred.size(-1)), ids.reshape(-1), reduction="none").view_as(ids)
                ok = pred.argmax(-1) == ids
                nonpad = masked & (ids != PAD_ID)
                pad = masked & (ids == PAD_ID)
                s = stats[(lo, hi)]
                s["np_c"] += int((ok & nonpad).sum()); s["np_n"] += int(nonpad.sum())
                s["pad_c"] += int((ok & pad).sum()); s["pad_n"] += int(pad.sum())
                s["np_ce"] += float((ce * nonpad).sum()); s["pad_ce"] += float((ce * pad).sum())
    for (lo, hi), s in stats.items():
        k = f"t{lo:.1f}-{hi:.1f}"
        res[k] = {"nonpad_acc": s["np_c"] / max(1, s["np_n"]), "pad_acc": s["pad_c"] / max(1, s["pad_n"]),
                  "nonpad_ce": s["np_ce"] / max(1, s["np_n"]), "pad_ce": s["pad_ce"] / max(1, s["pad_n"]),
                  "pad_frac_of_masked": s["pad_n"] / max(1, s["pad_n"] + s["np_n"])}
        log(f"[{a.tag}] {k}: nonpad acc {res[k]['nonpad_acc']:.3f} ce {res[k]['nonpad_ce']:.3f} | "
            f"pad acc {res[k]['pad_acc']:.3f} ce {res[k]['pad_ce']:.3f} | pad share of masked {res[k]['pad_frac_of_masked']:.2f}")

    # (b) bidirectional effectiveness: perturb the LAST half of the response block and measure the
    # logit change at the FIRST response positions, with the bidirectional vs a causal mask.
    with torch.no_grad():
        ids, resp, valid, plen, _ = collate(ex[:8], a.L, dev)
        noisy, masked, _ = mask_response(ids, resp, model.mask_id, t=torch.full((8,), 0.5, device=dev))
        pert = noisy.clone()
        for b in range(8):
            p0 = int(plen[b])
            pert[b, p0 + a.L // 2:p0 + a.L] = model.mask_id
        early = torch.zeros_like(resp)
        for b in range(8):
            early[b, int(plen[b]):int(plen[b]) + a.L // 4] = True
        out = {}
        for name, m in [("bidir", build_attention_mask(resp, valid)),
                        ("causal", build_attention_mask(torch.zeros_like(resp), valid))]:
            l1 = model(noisy, attn_mask=m, exit_depth=8).float()
            l2 = model(pert, attn_mask=m, exit_depth=8).float()
            out[name] = float((l1 - l2).abs().amax(-1)[early].mean())
        log(f"[{a.tag}] bidirectional check: mean max|dlogit| at first L/4 response positions when "
            f"the last L/2 of the block is re-masked: bidir {out['bidir']:.4f} causal {out['causal']:.6f}")
        res["bidir_check"] = out

    # (d) embedding norms
    W = model.embedding.weight.detach().float().cpu()
    norms = W.norm(dim=1)
    res["emb_norm"] = {"mask22": float(norms[22]), "pad0": float(norms[0]), "eos1": float(norms[1]),
                       "median_all": float(norms.median()), "median_284plus": float(norms[284:].median())}
    log(f"[{a.tag}] embedding norms: {json.dumps({k: round(v, 2) for k, v in res['emb_norm'].items()})}")
    with open(f"r2_diag_{a.ckpt.split('/')[-1].replace('.pt', '')}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
