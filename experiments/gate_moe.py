"""Gate test for the hard-routing project (backprop only, minutes): does a LEARNED hard router matter?
Trains each routing mode with AdamW and reports val loss + expert load. The project is viable only if
(soft / ste / gumbel) beat (random-frozen router) by a clear margin, i.e. routing carries loss."""
import argparse
import json
import time

import torch

from common import DEVICE, load_tokens
from moe import expert_load, moe_model
from scan_ste import MODELS, evaluate


def train(cfg, mode, tr, va, steps, lr, n_experts, seed, log_every=100):
    model = moe_model(cfg, DEVICE, seed, n_experts, mode).requires_grad_(True)
    if mode == 'random':
        for b in model.transformer.h:
            b.mlp.router.weight.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    best, hist = float('inf'), []
    for s in range(steps):
        b = tr[8 * s:8 * (s + 1)]
        opt.zero_grad()
        loss = model(b[:, :-1].contiguous(), b[:, 1:].contiguous())
        if not torch.isfinite(loss):
            return dict(best=float('nan'), hist=hist)
        loss.backward(); opt.step()
        if (s + 1) % log_every == 0 or s + 1 == steps:
            v = evaluate(model, va)
            best = min(best, v)
            hist.append(dict(step=s + 1, val=v, load=expert_load(model)))
    return dict(best=best, hist=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='small')
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--modes', nargs='+', default=['dense', 'soft', 'ste', 'gumbel', 'hard', 'random'])
    ap.add_argument('--experts', type=int, default=4)
    ap.add_argument('--lrs', type=float, nargs='+', default=[1e-3, 3e-3])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--out', default='gate_moe.jsonl')
    args = ap.parse_args()
    cfg = MODELS[args.model]['cfg']
    rows = load_tokens(cfg.sequence_len, 8 * args.steps + 256).to(DEVICE)
    tr, va = rows[:8 * args.steps], rows[8 * args.steps:]  # fixed 256-row val slice
    with open(args.out, 'a') as log:
        for mode in args.modes:
            for seed in args.seeds:
                t0 = time.time()
                res = {lr: train(cfg, mode, tr, va, args.steps, lr, args.experts, seed) for lr in args.lrs}
                lr, r = min(res.items(), key=lambda kv: kv[1]['best'])
                rec = dict(mode=mode, experts=args.experts, seed=seed, steps=args.steps, best_val=r['best'], best_lr=lr,
                           per_lr={k: v['best'] for k, v in res.items()}, final_load=r['hist'][-1]['load'],
                           curve=[(h['step'], round(h['val'], 4)) for h in r['hist']], sec=time.time() - t0)
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + '\n'); log.flush()


if __name__ == '__main__':
    main()
