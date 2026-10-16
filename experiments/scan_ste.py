"""Backprop-only scan: where does STE training of low-bit activations actually lose against fp32?
Varies model size, which Linear outputs are quantized, and bits; tunes lr per cell. Fast (seconds to ~1 min/run).
Output: the fp32-vs-quantized val-loss gap per cell. Dust is worth running only where this gap is large."""
import argparse
import json
import time

import torch

from common import DEVICE, ActQuant, GPTConfig, load_tokens, make_model

SITE_SETS = {
    'blocks': ('attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'),
    'all': ('attn.c_q', 'attn.c_k', 'attn.c_v', 'attn.c_proj', 'mlp.c_fc', 'mlp.c_proj'),
}
MODELS = {
    'tiny': dict(cfg=GPTConfig(sequence_len=256, n_layer=2, n_embd=128, n_head=4, n_kv_head=4), steps=150),
    'small': dict(cfg=GPTConfig(sequence_len=512, n_layer=4, n_embd=256, n_head=4, n_kv_head=4), steps=200),
}


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    tot = sum(model(b[:, :-1].contiguous(), b[:, 1:].contiguous()).item() * len(b) for b in rows.split(16))
    model.train()
    return tot / len(rows)


def make_opt(model, optimizer, lr):
    if optimizer == 'adam':
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    groups = [{'params': [p for n, p in model.named_parameters() if n != 'transformer.wte.weight'], 'lr': lr},
              {'params': [model.transformer.wte.weight], 'lr': 1000.0}]  # dust/baselines/backprop.py
    return torch.optim.SGD(groups, momentum=0.9)


def train(cfg, train_rows, val_rows, steps, lr, bits, sites, seed=0, optimizer='sgd'):
    model = make_model(cfg, DEVICE, seed).requires_grad_(True)
    quant = ActQuant(model, bits, ste=True, sites=sites) if bits else None
    opt = make_opt(model, optimizer, lr)
    best = float('inf')
    for s in range(steps):
        b = train_rows[8 * s:8 * (s + 1)]
        opt.zero_grad()
        loss = model(b[:, :-1].contiguous(), b[:, 1:].contiguous())
        if not torch.isfinite(loss):
            return float('nan')
        loss.backward(); opt.step()
        if (s + 1) % 50 == 0 or s + 1 == steps:
            best = min(best, evaluate(model, val_rows))
    if quant:
        quant.remove()
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['tiny', 'small'])
    ap.add_argument('--bits', type=int, nargs='+', default=[4, 3, 2])
    ap.add_argument('--lrs', type=float, nargs='+', default=None)
    ap.add_argument('--optimizer', choices=['sgd', 'adam'], default='sgd')
    ap.add_argument('--steps', type=int, default=None, help='override the per-model step count')
    ap.add_argument('--out', default='scan_ste.jsonl')
    args = ap.parse_args()
    if args.lrs is None:
        args.lrs = [1e-3, 3e-3, 1e-2] if args.optimizer == 'adam' else [0.1, 0.2, 0.4]
    log = open(args.out, 'a')
    for name in args.models:
        cfg, steps = MODELS[name]['cfg'], args.steps or MODELS[name]['steps']
        rows = load_tokens(cfg.sequence_len, 8 * steps + 64).to(DEVICE)
        tr, va = rows[:8 * steps], rows[8 * steps:]
        cells = [(0, 'none')] + [(b, s) for s in SITE_SETS for b in args.bits]
        base = None
        for bits, site_set in cells:
            t0 = time.time()
            res = {lr: train(cfg, tr, va, steps, lr, bits, SITE_SETS.get(site_set, ()), optimizer=args.optimizer)
                   for lr in args.lrs}
            lr, best = min(res.items(), key=lambda kv: kv[1])
            if bits == 0:
                base = best
            rec = dict(model=name, optimizer=args.optimizer, steps=steps, bits=bits, sites=site_set, best_val=best,
                       best_lr=lr, gap=best - base, per_lr=res, sec=time.time() - t0)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + '\n'); log.flush()


if __name__ == '__main__':
    main()
