"""Short training comparison on a tiny GPT: {backprop, dust} x {fp32, k-bit activations}. Backprop's low-bit
arm uses the straight-through estimator; Dust's uses no gradient through the quantizer at all."""
import argparse
import json
import time

import torch

from common import DEVICE, ActQuant, BinAwareDUST, DUST, load_tokens, make_model, make_optimizer, small_recipe, tiny_config


@torch.no_grad()
def evaluate(model, rows):
    tot = 0.0
    for b in rows.split(32):
        tot += model(b[:, :-1].contiguous(), b[:, 1:].contiguous()).item() * b.shape[0]
    return tot / len(rows)


def run(method, bits, rows, val, steps, population, lr, momentum, seed=0, log=None, ratio=0.0, optimizer='sgd',
        cfg=None, sites=None):
    cfg = cfg or tiny_config()
    model = make_model(cfg, DEVICE, seed)
    est = quant = None
    if method == 'dust':
        recipe = small_recipe(cfg.n_layer, population, lr=lr, momentum=momentum)
        est = BinAwareDUST(model, recipe, bits, ratio, seed) if ratio and bits else DUST(model, recipe, seed)
        opt = make_optimizer(model, recipe)
    else:
        model.requires_grad_(True)
        groups = [{'params': [p for n, p in model.named_parameters() if n != 'transformer.wte.weight'], 'lr': lr},
                  {'params': [model.transformer.wte.weight], 'lr': 1000.0}]  # as in dust/baselines/backprop.py
        opt = torch.optim.SGD(groups, momentum=momentum)
    if optimizer == 'adam':  # Dust writes parameter.grad, so any torch optimizer works on its estimate
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    if bits:
        quant = ActQuant(model, bits, ste=(method == 'backprop'), **({'sites': sites} if sites else {}))
    hist, t0 = [], time.time()
    for s in range(steps):
        b = rows[8 * s:8 * (s + 1)]
        x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
        if est:
            loss = est.step(x, y, opt)
        else:
            opt.zero_grad(); l = model(x, y); l.backward(); opt.step(); loss = l.item()
        if (s + 1) % 10 == 0 or s + 1 == steps:
            with torch.no_grad():
                model.requires_grad_(False)
                v = evaluate(model, val)
                if not est:
                    model.requires_grad_(True)
            hist.append(dict(step=s + 1, train=loss, val=v, sec=time.time() - t0))
            print(method, bits, f'ratio={ratio} {optimizer} lr={lr}', json.dumps(hist[-1]), flush=True)
            if log:
                log.write(json.dumps(dict(method=method, bits=bits, ratio=ratio, optimizer=optimizer, lr=lr,
                                          model=f'{cfg.n_layer}L{cfg.n_embd}T{cfg.sequence_len}', **hist[-1])) + '\n')
                log.flush()
    if quant: quant.remove()
    if est: est.close()
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--population', type=int, default=256)
    ap.add_argument('--bits', type=int, nargs='+', default=[0, 4, 2], help='0 = fp32')
    ap.add_argument('--methods', nargs='+', default=['backprop', 'dust'])
    ap.add_argument('--lr', type=float, default=0.2)
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--ratio', type=float, default=0.0, help='bin-aware sigma: ratio x quantizer step (0 = Dust default)')
    ap.add_argument('--optimizer', choices=['sgd', 'adam'], default='sgd')
    ap.add_argument('--model', choices=['tiny', 'small'], default='tiny')
    ap.add_argument('--sites', choices=['blocks', 'all'], default='blocks')
    ap.add_argument('--out', default='train_compare.jsonl')
    args = ap.parse_args()
    from scan_ste import MODELS, SITE_SETS
    cfg = MODELS[args.model]['cfg']
    rows = load_tokens(cfg.sequence_len, 8 * args.steps + 64).to(DEVICE)
    train, val = rows[:8 * args.steps], rows[8 * args.steps:]
    with open(args.out, 'a') as log:
        for bits in args.bits:
            for method in args.methods:
                run(method, bits, train, val, args.steps, args.population, args.lr, args.momentum, log=log,
                    ratio=args.ratio, optimizer=args.optimizer, cfg=cfg, sites=SITE_SETS[args.sites])


if __name__ == '__main__':
    main()
