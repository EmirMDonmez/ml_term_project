"""Directional-descent probe on a low-bit network: which estimated direction actually lowers the quantized loss?
A 2-bit net has no true gradient, so instead of cosines we do a line search: theta - eta * d/||d|| for each
candidate d (STE backprop, Dust at several populations / sigma rules, a random direction) and measure the
real quantized loss on the training batch and on held-out rows. Checkpoint: Adam+STE trained for `--warm` steps."""
import argparse
import json

import torch

from common import DEVICE, ActQuant, BinAwareDUST, DUST, load_tokens, make_model, small_recipe
from probe_cosine import backprop_gradients, dust_gradients
from scan_ste import MODELS, SITE_SETS, evaluate


@torch.no_grad()
def loss_at(model, params, direction, eta, x, y, held):
    norm = torch.sqrt(sum(d.float().pow(2).sum() for d in direction.values()))
    saved = {n: p.clone() for n, p in params.items()}
    for n, p in params.items():
        p.sub_(eta * direction[n].to(p.dtype) / norm)
    out = dict(batch=model(x, y).item(), held=evaluate(model, held))
    for n, p in params.items():
        p.copy_(saved[n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, default=2)
    ap.add_argument('--warm', type=int, default=100)
    ap.add_argument('--pops', type=int, nargs='+', default=[256, 1024, 4096])
    ap.add_argument('--etas', type=float, nargs='+', default=[0.03, 0.1, 0.3, 1.0, 3.0])
    ap.add_argument('--out', default='probe_descent.json')
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = MODELS['small']['cfg']
    sites = SITE_SETS['blocks']
    rows = load_tokens(cfg.sequence_len, 8 * (args.warm + 1) + 64).to(DEVICE)
    model = make_model(cfg, DEVICE, 0).requires_grad_(True)
    quant = ActQuant(model, args.bits, ste=True, sites=sites)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    for i in range(args.warm):
        b = rows[8 * i:8 * (i + 1)]
        opt.zero_grad(); model(b[:, :-1].contiguous(), b[:, 1:].contiguous()).backward(); opt.step()
    model.requires_grad_(False)
    b = rows[8 * args.warm:8 * (args.warm + 1)]
    x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
    held = rows[-64:]
    with torch.no_grad():
        base = dict(batch=model(x, y).item(), held=evaluate(model, held))
    print('checkpoint', json.dumps(base), flush=True)

    directions = {'ste': backprop_gradients(model, x, y)}
    quant.remove()
    g = torch.Generator(device=DEVICE).manual_seed(7)
    directions['random'] = {n: torch.randn(p.shape, device=DEVICE, generator=g) for n, p in model.named_parameters()}
    for P in args.pops:
        for label, ratio in (('default', 0.0), ('binaware1.0', 1.0)):
            est = BinAwareDUST(model, small_recipe(cfg.n_layer, P), args.bits, ratio, seed=3) if ratio else \
                DUST(model, small_recipe(cfg.n_layer, P), seed=3)
            q = ActQuant(model, args.bits, sites=sites)
            directions[f'dust_P{P}_{label}'] = dust_gradients(est, x, y)
            q.remove(); est.close()
            print('estimated', f'dust_P{P}_{label}', flush=True)

    params = dict(model.named_parameters())
    q = ActQuant(model, args.bits, sites=sites)  # evaluate with the quantizer active
    results = dict(base=base, curves={})
    for name, d in directions.items():
        curve = {eta: loss_at(model, params, d, eta, x, y, held) for eta in args.etas}
        best_eta, best = min(curve.items(), key=lambda kv: kv[1]['held'])
        results['curves'][name] = dict(curve=curve, best_eta=best_eta,
                                       drop_batch=base['batch'] - best['batch'], drop_held=base['held'] - best['held'])
        print(f'{name:22s} best eta {best_eta:<5} drop batch {results["curves"][name]["drop_batch"]:+.4f} '
              f'held {results["curves"][name]["drop_held"]:+.4f}   '
              + ' '.join(f'{e}:{v["held"]:.3f}' for e, v in curve.items()), flush=True)
    q.remove()
    json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
