"""Sigma sweep for low-bit activations: set each quantized site's jitter to ratio x its quantizer step and ask
(1) does the jitter now cross bins, (2) does a large-population Dust 'oracle' at that sigma agree with STE and
with the fp32 net's backprop gradient, (3) how fast do small populations converge to the oracle."""
import argparse
import json

import torch

from common import DEVICE, ActQuant, BinAwareDUST, load_tokens, make_model, small_recipe, tiny_config
from probe_cosine import backprop_gradients, cosines, crossing_rate, dust_gradients

KEEP = ('attn_out', 'mlp', 'wte', 'lm_head', 'c_v', 'lambdas')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, nargs='+', default=[2, 4])
    ap.add_argument('--ratios', type=float, nargs='+', default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument('--pops', type=int, nargs='+', default=[256, 1024])
    ap.add_argument('--oracle', type=int, default=4096)
    ap.add_argument('--warm-steps', type=int, default=50)
    ap.add_argument('--out', default='probe_sigma.json')
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = tiny_config()
    rows = load_tokens(cfg.sequence_len, 8 * (args.warm_steps + 1)).to(DEVICE)
    model = make_model(cfg, DEVICE, 0)
    model.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for i in range(args.warm_steps):
        b = rows[8 * i:8 * (i + 1)]
        opt.zero_grad(); model(b[:, :-1].contiguous(), b[:, 1:].contiguous()).backward(); opt.step()
    model.requires_grad_(False)
    b = rows[-8:]
    x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
    bp32 = backprop_gradients(model, x, y)
    fmt = lambda d: json.dumps({k: round(v, 3) for k, v in d.items() if k in KEEP})
    results = {}
    for bits in args.bits:
        q = ActQuant(model, bits, ste=True); ste = backprop_gradients(model, x, y); q.remove()
        res = {}
        oracles = {}
        for ratio in args.ratios:
            est = BinAwareDUST(model, small_recipe(cfg.n_layer, args.oracle), bits, ratio, seed=2)
            q = ActQuant(model, bits)
            oracle = dust_gradients(est, x, y)
            est.capture(x, y)
            step = {s: est.site_sigma(s, 0.2) for s in est.outputs if any(s.endswith(k) for k in est.qsites)}
            cross = {}
            for s, sg in step.items():
                from common import quant_codes
                o = est.outputs[s].float()
                cross[s.split('.', 3)[-1]] = (quant_codes(o + sg * torch.randn_like(o), bits) != quant_codes(o, bits)).float().mean().item()
            r = dict(crossing=cross, ste_vs_oracle=cosines(ste, oracle), bp32_vs_oracle=cosines(bp32, oracle))
            print(f'{bits}bit ratio {ratio}: crossing {json.dumps({k: round(v, 3) for k, v in cross.items()})}', flush=True)
            print(f'   STE vs oracle {fmt(r["ste_vs_oracle"])}', flush=True)
            print(f'   fp32-backprop vs oracle {fmt(r["bp32_vs_oracle"])}', flush=True)
            q.remove(); est.close()
            oracles[ratio] = oracle
            for P in args.pops:
                est = BinAwareDUST(model, small_recipe(cfg.n_layer, P), bits, ratio, seed=3); q = ActQuant(model, bits)
                g = dust_gradients(est, x, y)
                r[P] = cosines(g, oracle)
                print(f'   P={P} vs oracle {fmt(r[P])}', flush=True)
                q.remove(); est.close()
            res[ratio] = r
        # how much the smoothed gradient rotates with sigma
        rs = sorted(oracles)
        res['oracle_rotation'] = {f'{a}->{b}': cosines(oracles[a], oracles[b]) for a, b in zip(rs, rs[1:])}
        for k, v in res['oracle_rotation'].items():
            print(f'{bits}bit oracle rotation {k}: {fmt(v)}', flush=True)
        results[f'{bits}bit'] = res
    json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
