"""Cosine probe: how well does Dust's estimate align with (a) backprop in fp32, (b) STE and (c) a large-population
Dust 'oracle' when the block activations are fake-quantized to few bits? Also reports how often the jitter
actually crosses a quantization bin, which is the failure mode we fear for low-bit activations."""
import argparse
import json

import torch

from common import DEVICE, ActQuant, DUST, QUANT_SITES, load_tokens, make_model, quant_step, small_recipe, tiny_config


def dust_gradients(est, x, y, sigma_scale=1.0):
    """DUST.step without the optimizer update; returns {param name: estimated gradient of the mean loss}."""
    est.capture(x, y)
    r, m = est.settings, est.model
    grads = {}
    for layer in range(m.config.n_layer):
        p = f'transformer.h.{layer}.'
        for sites, count in (([p + 'attn.c_proj', p + 'mlp.c_proj'], r.writers[layer]), ([p + 'mlp.c_fc'], r.hidden[layer])):
            for site, err in est.direct_errors(sites, count, 0.2 * sigma_scale).items():
                grads[site + '.weight'] = est.reassemble(site, err)
    err = est.direct_errors(['transformer.wte'], r.embedding, 0.2 * sigma_scale)['transformer.wte']
    grads['transformer.wte.weight'] = est.reassemble('transformer.wte', err)
    targets = {}
    for layer in range(m.config.n_layer):
        s = (0.2 if layer < m.config.n_layer // 2 else 0.4) * sigma_scale
        targets[layer] = est.direct_errors([f'o@{layer}'], r.hubs[layer], s)[f'o@{layer}']
    grads['lm_head.weight'] = est.reassemble('lm_head', est.head_error(r.head))
    for kind, count in r.local.items():
        for site, err in est.local_errors(kind, count, targets).items():
            grads[site + '.weight'] = est.reassemble(site, err)
    grads.update(est.scalar_gradients(8))
    n = (y != -1).sum()
    return {k: v / n for k, v in grads.items()}


def backprop_gradients(model, x, y):
    model.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    model(x, y).backward()
    g = {k: p.grad.detach().clone() for k, p in model.named_parameters()}
    model.requires_grad_(False)
    return g


def group(name):
    if 'c_proj' in name or 'c_fc' in name:
        return 'mlp' if 'mlp' in name else 'attn_out'
    for k in ('c_q', 'c_k', 'c_v', 've_gate', 'value_embeds', 'wte', 'lm_head', 'lambdas'):
        if k in name:
            return k
    return name


def cosines(a, b):
    out = {}
    for k in a:
        if k in b:
            out.setdefault(group(k), []).append(torch.nn.functional.cosine_similarity(a[k].flatten().float(), b[k].flatten().float(), dim=0).item())
    return {g: sum(v) / len(v) for g, v in out.items()}


def crossing_rate(est, bits, sigma):
    """Share of quantized-site activations whose bin changes under one jitter y + sigma*a."""
    rates, ratios = {}, {}
    for name, out in est.outputs.items():
        if any(name.endswith(s) for s in QUANT_SITES):
            step = quant_step(out.float(), bits)
            a = torch.randn_like(out.float())
            from common import quant_codes
            changed = (quant_codes(out.float() + sigma * a, bits) != quant_codes(out.float(), bits)).float().mean().item()
            rates[name.split('.')[-2] + '.' + name.split('.')[-1]] = changed
            ratios[name.split('.')[-2] + '.' + name.split('.')[-1]] = (sigma / step.mean()).item()
    return rates, ratios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', type=int, nargs='+', default=[4, 2])
    ap.add_argument('--pops', type=int, nargs='+', default=[64, 256, 1024])
    ap.add_argument('--oracle', type=int, default=4096)
    ap.add_argument('--warm-steps', type=int, default=50, help='fp32 backprop steps before probing (init is atypical)')
    ap.add_argument('--out', default='probe_cosine.json')
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = tiny_config()
    rows = load_tokens(cfg.sequence_len, 8 * (args.warm_steps + 1)).to(DEVICE)
    model = make_model(cfg, DEVICE, 0)

    # warm up with fp32 backprop so activations have a realistic scale
    model.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for i in range(args.warm_steps):
        b = rows[8 * i:8 * (i + 1)]
        opt.zero_grad(); loss = model(b[:, :-1].contiguous(), b[:, 1:].contiguous()); loss.backward(); opt.step()
    model.requires_grad_(False)
    print(f'warm-up done, loss {loss.item():.3f}', flush=True)
    b = rows[-8:]
    x, y = b[:, :-1].contiguous(), b[:, 1:].contiguous()
    results = {}

    # (a) fp32: Dust vs backprop, the paper's diagnostic
    bp = backprop_gradients(model, x, y)
    results['fp32'] = {}
    for P in args.pops:
        est = DUST(model, small_recipe(cfg.n_layer, P), seed=1)
        results['fp32'][P] = cosines(dust_gradients(est, x, y), bp)
        est.close()
        print('fp32', P, json.dumps({k: round(v, 3) for k, v in results['fp32'][P].items()}), flush=True)

    # (b),(c) quantized activations: STE vs Dust vs large-P Dust oracle
    for bits in args.bits:
        res = {}
        q = ActQuant(model, bits, ste=True); ste = backprop_gradients(model, x, y); q.remove()
        est = DUST(model, small_recipe(cfg.n_layer, args.oracle), seed=2); q = ActQuant(model, bits)
        oracle = dust_gradients(est, x, y)
        res['crossing_rate_s0.2'], res['sigma_over_step'] = crossing_rate(est, bits, 0.2)
        res['ste_vs_oracle'] = cosines(ste, oracle)
        res['fp32bp_vs_oracle'] = cosines(bp, oracle)
        q.remove(); est.close()
        print(bits, 'bit crossing', json.dumps({k: round(v, 3) for k, v in res['crossing_rate_s0.2'].items()}), flush=True)
        print(bits, 'bit STE vs oracle', json.dumps({k: round(v, 3) for k, v in res['ste_vs_oracle'].items()}), flush=True)
        for P in args.pops:
            est = DUST(model, small_recipe(cfg.n_layer, P), seed=3); q = ActQuant(model, bits)
            g = dust_gradients(est, x, y)
            res[P] = dict(dust_vs_oracle=cosines(g, oracle), dust_vs_ste=cosines(g, ste))
            q.remove(); est.close()
            print(bits, 'bit P', P, 'vs oracle', json.dumps({k: round(v, 3) for k, v in res[P]['dust_vs_oracle'].items()}), flush=True)
        results[f'{bits}bit'] = res
    json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
