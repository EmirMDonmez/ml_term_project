"""Train one (task, method) configuration and append a JSON record to results.jsonl.

python3 run.py --task copy --method dust --K 16 --V 16 --L 8 --population 64 --seed 0 --steps 2000 --lr 3e-3
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimators import METHODS, State, train_step  # noqa: E402
from model import BottleneckModel  # noqa: E402
from tasks import TASKS, check_capacity, credit_matrix, make_batch, oracle_codes, shapes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def defaults(**overrides):
    cfg = dict(
        task='copy', method='dust', K=16, V=16, L=8, population=64, seed=0, steps=2000, lr=3e-3,
        tau=1.0, anneal=0.0, sigma=1.0, chunk=256, logit_scale=0.0, diversity=0.0, dec_draws=0, antithetic=0, credit='task', gamma=0.9, baseline_decay=0.9,
        batch=64, d=64, n_layer=2, n_head=4, causal=False, eval_every=25, eval_n=512,
        device='mps', out=os.path.join(HERE, 'results.jsonl'), tag='', quiet=False,
    )
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def parse():
    d = defaults()
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=TASKS, default=d.task)
    p.add_argument('--method', choices=METHODS, default=d.method)
    for k in ('K', 'V', 'L', 'population', 'seed', 'steps', 'chunk', 'batch', 'd', 'n_layer', 'n_head',
              'eval_every', 'eval_n', 'dec_draws', 'antithetic'):
        p.add_argument('--' + k, type=int, default=getattr(d, k))
    for k in ('lr', 'tau', 'anneal', 'sigma', 'gamma', 'baseline_decay', 'logit_scale', 'diversity'):
        p.add_argument('--' + k, type=float, default=getattr(d, k))
    p.add_argument('--credit', choices=('task', 'all', 'decay'), default=d.credit)
    p.add_argument('--causal', action='store_true')
    p.add_argument('--device', default=d.device)
    p.add_argument('--out', default=d.out)
    p.add_argument('--tag', default='')
    p.add_argument('--quiet', action='store_true')
    return p.parse_args()


@torch.no_grad()
def evaluate(model, held, T_out, method=None, task=None):
    inp, query, target = held
    if method == 'oracle':   # the oracle arm never uses the encoder: evaluate it on the oracle codes too
        pred = model.decode_hard(oracle_codes(task, inp, model.K), query, T_out).argmax(-1)
    else:
        pred, _ = model.predict(inp, query, T_out)   # hard argmax codes, every other arm
    correct = pred == target
    return correct.float().mean().item(), correct.all(-1).float().mean().item()


def run_one(cfg, log=print):
    """Train; return the result record (also appended to cfg.out unless cfg.out is None)."""
    check_capacity(cfg.task, cfg.V, cfg.K)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    T_in, Q, T_out = shapes(cfg.task, cfg.L)
    model = BottleneckModel(cfg.V, cfg.K, cfg.d, cfg.n_layer, cfg.n_head, max_len=T_in + Q + 1,
                            causal=cfg.causal, logit_scale=cfg.logit_scale).to(device)
    params = list(model.decoder.parameters())
    if cfg.method not in ('oracle', 'frozen'):
        params += list(model.encoder.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    held_gen = torch.Generator(device=device).manual_seed(10_000 + cfg.seed)
    held = make_batch(cfg.task, cfg.eval_n, cfg.L, cfg.V, held_gen, device, K=cfg.K)
    credit = credit_matrix(cfg.task, cfg.L, cfg.credit, cfg.gamma, device)
    state = State(device, cfg.seed)
    tau0 = cfg.tau

    curve, first99, first100, fwd_dec = [], None, None, 1
    tok_acc, exact = evaluate(model, held, T_out, cfg.method, cfg.task)
    curve.append((0, tok_acc, exact))
    t0 = time.monotonic()
    step = 0
    for step in range(1, cfg.steps + 1):
        if cfg.anneal > 0:   # linear anneal of tau from tau0 down to anneal
            cfg.tau = tau0 + (cfg.anneal - tau0) * min(1.0, step / cfg.steps)
        batch = make_batch(cfg.task, cfg.batch, cfg.L, cfg.V, gen, device, K=cfg.K)
        opt.zero_grad(set_to_none=True)
        info = train_step(model, cfg.method, batch, credit, cfg, state)
        fwd_dec = info['fwd_dec']
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            tok_acc, exact = evaluate(model, held, T_out, cfg.method, cfg.task)
            curve.append((step, round(tok_acc, 4), round(exact, 4)))
            if first99 is None and tok_acc >= 0.99:
                first99 = step
            if first100 is None and exact >= 1.0:
                first100 = step
            if not cfg.quiet and (step % (cfg.eval_every * 8) == 0 or exact >= 1.0):
                log(f'  step {step:5d} loss {info["loss"]:.3f} tok {tok_acc:.3f} exact {exact:.3f} '
                    f'({time.monotonic() - t0:.0f}s)')
            if exact >= 1.0:
                break
    cfg.tau = tau0
    wall = time.monotonic() - t0
    rec = dict(
        task=cfg.task, method=cfg.method, K=cfg.K, V=cfg.V, L=cfg.L, population=cfg.population if cfg.method in ('dust', 'reinforce_loo') else 0,
        seed=cfg.seed, lr=cfg.lr, tau=cfg.tau, anneal=cfg.anneal, sigma=cfg.sigma if cfg.method == 'dust' else None,
        credit=cfg.credit, logit_scale=cfg.logit_scale, diversity=cfg.diversity, dec_draws=cfg.dec_draws if cfg.method in ('dust', 'reinforce_loo') else 0, antithetic=cfg.antithetic if cfg.method == 'dust' else 0, steps_run=step, max_steps=cfg.steps, batch=cfg.batch, d=cfg.d,
        final_tok_acc=round(tok_acc, 4), final_exact_acc=round(exact, 4),
        best_tok_acc=round(max(c[1] for c in curve), 4), best_exact_acc=round(max(c[2] for c in curve), 4),
        steps_to_99tok=first99, steps_to_100exact=first100,
        fwd_dec_per_step=fwd_dec, fwd_enc_per_step=1, bwd_per_step=1,
        wall_s=round(wall, 1), ms_per_step=round(1000 * wall / max(step, 1), 1),
        device=cfg.device, tag=cfg.tag, curve=curve,
    )
    if cfg.out:
        with open(cfg.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return rec


def main():
    args = parse()
    cfg = defaults(**vars(args))
    rec = run_one(cfg)
    print(json.dumps({k: v for k, v in rec.items() if k != 'curve'}))


if __name__ == '__main__':
    main()
