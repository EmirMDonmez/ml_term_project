"""Tests for dust_san.py (CPU, tiny config; float64 where the algebra is checked).

    python3 experiments/san/test_dust_san.py            # tests 0-3 and 5 on CPU
    python3 experiments/san/test_dust_san.py --mps      # also the SAN-dev MPS training smoke (test 4)

0  PARITY/RESUME: the functional forward equals model(x, y, 'none'); zero-jitter resume from R0/R1 at
   every layer reproduces the clean per-token loss; with the same random jitter on each D group's sites,
   the resumed forward equals the full forward.
1  R-EXACTNESS: autograd's dL/d(site) at every site is fed to `reassemble` as if it were the estimate;
   the reassembled weight gradient must equal autograd's (rel err < 1e-5, float64). Embedding untied
   for this test so both credit sources are checked separately. Run without and with MLP padding.
2  LOCAL-ORACLE: each L kind gets the TRUE downstream error as target; cosine and scale β of the local
   estimate to autograd's site gradient at 64/256/1024 draws.
3  COSINE LADDER: full estimator at P in {64,256,1024} after 30 Adam warm-up steps; cosine to backprop
   per parameter group.
4  MPS SMOKE: 20 Dust steps at SAN-dev (config.json), P=256, batch 8, seq 512; backprop arm with the same
   frozen groups, lr and data; measured cost per step.
5  D-SITE ORACLE: each D group's estimate vs autograd's same-token error (its actual target) and the full
   error, with the scale coefficient β; float64, CPU.
Results go to dust_san_results.md next to this file.
"""
import argparse
import json
import os
import sys
import time

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from dust_san import DUSTSAN, SAN, SANConfig, small_recipe, group_of, GAIN_PARAMS  # noqa: E402

OUT = []


def log(s=''):
    print(s, flush=True)
    OUT.append(s)


def tiny_config(d=64, vocab=512, layers=3):
    return SANConfig(vocab_size=vocab, d_model=d, num_heads=4, num_kv_heads=2, num_layers=layers,
                     qk_head_dim=16, v_head_dim=24, max_seq_len=64, engram_orders=(2, 3), engram_slots=256,
                     engram_layers=(1,), global_layers=(layers - 1,), sliding_window=12, mhc_lanes=4,
                     qkv_conv_taps=3, attn_impl='explicit')


def load_tokens(vocab, rows, T, offset=0):
    data = torch.load(os.path.join(ROOT, 'dust', 'data', 'val.pt'), map_location='cpu', weights_only=True)
    seq = data[offset:offset + rows, :T + 1].long() % vocab
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def cosine(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    if a.norm() == 0 or b.norm() == 0:
        return float('nan')
    return (a @ b / (a.norm() * b.norm())).item()


def autograd_reference(est, x, y):
    """Capture under autograd: returns (site errors dL/d site, parameter gradients) of the summed loss."""
    model = est.model
    model.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        est.capture(x, y)
        est.clean_loss.sum().backward()
    E = {s: est.cache[s].grad.detach().clone() for s in est.sites if est.cache[s].grad is not None}
    P = {n: p.grad.detach().clone() for n, p in model.named_parameters()}
    model.requires_grad_(False)
    return E, P


def warm_up(model, cfg, steps=30, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.requires_grad_(True)
    for i in range(steps):
        x, y = load_tokens(cfg.vocab_size, 8, 32, offset=8 * i)
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        opt.step()
    model.requires_grad_(False)
    return loss.item()


# ---------------------------------------------------------------------------- test 0
def test_parity_resume(model, cfg, x, y):
    log('## 0. Parity and resume (fp32)')
    est = DUSTSAN(model, small_recipe(cfg, 64, nrep=2, slab=128), seed=1)
    with torch.no_grad():
        est.capture(x, y)
        ref = model(x, y, loss_reduction='none').view_as(y)
        d = (est.clean_loss - ref).abs().max().item()
        log(f'- functional forward vs model forward: max |Δ per-token loss| = {d:.2e}')
        assert d < 1e-5
        worst = 0.0
        for l in range(cfg.num_layers):
            for kind in ('R0', 'R1'):
                worst = max(worst, (est.losses(x, y, (kind, l)) - est.clean_loss).abs().max().item())
        log(f'- zero-jitter resume from R0/R1 at every layer: max |Δ| = {worst:.2e}')
        assert worst < 1e-6
        # Zero jitter cannot show that the resumed path APPLIES the jitter (a resume that dropped it would
        # pass above). Same random jitter on each D group's sites: full forward vs resumed forward.
        worst, moved = 0.0, float('inf')
        for l in range(cfg.num_layers):
            writers = ['rattn', 'rmlp'] + (['inject'] if l in model.sites else [])
            for names, kind in ((writers, 'R0'), (['hub'], 'R1'), (['rpre', 'rpost', 'rres'], 'R0')):
                est.jitter = {f'{s}@{l}': 0.3 * torch.randn_like(est.cache[f'{s}@{l}']) for s in names}
                try:
                    full, resumed = est.losses(x, y), est.losses(x, y, (kind, l))
                finally:
                    est.jitter = {}
                worst = max(worst, (full - resumed).abs().max().item())
                moved = min(moved, (full - est.clean_loss).abs().max().item())
        log(f'- jittered resume (same jitter, full vs resumed forward, every D group): max |Δ| = {worst:.2e} '
            f'(the jitter moves the loss by >= {moved:.2e})')
        assert worst < 1e-5 and moved > 1e-3
    log()


# ---------------------------------------------------------------------------- test 1
def test_r_exactness(model, cfg, x, y, label):
    log(f'## 1. R-exactness, float64, {label}')
    model = model.double()
    model.lm_head.weight = nn.Parameter(model.embedding.weight.detach().clone())   # untie: two sources
    est = DUSTSAN(model, small_recipe(cfg, 64, nrep=2, slab=128, train_gains=True), seed=1)
    E, P = autograd_reference(est, x, y)
    G = est.reassemble(E)
    rows, worst, zero = {}, 0.0, []
    for name, g in P.items():
        got = G[name].double()
        err = (got - g).norm().item()
        if g.norm() == 0:          # a zero reference would make the comparison trivial
            zero.append(name)
        rel = err / g.norm().item() if g.norm() > 0 else err
        grp = group_of(name) if name != 'lm_head.weight' else 'embedding (output role)'
        grp = 'embedding (input role)' if name == 'embedding.weight' else grp
        rows[grp] = max(rows.get(grp, 0.0), rel)
        worst = max(worst, rel)
    log('| group | max rel err over layers |')
    log('|---|---|')
    for grp in sorted(rows):
        log(f'| {grp} | {rows[grp]:.2e} |')
    # Sinkhorn null space: the exact gradient of the res logits has zero row sums (exact invariance) and
    # ~zero column sums (invariance up to the 20-iteration truncation).
    rs, cs = [], []
    for l in range(cfg.num_layers):
        g = E[f'rres@{l}'].view(-1, cfg.mhc_lanes, cfg.mhc_lanes)
        rs.append(g.sum(-1).norm().item() / g.norm().item())
        cs.append(g.sum(-2).norm().item() / g.norm().item())
    log(f'- Sinkhorn null space of the true res-logit error: |row sums|/|g| = {max(rs):.1e}, '
        f'|col sums|/|g| = {max(cs):.1e} (the projected noise drops exactly these components)')
    # Bias ceiling of the noise projections: cosine(P g, g) per layer for the exact res-logit error g.
    ceil = []
    for l in range(cfg.num_layers):
        g = E[f'rres@{l}'].view(-1, cfg.mhc_lanes, cfg.mhc_lanes)
        row = g - g.mean(-1, keepdim=True)
        dbl = row - row.mean(-2, keepdim=True)
        ceil.append(f'L{l}: row {cosine(row, g):.3f} / double {cosine(dbl, g):.3f}')
    log("- projection bias ceiling cosine(P g, g) on the true res-logit error: " + ', '.join(ceil))
    log(f'- reference gradients with zero norm (would pass trivially): {len(zero)} of {len(P)}'
        + (f' -> {zero}' if zero else ''))
    assert not zero, f'zero reference gradients: {zero}'
    log(f'- worst relative error: {worst:.2e}  -> {"PASS" if worst < 1e-5 else "FAIL"}')
    assert worst < 1e-5
    model.lm_head.weight = model.embedding.weight   # re-tie
    model.float()
    log()


# ---------------------------------------------------------------------------- test 2
def test_local_oracle(model, cfg, x, y, draws=(64, 256, 1024)):
    log('## 2. Local oracle (true downstream error as target), float64: cosine / β to autograd site gradient')
    log('β = <ĝ, g>/|g|² (-> 1 iff unbiased in scale; cosine alone cannot see a wrong σ divisor or factor)')
    model = model.double()
    est = DUSTSAN(model, small_recipe(cfg, 64, nrep=8, slab=128, train_gains=True), seed=2)
    E, _ = autograd_reference(est, x, y)
    C, L = est.cache, cfg.num_layers
    gO = {l: E[f'hub@{l}'] for l in range(L)}
    gA = {l: E[f'hub@{l}'] * C[f'sg@{l}'].detach() for l in range(L)}
    g_r = {l: E[f'rattn@{l}'] for l in range(L)}
    g_m = {l: E[f'rmlp@{l}'] for l in range(L)}
    g_i = {l: E[f'inject@{l}'] for l in model.sites}
    kinds = [
        ('q (γ n/a)', lambda K: est.local_attention('q', K, gA), 'q'),
        ('k γ=0.98', lambda K: est.local_attention('k', K, gA), 'k'),
        ('k γ=1', lambda K: with_gamma(est, 1.0, lambda: est.local_attention('k', K, gA)), 'k'),
        ('v γ=0.98', lambda K: est.local_attention('v', K, gA), 'v'),
        ('v γ=1', lambda K: with_gamma(est, 1.0, lambda: est.local_attention('v', K, gA)), 'v'),
        ('qn (QK-norm gain site)', lambda K: est.local_attention('qn', K, gA), 'qn'),
        ('kn γ=1', lambda K: with_gamma(est, 1.0, lambda: est.local_attention('kn', K, gA)), 'kn'),
        ('gate (per-channel, antithetic)', lambda K: est.local_gate(K, gO), 'zg'),
        ('op (out_proj -> sandwich norm)', lambda K: est.local_op(K, g_r), 'op'),
        ('h (pre-SiLU hidden)', lambda K: est.local_h(K, g_m), 'h'),
        ('lc (cond_v logits)', lambda K: est.local_lc(K, g_m), 'lc'),
        ('ek (engram key gate)', lambda K: est.local_ek(K, g_i), 'ek'),
    ]
    log('| kind | ' + ' | '.join(f'K={K}' for K in draws) + ' |')
    log('|---|' + '---|' * len(draws))
    with torch.no_grad():
        for label, fn, site in kinds:
            cells = []
            for K in draws:
                errs = fn(K)
                a = torch.cat([errs[s].flatten().double() for s in sorted(errs)])
                b = torch.cat([E[s].flatten().double() for s in sorted(errs)])
                cells.append(f'{cosine(a, b):.3f} / {scale(a, b):.2f}')
            log(f'| {label} | ' + ' | '.join(cells) + ' |')
    model.float()
    log()


def scale(a, b):
    """Regression coefficient of the estimate on the reference: E[β] = 1 for an unbiased estimate."""
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b / (b @ b)).item() if b.norm() > 0 else float('nan')


def with_gamma(est, gamma, fn):
    old = est.settings.gamma
    est.settings.gamma = gamma
    try:
        return fn()
    finally:
        est.settings.gamma = old


# ---------------------------------------------------------------------------- test 3
def test_cosine_ladder(model, cfg, x, y, pops=(64, 256, 1024)):
    log('## 3. Cosine ladder (fp32, after 30 Adam warm-up steps): cosine(Dust estimate, backprop) per group')
    est0 = DUSTSAN(model, small_recipe(cfg, 64, nrep=2, slab=128), seed=3)
    _, P = autograd_reference(est0, x, y)
    groups = {}
    for n in P:
        groups.setdefault(group_of(n), []).append(n)
    table, ratios, betas = {g: [] for g in groups}, {g: [] for g in groups}, {g: [] for g in groups}
    for P_ in pops:
        est = DUSTSAN(model, small_recipe(cfg, P_, slab=128, train_gains=True), seed=3)
        t0 = time.time()
        G, _ = est.estimate(x, y)
        dt = time.time() - t0
        for g, names in groups.items():
            a = torch.cat([G[n].flatten().float() for n in names])
            b = torch.cat([P[n].flatten().float() for n in names])
            table[g].append(cosine(a, b))
            betas[g].append(scale(a, b))
            ratios[g].append((a.norm() / b.norm()).item() if b.norm() > 0 else float('nan'))
        log(f'- P={P_}: recipe writers={est.settings.writers} hubs={est.settings.hubs} '
            f'routers={est.settings.routers} emb={est.settings.embedding} head={est.settings.head} '
            f'local={est.settings.local} nrep={est.settings.nrep}; {dt:.1f}s on CPU')
    log()
    log('β = <ĝ, ∇>/|∇|² (scale bias; noisy at small P), ‖ĝ‖/‖∇‖ (inflated by variance).')
    log('| group | ' + ' | '.join(f'cos (β) P={p}' for p in pops) + ' | ' + ' | '.join(f'‖ĝ‖/‖∇‖ P={p}' for p in pops) + ' |')
    log('|---|' + '---|' * (2 * len(pops)))
    for g in sorted(table):
        log(f'| {g} | ' + ' | '.join(f'{c:.3f} ({b:.2f})' for c, b in zip(table[g], betas[g])) + ' | '
            + ' | '.join(f'{r:.2f}' for r in ratios[g]) + ' |')
    log()
    return table


# ---------------------------------------------------------------------------- test 4
def test_mps_smoke(steps=20, population=256, batch=8, seq=512, lr=0.1, momentum=0.9, nrep=4):
    log(f'## 4. MPS smoke: SAN-dev, P={population}, batch {batch}, seq {seq}, {steps} steps, SGD lr={lr} momentum={momentum}, nrep={nrep}')
    dev = torch.device('mps')
    cfg = SANConfig.from_json(os.path.join(HERE, 'config.json'))
    torch.manual_seed(0)
    model = SAN(cfg).to(dev).requires_grad_(False)
    data = torch.load(os.path.join(ROOT, 'dust', 'data', 'train_1M.pt'), map_location='cpu', weights_only=True)
    recipe = small_recipe(cfg, population, nrep=nrep, lr=lr, momentum=momentum)
    log(f'- recipe: writers={recipe.writers} hubs={recipe.hubs} routers={recipe.routers} emb={recipe.embedding} '
        f'head={recipe.head} local={recipe.local} gains frozen={not recipe.train_gains}')
    est = DUSTSAN(model, recipe, seed=0)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    losses, times, peak = [], [], 0
    for step in range(steps):
        rows = data[step * batch:(step + 1) * batch, :seq + 1].long().to(dev)
        x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
        torch.mps.synchronize()
        t0 = time.time()
        loss = est.step(x, y, opt)
        torch.mps.synchronize()
        times.append(time.time() - t0)
        peak = max(peak, torch.mps.driver_allocated_memory())
        losses.append(loss)
        print(f'  step {step + 1:2d} loss {loss:.4f} {times[-1]:.1f}s', flush=True)
    log('- loss trajectory: ' + ', '.join(f'{v:.3f}' for v in losses))
    log(f'- s/step: mean {sum(times) / len(times):.1f} (first {times[0]:.1f}, last {times[-1]:.1f}); '
        f'peak MPS driver memory {peak / 2**30:.2f} GB')
    # backprop reference with the same optimizer and data (loss for context, time for the cost ratio)
    torch.manual_seed(0)
    ref = SAN(cfg).to(dev)
    if not recipe.train_gains:   # DESIGN §3.3 freezing rule: frozen in BOTH arms
        for name, p in ref.named_parameters():
            if group_of(name) in GAIN_PARAMS:
                p.requires_grad_(False)
    opt = torch.optim.SGD([p for p in ref.parameters() if p.requires_grad], lr=lr, momentum=momentum)
    ref_losses, ref_times = [], []
    for step in range(steps):
        rows = data[step * batch:(step + 1) * batch, :seq + 1].long().to(dev)
        torch.mps.synchronize()
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        loss = ref(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())
        loss.backward()
        opt.step()
        torch.mps.synchronize()
        ref_times.append(time.time() - t0)
        ref_losses.append(loss.item())
    fwd_times = []
    with torch.no_grad():
        for step in range(5):
            rows = data[step * batch:(step + 1) * batch, :seq + 1].long().to(dev)
            torch.mps.synchronize()
            t0 = time.time()
            ref(rows[:, :-1].contiguous(), rows[:, 1:].contiguous())
            torch.mps.synchronize()
            fwd_times.append(time.time() - t0)
    log('- backprop SGD, same lr/data/frozen gains (context): ' + ', '.join(f'{v:.3f}' for v in ref_losses))
    bp, fw, du = sum(ref_times[1:]) / (len(ref_times) - 1), sum(fwd_times[1:]) / (len(fwd_times) - 1), sum(times[1:]) / (len(times) - 1)
    draws = est.settings
    n_fwd = (sum(draws.writers) + sum(draws.hubs) + sum(draws.routers) + draws.embedding) // draws.nrep
    log(f'- cost per step (mean over steps 2..{steps}): Dust {du:.1f} s, backprop fwd+bwd+SGD {bp:.2f} s, '
        f'plain forward {fw:.2f} s -> Dust / backprop = {du / bp:.0f}x, Dust / forward = {du / fw:.0f}x '
        f'({n_fwd} draw forwards of batch {batch}x{draws.nrep} plus {draws.head} head slabs and the local kinds)')
    log()


# ---------------------------------------------------------------------------- test 5
def test_direct_oracle(model, cfg, x, y, K=1024, nrep=8):
    """Every D site (and the head) alone against autograd: its actual target is the SAME-TOKEN error
    ∂L_t/∂y_t (Dust's γ=0 reward), computed with one backward per position. β -> 1 iff unbiased."""
    log(f'## 5. D-site oracle (float64, K={K} draws per group, nrep={nrep}, default σ): estimate vs autograd')
    model = model.double()
    est = DUSTSAN(model, small_recipe(cfg, 64, nrep=nrep, slab=128), seed=5)
    B, T, L, n = x.shape[0], x.shape[1], cfg.num_layers, cfg.mhc_lanes
    sites = ['x0'] + [f'{k}@{l}' for l in range(L) for k in ('rattn', 'rmlp', 'hub', 'rpre', 'rpost', 'rres')]
    sites += [f'inject@{l}' for l in model.sites] + ['logits']
    model.requires_grad_(True)
    with torch.enable_grad():
        est.capture(x, y)
        outs = [est.cache[s] for s in sites]
        full = dict(zip(sites, torch.autograd.grad(est.clean_loss.sum(), outs, retain_graph=True)))
        diag = {s: torch.zeros_like(o) for s, o in zip(sites, outs)}
        for t in range(T):
            for s, g in zip(sites, torch.autograd.grad(est.clean_loss[:, t].sum(), outs, retain_graph=True)):
                diag[s][:, t] = g[:, t]
    model.requires_grad_(False)

    def proj(g):   # the rres estimate targets the projection of the error the noise is restricted to
        g = g.view(B, T, n, n)
        g = g - g.mean(-1, keepdim=True)
        if est.settings.res_projection == 'double':
            g = g - g.mean(-2, keepdim=True)
        return g.reshape(B, T, n * n)
    with torch.no_grad():
        est.capture(x, y)
        E = {}
        for l in range(L):
            writers = [f'rattn@{l}', f'rmlp@{l}'] + ([f'inject@{l}'] if l in model.sites else [])
            E.update(est.direct_errors(writers, K, resume=('R0', l)))
            E.update(est.direct_errors([f'hub@{l}'], K, resume=('R1', l)))
            routers = [f'rpre@{l}', f'rpost@{l}'] + ([f'rres@{l}'] if l < L - 1 else [])   # as `estimate`
            E.update(est.direct_errors(routers, K, resume=('R0', l)))
        E.update(est.direct_errors(['x0'], K))
        unit = nrep * (cfg.vocab_size // est.settings.slab)
        E['logits'] = est.head_error(max(unit, 4 * K // unit * unit))
        alone = {s: est.direct_errors([s], K, resume=('R0', 0))[s] for s in ('rpre@0', 'rres@0')}
    log('| site | cos (same-token) | β (same-token) | cos (full) | β (full) | ‖same-token‖/‖full‖ |')
    log('|---|---|---|---|---|---|')
    for s in sites:
        if s not in E:
            continue
        g, gd, gf = E[s].double(), diag[s].double(), full[s].double()
        if s.startswith('rres'):
            gd, gf = proj(gd), proj(gf)
        log(f'| {s} | {cosine(g, gd):.3f} | {scale(g, gd):.2f} | {cosine(g, gf):.3f} | {scale(g, gf):.2f} | '
            f'{(gd.norm() / gf.norm()).item():.3g} |')
    last = full[f'rres@{L - 1}'].norm().item()
    log(f'- rres@{L - 1} (last layer): |autograd error| = {last:.1e} (exactly 0 up to round-off: the final Sinkhorn '
        f'step makes columns sum to 1 and the head reads the lane mean), so `estimate` no longer draws it.')
    for s, a in alone.items():
        ref = diag[s].double() if s == 'rpre@0' else proj(diag[s].double())
        log(f'- {s} jittered alone (no co-jitter): cos {cosine(a, ref):.3f}, β {scale(a.double(), ref):.2f}; '
            f'|∇ {s}| / |∇ rpost@0| = {(full[s].norm() / full["rpost@0"].norm()).item():.1e}.')
    log('  At layer 0 the lanes are identical copies of x0, so the pre/res logits barely matter; in the joint '
        'router group they are swamped by rpost interference (variance, not bias).')
    model.float()
    log()


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mps', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--lr', type=float, default=0.1)
    ap.add_argument('--steps', type=int, default=20)
    ap.add_argument('--out', default=os.path.join(HERE, 'dust_san_results.md'),
                    help='results file; with --only, sections of an existing file are merged, not overwritten')
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    log('# dust_san results')
    log(f'torch {torch.__version__}; tests 0-3 on CPU at a tiny config; test 4 on MPS at SAN-dev.')
    log()
    cfg = tiny_config()
    torch.manual_seed(0)
    model = SAN(cfg).requires_grad_(False)
    log(f'tiny config: {cfg}')
    final = warm_up(model, cfg)
    log(f'warm-up: 30 Adam steps (lr 3e-3, batch 8x32 of val tokens mod {cfg.vocab_size}), final loss {final:.3f}')
    log()
    x, y = load_tokens(cfg.vocab_size, 4, 32, offset=400)
    run = lambda name: not args.only or name in args.only.split(',')
    if run('0'):
        test_parity_resume(model, cfg, x, y)
    if run('1'):
        test_r_exactness(model, cfg, x, y, 'd=64 (n=64, no MLP padding)')
        cfg96 = tiny_config(d=96)
        torch.manual_seed(1)
        m96 = SAN(cfg96).requires_grad_(False)
        warm_up(m96, cfg96, steps=10)
        test_r_exactness(m96, cfg96, x, y, 'd=96 (n=128, MLP padded by 32; engram sub_dim 48)')
    if run('2'):
        test_local_oracle(model, cfg, x, y)
    if run('3'):
        test_cosine_ladder(model, cfg, x, y)
    if run('5'):
        test_direct_oracle(model, cfg, x, y)
    if args.mps and run('4'):
        test_mps_smoke(steps=args.steps, lr=args.lr)
    path = args.out
    text = '\n'.join(OUT) + '\n'
    if args.only and os.path.exists(path):
        text = merge_sections(open(path).read(), text)
    with open(path, 'w') as f:
        f.write(text)
    print(f'wrote {path}')


def split_sections(text):
    """'## ...' sections -> dict {key: [texts]}: key N for '## N. ...' (a test may log several), the full
    title for an unnumbered '## ' heading (e.g. the deviations), '' for the preamble."""
    out, key, buf = {}, '', []
    for line in text.splitlines():
        if line.startswith('## '):
            out.setdefault(key, []).append('\n'.join(buf).rstrip('\n'))
            key, buf = (line[3:].split('.', 1)[0] if line[3:4].isdigit() else line[3:].strip()), []
        buf.append(line)
    out.setdefault(key, []).append('\n'.join(buf).rstrip('\n'))
    return out


def merge_sections(old, new):
    """Replace in `old` every section whose key appears in `new` (and the preamble); keep the rest.
    Numbered sections are ordered by number, unnumbered ones follow in their original order."""
    o, n = split_sections(old), split_sections(new)
    order = {k: i for i, k in enumerate(list(o) + [k for k in n if k not in o])}
    keys = sorted(set(o) | set(n), key=lambda k: (-1, 0) if k == '' else (0, int(k)) if k.isdigit() else (1, order[k]))
    merged = [s for k in keys for s in n.get(k, o.get(k, []))]
    return '\n\n'.join(s for s in merged if s) + '\n'


if __name__ == '__main__':
    main()
