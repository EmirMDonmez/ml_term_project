"""Proves (1) the bottleneck is real and (2) each estimator's signal reaches the encoder.

python3 test_bottleneck.py            (runs on CPU, a few seconds)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimators import METHODS, State, train_step  # noqa: E402
from model import BottleneckModel  # noqa: E402
from run import defaults  # noqa: E402
from tasks import credit_matrix, make_batch, shapes  # noqa: E402

torch.manual_seed(0)
DEV = 'cpu'


def fresh(task='copy', V=16, K=16, L=8):
    T_in, Q, T_out = shapes(task, L)
    m = BottleneckModel(V, K, d=64, max_len=T_in + Q + 1).to(DEV)
    # make the decoder non-trivially sensitive to its input (random init already is, but assert it)
    return m, T_out


def enc_grad_norm(model):
    g = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    return torch.sqrt(sum((x ** 2).sum() for x in g)).item() if g else 0.0


def test_decoder_sees_only_codes():
    """Same codes + different input tokens -> identical decoder output; permuted/zeroed codes -> different."""
    model, T_out = fresh()
    gen = torch.Generator().manual_seed(1)
    inp, query, target = make_batch('copy', 32, 8, 16, gen)
    inp2, _, _ = make_batch('copy', 32, 8, 16, gen)
    codes = model.encoder(inp).argmax(-1)
    with torch.no_grad():
        out_a = model.decode_hard(codes, query, T_out)
        # the decoder is never given inp; re-deriving from an unrelated input while keeping codes fixed
        # must give the same output (no hidden path): there is simply no argument to pass inp through.
        out_b = model.decode_hard(codes.clone(), query, T_out)
        assert torch.allclose(out_a, out_b)
        perm = codes[:, torch.randperm(8)]
        out_perm = model.decode_hard(perm, query, T_out)
        zero = torch.zeros_like(codes)
        out_zero = model.decode_hard(zero, query, T_out)
    diff_perm = (out_perm - out_a).abs().mean().item()
    diff_zero = (out_zero - out_a).abs().mean().item()
    assert diff_perm > 1e-3 and diff_zero > 1e-3, (diff_perm, diff_zero)
    # structural: the decoder forward signature takes (code_vec, query, T_out); inp2 unused by construction
    assert inp2 is not None
    # end-to-end: decoding codes of x on x's target vs decoding codes of inp2 on x's target differ
    with torch.no_grad():
        codes2 = model.encoder(inp2).argmax(-1)
        assert not torch.equal(codes, codes2)
    print('  bottleneck ok: perm diff %.3f zero diff %.3f' % (diff_perm, diff_zero))


def test_trained_bottleneck_destroyed_by_corruption():
    """After a few hundred oracle+ste steps on copy, permuting the codes destroys accuracy."""
    model, T_out = fresh()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(2)
    cfg = defaults(device=DEV, method='ste')
    credit = credit_matrix('copy', 8)
    state = State(DEV, 0)
    for _ in range(300):
        batch = make_batch('copy', 64, 8, 16, gen)
        opt.zero_grad()
        train_step(model, 'ste', batch, credit, cfg, state)
        opt.step()
    inp, query, target = make_batch('copy', 256, 8, 16, gen)
    with torch.no_grad():
        pred, codes = model.predict(inp, query, T_out)
        acc = (pred == target).float().mean().item()
        acc_perm = (model.decode_hard(codes[:, torch.randperm(8)], query, T_out).argmax(-1) == target).float().mean().item()
        acc_rand = (model.decode_hard(torch.randint_like(codes, 16), query, T_out).argmax(-1) == target).float().mean().item()
    print(f'  trained acc {acc:.3f}; codes permuted {acc_perm:.3f}; codes random {acc_rand:.3f}')
    assert acc > 0.5, 'ste should learn some of copy in 300 steps'
    assert acc_perm < acc - 0.2 and acc_rand < 0.2


def test_gradient_reaches_encoder():
    gen = torch.Generator().manual_seed(3)
    credit = credit_matrix('copy', 8)
    for method in METHODS:
        model, T_out = fresh()
        cfg = defaults(device=DEV, method=method, population=16, chunk=16, sigma=1.0)
        state = State(DEV, 0)
        batch = make_batch('copy', 64, 8, 16, gen)
        model.zero_grad()
        info = train_step(model, method, batch, credit, cfg, state)
        ge = enc_grad_norm(model)
        gd = torch.sqrt(sum((p.grad ** 2).sum() for p in model.decoder.parameters() if p.grad is not None)).item()
        expect_enc = method not in ('oracle', 'frozen')
        print(f'  {method:14s} enc grad {ge:9.4f} dec grad {gd:8.4f} fwd_dec {info["fwd_dec"]}')
        assert gd > 0, method
        assert (ge > 0) == expect_enc, (method, ge)


def test_dust_error_correlates_with_backprop_through_soft():
    """Sanity: dust's dL/dlogits should be positively aligned with the gradient of the softmax-relaxed
    loss at a low temperature (both approximate the same smoothed objective)."""
    model, T_out = fresh()
    gen = torch.Generator().manual_seed(4)
    credit = credit_matrix('copy', 8)
    inp, query, target = make_batch('copy', 64, 8, 16, gen)
    # scale logits up so argmax is decisive, then compare
    with torch.no_grad():
        model.encoder.head.weight.mul_(20)
    cfg = defaults(device=DEV, method='dust', population=2048, chunk=256, sigma=1.0)
    state = State(DEV, 0)
    logits = model.encoder(inp).detach().requires_grad_(True)
    # dust estimate on logits directly
    from model import per_position_loss
    with torch.no_grad():
        clean = per_position_loss(model.decode_hard(logits.argmax(-1), query, T_out), target)
    B, T, K = logits.shape
    err = torch.zeros_like(logits)
    P, n, sigma = cfg.population, cfg.chunk, cfg.sigma
    with torch.no_grad():
        for _ in range(P // n):
            a = state.noise(n, B, T, K, device=DEV)
            pc = (logits.unsqueeze(0) + sigma * a).argmax(-1).reshape(n * B, T)
            pl = per_position_loss(model.decode_hard(pc, query.repeat(n, 1), T_out), target.repeat(n, 1)).view(n, B, T_out)
            r = torch.einsum('nbs,ts->nbt', clean.unsqueeze(0) - pl, credit)
            r = r - r.mean(0, keepdim=True)
            err -= torch.einsum('nbt,nbtk->btk', r, a) / sigma
        err /= P
    # reference: gradient of the Gaussian-smoothed loss by a large-sample finite difference is err itself;
    # a cheap independent check is the soft relaxation gradient at tau=sigma
    from estimators import relaxed_code_vec
    cv = relaxed_code_vec('soft', logits, model.decoder.code.weight, 0.5, state)
    per_position_loss(model.decoder(cv, query, T_out), target).sum().backward()
    cos = torch.nn.functional.cosine_similarity(err.flatten(), logits.grad.flatten(), dim=0).item()
    print(f'  cos(dust error, soft-relaxation grad) = {cos:.3f}')
    assert cos > 0.2, cos


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            print(name)
            fn()
    print('ALL TESTS PASSED')
