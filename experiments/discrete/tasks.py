"""Synthetic tasks whose solution MUST pass through a discrete bottleneck of K codes.

Every task returns (inp, query, target, credit):
  inp     [B, T_in]   input tokens in [0, V)
  query   [B, Q]      extra tokens the decoder sees (Q=0 for most tasks)
  target  [B, T_out]  output tokens in [0, V)
  credit  [T_in, T_out] which code positions t may affect which output positions s
                      (used by the per-position reward in dust / reinforce)

All tasks have a known optimal channel code (`oracle_codes`) so 100% accuracy is attainable.
Data is sampled fresh every step from a torch.Generator (effectively infinite), the held-out set
uses a disjoint generator seed.
"""
import torch

TASKS = ('copy', 'sort', 'recall', 'compress', 'mod')


def shapes(task, L):
    """(T_in, Q, T_out) for the task at length L."""
    if task in ('copy', 'sort', 'mod'):
        return L, 0, L
    if task == 'recall':  # L key/value pairs, one query key, one value out
        return 2 * L, 1, 1
    if task == 'compress':  # each of L/2 tokens written twice; K*K >= V so two codes carry one token
        assert L % 2 == 0
        return L, 0, L // 2
    raise ValueError(task)


def check_capacity(task, V, K):
    if task in ('copy', 'sort', 'recall') and K < V:
        raise ValueError(f'{task} needs K >= V for a lossless code (K={K}, V={V})')
    if task == 'compress' and K * K < V:
        raise ValueError(f'compress needs K*K >= V (K={K}, V={V})')
    if task == 'mod' and K >= V:
        raise ValueError('mod is only interesting with K < V')


def credit_matrix(task, L, mode='task', gamma=0.9, device='cpu'):
    """credit[t, s] = weight of output position s in the reward of code position t.

    mode 'task': the true dependency structure (identity for copy/mod, all-ones for sort/recall,
                 pair->slot for compress); 'all': every code gets every output's reward;
                 'decay': gamma^|t-s| (a soft locality prior for tasks where it is unknown).
    """
    T_in, _, T_out = shapes(task, L)
    if mode == 'all':
        return torch.ones(T_in, T_out, device=device)
    if mode == 'decay':
        t = torch.arange(T_in, device=device)[:, None]
        s = torch.arange(T_out, device=device)[None, :]
        return gamma ** (t - s).abs().float()
    assert mode == 'task'
    if task in ('copy', 'mod'):
        return torch.eye(L, device=device)
    if task in ('sort', 'recall'):
        return torch.ones(T_in, T_out, device=device)
    if task == 'compress':
        c = torch.zeros(T_in, T_out, device=device)
        for i in range(T_out):
            c[2 * i, i] = 1.0
            c[2 * i + 1, i] = 1.0
        return c
    raise ValueError(task)


def make_batch(task, B, L, V, gen, device='cpu', K=None):
    """Sample one batch on the generator's device, then move to `device`."""
    gd = gen.device
    if task in ('copy', 'sort', 'mod'):
        inp = torch.randint(V, (B, L), generator=gen, device=gd)
        if task == 'copy':
            target = inp.clone()
        elif task == 'sort':
            target = inp.sort(-1).values
        else:
            target = inp % K
        query = inp.new_zeros(B, 0)
    elif task == 'recall':
        assert L <= V, 'need L distinct keys drawn from V'
        # distinct keys per row via argsort of random scores; values arbitrary
        keys = torch.rand(B, V, generator=gen, device=gd).argsort(-1)[:, :L]
        vals = torch.randint(V, (B, L), generator=gen, device=gd)
        inp = torch.stack([keys, vals], -1).reshape(B, 2 * L)
        which = torch.randint(L, (B,), generator=gen, device=gd)
        query = keys.gather(1, which[:, None])
        target = vals.gather(1, which[:, None])
    elif task == 'compress':
        n = L // 2
        x = torch.randint(V, (B, n), generator=gen, device=gd)
        inp = x.repeat_interleave(2, dim=1)
        target = x
        query = inp.new_zeros(B, 0)
    else:
        raise ValueError(task)
    return inp.to(device), query.to(device), target.to(device)


def oracle_codes(task, inp, K):
    """A known channel code that makes the task solvable by the decoder alone (upper-bound control)."""
    if task in ('copy', 'sort', 'recall'):
        return inp  # identity, needs K >= V
    if task == 'mod':
        return inp % K
    if task == 'compress':
        codes = inp.clone()
        codes[:, 0::2] = inp[:, 0::2] // K
        codes[:, 1::2] = inp[:, 1::2] % K
        return codes
    raise ValueError(task)
