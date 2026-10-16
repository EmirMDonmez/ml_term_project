"""Hard-routed mixture-of-experts MLP dropped into Dust's GPT, with the relaxations backprop needs.

Routing modes (forward / what backprop sees through the argmax):
  dense   : Dust's original relu^2 MLP (no routing)                   -- reference
  soft    : y = sum_e p_e expert_e(x), p = softmax(logits)           -- differentiable upper reference
  hard    : y = expert_argmax(x); backprop gets NO signal to router    -- what Dust trains natively
  ste     : forward hard; backward through (onehot - p.detach() + p)  -- straight-through relaxation
  gumbel  : ste with Gumbel noise on logits at temperature tau        -- Gumbel-softmax ST relaxation
  random  : hard routing with a frozen random router                   -- control: does a LEARNED router matter?
All experts are computed for every token (small models); the routing mask selects. Expert width is
4*d/E so the parameter count matches the dense MLP for any E.
"""
import torch
from torch import nn
from torch.nn import functional as F

from common import GPTConfig, make_model


class MoEMLP(nn.Module):
    def __init__(self, d, n_experts, mode, tau=1.0):
        super().__init__()
        self.mode, self.tau, self.E = mode, tau, n_experts
        hidden = 4 * d // n_experts
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(nn.ModuleDict(dict(c_fc=nn.Linear(d, hidden, bias=False),
                                                        c_proj=nn.Linear(hidden, d, bias=False)))
                                     for _ in range(n_experts))
        self.last_assign = None  # [B, T] expert ids of the last forward, for load statistics

    def forward(self, x):
        logits = self.router(x)  # Dust jitters this Linear's output: a flipped argmax changes the loss
        outs = torch.stack([e['c_proj'](F.relu(e['c_fc'](x)).square()) for e in self.experts], -1)  # [B,T,d,E]
        if self.mode == 'soft':
            w = F.softmax(logits, -1)
        else:
            z = logits
            if self.mode == 'gumbel' and self.training:
                z = logits - torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-9)))
            idx = z.argmax(-1)
            self.last_assign = idx
            onehot = F.one_hot(idx, self.E).to(x.dtype)
            if self.mode in ('ste', 'gumbel'):
                p = F.softmax(z / self.tau, -1)
                w = onehot - p.detach() + p
            else:  # hard, random
                w = onehot
        return (outs * w.unsqueeze(-2)).sum(-1)


def moe_model(cfg, device, seed, n_experts=4, mode='hard', tau=1.0):
    """Dust's GPT with every block's MLP replaced by a MoEMLP; dense keeps the original."""
    model = make_model(cfg, device, seed)
    if mode == 'dense':
        return model
    g = torch.Generator().manual_seed(seed + 101)
    s = 3 ** 0.5 * cfg.n_embd ** (-0.5)
    for block in model.transformer.h:
        moe = MoEMLP(cfg.n_embd, n_experts, mode, tau).to(device)
        with torch.no_grad():
            for e in moe.experts:
                nn.init.uniform_(e['c_fc'].weight, -s, s)
                nn.init.uniform_(e['c_proj'].weight, -1.5 * (3 / e['c_proj'].weight.shape[1]) ** 0.5,
                                 1.5 * (3 / e['c_proj'].weight.shape[1]) ** 0.5)
            moe.router.weight.copy_(torch.randn(moe.router.weight.shape, generator=g).to(device) * s)
        if mode == 'random':
            moe.router.weight.requires_grad_(False)
        block.mlp = moe
    return model.requires_grad_(False)


def expert_load(model):
    """Fraction of tokens per expert in the last forward, averaged over blocks (routing collapse check)."""
    loads = []
    for block in model.transformer.h:
        if isinstance(block.mlp, MoEMLP) and block.mlp.last_assign is not None:
            loads.append(torch.bincount(block.mlp.last_assign.flatten(), minlength=block.mlp.E).float()
                         / block.mlp.last_assign.numel())
    return torch.stack(loads).mean(0).tolist() if loads else None
