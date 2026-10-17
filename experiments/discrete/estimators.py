"""Gradient estimators for the encoder (everything upstream of the hard argmax).

The decoder is differentiable and is trained by ordinary backprop in EVERY arm; the arms differ only
in how the encoder's code logits receive an error signal:

  soft      continuous relaxation: decoder sees softmax(logits/tau) @ E during training, hard argmax
            at eval (train/test mismatch is the known failure mode; `anneal` lowers tau over training)
  ste       hard forward (one-hot of argmax), backward through onehot - p.detach() + p
  gumbel    Gumbel-softmax straight-through (Jang et al. 2017; Maddison et al. 2017), temperature tau
  reinforce sample codes from softmax(logits); score-function gradient with a moving-average baseline;
            'reinforce' uses PER-POSITION rewards (code t is paid by the loss at the outputs it can
            affect, via the task's credit matrix); 'reinforce_seq' pays every code the sequence loss
  reinforce_loo compute-matched REINFORCE: P categorical samples per position per step (the same P extra
            decoder forwards as dust), per-position rewards through the credit matrix, leave-one-out
            baseline across the P samples (RLOO; Kool et al. 2019), decoder trained on the clean hard
            pass (+ dec_draws sampled codes) exactly as in the dust arm. The ONLY differences from dust
            are the perturbation (categorical sample vs Gaussian jitter on the logits) and the weighting
            (onehot - p score function vs a / sigma).
  dust      (ours) Dust-style activation jitter on the code LOGITS: P draws of a ~ N(0, I) per position,
            codes = argmax(logits + sigma a), one extra DECODER forward per draw, per-position reward
            r = clean loss - perturbed loss routed through the credit matrix, centered across the draw
            chunk, error = -(1/(P sigma)) sum_i r_i a_i, then logits.backward(error) sends the error
            through the encoder by backprop (hybrid: zeroth-order across the argmax, first-order below).
            NOTE (perturbed optimizers): with Gaussian noise on the logits this is exactly the
            perturbed-argmax gradient of Berthet et al. 2020 ("Learning with differentiable perturbed
            optimizers"), estimated with a per-position reward and Dust's centering; the only
            difference from Dust proper is that the jitter sits on the encoder's output instead of
            on every layer (dust_full, left as future work).
  oracle    codes fixed to the known optimal channel code (decoder-only training; upper bound)
  frozen    encoder frozen at its random init (decoder-only training; lower bound / bottleneck check)
"""
import torch
import torch.nn.functional as F

from model import per_position_loss

METHODS = ('soft', 'ste', 'gumbel', 'reinforce', 'reinforce_seq', 'reinforce_loo', 'dust', 'oracle', 'frozen')


class State:
    """Per-run mutable state: RNG for noise/sampling and the REINFORCE baselines."""

    def __init__(self, device, seed):
        self.gen = torch.Generator(device=device).manual_seed(seed + 101)
        self.baseline = None   # [T_in] EMA of per-position rewards (reinforce) or scalar (reinforce_seq)

    def noise(self, *shape, device):
        return torch.randn(*shape, generator=self.gen, device=device)


def relaxed_code_vec(method, logits, E, tau, state):
    """Relaxed/straight-through code vectors [B, T, d] for soft / ste / gumbel."""
    if method == 'soft':
        return F.softmax(logits / tau, -1) @ E
    if method == 'ste':
        p = F.softmax(logits / tau, -1)
        onehot = F.one_hot(logits.argmax(-1), logits.shape[-1]).to(p.dtype)
        return (onehot - p.detach() + p) @ E
    if method == 'gumbel':
        u = torch.rand(logits.shape, generator=state.gen, device=logits.device).clamp_(1e-10, 1 - 1e-10)
        g = -torch.log(-torch.log(u))
        y = F.softmax((logits + g) / tau, -1)
        onehot = F.one_hot(y.argmax(-1), logits.shape[-1]).to(y.dtype)
        return (onehot - y.detach() + y) @ E
    raise ValueError(method)


def diversity_loss(logits):
    """Negative entropy of the batch-marginal code usage per position (wav2vec 2.0's diversity loss).

    Pushes every code to be used somewhere in the batch; computed from softmax(logits) so it is a plain
    backprop term applied identically in every arm (it regularizes the encoder, it is not a task gradient).
    """
    usage = F.softmax(logits, -1).mean(0)                     # [T, K]
    return (usage * torch.log(usage + 1e-9)).sum(-1).mean()


def train_step(model, method, batch, credit, cfg, state):
    """One optimizer-free step: populates .grad on model parameters. Returns dict of scalars.

    batch = (inp, query, target); credit = [T_in, T_out]; cfg has tau, sigma, population, chunk,
    baseline_decay, oracle_task/K.
    """
    inp, query, target = batch
    T_out = target.shape[1]
    dec = model.decoder
    info = {'fwd_dec': 1, 'fwd_enc': 1}

    div = getattr(cfg, 'diversity', 0.0)

    if method in ('soft', 'ste', 'gumbel'):
        logits = model.encoder(inp)
        code_vec = relaxed_code_vec(method, logits, dec.code.weight, cfg.tau, state)
        loss_pos = per_position_loss(dec(code_vec, query, T_out), target)
        total = loss_pos.mean() + (div * diversity_loss(logits) if div else 0.0)
        total.backward()
        info['loss'] = loss_pos.mean().item()
        return info

    if method in ('oracle', 'frozen'):
        with torch.no_grad():
            if method == 'oracle':
                from tasks import oracle_codes
                codes = oracle_codes(cfg.task, inp, model.K)
            else:
                codes = model.encoder(inp).argmax(-1)
        loss_pos = per_position_loss(model.decode_hard(codes, query, T_out), target)
        loss_pos.mean().backward()
        info['loss'] = loss_pos.mean().item()
        return info

    if method in ('reinforce', 'reinforce_seq'):
        logits = model.encoder(inp)
        logp = F.log_softmax(logits, -1)
        with torch.no_grad():
            # Gumbel-max sampling from the categorical (same RNG stream as gumbel for comparability)
            u = torch.rand(logits.shape, generator=state.gen, device=logits.device).clamp_(1e-10, 1 - 1e-10)
            codes = (logits - torch.log(-torch.log(u))).argmax(-1)
        loss_pos = per_position_loss(model.decode_hard(codes, query, T_out), target)
        loss_pos.mean().backward()  # decoder learns on the sampled codes
        with torch.no_grad():
            R = -loss_pos.detach()                                   # [B, T_out]
            if method == 'reinforce':
                R_code = R @ credit.T                                # [B, T_in] per-position credit
            else:
                R_code = R.sum(-1, keepdim=True).expand(-1, inp.shape[1])  # same sequence reward for all
            batch_mean = R_code.mean(0)                              # [T_in]
            if state.baseline is None:
                state.baseline = batch_mean.clone()
            adv = R_code - state.baseline
            state.baseline.mul_(cfg.baseline_decay).add_((1 - cfg.baseline_decay) * batch_mean)
        chosen = logp.gather(-1, codes.unsqueeze(-1)).squeeze(-1)    # [B, T_in]
        surrogate = -(adv * chosen).mean() + (div * diversity_loss(logits) if div else 0.0)
        surrogate.backward()                                         # encoder grads only (logp path)
        info['loss'] = loss_pos.mean().item()
        return info

    if method == 'reinforce_loo':
        logits = model.encoder(inp)
        with torch.no_grad():
            codes = logits.argmax(-1)
        loss_pos = per_position_loss(model.decode_hard(codes, query, T_out), target)
        loss_pos.mean().backward()                                   # decoder grads (clean hard pass)
        base = logits.detach()
        B, T, K = base.shape
        P = cfg.population
        n = min(P, cfg.chunk)
        assert P % n == 0 and n >= 2, 'leave-one-out needs >= 2 samples per chunk'
        p = F.softmax(base, -1)
        err = torch.zeros_like(base)
        with torch.no_grad():
            q_rep, t_rep = query.repeat(n, 1), target.repeat(n, 1)
            for _ in range(P // n):
                u = torch.rand((n, B, T, K), generator=state.gen, device=base.device).clamp_(1e-10, 1 - 1e-10)
                scodes = (base.unsqueeze(0) - torch.log(-torch.log(u))).argmax(-1)          # [n, B, T]
                pl = per_position_loss(model.decode_hard(scodes.reshape(n * B, T), q_rep, T_out), t_rep)
                R = -torch.einsum('nbs,ts->nbt', pl.view(n, B, T_out), credit)              # reward per code
                adv = R - (R.sum(0, keepdim=True) - R) / (n - 1)                             # LOO baseline
                score = F.one_hot(scodes, K).to(p.dtype) - p.unsqueeze(0)                   # d log p / d logits
                err -= torch.einsum('nbt,nbtk->btk', adv, score)   # dL/dlogits = -E[adv * dlogp]
            err /= P * B * T_out                                     # gradient of the MEAN loss (as in every arm)
        n_dec = getattr(cfg, 'dec_draws', 0)
        if n_dec:
            u = torch.rand((n_dec, B, T, K), generator=state.gen, device=base.device).clamp_(1e-10, 1 - 1e-10)
            scodes = (base.unsqueeze(0) - torch.log(-torch.log(u))).argmax(-1).reshape(n_dec * B, T)
            pl = per_position_loss(model.decode_hard(scodes, query.repeat(n_dec, 1), T_out), target.repeat(n_dec, 1))
            pl.mean().backward()
        if div:
            (div * diversity_loss(logits)).backward(retain_graph=True)
        logits.backward(err)
        info['fwd_dec'] = 1 + P + n_dec
        info['loss'] = loss_pos.mean().item()
        info['err_norm'] = err.norm().item()
        return info

    if method == 'dust':
        logits = model.encoder(inp)                                  # keeps the graph for the encoder
        with torch.no_grad():
            codes = logits.argmax(-1)
        loss_pos = per_position_loss(model.decode_hard(codes, query, T_out), target)
        loss_pos.mean().backward()                                   # decoder grads (clean hard pass)
        clean = loss_pos.detach()
        base = logits.detach()
        B, T, K = base.shape
        P, sigma = cfg.population, cfg.sigma
        n = min(P, cfg.chunk)
        assert P % n == 0
        err = torch.zeros_like(base)
        with torch.no_grad():
            q_rep = query.repeat(n, 1)
            t_rep = target.repeat(n, 1)
            anti = getattr(cfg, 'antithetic', 0)
            for _ in range(P // n):
                a = state.noise(n, B, T, K, device=base.device)
                if anti:  # antithetic pairs (+a, -a): two-sided differences, odd-order terms cancel
                    a = torch.cat([a[: n // 2], -a[: n // 2]], 0)
                pcodes = (base.unsqueeze(0) + sigma * a).argmax(-1).reshape(n * B, T)
                pl = per_position_loss(model.decode_hard(pcodes, q_rep, T_out), t_rep).view(n, B, T_out)
                r = clean.unsqueeze(0) - pl                          # [n, B, T_out] loss drop
                r = torch.einsum('nbs,ts->nbt', r, credit)           # route to code positions
                if n > 1:
                    r = r - r.mean(0, keepdim=True)                  # Dust: center across the draw chunk
                err -= torch.einsum('nbt,nbtk->btk', r, a) / sigma
            # estimate of d(mean loss)/dlogits: the per-draw sum over credited outputs estimates the gradient of
            # the summed loss, so divide by the B * T_out loss terms (the backprop arms all use loss.mean()).
            # Without this the dust/reinforce_loo error was ~B*T_out = 512x too large relative to the diversity
            # term (Adam made it harmless when diversity = 0, but diversity 0.3 was effectively 0.3/512).
            err /= P * B * T_out
        n_dec = getattr(cfg, 'dec_draws', 0)
        if n_dec:
            # Berthet-style stochastic forward model: also train the decoder on perturbed codes so that
            # codes the jitter explores are decodable (otherwise dead codes stay dead). Extra cost:
            # n_dec decoder forward+backward.
            a = state.noise(n_dec, B, T, K, device=base.device)
            pcodes = (base.unsqueeze(0) + sigma * a).argmax(-1).reshape(n_dec * B, T)
            pl = per_position_loss(model.decode_hard(pcodes, query.repeat(n_dec, 1), T_out), target.repeat(n_dec, 1))
            pl.mean().backward()
        if div:
            (div * diversity_loss(logits)).backward(retain_graph=True)
        logits.backward(err)                                         # error vector -> encoder params
        info['fwd_dec'] = 1 + P + n_dec
        info['loss'] = clean.mean().item()
        info['err_norm'] = err.norm().item()
        return info

    raise ValueError(method)
