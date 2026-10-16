"""Shared pieces for the Dust + low-bit prototype: tiny GPT, fake quantizers, small-model recipes, data."""
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dust'))
from dust import DUST, GPTConfig, Recipe, make_model, make_optimizer  # noqa: E402

DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def tiny_config(seq=256, layers=2, width=128, heads=4):
    return GPTConfig(sequence_len=seq, n_layer=layers, n_embd=width, n_head=heads, n_kv_head=heads)


def small_recipe(layers, population, nrep=8, lr=0.2, momentum=0.9, gamma=0.98):
    """Dust's 8-layer allocation shape, collapsed to `layers` blocks. `population` counts direct draws."""
    per = max(nrep, population // (2 * layers + 1) // nrep * nrep)  # writers + hidden per block, + embedding
    hub = max(nrep, per // 4 // nrep * nrep)
    loc = {k: max(nrep, v * per // 38 // nrep * nrep) for k, v in zip(('q', 'v', 'gate', 'k', 've'), (2, 20, 6, 12, 8))}
    slabs = 4096 // 256
    head = max(nrep * slabs, 4 * population // (nrep * slabs) * nrep * slabs)
    return Recipe([per] * layers, [per] * layers, [hub] * layers, per, head, loc, nrep, lr, momentum, gamma)


# ---- fake quantization -------------------------------------------------------------------------

class _STERound(torch.autograd.Function):
    """round() with a straight-through backward, the standard QAT trick."""
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g


# 'absmax': per-tensor absmax scale (degenerate at 2 bits: heavy tails push nearly everything into the zero bin).
# 'rms': per-token step = alpha * rms(x), alpha = MSE-optimal uniform step for a unit Gaussian.
QMODE = dict(mode='rms')
ALPHA = {2: 0.996, 3: 0.586, 4: 0.335, 8: 0.035}


def quant_step(x, bits):
    """Bin width of the dynamic quantizer: a scalar for absmax, a per-token [..., 1] tensor for rms."""
    qmax = 2 ** (bits - 1) - 1
    if QMODE['mode'] == 'absmax':
        return x.abs().amax().clamp(min=1e-8) / qmax
    return ALPHA[bits] * x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-8)


def quant_codes(x, bits):
    """Integer levels a tensor quantizes to (for bin-crossing counts that ignore scale drift)."""
    qmax = 2 ** (bits - 1) - 1
    return (x / quant_step(x, bits)).round().clamp(-qmax - 1, qmax)


def fake_quant(x, bits, ste=False):
    """Symmetric uniform quantizer with integer levels [-2^(b-1), 2^(b-1)-1]; scale is detached."""
    qmax = 2 ** (bits - 1) - 1
    step = quant_step(x.detach(), bits)
    y = x / step
    y = _STERound.apply(y) if ste else y.round()
    return y.clamp(-qmax - 1, qmax) * step


QUANT_SITES = ('attn.c_proj', 'mlp.c_fc', 'mlp.c_proj')  # Dust's direct sites inside each block


class ActQuant:
    """Forward hooks that quantize selected Linear outputs. Register AFTER DUST so the jitter is quantized too."""
    def __init__(self, model, bits, ste=False, sites=QUANT_SITES):
        self.bits, self.ste, self.hooks, self.crossings = bits, ste, [], {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and any(name.endswith(s) for s in sites):
                self.hooks.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def hook(module, args, output):
            return fake_quant(output, self.bits, self.ste)
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()


class BinAwareDUST(DUST):
    """Dust whose jitter scale at a quantized site is `ratio` x that site's quantizer step, so the noise can
    actually move the quantized output. Unquantized sites (hubs, embedding) keep Dust's sigma."""
    def __init__(self, model, settings, bits, ratio, seed=42, sites=QUANT_SITES, **kw):
        super().__init__(model, settings, seed, **kw)
        self.bits, self.ratio, self.qsites = bits, ratio, sites

    def site_sigma(self, site, sigma):
        if self.ratio and any(site.endswith(s) for s in self.qsites):
            return (self.ratio * quant_step(self.outputs[site].float(), self.bits).mean()).item()
        return sigma

    def direct_errors(self, sites, draws, sigma):
        n = self.settings.nrep
        x, y = self.x.repeat(n, 1), self.y.repeat(n, 1)
        width = lambda s: self.model.config.n_embd if s.startswith('o@') else self.outputs[s].shape[-1]
        sig = {s: self.site_sigma(s, sigma) for s in sites}
        errors = {s: torch.zeros(self.batch, self.length, width(s), device=self.device) for s in sites}
        for _ in range(draws // n):
            noise = {s: self.noise(n * self.batch, self.length, width(s)) for s in sites}
            self.jitter = {s: sig[s] * a for s, a in noise.items()}
            try:
                perturbed_loss = self.losses(x, y).view(n, self.batch, self.length)
            finally:
                self.jitter = {}
            reward = self.clean_loss.unsqueeze(0) - perturbed_loss
            if n > 1:
                reward = reward - reward.mean(0, keepdim=True)
            for site, a in noise.items():
                errors[site] -= torch.einsum('nbt,nbtd->btd', reward.to(self.dtype),
                                             a.view(n, self.batch, self.length, -1)).float() / sig[site]
        return {s: error / draws for s, error in errors.items()}


# ---- data ----------------------------------------------------------------------------------------

def load_tokens(seq, n_rows, path=None):
    """Rows of seq+1 token ids. Uses Dust's prepared FineWeb file if present, else streams a few docs.
    train_1M.pt is a prefix of train_10M.pt (same pool), so switching files keeps short runs identical."""
    if path is None:
        path = next((p for p in (ROOT / 'dust' / 'data' / 'train_10M.pt', ROOT / 'dust' / 'data' / 'train_1M.pt')
                     if p.exists()), ROOT / 'dust' / 'data' / 'train_1M.pt')
    if path.exists():
        data = torch.load(path, map_location='cpu', weights_only=True).long()
        flat = data.reshape(-1)
    else:
        from datasets import load_dataset
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT / 'dust' / 'tokenizer' / 'tokenizer.json'))
        corpus = iter(load_dataset('HuggingFaceFW/fineweb', name='sample-10BT', split='train', streaming=True))
        ids, end = [], tok.token_to_id('<|endoftext|>')
        while len(ids) < n_rows * (seq + 1):
            ids.append(end)
            ids.extend(tok.encode(next(corpus)['text']).ids)
        flat = torch.tensor(ids, dtype=torch.long)
    usable = len(flat) // (seq + 1) * (seq + 1)
    rows = flat[:usable].view(-1, seq + 1)
    if len(rows) < n_rows:
        raise ValueError(f'only {len(rows)} rows of length {seq + 1}')
    return rows[:n_rows]
