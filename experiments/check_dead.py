"""How degenerate is each quantizer on real activations? Reports the share of activations that quantize to zero
and the share of jittered activations that change bin, per site, for per-tensor absmax vs per-token RMS scaling."""
import torch

from common import DEVICE, QUANT_SITES, load_tokens, make_model, tiny_config
import common

torch.manual_seed(0)
cfg = tiny_config()
rows = load_tokens(cfg.sequence_len, 8 * 51).to(DEVICE)
model = make_model(cfg, DEVICE, 0).requires_grad_(True)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
for i in range(50):
    b = rows[8 * i:8 * (i + 1)]
    opt.zero_grad(); model(b[:, :-1].contiguous(), b[:, 1:].contiguous()).backward(); opt.step()
model.requires_grad_(False)
acts = {}
hooks = [m.register_forward_hook(lambda mod, a, o, n=n: acts.__setitem__(n, o.detach().float()))
         for n, m in model.named_modules() if any(n.endswith(s) for s in QUANT_SITES)]
b = rows[-8:]
with torch.no_grad():
    model(b[:, :-1].contiguous(), b[:, 1:].contiguous())
for mode in ('absmax', 'rms'):
    common.QMODE['mode'] = mode
    for bits in (2, 4):
        for n, o in acts.items():
            q = common.fake_quant(o, bits)
            step = common.quant_step(o, bits).mean().item()
            cross = (common.fake_quant(o + 0.2 * torch.randn_like(o), bits) != q).float().mean().item()
            print(f'{mode:6s} {bits}bit {n[-14:]:14s} zero={((q == 0).float().mean().item()):.3f} '
                  f'levels_used={q.unique().numel():2d} step={step:.3f} rms={o.pow(2).mean().sqrt().item():.3f} '
                  f'cross@0.2={cross:.3f}', flush=True)
