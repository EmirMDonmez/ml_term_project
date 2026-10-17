"""Adversarial checks of the dust estimator through the ACTUAL estimators.train_step code path.
(A) 1-position toy: K codes, loss table c_k, F(l)=sum_k c_k P(argmax(l+sigma a)=k) by quadrature; finite-difference grad.
(B) real model, one batch: cos of dust err with the exact soft-model gradient, a high-P independent estimate, STE, Gumbel.
"""
import math, sys, torch
from torch import nn
import os; D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, D)
from estimators import State, train_step
from model import BottleneckModel
from run import defaults
from tasks import credit_matrix, make_batch
torch.set_default_dtype(torch.float64)

class FixedLogits(nn.Module):
    def __init__(self, l): super().__init__(); self.l = nn.Parameter(l.clone())
    def forward(self, inp): return self.l

# ---------- (A) toy ----------
class ToyDec(nn.Module):
    """decode_hard(codes) -> [B,1,2] logits with CE(target=0) == c[code]."""
    def __init__(self, c):
        super().__init__(); self.code = nn.Embedding(len(c), 1); self.register_buffer('z', torch.log(torch.expm1(c)))
        self.dummy = nn.Parameter(torch.zeros(1))
    def __call__(self, *a): raise RuntimeError
class Toy(nn.Module):
    def __init__(self, l, c):
        super().__init__(); self.encoder = FixedLogits(l); self.decoder = ToyDec(c); self.K = len(c)
    def decode_hard(self, codes, query, T_out):
        z = self.decoder.z[codes]                                   # [B,1]
        return torch.stack([torch.zeros_like(z), z], -1) + 0 * self.decoder.dummy

def smoothed(l, c, sigma, n=4001):
    z = torch.linspace(-9, 9, n); w = torch.exp(-z ** 2 / 2) / math.sqrt(2 * math.pi) * (z[1] - z[0])
    F = 0.0
    for k in range(len(l)):
        diff = (l[k] - l) / sigma                                    # P(k wins)=int phi(z) prod_j Phi(z+diff_j)
        Phi = 0.5 * (1 + torch.erf((z[:, None] + diff[None, :]) / math.sqrt(2)))
        Phi[:, k] = 1.0
        F = F + c[k] * (w * Phi.prod(1)).sum()
    return F

torch.manual_seed(0)
K = 6
for sigma in (0.5, 2.0):
    l = torch.randn(K) * 1.5; c = torch.rand(K) * 2 + 0.1
    fd = torch.zeros(K); h = 1e-4
    for k in range(K):
        e = torch.zeros(K); e[k] = h
        fd[k] = (smoothed(l + e, c, sigma) - smoothed(l - e, c, sigma)) / (2 * h)
    m = Toy(l.view(1, 1, K), c)
    for chunk in (2, 64, 4096):
        cfg = defaults(device='cpu', method='dust', population=2 ** 18 if chunk > 2 else 2 ** 16, chunk=chunk, sigma=sigma, task='copy')
        st = State('cpu', 1)
        m.zero_grad()
        inp = torch.zeros(1, 1, dtype=torch.long); q = inp.new_zeros(1, 0); tgt = torch.zeros(1, 1, dtype=torch.long)
        train_step(m, 'dust', (inp, q, tgt), torch.eye(1), cfg, st)
        g = m.encoder.l.grad.view(-1)
        cos = torch.nn.functional.cosine_similarity(g, fd, 0).item()
        print(f'A toy sigma={sigma} chunk={chunk:5d}: cos(dust, FD)={cos:.4f}  |dust|/|FD|={(g.norm()/fd.norm()).item():.4f}  (expected (1-1/n)={1-1/chunk:.4f})')
    print('   FD  :', [round(x, 4) for x in fd.tolist()]); print('   dust:', [round(x, 4) for x in g.tolist()])

# ---------- (B) real model, one batch ----------
torch.set_default_dtype(torch.float32)
torch.manual_seed(0)
V, Kc, L, B = 16, 32, 8, 64
gen = torch.Generator().manual_seed(4)
inp, query, target = make_batch('copy', B, L, V, gen)

def grad_of(method, l0, model, credit='task', P=64, chunk=256, sigma=2.0, tau=1.0, seed=0):
    enc = model.encoder; model.encoder = FixedLogits(l0)
    cfg = defaults(device='cpu', method=method, population=P, chunk=chunk, sigma=sigma, tau=tau, task='copy')
    model.zero_grad(); train_step(model, method, (inp, query, target), credit_matrix('copy', L, credit), cfg, State('cpu', seed))
    g = model.encoder.l.grad.clone(); model.encoder = enc; return g

cosf = lambda a, b: torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), 0).item()
for trained in (False, True):
    model = BottleneckModel(V, Kc, 64, max_len=L + 1, logit_scale=6.0)
    if trained:  # STE-train 150 steps so the decoder is meaningful (mid-training state, ~0.8 acc)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3); g2 = torch.Generator().manual_seed(9); st = State('cpu', 0)
        for _ in range(40):
            opt.zero_grad(); train_step(model, 'ste', make_batch('copy', 64, L, V, g2), credit_matrix('copy', L), defaults(device='cpu', tau=0.5), st); opt.step()
        with torch.no_grad():
            p, _ = model.predict(inp, query, L); print('trained decoder acc on batch', (p == target).float().mean().item())
    with torch.no_grad(): l0 = model.encoder(inp)
    for sigma in (1.0, 2.0, 4.0):
        ref_all = sum(grad_of('dust', l0, model, 'all', P=4096, chunk=256, sigma=sigma, seed=s) for s in range(4)) / 4   # truth of smoothed obj (credit all, P=16k)
        ref_task = sum(grad_of('dust', l0, model, 'task', P=4096, chunk=256, sigma=sigma, seed=10 + s) for s in range(4)) / 4
        row = []
        for P in (16, 64, 256):
            g = grad_of('dust', l0, model, 'task', P=P, chunk=256, sigma=sigma, seed=100)
            row.append(f'P={P}: cos(.,ref_all)={cosf(g, ref_all):+.3f}')
        soft = grad_of('soft', l0, model, tau=sigma)
        print(f'B trained={trained} sigma={sigma}: cos(ref_task,ref_all)={cosf(ref_task, ref_all):+.3f}  cos(ref_all,soft tau=sigma)={cosf(ref_all, soft):+.3f} '
              f'cos(ref_all,ste)={cosf(ref_all, grad_of("ste", l0, model, tau=0.5)):+.3f}  cos(ref_all,gumbel)={cosf(ref_all, grad_of("gumbel", l0, model)):+.3f} | ' + '  '.join(row))
    s = grad_of('soft', l0, model, tau=1.0); d = grad_of('dust', l0, model, P=64, sigma=2.0)
    print(f'   scale: |soft grad|={s.norm():.4g}  |dust err P=64|={d.norm():.4g}  ratio={d.norm()/s.norm():.1f}  (B*T_out={B*L})')
    rl = grad_of('reinforce_loo', l0, model, P=4096, chunk=256); print(f'   cos(reinforce_loo P=4096, dust ref_all sigma=4)={cosf(rl, ref_all):+.3f}  |rloo|={rl.norm():.4g}')
