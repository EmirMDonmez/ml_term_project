"""Parity test: PyTorch SAN (san_torch.py) vs the Flax reference activations in reference*.npz.

    python3 experiments/san/test_parity.py [--npz reference.npz] [--mps] [--tol 1e-3]

Loads the reference params into the torch model, runs one forward on CPU with activation
capture, and prints max|diff| / max|ref| / relative diff for every captured intermediate in
forward order (so the first divergence is visible), then the logits. Also compares the
parameter count with PARAMS.md and, with --mps, times one forward at seq 512 batch 8 on MPS.
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from san_torch import SAN, SANConfig  # noqa: E402


def compare(name, got, ref):
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape:
        return f"{name:34s} SHAPE MISMATCH torch {got.shape} vs ref {ref.shape}"
    if ref.dtype in (np.int32, np.int64, np.uint8, np.bool_):
        n_bad = int((got.astype(np.int64) != ref.astype(np.int64)).sum())
        return f"{name:34s} {str(ref.shape):22s} exact mismatches={n_bad}", n_bad == 0, n_bad
    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    mad = float(diff.max()) if diff.size else 0.0
    mref = float(np.abs(ref).max()) if ref.size else 0.0
    rel = mad / mref if mref > 0 else 0.0
    ew_rel = float((diff / (np.abs(ref) + 1e-6)).max()) if diff.size else 0.0
    line = (f"{name:34s} {str(ref.shape):22s} max|diff|={mad:9.3e} max|ref|={mref:9.3e} "
            f"rel={rel:9.3e} ew_rel={ew_rel:9.3e}")
    return line, mad, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "reference.npz"))
    ap.add_argument("--tol", type=float, default=1e-4, help="max abs logits diff allowed "
                    "(observed ~5e-6 in float32; Sinkhorn row/col order alone moves logits by ~1e-3)")
    ap.add_argument("--mps", action="store_true", help="time one forward at seq 512 batch 8 on MPS")
    ap.add_argument("--attn", default="explicit", choices=["explicit", "sdpa"])
    args = ap.parse_args()

    z = np.load(args.npz)
    import json
    cfg = SANConfig.from_dict(json.loads(str(z["config_json"])))
    cfg.attn_impl = args.attn
    print("config:", cfg)
    torch.manual_seed(0)
    model = SAN(cfg).float().eval()
    used = model.load_flax(args.npz)
    print(f"loaded {len(used)} Flax params into {sum(1 for _ in model.parameters())} torch tensors")

    # ---------------------------------------------------------------- param count vs PARAMS.md
    n_torch = model.num_params()
    n_npz = sum(int(z[k].size) for k in z.files if k.startswith("param/"))
    n_md = None
    md = os.path.join(HERE, "PARAMS.md")
    if os.path.exists(md):
        m = re.search(r"Total: ([\d,]+) parameters", open(md).read())
        n_md = int(m.group(1).replace(",", "")) if m else None
    print(f"param count: torch={n_torch:,} npz={n_npz:,} PARAMS.md={n_md:,} "
          f"non-table={model.num_params(exclude_engram_tables=True):,} "
          f"-> {'MATCH' if n_torch == n_npz == n_md else 'MISMATCH'}")

    # ---------------------------------------------------------------- forward on CPU with capture
    tokens = torch.from_numpy(z["tokens"].astype(np.int64))
    cap = {}
    with torch.no_grad():
        logits = model(tokens, cap=cap)
    ref_acts = {k[len("act/"):]: z[k] for k in z.files if k.startswith("act/")}

    print("\n== intermediates in forward order (torch capture order) ==")
    worst = (0.0, None)
    first_bad = None
    checked = set()
    for name, got in cap.items():
        if name == "logits":
            continue
        if name not in ref_acts:
            print(f"{name:34s} (not in reference)")
            continue
        checked.add(name)
        r = compare(name, got.cpu().numpy(), ref_acts[name])
        print(r[0])
        if len(r) == 3 and isinstance(r[1], float):
            if r[1] > worst[0]:
                worst = (r[1], name)
            if first_bad is None and r[1] > args.tol:
                first_bad = name
        elif len(r) == 3 and not r[1] and first_bad is None:
            first_bad = name
    missing = sorted(set(ref_acts) - checked)
    if missing:
        print("reference activations not captured by torch:", missing)

    print("\n== logits ==")
    line, mad, rel = compare("logits", logits.numpy(), z["logits"])
    print(line)
    print(f"\nworst intermediate: {worst[1]} max|diff|={worst[0]:.3e}")
    print(f"first intermediate over tol={args.tol:g}: {first_bad}")
    ok = mad < args.tol
    print(f"LOGITS PARITY: {'PASS' if ok else 'FAIL'} (max abs diff {mad:.3e}, tol {args.tol:g})")

    # ---------------------------------------------------------------- backprop arm + Dust site contract
    # Every parameter must get a finite, non-zero gradient through the CE loss (ignore_index=-1), and
    # every nn.Linear / nn.Embedding (Dust's hook sites) must take one positional tensor and return
    # one tensor: Linear sites (B,T,in)->(B,T,out), embedding sites (B,T) int -> (B,T,width).
    from torch import nn
    model.train()
    tok = tokens[:, :32]
    tgt = tok.roll(-1, 1).clone(); tgt[:, -1] = -1
    sites = {n: m for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Embedding))}
    io = {}
    hooks = [m.register_forward_hook(lambda mod, a, o, n=n: io.__setitem__(n, (a, o)))
             for n, m in sites.items()]
    loss = model(tok, tgt)
    loss.backward()
    for h in hooks:
        h.remove()
    bad_grad = [n for n, p in model.named_parameters()
                if p.grad is None or not torch.isfinite(p.grad).all()]
    # exactly-zero grads are legitimate at init (cond_v behind zero cond_u), so only reported
    zero_grad = [n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().max() == 0]
    model.zero_grad(set_to_none=True); model.eval()
    bad_site = []
    for n, (a, o) in io.items():
        emb = isinstance(sites[n], nn.Embedding)
        if len(a) != 1 or not torch.is_tensor(o) or o.ndim != 3 or a[0].ndim != (2 if emb else 3):
            bad_site.append(f"{n}: in {[tuple(x.shape) for x in a]} out {getattr(o, 'shape', None)}")
    grad_ok = not bad_grad and not bad_site and "lm_head" in io and "embedding" in io
    print(f"\nbackprop/site check: loss={loss.item():.4f} sites={len(sites)} (lm_head {'present' if 'lm_head' in io else 'MISSING'}) "
          f"bad grads={bad_grad or 'none'} bad sites={bad_site or 'none'} -> {'PASS' if grad_ok else 'FAIL'}"
          + (f"\n  (exactly-zero grads: {zero_grad})" if zero_grad else ""))
    ok = ok and grad_ok

    # ---------------------------------------------------------------- MPS timing (one call)
    if args.mps:
        if not torch.backends.mps.is_available():
            print("MPS not available")
        else:
            dev = torch.device("mps")
            m = model.to(dev)
            B, T = 8, 512
            idx = torch.randint(0, cfg.vocab_size, (B, T), device=dev)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = m(idx)
            torch.mps.synchronize()
            dt = time.perf_counter() - t0
            print(f"MPS forward B={B} T={T}: {dt * 1e3:.1f} ms (one call, includes first-call "
                  f"kernel compilation); logits {tuple(out.shape)} finite={bool(torch.isfinite(out).all())}")
            model.to("cpu")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
