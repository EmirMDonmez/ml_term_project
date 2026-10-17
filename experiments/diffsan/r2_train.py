"""Round-2 trainer (Task C, longer adaptation). Same data/model/split as round-1 train.py, plus
the fixes from the r2:diag diagnosis (see progress.log [r2:diag*] and the --help text):

  --mask-init norm     re-initialise the [MASK] embedding row (id 22, `<imagen>`, never trained in
                       needle3: norm 1504 vs median token norm 666, and it moved only 0.25 in
                       round-1's 500 steps because Adam steps ~lr per element on elements of
                       size ~47) to the mean token-embedding direction scaled to the median norm.
                       'keep' = round-1 behaviour.
  --emb-lr-mult k      extra lr multiplier for the embedding matrix (Adam per-element step
                       ~lr is tiny relative to embedding element size ~20); applied to the whole
                       tied embedding/lm_head tensor.  1 = round-1.
  --pad-weight w       loss weight of masked PAD targets (positions after EOS); round-1 = 1
                       (pads were ~53% of masked tokens).  Loss = sum(w_i ce_i)/sum(w_i) over
                       masked response positions, w_i = 1 for target+EOS tokens, w for pads.
  --anneal-steps N     DiffuLLaMA attention-mask annealing: for step < N each future response
                       key (j > i, both in the block) is visible to query i with prob step/N
                       (causal at step 0, fully bidirectional from step N on).  0 = off.
  --t-min              t ~ U(t_min, 1).

Logging every --log-every steps: loss, non-pad masked acc (target tokens + EOS), pad acc,
non-pad acc in t-buckets [0,.33),[.33,.67),[.67,1], acc on masked positions whose left
neighbour is also masked ("prev-masked"), lr, grad norm, s/step.  Checkpoints every
--save-every steps to <save>_s<step>.pt plus the final <save>.pt.
AR control (--objective ar) uses the same data order, lr schedule and checkpoints; its
tok-acc is teacher-forced next-token acc on target+EOS (no pads), i.e. already 'non-pad'.
"""
import argparse
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from common import load_model, build_examples, collate, ar_loss, append_result
from diffusion import (ladder_parameters, mask_response, shift_logits, log_progress, PAD_ID)


def anneal_mask(resp, valid, p, gen=None):
    """Causal + each future in-block key visible w.p. p (+ pad-tail hiding as build_attention_mask)."""
    B, T = resp.shape
    dev = resp.device
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))[None]
    block = resp[:, :, None] & resp[:, None, :]
    if p >= 1.0:
        extra = block
    elif p <= 0.0:
        extra = torch.zeros_like(block)
    else:
        extra = block & (torch.rand(B, T, T, device=dev) < p)
    vis = causal | extra
    vis = vis & (valid[:, None, :] | torch.eye(T, dtype=torch.bool, device=dev)[None])
    return vis[:, None]


def diff_loss(model, ids, resp, valid, depth, pad_weight, anneal_p, t_min):
    B = ids.shape[0]
    t = t_min + (1 - t_min) * torch.rand(B, device=ids.device)
    noisy, masked, t = mask_response(ids, resp, model.mask_id, t=t)
    attn = anneal_mask(resp, valid, anneal_p)
    pred = shift_logits(model(noisy, attn_mask=attn, exit_depth=depth), True)
    ce = F.cross_entropy(pred.reshape(-1, pred.size(-1)).float(), ids.reshape(-1),
                         reduction="none").view_as(ids)
    nonpad = masked & (ids != PAD_ID)
    pad = masked & (ids == PAD_ID)
    w = nonpad.float() + pad_weight * pad.float()
    loss = (ce * w).sum() / w.sum().clamp(min=1e-6)
    with torch.no_grad():
        ok = pred.argmax(-1) == ids
        prevm = torch.zeros_like(masked)
        prevm[:, 1:] = noisy[:, :-1] == model.mask_id
        st = {"np": (int((ok & nonpad).sum()), int(nonpad.sum())),
              "pad": (int((ok & pad).sum()), int(pad.sum())),
              "np_ce": (float((ce * nonpad).sum()), int(nonpad.sum())),
              "prevm": (int((ok & nonpad & prevm).sum()), int((nonpad & prevm).sum()))}
        for bi, (lo, hi) in enumerate([(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01)]):
            sel = nonpad & ((t >= lo) & (t < hi))[:, None]
            st[f"tb{bi}"] = (int((ok & sel).sum()), int(sel.sum()))
    return loss, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["diffusion", "ar"], required=True)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb-lr-mult", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--L", type=int, default=56)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--mask-init", choices=["keep", "norm"], default="norm")
    ap.add_argument("--pad-weight", type=float, default=0.25)
    ap.add_argument("--anneal-steps", type=int, default=0)
    ap.add_argument("--t-min", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", default=None)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--pad-T", type=int, default=64, help="round sequence length up to a multiple (0=off)")
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()

    def log(m):
        print(log_progress(m, tag=f"r2:{a.tag}"), flush=True)

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    model = load_model(a.engram_mode, dev)
    if a.mask_init == "norm":
        with torch.no_grad():
            W = model.embedding.weight
            norms = W[284:].float().norm(dim=1)
            mean_dir = W[284:].float().mean(0)
            new = mean_dir / mean_dir.norm() * norms.median()
            old = float(W[model.mask_id].detach().norm())
            W[model.mask_id] = new.to(W.dtype)
        log(f"mask-init norm: row {model.mask_id} norm {old:.1f} -> {float(W[model.mask_id].detach().norm()):.1f} "
            f"(mean direction of rows 284+, median norm)")
    params = ladder_parameters(model, a.depth)
    emb = [p for p in params if p is model.embedding.weight]
    rest = [p for p in params if p is not model.embedding.weight]
    n_train = sum(p.numel() for p in params)
    train = build_examples("train")
    log(f"objective={a.objective} engram={a.engram_mode} depth={a.depth} L={a.L} batch={a.batch}/{a.accum} "
        f"lr={a.lr} warmup={a.warmup} emb_lr_mult={a.emb_lr_mult} mask_init={a.mask_init} pad_weight={a.pad_weight} "
        f"anneal_steps={a.anneal_steps} t_min={a.t_min} steps={a.steps} trainable={n_train:,} train_rows={len(train)} "
        f"truncated_targets={sum(len(e['target_ids'])+1 > a.L for e in train)}")
    opt = torch.optim.AdamW([{"params": rest, "mult": 1.0}, {"params": emb, "mult": a.emb_lr_mult}],
                            lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    def save(path, step, curve):
        keep = {id(p) for p in params}
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
        torch.save({"state_dict": sd, "args": vars(a), "curve": curve, "step": step}, path)
        log(f"saved step {step} ({len(sd)} tensors) -> {path}")

    model.train()
    def epoch_batches(mb):
        # shuffle, then sort by prompt length inside chunks of 64 micro-batches (less pad waste in T),
        # then shuffle the micro-batches; identical for both objectives (same seed)
        idx = list(range(len(train)))
        random.shuffle(idx)
        out = []
        for c in range(0, len(idx), 64 * mb):
            chunk = sorted(idx[c:c + 64 * mb], key=lambda i: len(train[i]["prompt_ids"]))
            out += [chunk[j:j + mb] for j in range(0, len(chunk), mb) if len(chunk[j:j + mb]) == mb]
        random.shuffle(out)
        return out
    mbs, ptr = [], 0
    t0 = time.time()
    curve = []
    agg = {}
    run_loss, run_n = 0.0, 0
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["mult"]
        opt.zero_grad(set_to_none=True)
        mb = a.batch // a.accum
        p_anneal = 1.0 if a.anneal_steps <= 0 else min(1.0, step / a.anneal_steps)
        for _ in range(a.accum):
            if ptr >= len(mbs):
                mbs, ptr = epoch_batches(mb), 0
            batch = [train[i] for i in mbs[ptr]]
            ptr += 1
            ids, resp, valid, plen, trunc = collate(batch, a.L, dev)
            if a.pad_T:                      # round T up -> few distinct shapes (MPS graph cache growth)
                T = ids.shape[1]
                extra = -T % a.pad_T
                if extra:
                    ids = F.pad(ids, (0, extra), value=PAD_ID)
                    resp = F.pad(resp, (0, extra), value=False)
                    valid = F.pad(valid, (0, extra), value=False)
            if a.objective == "diffusion":
                loss, st = diff_loss(model, ids, resp, valid, a.depth, a.pad_weight, p_anneal, a.t_min)
            else:
                loss, s0 = ar_loss(model, ids, resp, valid, exit_depth=a.depth, return_stats=True)
                st = {"np": (round(s0["acc"] * s0["tokens"]), s0["tokens"]),
                      "np_ce": (float(loss.detach()) * s0["tokens"], s0["tokens"])}
            (loss / a.accum).backward()
            run_loss += float(loss.detach()) / a.accum
            for k, (c, n) in st.items():
                o = agg.setdefault(k, [0.0, 0])
                o[0] += c; o[1] += n
        run_n += 1
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if a.device == "mps" and (step + 1) % 10 == 0:
            torch.mps.empty_cache()
        if a.probe and step == 2:
            torch.mps.synchronize(); tp = time.time()
        if a.probe and step == a.probe - 1:
            torch.mps.synchronize()
            log(f"PROBE {(time.time()-tp)/(a.probe-3)*1000:.0f} ms/step batch={a.batch}/{a.accum} T={ids.shape[1]} "
                f"mps_mem={torch.mps.current_allocated_memory()/2**30:.1f}GB loss={run_loss/run_n:.3f}")
            return
        if (step + 1) % a.log_every == 0 or step == a.steps - 1:
            el = time.time() - t0
            r = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in agg.items()}
            rec = {"step": step + 1, "loss": run_loss / run_n, "nonpad_acc": r["np"], "nonpad_ce": r["np_ce"],
                   "lr": lr_at(step), "gn": float(gn), "elapsed_min": el / 60}
            msg = (f"step {step+1}/{a.steps} loss {run_loss/run_n:.4f} nonpad-acc {r['np']:.3f} nonpad-ce {r['np_ce']:.3f}")
            if a.objective == "diffusion":
                rec.update({"pad_acc": r["pad"], "prev_masked_acc": r["prevm"],
                            "acc_t_lo": r["tb0"], "acc_t_mid": r["tb1"], "acc_t_hi": r["tb2"], "anneal_p": p_anneal})
                msg += (f" pad-acc {r['pad']:.3f} prevmasked-acc {r['prevm']:.3f} acc@t[0,.33) {r['tb0']:.3f} "
                        f"[.33,.67) {r['tb1']:.3f} [.67,1] {r['tb2']:.3f} anneal_p {p_anneal:.2f}")
            msg += (f" lr {lr_at(step):.2e} gn {float(gn):.2f} {el/(step+1):.2f}s/step elapsed {el/60:.1f}min"
                    f" mps_drv {torch.mps.driver_allocated_memory()/2**30 if a.device=='mps' else 0:.1f}GB")
            log(msg)
            curve.append(rec)
            agg, run_loss, run_n = {}, 0.0, 0
        if a.save and a.save_every and (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            save(a.save.replace(".pt", f"_s{step+1}.pt"), step + 1, curve)
    model.eval()
    if a.save:
        save(a.save, a.steps, curve)
    append_result({"kind": "train", "round": 2, "tag": a.tag, "args": vars(a), "curve": curve,
                   "minutes": (time.time() - t0) / 60})


if __name__ == "__main__":
    main()
