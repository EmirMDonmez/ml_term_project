"""Round 3 diffusion trainer: training layout aligned with the round-3 decoders (r3_decode.py).

Decisions (documented in r3_eval_plan.md, section "training design")
--------------------------------------------------------------------
(1) LAYOUT / NOISE MIXTURE.  Response block = segment-wise gold call tokens (r3_common.add_seg) +
    EOS + `slack` PADs, slack ~ U{0..--slack-max}.  Each example gets ONE of three noise types:
      plan  (p=--p-plan, default 0.40): every block position except position 0 (`<tool_call>`,
            forced by the grammar at inference) is [MASK]  == exactly the plan canvas of the
            decoder.  All structural decisions (refuse vs call, tool name, #calls, optional keys,
            where EOS goes) and a first guess of the values are learned from an all-MASK input:
            this is the "t=1 for structural positions" weighting (round 2's plan forward saw t=1
            in only ~1/L of its examples and was degenerate, P(call)~0.99 on refusals).
      skel  (p=--p-skel, default 0.40): SKELETON-SLOT layout: literal tokens of the gold call
            visible, value-slot tokens masked w.p. t, t = 1 with prob --skel-t1 (0.5; == the fill
            forward of the 2-forward decoder, all values masked) else t ~ U(0,1) (fill steps of the
            S=3/4 decoders); >=1 value token masked; rows without value tokens (refusals,
            zero-argument calls) fall back to `plan`.
      std   (rest, 0.20): LLaDA masking of every block position except 0 w.p. t ~ U(0,1) (keeps
            the generic denoiser for the grammar-mode decoder's partially committed canvases).
    Loss = per-example mean CE over its masked positions (PAD targets weight --pad-weight, all
    other targets 1), averaged over the batch (each example counts once, whatever its type),
    + --len-weight * CE of the length head.
(2) BLOCK LENGTH matched to the call: the block is the call itself + EOS + a few PADs (no 56-token
    canvas); the LENGTH HEAD (r3_common.LenHead, a d_model x 128 linear layer, new parameters)
    reads the final hidden state at the last prompt position, i.e. it costs no extra forward at
    inference (the prefill computes that state; the prompt is causal and never sees the block).
    Target = len(seg_ids)+1.  At inference L_b = smallest length with predicted CDF >= q.
(3) INIT from ckpt/r2_ar8.pt (AR fine-tune), --mask-init norm (MASK row 22 re-initialised to the
    mean token direction at the median norm; r2_ar8 never trained it).  SHIFT kept (DiffuLLaMA /
    Dream convention, as round 2): the token at block position r is predicted from the hidden
    state at r-1.  With AR init this is exactly the AR head semantics (a value token after a
    visible literal is predicted from the literal's state, as the AR model did).  Because the AR
    model is causal, the in-block attention is ANNEALED (DiffuLLaMA): future in-block keys are
    visible w.p. step/--anneal-steps, fully bidirectional afterwards (r2_train.anneal_mask).
(4) Optim: AdamW (0.9, 0.95), wd 0, clip 1.0, lr warmup + cosine to 10%; the length head gets
    --len-lr-mult x lr (zero-init new layer).  --max-hours: after --time-probe steps the measured
    s/step fixes the total step count to min(--steps, what fits in max-hours) (cosine horizon set
    once, logged); a hard wall-clock stop saves and exits if exceeded anyway.
Logging every --log-every steps to progress.log tagged [r3:<tag>]: loss, per-type masked accuracy
(non-pad), skel value accuracy, plan accuracy split literal/value, length-head exact acc and
coverage (P(L_b >= true) at q=0.9), lr, grad norm, s/step, MPS driver memory, swap used.
"""
import argparse
import json
import math
import os
import random
import subprocess
import time

import torch
import torch.nn.functional as F

from r3_common import (load_split, add_seg, LenHead, choose_len, mask_init_norm, log, N_LEN, HERE)
from common import load_model, append_result
from diffusion import ladder_parameters, PAD_ID, EOS_ID, BOS_ID, MASK_ID
from r2_train import anneal_mask
import data as D

LMAX = 96


def swap_used_gb():
    try:
        s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        return float(s.split("used = ")[1].split("M")[0]) / 1024
    except Exception:                                    # noqa: BLE001
        return float("nan")


def make_batch(rows, kinds, gen, a, device):
    """rows -> ids, noisy, resp, valid, masked, weight, plen, len_target, kind (B,), isval."""
    B = len(rows)
    blocks, isv = [], []
    for r in rows:
        hi = a.slack_short if float(torch.rand(1, generator=gen)) < a.p_slack_short else a.slack_max
        sl = int(torch.randint(0, hi + 1, (1,), generator=gen))
        blk = (r["seg_ids"] + [EOS_ID] + [PAD_ID] * sl)[:LMAX]
        iv = (r["seg_isval"] + [False] * (1 + sl))[:LMAX]
        blocks.append(blk); isv.append(iv)
    plen = [1 + len(r["prompt_ids"]) for r in rows]
    T = max(p + len(b) for p, b in zip(plen, blocks))
    if a.pad_T:
        T += -T % a.pad_T
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    resp = torch.zeros(B, T, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    isval = torch.zeros(B, T, dtype=torch.bool)
    first = torch.zeros(B, T, dtype=torch.bool)
    for b, (r, blk, iv) in enumerate(zip(rows, blocks, isv)):
        seq = [BOS_ID] + list(r["prompt_ids"]) + blk
        ids[b, :len(seq)] = torch.tensor(seq)
        resp[b, plen[b]:len(seq)] = True
        valid[b, :len(seq)] = True
        isval[b, plen[b]:len(seq)] = torch.tensor(iv)
        first[b, plen[b]] = True
    u = torch.rand(B, T, generator=gen)
    kind = torch.tensor(kinds)
    kind = torch.where((kind == 1) & ~isval.any(1), torch.zeros_like(kind), kind)   # skel w/o values -> plan
    t = torch.rand(B, generator=gen)
    t_skel = torch.where(torch.rand(B, generator=gen) < a.skel_t1, torch.ones(B), t)
    cand = resp & ~first
    m_plan = cand
    m_skel = isval & (u < t_skel[:, None])
    m_std = cand & (u < t[:, None])
    masked = torch.where((kind == 0)[:, None], m_plan, torch.where((kind == 1)[:, None], m_skel, m_std))
    pool = torch.where((kind == 1)[:, None], isval, cand)
    none = ~masked.any(1) & pool.any(1)
    if none.any():                                          # >= 1 masked position per example
        pick = torch.where(pool, u, torch.full_like(u, 2.0)).argmin(1)
        masked[none, pick[none]] = True
    noisy = torch.where(masked, torch.full_like(ids, MASK_ID), ids)
    w = torch.where(ids == PAD_ID, torch.full((B, T), a.pad_weight), torch.ones(B, T)) * masked
    len_t = torch.tensor([min(N_LEN - 1, len(r["seg_ids"]) + 1) for r in rows])
    out = [ids, noisy, resp, valid, masked, w, isval]
    out = [x.to(device) for x in out]
    return (*out, torch.tensor(plen, device=device), len_t.to(device), kind.to(device))


def loss_and_stats(model, lh, batch, depth, anneal_p, a):
    ids, noisy, resp, valid, masked, w, isval, plen, len_t, kind = batch
    B, T = ids.shape
    attn = anneal_mask(resp, valid, anneal_p)
    h = model.hidden(noisy, attn_mask=attn, exit_depth=depth)
    bi, ti = masked.nonzero(as_tuple=True)
    logits = model.unembed(h[bi, ti - 1])                       # shift: position r from hidden r-1
    tgt = ids[bi, ti]
    ce = F.cross_entropy(logits.float(), tgt, reduction="none")
    wt = w[bi, ti]
    num = torch.zeros(B, device=ids.device).index_add_(0, bi, ce * wt)
    den = torch.zeros(B, device=ids.device).index_add_(0, bi, wt)
    loss_tok = (num / den.clamp(min=1e-6)).mean()
    ll = lh(h[torch.arange(B, device=ids.device), plen - 1])
    loss_len = F.cross_entropy(ll, len_t)
    loss = loss_tok + a.len_weight * loss_len
    with torch.no_grad():
        ok = logits.argmax(-1) == tgt
        nonpad = tgt != PAD_ID
        kb = kind[bi]
        iv = isval[bi, ti]
        st = {}
        for k, name in enumerate(("plan", "skel", "std")):
            sel = (kb == k) & nonpad
            st[f"{name}_acc"] = (int((ok & sel).sum()), int(sel.sum()))
        sel = (kb == 0) & nonpad
        st["plan_lit_acc"] = (int((ok & sel & ~iv).sum()), int((sel & ~iv).sum()))
        st["plan_val_acc"] = (int((ok & sel & iv).sum()), int((sel & iv).sum()))
        sel = (kb == 0) & ~nonpad
        st["plan_pad_acc"] = (int((ok & sel).sum()), int(sel.sum()))
        lp = ll.argmax(-1)
        Lb = choose_len(ll, 0.9)
        st["len_acc"] = (int((lp == len_t).sum()), B)
        st["len_cov90"] = (int((Lb >= len_t).sum()), B)
        st["len_over90"] = (float((Lb - len_t).clamp(min=0).sum()), B)
        st["tok_ce"] = (float(loss_tok) * B, B)
        st["len_ce"] = (float(loss_len) * B, B)
    return loss, st


@torch.no_grad()
def dev_eval(model, lh, dev_rows, depth, a, device, seed=123):
    """Fixed-noise dev metrics: each dev row once as plan, once as skel(t=1), once as std."""
    model.eval()
    agg = {}
    for kind in (0, 1, 2):
        gen = torch.Generator().manual_seed(seed + kind)
        sk = a.skel_t1
        a.skel_t1 = 1.0
        for i in range(0, len(dev_rows), 16):
            rows = dev_rows[i:i + 16]
            batch = make_batch(rows, [kind] * len(rows), gen, a, device)
            _, st = loss_and_stats(model, lh, batch, depth, 1.0, a)
            for k, (c, n) in st.items():
                o = agg.setdefault(k, [0.0, 0]); o[0] += c; o[1] += n
        a.skel_t1 = sk
    model.train()
    return {k: v[0] / v[1] if v[1] else float("nan") for k, v in agg.items()}


def fmt(r):
    return (f"plan-acc {r['plan_acc']:.3f} (lit {r['plan_lit_acc']:.3f} val {r['plan_val_acc']:.3f} pad {r['plan_pad_acc']:.3f}) "
            f"skel-val-acc {r['skel_acc']:.3f} std-acc {r['std_acc']:.3f} len-acc {r['len_acc']:.3f} "
            f"len-cov@.9 {r['len_cov90']:.3f} len-over@.9 {r['len_over90']:.2f} tok-ce {r['tok_ce']:.3f} len-ce {r['len_ce']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="ckpt/r2_ar8.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--max-hours", type=float, default=0.0)
    ap.add_argument("--time-probe", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--len-lr-mult", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--mask-init", choices=["keep", "norm"], default="norm")
    ap.add_argument("--p-plan", type=float, default=0.40)
    ap.add_argument("--p-skel", type=float, default=0.40)
    ap.add_argument("--skel-t1", type=float, default=0.5)
    ap.add_argument("--slack-max", type=int, default=24)
    ap.add_argument("--slack-short", type=int, default=4)
    ap.add_argument("--p-slack-short", type=float, default=0.5)
    ap.add_argument("--pad-weight", type=float, default=0.5)
    ap.add_argument("--len-weight", type=float, default=0.25)
    ap.add_argument("--anneal-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--dev-every", type=int, default=1000)
    ap.add_argument("--save", default=None, help="checkpoint prefix, e.g. ckpt/r3_diff8 -> ckpt/r3_diff8_s<step>.pt")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--done-file", default=None)
    ap.add_argument("--pad-T", type=int, default=64)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps and exit")
    a = ap.parse_args()
    L = lambda m: log(m, a.tag)  # noqa: E731

    torch.manual_seed(a.seed); random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.init)
    if a.mask_init == "norm":
        old, new = mask_init_norm(model)
        L(f"mask-init norm: row {model.mask_id} norm {old:.1f} -> {new:.1f}")
    lh = LenHead(model.config.d_model)
    params = ladder_parameters(model, a.depth)
    train, src = load_split("train_r3", tok)
    dev_rows, _ = load_split("dev", tok)
    nb = add_seg(train, tok) + add_seg(dev_rows, tok)
    lh.set_prior([r["seg_len"] for r in train])
    lh = lh.to(dev)
    dev64 = dev_rows[:64]
    n_trunc = sum(r["seg_len"] + a.slack_max > LMAX for r in train)
    L(f"init={a.init} engram={a.engram_mode} depth={a.depth} batch={a.batch} lr={a.lr} len_lr_mult={a.len_lr_mult} "
      f"warmup={a.warmup} steps={a.steps} max_hours={a.max_hours} mix plan/skel/std={a.p_plan}/{a.p_skel}/"
      f"{1 - a.p_plan - a.p_skel:.2f} skel_t1={a.skel_t1} slack=U{{0..{a.slack_short}}} w.p. {a.p_slack_short} else U{{0..{a.slack_max}}} pad_weight={a.pad_weight} "
      f"len_weight={a.len_weight} anneal_steps={a.anneal_steps} train_rows={len(train)} ({src}) dev_rows={len(dev_rows)} "
      f"seg_fallback={nb} trunc@{LMAX}={n_trunc} trainable={sum(p.numel() for p in params) + sum(p.numel() for p in lh.parameters()):,}")
    opt = torch.optim.AdamW([{"params": params, "mult": 1.0}, {"params": list(lh.parameters()), "mult": a.len_lr_mult}],
                            lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = [a.steps]

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = min(1.0, (step - a.warmup) / max(1, total[0] - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    curve = []

    def save(path, step):
        keep = {id(p) for p in params}
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
        torch.save({"state_dict": sd, "len_head": {k: v.cpu() for k, v in lh.state_dict().items()},
                    "args": vars(a), "curve": curve, "step": step, "round": 3}, path)
        L(f"saved step {step} -> {path}")

    def batches():
        while True:
            idx = list(range(len(train)))
            random.shuffle(idx)
            chunks = []
            for c in range(0, len(idx), 64 * a.batch):         # length-sorted chunks (less pad waste in T)
                ch = sorted(idx[c:c + 64 * a.batch], key=lambda i: len(train[i]["prompt_ids"]))
                chunks += [ch[j:j + a.batch] for j in range(0, len(ch), a.batch) if len(ch[j:j + a.batch]) == a.batch]
            random.shuffle(chunks)
            yield from chunks

    it = batches()
    model.train()
    t0 = time.time()
    agg, run_loss, run_n = {}, 0.0, 0
    tprobe = None
    step = 0
    if not a.probe:
        r = dev_eval(model, lh, dev64, a.depth, a, dev)
        L(f"dev64 step 0 (init, bidirectional, before training): {fmt(r)}")
    while step < total[0]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["mult"]
        opt.zero_grad(set_to_none=True)
        rows = [train[i] for i in next(it)]
        u = torch.rand(len(rows), generator=gen)
        kinds = [0 if x < a.p_plan else 1 if x < a.p_plan + a.p_skel else 2 for x in u.tolist()]
        batch = make_batch(rows, kinds, gen, a, dev)
        p_anneal = 1.0 if a.anneal_steps <= 0 else min(1.0, step / a.anneal_steps)
        loss, st = loss_and_stats(model, lh, batch, a.depth, p_anneal, a)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params + list(lh.parameters()), 1.0)
        opt.step()
        run_loss += float(loss.detach()); run_n += 1
        for k, (c, n) in st.items():
            o = agg.setdefault(k, [0.0, 0]); o[0] += c; o[1] += n
        step += 1
        if a.device == "mps" and step % 10 == 0:
            torch.mps.empty_cache()
        if step == 10:
            if a.device == "mps":
                torch.mps.synchronize()
            tprobe = time.time()
        if a.probe and step == a.probe:
            torch.mps.synchronize()
            L(f"PROBE {(time.time() - tprobe) / (a.probe - 10) * 1000:.0f} ms/step batch={a.batch} "
              f"mps_drv={torch.mps.driver_allocated_memory() / 2**30:.1f}GB swap_used={swap_used_gb():.1f}GB loss={run_loss / run_n:.3f}")
            return
        if a.max_hours and step == a.time_probe:
            sps = (time.time() - tprobe) / (step - 10)
            budget = a.max_hours * 3600 - (time.time() - t0) - 600          # 10 min for dev evals / saves
            fit = step + int(budget / sps)
            total[0] = min(a.steps, fit)
            L(f"time probe: {sps:.2f} s/step over steps 10-{step} -> total steps {total[0]} "
              f"(requested {a.steps}, {fit} fit in {a.max_hours} h); cosine horizon fixed to {total[0]}")
        if step % a.log_every == 0 or step == total[0]:
            el = time.time() - t0
            r = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in agg.items()}
            rec = {"step": step, "loss": run_loss / run_n, **r, "lr": lr_at(step - 1), "gn": float(gn),
                   "anneal_p": p_anneal, "elapsed_min": el / 60}
            curve.append(rec)
            L(f"step {step}/{total[0]} loss {run_loss / run_n:.4f} {fmt(r)} anneal_p {p_anneal:.2f} lr {lr_at(step - 1):.2e} "
              f"gn {float(gn):.2f} {el / step:.2f}s/step elapsed {el / 60:.1f}min "
              f"mps_drv {torch.mps.driver_allocated_memory() / 2**30 if a.device == 'mps' else 0:.1f}GB swap {swap_used_gb():.1f}GB")
            agg, run_loss, run_n = {}, 0.0, 0
        if a.dev_every and step % a.dev_every == 0 and step < total[0]:
            r = dev_eval(model, lh, dev64, a.depth, a, dev)
            curve.append({"step": step, "dev": r})
            L(f"dev64 step {step}: {fmt(r)}")
        if a.save and a.save_every and step % a.save_every == 0 and step < total[0]:
            save(f"{a.save}_s{step}.pt", step)
        if a.max_hours and time.time() - t0 > a.max_hours * 3600:
            L(f"HARD STOP: wall clock {(time.time() - t0) / 3600:.2f} h > {a.max_hours} h at step {step}")
            break
    r = dev_eval(model, lh, dev64, a.depth, a, dev)
    curve.append({"step": step, "dev": r})
    L(f"dev64 step {step} (final): {fmt(r)}")
    model.eval()
    final = None
    if a.save:
        final = f"{a.save}_s{step}.pt"
        save(final, step)
    append_result({"kind": "train", "round": 3, "tag": a.tag, "args": vars(a), "curve": curve,
                   "minutes": (time.time() - t0) / 60, "final_step": step, "final_ckpt": final})
    if a.done_file:
        with open(a.done_file, "w") as f:
            json.dump({"status": "ok", "final_step": step, "final_ckpt": final, "minutes": (time.time() - t0) / 60,
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    L(f"DONE {step} steps in {(time.time() - t0) / 60:.1f} min, final ckpt {final}")


if __name__ == "__main__":
    main()
