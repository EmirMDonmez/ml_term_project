"""Round 4 task D: PAD-SLOT fine-tune of the round-3 diffusion SAN (ckpt/r3_diff8_s12000.pt).

Layout (spec: r4_layout.md).  Every training block is the gold call rendered in the PAD-SLOT
skeleton layout: literal tokens of the segment-wise tokenization (r3_common.add_seg, merges=False)
unchanged; every VALUE SLOT has a fixed width W determined by the schema only:
    number / integer  W = 6   (== grammar m_num)
    free string       W = --cap-str (16 == grammar m_str)
    enum / const / boolean   W = longest allowed value (tokenized in isolation) == constrained
                      Grammar slot info max_len (== constrained.skeleton_target slot_len='max')
A value of k tokens occupies the first k positions of its slot, positions k..W-1 are PAD.
Then EOS, then `slack` trailing PADs (same slack law as round 3).  The block length (incl. EOS)
is therefore a function of the STRUCTURE only (tools + key set) -- the new length-head target.
Rows with a string value longer than --cap-str tokens cannot be rendered (the grammar cannot
produce them either) and are dropped from training (counted in the log).

Noise mixture as round 3 (r3_train.py docstring), all on this layout:
  plan (p 0.40)  every block position except 0 masked (the plan canvas; structure decisions)
  skel (p 0.40)  literals visible, value-slot positions INCL. the slot PADs masked w.p. t
                 (t=1 w.p. 0.5: the one-shot fill) -> the model learns where a value ends
  std  (0.20)    LLaDA masking of every block position except 0
Loss weights: value tokens / literals / EOS 1; slot-PAD targets --slot-pad-weight (1.0: the
PAD boundary IS the value-length decision); trailing PADs after EOS --pad-weight (0.5, as r3).
Length head: target = PAD-slot block length incl. EOS (clipped at 127); norm+fc initialised from
the r3 head, output layer zero + log-prior of the new lengths (--len-init r3fc).
Init: r3 checkpoint (bidirectional already, so --anneal-steps 0 -> fully bidirectional block
attention from step 0; MASK row kept).

dev64 (fixed noise, 64 dev rows, each once as plan / skel t=1 / std): r3 metrics plus slot-level
metrics on the one-shot argmax (no grammar):
  slot-exact   all W positions of a slot (value tokens + PADs) == gold
  pad-bound    predicted value length (index of the first PAD in the slot, W if none) == gold k
  stutter      predicted value (before its first PAD) has an adjacent repeated token while gold
               has none (the round-3 failure signature)
  broken down by slot kind (num / str / lit) for skel; plan-slot metrics are teacher-forced
  w.r.t. positions (the gold structure), i.e. what the plan forward guesses for each value.
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from r3_common import (load_split, add_seg, LenHead, choose_len, grammar_for, N_LEN)
from r3_train import swap_used_gb
from common import load_model, append_result
from diffusion import ladder_parameters, PAD_ID, EOS_ID, BOS_ID, MASK_ID
from r2_train import anneal_mask
import data as D

LMAX = 160
KIND_ID = {"number": 0, "string": 1, "literal": 2}
KIND_NAME = ("num", "str", "lit")


def add_pad(rows, tok, cap_str=16, cap_num=6, max_calls=2):
    """PAD-slot layout per row (in place): pad_ids, pad_slot (per token: slot index or -1),
    pad_slots [(start, width, k, kind_id)], pad_len (= len(pad_ids)+1 incl. EOS), pad_ok."""
    n_long = 0
    for r in rows:
        r["pad_ok"] = False
        if not r.get("seg_ok"):
            continue
        g = grammar_for(r["tools"], tok, max(max_calls, len(r["calls"])))
        toks, tags, _ = g.segment_tokens(r["calls"])
        ids, sid, slots = [], [], []
        p, ok = 0, True
        while p < len(toks):
            if tags[p] is None:
                ids.append(toks[p]); sid.append(-1); p += 1
                continue
            u = tags[p]
            q = p
            while q < len(toks) and tags[q] == u:
                q += 1
            kind = g.slots[u]["kind"]
            W = cap_num if kind == "number" else cap_str if kind == "string" else g.slots[u]["max_len"]
            k = q - p
            if k > W:
                ok = False
                break
            slots.append((len(ids), W, k, KIND_ID[kind]))
            ids += toks[p:q] + [PAD_ID] * (W - k)
            sid += [len(slots) - 1] * W
            p = q
        if not ok:
            n_long += 1
            continue
        r["pad_ids"], r["pad_slot"], r["pad_slots"] = ids, sid, slots
        r["pad_len"] = len(ids) + 1
        r["pad_ok"] = True
    return n_long


def make_batch(rows, kinds, gen, a, device):
    B = len(rows)
    blocks, sids = [], []
    for r in rows:
        hi = a.slack_short if float(torch.rand(1, generator=gen)) < a.p_slack_short else a.slack_max
        sl = int(torch.randint(0, hi + 1, (1,), generator=gen))
        blocks.append((r["pad_ids"] + [EOS_ID] + [PAD_ID] * sl)[:LMAX])
        sids.append((r["pad_slot"] + [-1] * (1 + sl))[:LMAX])
    plen = [1 + len(r["prompt_ids"]) for r in rows]
    T = max(p + len(b) for p, b in zip(plen, blocks))
    if a.pad_T:
        T += -T % a.pad_T
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    resp = torch.zeros(B, T, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    slot = torch.full((B, T), -1, dtype=torch.long)
    first = torch.zeros(B, T, dtype=torch.bool)
    for b, (r, blk, sd) in enumerate(zip(rows, blocks, sids)):
        seq = [BOS_ID] + list(r["prompt_ids"]) + blk
        ids[b, :len(seq)] = torch.tensor(seq)
        resp[b, plen[b]:len(seq)] = True
        valid[b, :len(seq)] = True
        slot[b, plen[b]:len(seq)] = torch.tensor(sd)
        first[b, plen[b]] = True
    isval = slot >= 0                                         # value token OR slot PAD
    u = torch.rand(B, T, generator=gen)
    kind = torch.tensor(kinds)
    kind = torch.where((kind == 1) & ~isval.any(1), torch.zeros_like(kind), kind)   # skel w/o slots -> plan
    t = torch.rand(B, generator=gen)
    t_skel = torch.where(torch.rand(B, generator=gen) < a.skel_t1, torch.ones(B), t)
    cand = resp & ~first
    m_plan = cand
    m_skel = isval & (u < t_skel[:, None])
    m_std = cand & (u < t[:, None])
    masked = torch.where((kind == 0)[:, None], m_plan, torch.where((kind == 1)[:, None], m_skel, m_std))
    pool = torch.where((kind == 1)[:, None], isval, cand)
    none = ~masked.any(1) & pool.any(1)
    if none.any():
        pick = torch.where(pool, u, torch.full_like(u, 2.0)).argmin(1)
        masked[none, pick[none]] = True
    noisy = torch.where(masked, torch.full_like(ids, MASK_ID), ids)
    ispad = ids == PAD_ID
    w = torch.ones(B, T)
    w = torch.where(ispad & ~isval, torch.full((B, T), a.pad_weight), w)
    w = torch.where(ispad & isval, torch.full((B, T), a.slot_pad_weight), w)
    w = w * masked
    len_t = torch.tensor([min(N_LEN - 1, r["pad_len"]) for r in rows])
    out = [ids, noisy, resp, valid, masked, w, isval, slot]
    out = [x.to(device) for x in out]
    return (*out, torch.tensor(plen, device=device), len_t.to(device), kind.to(device))


def forward_loss(model, lh, batch, depth, anneal_p, a, want_pred=False):
    ids, noisy, resp, valid, masked, w, isval, slot, plen, len_t, kind = batch
    B, T = ids.shape
    attn = anneal_mask(resp, valid, anneal_p)
    h = model.hidden(noisy, attn_mask=attn, exit_depth=depth)
    bi, ti = masked.nonzero(as_tuple=True)
    logits = model.unembed(h[bi, ti - 1])                   # shift: position r from hidden r-1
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
        pred = logits.argmax(-1)
        ok = pred == tgt
        ispad = tgt == PAD_ID
        kb = kind[bi]
        iv = isval[bi, ti]
        st = {}
        for k, name in enumerate(("plan", "skel", "std")):
            sel = (kb == k) & ~(ispad & ~iv)                  # everything but trailing PAD
            st[f"{name}_acc"] = (int((ok & sel).sum()), int(sel.sum()))
        sel = kb == 0
        st["plan_lit_acc"] = (int((ok & sel & ~iv & ~ispad).sum()), int((sel & ~iv & ~ispad).sum()))
        st["plan_val_acc"] = (int((ok & sel & iv & ~ispad).sum()), int((sel & iv & ~ispad).sum()))
        st["plan_spad_acc"] = (int((ok & sel & iv & ispad).sum()), int((sel & iv & ispad).sum()))
        st["plan_tpad_acc"] = (int((ok & sel & ~iv & ispad).sum()), int((sel & ~iv & ispad).sum()))
        sel = kb == 1
        st["skel_tok_acc"] = (int((ok & sel & ~ispad).sum()), int((sel & ~ispad).sum()))
        st["skel_spad_acc"] = (int((ok & sel & ispad).sum()), int((sel & ispad).sum()))
        lp = ll.argmax(-1)
        Lb = choose_len(ll, 0.9)
        st["len_acc"] = (int((lp == len_t).sum()), B)
        st["len_cov90"] = (int((Lb >= len_t).sum()), B)
        st["len_over90"] = (float((Lb - len_t).clamp(min=0).sum()), B)
        st["tok_ce"] = (float(loss_tok) * B, B)
        st["len_ce"] = (float(loss_len) * B, B)
    extra = (bi, ti, pred) if want_pred else None
    return loss, st, extra


def slot_metrics(batch, extra, rows, agg):
    """Slot-level one-shot argmax metrics for skel(t=1)/plan dev batches (all slot positions masked)."""
    ids, noisy, resp, valid, masked, w, isval, slot, plen, len_t, kind = batch
    bi, ti, pred = extra
    P = torch.full(ids.shape, -1, dtype=torch.long)
    P[bi.cpu(), ti.cpu()] = pred.cpu()
    ids_c, kind_c = ids.cpu(), kind.cpu()
    for b, r in enumerate(rows):
        kn = ("plan", "skel", "std")[int(kind_c[b])]
        if kn == "std":
            continue
        base = int(plen[b])
        for (s0, W, k, kid) in r["pad_slots"]:
            if base + s0 + W > ids.shape[1]:
                continue
            pr = P[b, base + s0: base + s0 + W].tolist()
            gd = ids_c[b, base + s0: base + s0 + W].tolist()
            if any(x < 0 for x in pr):                        # not all masked (cannot happen at t=1)
                continue
            khat = next((i for i, x in enumerate(pr) if x == PAD_ID), W)
            val = pr[:khat]
            gval = gd[:k]
            stut_p = any(x == y for x, y in zip(val, val[1:]))
            stut_g = any(x == y for x, y in zip(gval, gval[1:]))
            for key in (f"{kn}_slot", f"{kn}_slot_{KIND_NAME[kid]}"):
                o = agg.setdefault(key, [0, 0, 0, 0, 0])      # n, exact, boundary, stutter, value-exact
                o[0] += 1
                o[1] += int(pr == gd)
                o[2] += int(khat == k)
                o[3] += int(stut_p and not stut_g)
                o[4] += int(val == gval)


@torch.no_grad()
def dev_eval(model, lh, dev_rows, depth, a, device, seed=123):
    model.eval()
    agg, sagg = {}, {}
    sk = a.skel_t1
    a.skel_t1 = 1.0
    for kind in (0, 1, 2):
        gen = torch.Generator().manual_seed(seed + kind)
        for i in range(0, len(dev_rows), 16):
            rows = dev_rows[i:i + 16]
            batch = make_batch(rows, [kind] * len(rows), gen, a, device)
            _, st, extra = forward_loss(model, lh, batch, depth, 1.0, a, want_pred=True)
            for k, (c, n) in st.items():
                o = agg.setdefault(k, [0.0, 0]); o[0] += c; o[1] += n
            slot_metrics(batch, extra, rows, sagg)
    a.skel_t1 = sk
    model.train()
    out = {k: v[0] / v[1] if v[1] else float("nan") for k, v in agg.items()}
    for k, (n, ex, bd, stt, vx) in sagg.items():
        out[k] = {"n": n, "exact": ex / n, "pad_bound": bd / n, "stutter": stt / n, "value_exact": vx / n}
    return out


def fmt(r):
    return (f"plan-acc {r['plan_acc']:.3f} (lit {r['plan_lit_acc']:.3f} val {r['plan_val_acc']:.3f} "
            f"slotpad {r['plan_spad_acc']:.3f} tailpad {r['plan_tpad_acc']:.3f}) "
            f"skel-acc {r['skel_acc']:.3f} (tok {r['skel_tok_acc']:.3f} slotpad {r['skel_spad_acc']:.3f}) "
            f"std-acc {r['std_acc']:.3f} len-acc {r['len_acc']:.3f} len-cov@.9 {r['len_cov90']:.3f} "
            f"len-over@.9 {r['len_over90']:.2f} tok-ce {r['tok_ce']:.3f} len-ce {r['len_ce']:.3f}")


def fmt_slots(r):
    parts = []
    for kn in ("skel", "plan"):
        for sub in ("", "_num", "_str", "_lit"):
            k = f"{kn}_slot{sub}"
            if k in r:
                m = r[k]
                parts.append(f"{kn}{sub or '_all'}[n{m['n']}] exact {m['exact']:.3f} pad-bound {m['pad_bound']:.3f} "
                             f"stutter {m['stutter']:.3f}")
    return " | ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="ckpt/r3_diff8_s12000.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-minutes", type=float, default=75.0, help="hard wall-clock cap for the whole run")
    ap.add_argument("--time-probe", type=int, default=60)
    ap.add_argument("--reserve-min", type=float, default=5.0, help="minutes reserved for dev evals / saves")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--len-lr-mult", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cap-str", type=int, default=16)
    ap.add_argument("--cap-num", type=int, default=6)
    ap.add_argument("--p-plan", type=float, default=0.40)
    ap.add_argument("--p-skel", type=float, default=0.40)
    ap.add_argument("--skel-t1", type=float, default=0.5)
    ap.add_argument("--slack-max", type=int, default=24)
    ap.add_argument("--slack-short", type=int, default=4)
    ap.add_argument("--p-slack-short", type=float, default=0.5)
    ap.add_argument("--pad-weight", type=float, default=0.5)
    ap.add_argument("--slot-pad-weight", type=float, default=1.0)
    ap.add_argument("--len-weight", type=float, default=0.25)
    ap.add_argument("--len-init", choices=["r3fc", "fresh"], default="r3fc")
    ap.add_argument("--anneal-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="train")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--dev-every", type=int, default=1000)
    ap.add_argument("--save", default=None)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--done-file", default=None)
    ap.add_argument("--pad-T", type=int, default=64)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    def L(m):  # progress.log prefix [r4:<tag>]
        from diffusion import log_progress
        print(log_progress(m, tag=f"r4:{a.tag}"), flush=True)

    torch.manual_seed(a.seed); random.seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.init)
    lh = LenHead(model.config.d_model)
    sd0 = torch.load(a.init, map_location="cpu")
    params = ladder_parameters(model, a.depth)
    train, src = load_split("train_r3", tok)
    dev_rows, _ = load_split("dev", tok)
    add_seg(train, tok); add_seg(dev_rows, tok)
    nl_tr = add_pad(train, tok, a.cap_str, a.cap_num)
    nl_dv = add_pad(dev_rows, tok, a.cap_str, a.cap_num)
    n_all = len(train)
    train = [r for r in train if r["pad_ok"]]
    dev_rows = [r for r in dev_rows if r["pad_ok"]]
    if a.len_init == "r3fc" and "len_head" in sd0:
        lsd = {k: v for k, v in sd0["len_head"].items() if not k.startswith("out.")}
        lh.load_state_dict(lsd, strict=False)
    lh.set_prior([r["pad_len"] for r in train])
    lh = lh.to(dev)
    dev64 = dev_rows[:64]
    pl = [r["pad_len"] for r in train]
    sl = [r["seg_len"] for r in train]
    L(f"init={a.init} layout=padslot cap_str={a.cap_str} cap_num={a.cap_num} enum/bool=max-value-len depth={a.depth} "
      f"batch={a.batch} lr={a.lr} len_lr_mult={a.len_lr_mult} len_init={a.len_init} warmup={a.warmup} steps={a.steps} "
      f"max_minutes={a.max_minutes} mix plan/skel/std={a.p_plan}/{a.p_skel}/{1 - a.p_plan - a.p_skel:.2f} skel_t1={a.skel_t1} "
      f"slack=U{{0..{a.slack_short}}} w.p. {a.p_slack_short} else U{{0..{a.slack_max}}} pad_weight(tail)={a.pad_weight} "
      f"slot_pad_weight={a.slot_pad_weight} len_weight={a.len_weight} anneal_steps={a.anneal_steps} "
      f"train_rows={len(train)}/{n_all} ({src}; dropped {nl_tr} with a string > {a.cap_str} tok, "
      f"{n_all - len(train) - nl_tr} unsegmentable) dev_rows={len(dev_rows)} (dropped {nl_dv}) "
      f"block len incl EOS: padslot mean {sum(pl) / len(pl):.1f} max {max(pl)} vs r3 seg mean {sum(sl) / len(sl):.1f} max {max(sl)} "
      f"trainable={sum(p.numel() for p in params) + sum(p.numel() for p in lh.parameters()):,}")
    opt = torch.optim.AdamW([{"params": params, "mult": 1.0}, {"params": list(lh.parameters()), "mult": a.len_lr_mult}],
                            lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = [a.steps]

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = min(1.0, (step - a.warmup) / max(1, total[0] - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    curve = []
    layout = {"kind": "padslot", "cap_str": a.cap_str, "cap_num": a.cap_num, "enum_bool": "longest allowed value",
              "len_head_target": "padslot block length incl EOS", "spec": "r4_layout.md"}

    def save(path, step):
        keep = {id(p) for p in params}
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
        torch.save({"state_dict": sd, "len_head": {k: v.cpu() for k, v in lh.state_dict().items()},
                    "args": vars(a), "layout": layout, "curve": curve, "step": step, "round": 4}, path)
        L(f"saved step {step} -> {path} ({(time.time() - t0) / 60:.1f} min)")

    def batches():
        while True:
            idx = list(range(len(train)))
            random.shuffle(idx)
            chunks = []
            for c in range(0, len(idx), 64 * a.batch):
                ch = sorted(idx[c:c + 64 * a.batch], key=lambda i: len(train[i]["prompt_ids"]))
                chunks += [ch[j:j + a.batch] for j in range(0, len(ch), a.batch) if len(ch[j:j + a.batch]) == a.batch]
            random.shuffle(chunks)
            yield from chunks

    it = batches()
    model.train()
    agg, run_loss, run_n = {}, 0.0, 0
    tprobe = None
    step = 0
    if not a.probe:
        r = dev_eval(model, lh, dev64, a.depth, a, dev)
        curve.append({"step": 0, "dev": r})
        L(f"dev64 step 0 (r3 init on the padslot layout): {fmt(r)}")
        L(f"dev64 step 0 slots: {fmt_slots(r)}")
    t_train0 = time.time()
    while step < total[0]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["mult"]
        opt.zero_grad(set_to_none=True)
        rows = [train[i] for i in next(it)]
        u = torch.rand(len(rows), generator=gen)
        kinds = [0 if x < a.p_plan else 1 if x < a.p_plan + a.p_skel else 2 for x in u.tolist()]
        batch = make_batch(rows, kinds, gen, a, dev)
        p_anneal = 1.0 if a.anneal_steps <= 0 else min(1.0, step / a.anneal_steps)
        loss, st, _ = forward_loss(model, lh, batch, a.depth, p_anneal, a)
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
        if a.max_minutes and step == a.time_probe:
            sps = (time.time() - tprobe) / (step - 10)
            budget = a.max_minutes * 60 - (time.time() - t0) - a.reserve_min * 60
            fit = step + int(budget / sps)
            total[0] = min(a.steps, fit)
            L(f"time probe: {sps:.2f} s/step over steps 10-{step} -> total steps {total[0]} "
              f"(requested {a.steps}, {fit} fit in {a.max_minutes} min incl. {a.reserve_min} min reserve); cosine horizon {total[0]}")
        if step % a.log_every == 0 or step == total[0]:
            el = time.time() - t_train0
            r = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in agg.items()}
            rec = {"step": step, "loss": run_loss / run_n, **r, "lr": lr_at(step - 1), "gn": float(gn),
                   "elapsed_min": (time.time() - t0) / 60}
            curve.append(rec)
            L(f"step {step}/{total[0]} loss {run_loss / run_n:.4f} {fmt(r)} lr {lr_at(step - 1):.2e} "
              f"gn {float(gn):.2f} {el / step:.2f}s/step elapsed {(time.time() - t0) / 60:.1f}min "
              f"mps_drv {torch.mps.driver_allocated_memory() / 2**30 if a.device == 'mps' else 0:.1f}GB swap {swap_used_gb():.1f}GB")
            agg, run_loss, run_n = {}, 0.0, 0
        if a.dev_every and step % a.dev_every == 0 and step < total[0]:
            r = dev_eval(model, lh, dev64, a.depth, a, dev)
            curve.append({"step": step, "dev": r})
            L(f"dev64 step {step}: {fmt(r)}")
            L(f"dev64 step {step} slots: {fmt_slots(r)}")
        if a.save and a.save_every and step % a.save_every == 0 and step < total[0]:
            save(f"{a.save}_s{step}.pt", step)
        if a.max_minutes and time.time() - t0 > (a.max_minutes - 1.5) * 60:
            L(f"HARD STOP: wall clock {(time.time() - t0) / 60:.1f} min near cap {a.max_minutes} min at step {step}")
            break
    r = dev_eval(model, lh, dev64, a.depth, a, dev)
    curve.append({"step": step, "dev": r})
    L(f"dev64 step {step} (final): {fmt(r)}")
    L(f"dev64 step {step} (final) slots: {fmt_slots(r)}")
    model.eval()
    final = None
    if a.save:
        final = f"{a.save}_s{step}.pt"
        save(final, step)
    append_result({"kind": "train", "round": 4, "tag": a.tag, "args": vars(a), "layout": layout, "curve": curve,
                   "minutes": (time.time() - t0) / 60, "final_step": step, "final_ckpt": final})
    if a.done_file:
        with open(a.done_file, "w") as f:
            json.dump({"status": "ok", "final_step": step, "final_ckpt": final, "minutes": (time.time() - t0) / 60,
                       "layout": layout, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    L(f"DONE {step} steps in {(time.time() - t0) / 60:.1f} min, final ckpt {final}")


if __name__ == "__main__":
    main()
