"""Adapt the 8L ladder rung of needle3 to masked diffusion (or AR finetune control).

usage: train.py --objective {diffusion,ar} --engram-mode {hash_mask,zero_masked} --steps N
                --batch B --lr LR --L 48 --depth 8 --device mps --tag NAME [--autocast]
"""
import argparse
import math
import os
import random
import time

import torch

from common import (load_model, build_examples, collate, ar_loss, log, HERE, append_result)
from diffusion import diffusion_loss, ladder_parameters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["diffusion", "ar"], required=True)
    ap.add_argument("--engram-mode", default="hash_mask")
    ap.add_argument("--weight", default="none", choices=["none", "1/t"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step (memory)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--autocast", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", default=None)
    ap.add_argument("--probe", action="store_true", help="time a few steps and exit")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device(a.device)
    model = load_model(a.engram_mode, dev)
    params = ladder_parameters(model, a.depth)
    n_train = sum(p.numel() for p in params)
    train = build_examples("train")
    log(f"[{a.tag}] objective={a.objective} engram={a.engram_mode} depth={a.depth} L={a.L} batch={a.batch} "
        f"lr={a.lr} steps={a.steps} weight={a.weight} autocast={a.autocast} trainable={n_train:,} "
        f"train_rows={len(train)} truncated_targets={sum(len(e['target_ids'])+1 > a.L for e in train)}")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    model.train()
    order = list(range(len(train)))
    random.shuffle(order)
    ptr = 0
    t0 = time.time()
    run_loss, run_acc, run_n = 0.0, 0.0, 0
    curve = []
    for step in range(a.steps):
        if ptr + a.batch > len(order):
            random.shuffle(order)
            ptr = 0
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        mb = a.batch // a.accum
        loss_tot, acc_tot = 0.0, 0.0
        for _ in range(a.accum):
            if ptr + mb > len(order):
                random.shuffle(order)
                ptr = 0
            batch = [train[i] for i in order[ptr:ptr + mb]]
            ptr += mb
            ids, resp, valid, plen, trunc = collate(batch, a.L, dev)
            with torch.autocast(device_type=a.device, dtype=torch.bfloat16, enabled=a.autocast):
                if a.objective == "diffusion":
                    loss, st = diffusion_loss(model, ids, resp, valid, shift=True, weight=a.weight,
                                              exit_depth=a.depth, return_stats=True)
                    acc = st["masked_acc"]
                else:
                    loss, st = ar_loss(model, ids, resp, valid, exit_depth=a.depth, return_stats=True)
                    acc = st["acc"]
            (loss / a.accum).backward()
            loss_tot += float(loss.detach()) / a.accum; acc_tot += acc / a.accum
        loss, acc = loss_tot, acc_tot
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run_loss += loss; run_acc += acc; run_n += 1
        if a.probe and step == 2:
            if a.device == "mps":
                torch.mps.synchronize()
            t1 = time.time()
        if a.probe and step == 7:
            if a.device == "mps":
                torch.mps.synchronize()
            dt = (time.time() - t1) / 5
            log(f"[{a.tag}] PROBE {dt*1000:.0f} ms/step batch={a.batch}/{a.accum} T={ids.shape[1]} loss={float(loss):.3f} mps_mem={torch.mps.current_allocated_memory()/2**30 if a.device=='mps' else 0:.1f}GB "
                f"acc={acc:.3f} gradnorm={float(gn):.2f}")
            return
        if (step + 1) % a.log_every == 0 or step == a.steps - 1:
            el = time.time() - t0
            mem = torch.mps.current_allocated_memory() / 2**30 if a.device == "mps" else 0.0
            msg = (f"[{a.tag}] step {step+1}/{a.steps} loss {run_loss/run_n:.4f} tok-acc {run_acc/run_n:.3f} "
                   f"lr {lr_at(step):.2e} gn {float(gn):.2f} {el/ (step+1):.2f}s/step elapsed {el/60:.1f}min mps_mem {mem:.1f}GB")
            log(msg)
            curve.append({"step": step + 1, "loss": run_loss / run_n, "acc": run_acc / run_n})
            run_loss, run_acc, run_n = 0.0, 0.0, 0
    model.eval()
    if a.save:
        keep = {id(p) for p in params}
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
        torch.save({"state_dict": sd, "args": vars(a), "curve": curve}, a.save)
        log(f"[{a.tag}] saved {len(sd)} tensors -> {a.save}")
    append_result({"kind": "train", "tag": a.tag, "args": vars(a), "curve": curve,
                   "minutes": (time.time() - t0) / 60})


if __name__ == "__main__":
    main()
