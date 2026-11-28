"""Round 6: M3 joint training (r6_design.md 3.5) and, with --arm ar6, the AR6 comparator (3.6; r6_train_ar6.py).

Both arms: init ckpt/r2_ar8.pt (common.load_model zero_masked), all 8-layer ladder params (52,154,848) trained, the
SAME sampler (r6_common.Sampler: train_r3 + r5_aug, p_aug .35, refusal x2, parallel x1.5, seed), optimizer and
schedule (the r5 phase-1 recipe): AdamW (0.9, 0.95), wd 0, lr 1e-4 (head x10), warmup 200, cosine to 10% over
--steps, clip 1.0, B 8, torch.set_num_threads(4), mps.empty_cache every 10 steps, prompts right-padded to a
multiple of 64 (as r2/r5).
  m3   + SchemaHead(values=True) 856,579 on ONE causal prompt forward (model.hidden): n-calls CE + tool BCE +
       optional-key BCE + pointer loss (r6_train_heads.row_loss), teacher-forced on gold structure.  The head runs
       on CPU on the gathered states (r6_common.value_scores_row builds CPU tensors).  Monitoring every 500 steps:
       dev256 / heldout_clean / heldout_fresh loss, structure acc and pure head-decode exact.
  ar6  next-token CE on the canonical target (common.collate + common.ar_loss = the r2_train AR branch), L 56.
       Monitoring every 500 steps: dev256 CE (loss only).
Checkpoints: ckpt/r6_m3_sNNNN.pt (r6_common.save_m3) / ckpt/r6_ar6_sNNNN.pt (save_ar6 = r2_ar8 format, loads in
r4_constrained_ar.py unchanged) at 2000, 3000, 4000; with --steps 8000 (the extension rerun) every 1000.  Existing
files are never overwritten: before a rerun move the 4000-step files aside (they stay as the logged curve).
Selection and the extension decision use r6_eval / r4_constrained_ar outputs, never this script's monitoring.

Modes
  --pilot N   LR pilot (design 6.4 item 4): the first N (300) steps of the full run's schedule, no checkpoint.
              Pilot loss = mean over heldout_clean + heldout_fresh (selection sets, not in r2_ar8's training data,
              unlike dev256) at 0, 100, ..., N: AR CE for AR6, the head loss for M3.  Verdict DIVERGED iff a
              non-finite loss / grad norm occurs or the final pilot loss exceeds the MINIMUM of the pilot curve by
              more than 0.5 nats (proposed operational reading of "dev loss diverges", to be confirmed by the user;
              the minimum, not step 0, because M3's fresh head makes its step-0 loss a few nats too high); then the
              arm's run uses --lr 5e-5.  Writes r6_pilot_<arm>_lr<lr>.json.
  --decide-extension S3000_FILES S4000_FILES   comma-separated eval jsons (heldout_clean + heldout_fresh, 300 rows
              each) of the s3000 and s4000 checkpoints -> hc+hf mean exact, and RERUN iff s4000 - s3000 > 0.02.
  --select LABEL=HC_JSON,HF_JSON ...   the selection rule over candidates given in preference order (earlier
              checkpoint first, then the smaller tail): highest hc+hf mean exact, ties to the earliest.  Any arm.
  --smoke     print only (no progress.log / results.jsonl); with --limit-train / --eval-limit for <= 30-step checks.

usage: r6_train_m3.py [--arm m3] [--steps 4000] [--lr 1e-4] [--device mps] [--pilot 300] [--smoke] ...
"""
import argparse
import json
import math
import os
import time
from collections import Counter

import torch
import torch.nn.functional as F

import data as D
import r6_common as C
from common import HERE, load_model, collate, ar_loss, append_result
from diffusion import ladder_parameters, build_attention_mask, BOS_ID, PAD_ID
from r6_train_heads import Prep, row_loss, batch_loss, evaluate, reach_counts, reach_share, fmt, save_paths, check_free, \
    make_logger, TRUNK_PARAMS

HEAD_PARAMS = 856579
EXT_MARGIN = 0.02
PILOT_SLACK = 0.5
PILOT_SETS = ("heldout_clean", "heldout_fresh")


# ============================================================================ schedule / rules (checked in test_r6 16)
def lr_at(step, lr, warmup, horizon):
    """r5_train.lr_at with start_step 0: linear warmup, then cosine from lr to 0.1 lr over the horizon."""
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, horizon - warmup))
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))


def default_save_steps(steps):
    """{2000, 3000, 4000} for the 4000-step run; every 1000 for the 8000-step extension rerun."""
    return [2000, 3000, 4000] if steps == 4000 else list(range(1000, steps + 1, 1000))


def pilot_verdict(dev_losses, finite=True):
    """True = diverged (see module docstring): non-finite anywhere, or final > min(curve) + PILOT_SLACK."""
    return (not finite) or not all(math.isfinite(x) for x in dev_losses) or dev_losses[-1] > min(dev_losses) + PILOT_SLACK


def hchf_exact(files):
    """Mean exact over heldout_clean + heldout_fresh (300 rows each) from eval jsons ({summary: {split}, rows})."""
    by = {}
    for f in files:
        d = json.load(open(f))
        by[d["summary"]["split"]] = [bool(r["exact"]) for r in d["rows"]]
    assert sorted(by) == ["heldout_clean", "heldout_fresh"] and all(len(v) == 300 for v in by.values()), \
        {k: len(v) for k, v in by.items()}
    allv = by["heldout_clean"] + by["heldout_fresh"]
    return sum(allv) / len(allv)


def select_best(cands):
    """Selection rule (r6_selection_rule.md 2): cands = [(label, hc+hf exact)] in preference order (earlier ckpt
    first, then the smaller tail) -> the label with the highest exact; ties go to the earliest in the list."""
    return max(enumerate(cands), key=lambda x: (round(x[1][1], 9), -x[0]))[1][0]


def extension_needed(e3000, e4000):
    return round(e4000 - e3000, 9) > EXT_MARGIN            # rounded: 0.52 - 0.50 must not count as > 0.02


# ============================================================================ M3 states
def prompt_batch(rows, device, pad_T=64):
    """[BOS]+prompt right-padded (to a multiple of pad_T), causal mask hiding the pad tail."""
    plen = [1 + len(r["prompt_ids"]) for r in rows]
    T = max(plen)
    T += -T % pad_T if pad_T else 0
    ids = torch.full((len(rows), T), PAD_ID, dtype=torch.long)
    for b, r in enumerate(rows):
        ids[b, :plen[b]] = torch.tensor([BOS_ID] + list(r["prompt_ids"]))
    valid = torch.arange(T)[None] < torch.tensor(plen)[:, None]
    attn = build_attention_mask(torch.zeros(len(rows), T, dtype=torch.bool), valid)
    return ids.to(device), attn.to(device), plen


def m3_feats(model, rows, preps, device, depth=8, pad_T=64):
    """One causal prompt forward for the batch -> per row the r6_common.row_feats dict, gathered with one index per
    row and moved to CPU (differentiable)."""
    ids, attn, plen = prompt_batch(rows, device, pad_T)
    h = model.hidden(ids, attn_mask=attn, exit_depth=depth)
    out = []
    for b, p in enumerate(preps):
        lay = p["lay"]
        keys = list(lay["anchors"])
        nq = lay["q_last"] - lay["q_first"] + 1
        idx = [plen[b] - 1] + list(range(1 + lay["q_first"], 2 + lay["q_last"])) + [1 + lay["anchors"][k] for k in keys]
        x = h[b, torch.tensor(idx, device=device)].float().cpu()
        out.append({"h_last": x[0], "q": x[1:1 + nq], "q_first": lay["q_first"], "anchors": dict(zip(keys, x[1 + nq:]))})
    return out


# ============================================================================ main
def main(argv=None, arm_default="m3"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["m3", "ar6"], default=arm_default)
    ap.add_argument("--init", default="ckpt/r2_ar8.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--L", type=int, default=56, help="AR6 response block (r2 AR branch)")
    ap.add_argument("--pad-T", type=int, default=64)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default="", help="checkpoint prefix (default ckpt/r6_m3 | ckpt/r6_ar6)")
    ap.add_argument("--save-steps", default="", help="default: 2000,3000,4000 (steps 4000) or every 1000")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sets", default="", help="default m3: dev,heldout_clean,heldout_fresh; ar6: dev")
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--pilot", type=int, default=0, help="LR pilot: run this many steps of the --steps schedule")
    ap.add_argument("--decide-extension", nargs=2, metavar=("S3000_FILES", "S4000_FILES"))
    ap.add_argument("--select", nargs="+", metavar="LABEL=HC_JSON,HF_JSON",
                    help="selection rule: candidates in preference order (earlier ckpt, then smaller tail)")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke only: first N train_r3 rows (+ their aug)")
    ap.add_argument("--eval-limit", type=int, default=0, help="smoke only: first N rows per eval set")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    L = make_logger(f"r6:{a.arm}:{a.tag or ('pilot' if a.pilot else 'train')}", a.smoke)

    if a.select:
        cands = []
        for x in a.select:
            lab, fs = x.split("=", 1)
            cands.append((lab, hchf_exact([os.path.join(HERE, f) if not os.path.isabs(f) else f for f in fs.split(",")])))
        best = select_best(cands)
        L(f"selection ({a.arm}, hc+hf mean exact, ties -> earlier): "
          + " ".join(f"{lab} {e:.4f}" for lab, e in cands) + f" -> SELECTED {best}")
        return best

    if a.decide_extension:
        e3, e4 = (hchf_exact([os.path.join(HERE, f) if not os.path.isabs(f) else f for f in x.split(",")])
                  for x in a.decide_extension)
        need = extension_needed(e3, e4)
        L(f"extension rule ({a.arm}): hc+hf exact s3000 {e3:.4f} s4000 {e4:.4f} diff {e4 - e3:+.4f} -> "
          + ("RERUN from r2_ar8 with --steps 8000 (select among its 2000..8000)" if need else "no rerun (select among 2000/3000/4000)"))
        return need

    assert a.smoke or not (a.limit_train or a.eval_limit), "--limit-train / --eval-limit are for --smoke runs"
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    is_m3 = a.arm == "m3"
    run_steps = a.pilot or a.steps
    if a.pilot:
        saves = {}
    else:
        prefix = a.save or os.path.join(HERE, "ckpt", f"r6_{a.arm}")
        steps_ = [int(x) for x in a.save_steps.split(",") if x] if a.save_steps else default_save_steps(a.steps)
        saves = save_paths(prefix, steps_)
        check_free(saves.values(), a.overwrite)
    sets = [s for s in (a.eval_sets or ("dev,heldout_clean,heldout_fresh" if is_m3 else "dev")).split(",") if s]
    if a.pilot:
        sets = list(PILOT_SETS)
    assert "heldout_fresh3" not in sets, "no model touches heldout_fresh3 before the prereg (r6_design 5.2)"

    train, aug = C.load_rows("train_r3", tok), C.load_rows("r5_aug", tok)
    if a.limit_train:
        train = train[:a.limit_train]
        keep = {r["id"] for r in train}
        aug = [r for r in aug if r["meta"]["orig"] in keep]
    evals = {s: [r for r in C.load_rows(s, tok) if r["seg_ok"]] for s in sets}
    if a.eval_limit:
        evals = {s: v[:a.eval_limit] for s, v in evals.items()}
    sm = C.Sampler(train, aug, seed=a.seed)

    model = load_model(a.engram_mode, dev, os.path.join(HERE, a.init) if not os.path.isabs(a.init) else a.init)
    params = ladder_parameters(model, a.depth)
    n_trunk = sum(p.numel() for p in params)
    assert n_trunk == TRUNK_PARAMS, n_trunk
    groups = [{"params": params, "mult": 1.0}]
    head = None
    if is_m3:
        head = C.SchemaHead(widths=False, values=True)
        n_head = sum(p.numel() for p in head.parameters())
        assert n_head == HEAD_PARAMS, n_head
        head.set_prior([len(r["calls"]) for r in sm.train])
        groups.append({"params": list(head.parameters()), "mult": a.head_lr_mult})
    n_tot = n_trunk + (n_head if is_m3 else 0)
    assert n_tot <= 1.02 * TRUNK_PARAMS, n_tot                        # design 4: candidates within +2% of the AR
    all_params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    prep = Prep(tok)
    L(f"arm={a.arm} init={a.init} params trunk {n_trunk:,} + head {n_tot - n_trunk:,} = {n_tot:,} "
      f"(+{n_tot / TRUNK_PARAMS - 1:.2%} vs AR) train={len(sm.train)} aug={len(aug)} eval={ {s: len(v) for s, v in evals.items()} } "
      f"steps={run_steps}{f' (pilot of the {a.steps}-step schedule)' if a.pilot else ''} B={a.batch} lr={a.lr} "
      f"head_mult={a.head_lr_mult if is_m3 else '-'} warmup={a.warmup} cosine->10% over {a.steps} clip 1.0 wd 0 "
      f"device={a.device} threads={a.threads} seed={a.seed} saves={list(saves)}")

    def ar_batch(rows):
        ids, resp, valid, _, trunc = collate(rows, a.L, dev)
        if a.pad_T:
            extra = -ids.shape[1] % a.pad_T
            if extra:
                ids = F.pad(ids, (0, extra), value=PAD_ID)
                resp, valid = F.pad(resp, (0, extra), value=False), F.pad(valid, (0, extra), value=False)
        return ids, resp, valid, sum(trunc)

    @torch.no_grad()
    def run_eval(step):
        model.eval()
        te = time.time()
        rec = {"step": step}
        for s, rows in evals.items():
            if is_m3:
                def pairs():
                    for i in range(0, len(rows), a.eval_batch):
                        rb = rows[i:i + a.eval_batch]
                        yield from zip(rb, m3_feats(model, rb, [prep(r) for r in rb], dev, a.depth, a.pad_T))
                rec[s] = evaluate(head, pairs(), prep, tok)
            else:
                ce = n = 0
                for i in range(0, len(rows), a.eval_batch):
                    ids, resp, valid, _ = ar_batch(rows[i:i + a.eval_batch])
                    loss, st = ar_loss(model, ids, resp, valid, exit_depth=a.depth, return_stats=True)
                    ce += float(loss) * st["tokens"]; n += st["tokens"]
                rec[s] = {"n": len(rows), "loss": ce / n}
            L(f"eval step {step} {s}: {fmt(rec[s])}")
        if dev.type == "mps":
            torch.mps.empty_cache()
        rec["eval_s"] = time.time() - te
        model.train()
        return rec

    curve = [run_eval(0)]
    model.train()
    agg, n_agg, reach, finite, ntrunc = Counter(), 0, Counter(), True, 0
    tl = time.time()
    for step in range(run_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.steps) * g["mult"]
        opt.zero_grad(set_to_none=True)
        rows = sm.draw(a.batch)
        if is_m3:
            preps = [prep(r) for r in rows]
            reach_counts(rows, prep, reach)
            fs = m3_feats(model, rows, preps, dev, a.depth, a.pad_T)
            loss, terms = batch_loss([row_loss(head, f, r, p) for f, r, p in zip(fs, rows, preps)])
        else:
            ids, resp, valid, nt = ar_batch(rows)
            ntrunc += nt
            loss, st = ar_loss(model, ids, resp, valid, exit_depth=a.depth, return_stats=True)
            terms = {"tok_acc": st["acc"]}
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        lv = float(loss.detach())
        if not (math.isfinite(lv) and math.isfinite(float(gn))):
            finite = False
            L(f"NON-FINITE at step {step + 1}: loss {lv} gn {float(gn)}")
            if not a.pilot:
                raise FloatingPointError(f"non-finite loss/grad at step {step + 1}")
            break
        agg.update(terms); agg["loss"] += lv; agg["gn"] += float(gn); n_agg += 1
        done = step + 1
        if dev.type == "mps" and done % 10 == 0:
            torch.mps.empty_cache()
        if done % a.log_every == 0 or done == run_steps:
            miss, tot = reach_share(reach)
            extra = f" unreachable slots {miss}/{tot}" if tot else f" truncated targets {ntrunc}"
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if dev.type == "mps" else 0
            L(f"step {done}/{run_steps} " + " ".join(f"{k} {v / n_agg:.4f}" for k, v in sorted(agg.items()))
              + f" lr {lr_at(step, a.lr, a.warmup, a.steps):.2e}{extra} {(time.time() - tl) / done:.2f}s/step(incl eval) "
              f"elapsed {(time.time() - t0) / 60:.1f}min mps_drv {mem:.1f}GB")
            curve.append({"step": done, **{k: v / n_agg for k, v in agg.items()}})
            agg, n_agg = Counter(), 0
        ev_every = 100 if a.pilot else a.eval_every
        if (ev_every and done % ev_every == 0 and done < run_steps) or done in saves or (a.pilot and done == run_steps):
            curve.append(run_eval(done))
        if done in saves:
            if is_m3:
                C.save_m3(saves[done], model, head, vars(a), done, a.depth, curve=curve)
            else:
                C.save_ar6(saves[done], model, vars(a), done, a.depth, curve=curve)
            L(f"saved step {done} -> {saves[done]}")
    miss, tot = reach_share(reach)
    if tot >= 2000:                                                # design 3.4: skipped share must stay < 3%
        assert miss / tot < 0.03, (miss, tot)
    if a.pilot:
        dl = [sum(c[s]["loss"] for s in PILOT_SETS) / len(PILOT_SETS) for c in curve if all(s in c for s in PILOT_SETS)]
        div = pilot_verdict(dl, finite)
        res = {"arm": a.arm, "lr": a.lr, "steps": run_steps, "dev_loss": dl, "finite": finite, "diverged": div,
               "rule": f"diverged iff non-finite or final {'+'.join(PILOT_SETS)} mean loss > min of the pilot curve + {PILOT_SLACK}",
               "sets": list(PILOT_SETS),
               "use_lr": 5e-5 if div else a.lr, "args": vars(a)}
        if not a.smoke:
            with open(os.path.join(HERE, f"r6_pilot_{a.arm}_lr{a.lr:g}.json"), "w") as f:
                json.dump(res, f, indent=1)
        L(f"PILOT {a.arm} lr {a.lr:g}: hc+hf loss {[round(x, 4) for x in dl]} -> "
          + (f"DIVERGED: run with --lr 5e-5" if div else f"stable: run with --lr {a.lr:g}"))
        return res
    if not a.smoke:
        append_result({"kind": "train", "round": 6, "tag": f"r6_{a.arm}_{a.tag or 'train'}", "args": vars(a),
                       "curve": curve, "minutes": (time.time() - t0) / 60, "ckpts": list(saves.values()),
                       "reach": dict(reach)})
    L(f"DONE {run_steps} steps in {(time.time() - t0) / 60:.1f} min; ckpts {list(saves.values())}")
    return saves


if __name__ == "__main__":
    main()
