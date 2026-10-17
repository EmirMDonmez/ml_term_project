"""Round 5 task A: contiguous-layout diffusion SAN retrain aimed at the STRUCTURE / LENGTH decisions.

Init: ckpt/r3_diff8_s12000.pt (contiguous segment-wise layout, its length head already predicts the
contiguous block length).  Layout unchanged = r3 (r3_common.add_seg: literals of the skeleton
grammar, values tokenised in isolation == r4_decode copy candidates / r4_constraints), so the
checkpoint runs with `r4_eval.py --layout contig` (copy + range) and the r3 decoders as-is.

Diagnosis (round-4 contig decode of the r3 checkpoint on heldout_fresh, r5 report): the plan forward
FOLLOWS THE CANVAS LENGTH.  Every '#calls 1->2' error (11) has L_b 8..38 tokens above the gold
length and 19/20 'extra optional key' errors have L_b above gold: the length head (an MLP on
one causal prompt state) makes the structure decision and the plan forward fills whatever canvas it
gets.  Cause in training: r3's slack law (U{0..4} w.p. .5, else U{0..24}) makes the canvas end a
strong hint of the call end.  Also value pools are tiny (164 distinct content strings in train), so
copied spans of unseen values are truncated, which also corrupts the contiguous length.

Changes vs r3_train.py
  noise mixture (per example)
    plan_gen   (--p-gen .30)  all block positions but 0 masked, EOS MASKED, slack ~ U{0..--slack-gen}
               (32, uniform): the canvas end carries (almost) no information, the plan forward must
               decide the call end / structure from the content.  Decoder: head L_b (q) + margin.
    plan_exact (--p-exact .20) slack 0, EOS VISIBLE at the last position, all else masked: the
               'exact-length' plan (r4_decode len_mode exact pins EOS at L-1), in distribution now.
    skel       (--p-skel .35) literals + EOS + PAD tail visible, value tokens masked w.p. t (t=1 w.p.
               .5): the S>=2 fill; tail slack ~ U{0..slack-gen}.
    std        (rest .15)     LLaDA masking of every block position but 0, slack ~ U{0..slack-gen}.
  loss weights: literal / EOS targets in plan_gen / plan_exact x --w-struct (2.0; the structural
    decisions), value tokens 1, tail PADs --pad-weight (0.5) for the first --pad-near (4) after EOS,
    --pad-far-weight (0.1) beyond (a 32-PAD tail must not swamp the per-example mean).
  sampling: refusal kinds (irrelevant/negation/missing/invalid) x --w-refusal (2.0), parallel x
    --w-parallel (1.5); call rows replaced w.p. --p-aug (.35) by a value-substituted variant
    (r5_aug.py: new copy spans / in-range numbers in query AND gold; training text only).
  length head: same LenHead, r3 weights, target contiguous seg_len incl EOS, --len-weight 0.5.
Logging every --log-every (100) steps to progress.log [r5:<tag>]: train loss / accuracies, and on
dev64 (train distribution) and hc64 (heldout_clean, 64 rows evenly spaced by id, a DEVELOPMENT set)
the plan forward's STRUCTURE decisions under the real decoder (r4_decode contig, copy + range,
S=1 joint Viterbi = the S=1 output), for len modes q90 (head q=.9), q90+8 (margin 8) and exact
(head argmax, EOS pinned): refusal-vs-call, tool names, #calls, struct (names+key sets),
parallel #calls, plan length L* == gold, S=1 exact; length head argmax exact / q.9 coverage;
value-slot accuracy (skel t=1 teacher forced, slot exact).  Checkpoints every 2000 steps.
"""
import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

import data as D
import r4_decode as R
from r3_common import load_split, add_seg, LenHead, choose_len, grammar_for, N_LEN
from r3_train import swap_used_gb
from r3_eval import plan_decisions
from common import load_model, append_result, build_examples, CACHE
from diffusion import ladder_parameters, PAD_ID, EOS_ID, BOS_ID, MASK_ID, log_progress
from r2_train import anneal_mask

LMAX = 128
REFUSAL_KINDS = {"irrelevant", "negation", "missing", "invalid"}
KINDS = ("gen", "exact", "skel", "std")

# bigger grammar cache than r4_decode's 64 (dev64 + hc64 = 128 queries per eval pass)
_G4 = {}


def _get_grammar4(tools, query, tok, opts):
    key = (json.dumps(tools, sort_keys=True), query if (opts.copy or opts.num_mode == "appear" or opts.str_cap == "query")
           else "", opts)
    if key not in _G4:
        if len(_G4) > 1024:
            _G4.clear()
        _G4[key] = R.Grammar4(tools, R.CD.get_vocab(tok), query, opts)
    return _G4[key]


R.get_grammar4 = _get_grammar4


def make_batch(rows, kinds, gen, a, device):
    B = len(rows)
    blocks, isv, eos_at = [], [], []
    for r, k in zip(rows, kinds):
        sl = 0 if k == 1 else int(torch.randint(0, a.slack_gen + 1, (1,), generator=gen))
        blk = (r["seg_ids"] + [EOS_ID] + [PAD_ID] * sl)[:LMAX]
        iv = (r["seg_isval"] + [False] * (1 + sl))[:LMAX]
        blocks.append(blk); isv.append(iv); eos_at.append(min(len(r["seg_ids"]), LMAX - 1))
    plen = [1 + len(r["prompt_ids"]) for r in rows]
    T = max(p + len(b) for p, b in zip(plen, blocks))
    if a.pad_T:
        T += -T % a.pad_T
    ids = torch.full((B, T), PAD_ID, dtype=torch.long)
    resp = torch.zeros(B, T, dtype=torch.bool)
    valid = torch.zeros(B, T, dtype=torch.bool)
    isval = torch.zeros(B, T, dtype=torch.bool)
    first = torch.zeros(B, T, dtype=torch.bool)
    eos = torch.zeros(B, T, dtype=torch.bool)
    tail_far = torch.zeros(B, T, dtype=torch.bool)
    for b, (r, blk, iv) in enumerate(zip(rows, blocks, isv)):
        seq = [BOS_ID] + list(r["prompt_ids"]) + blk
        ids[b, :len(seq)] = torch.tensor(seq)
        resp[b, plen[b]:len(seq)] = True
        valid[b, :len(seq)] = True
        isval[b, plen[b]:len(seq)] = torch.tensor(iv)
        first[b, plen[b]] = True
        eos[b, plen[b] + eos_at[b]] = True
        tail_far[b, plen[b] + eos_at[b] + 1 + a.pad_near:len(seq)] = True
    u = torch.rand(B, T, generator=gen)
    kind = torch.tensor(kinds)
    kind = torch.where((kind == 2) & ~isval.any(1), torch.zeros_like(kind), kind)   # skel w/o values -> gen
    t = torch.rand(B, generator=gen)
    t_skel = torch.where(torch.rand(B, generator=gen) < a.skel_t1, torch.ones(B), t)
    cand = resp & ~first
    m_gen = cand
    m_exact = cand & ~eos
    m_skel = isval & (u < t_skel[:, None])
    m_std = cand & (u < t[:, None])
    K = kind[:, None]
    masked = torch.where(K == 0, m_gen, torch.where(K == 1, m_exact, torch.where(K == 2, m_skel, m_std)))
    pool = torch.where(K == 2, isval, cand)
    none = ~masked.any(1) & pool.any(1)
    if none.any():
        pick = torch.where(pool, u, torch.full_like(u, 2.0)).argmin(1)
        masked[none, pick[none]] = True
    noisy = torch.where(masked, torch.full_like(ids, MASK_ID), ids)
    ispad = ids == PAD_ID
    w = torch.ones(B, T)
    lit = resp & ~isval & ~ispad
    w = torch.where(lit & (K <= 1), torch.full((B, T), a.w_struct), w)
    w = torch.where(ispad, torch.full((B, T), a.pad_weight), w)
    w = torch.where(ispad & tail_far, torch.full((B, T), a.pad_far_weight), w)
    w = w * masked
    len_t = torch.tensor([min(N_LEN - 1, r["seg_len"]) for r in rows])
    out = [ids, noisy, resp, valid, masked, w, isval]
    out = [x.to(device) for x in out]
    return (*out, torch.tensor(plen, device=device), len_t.to(device), kind.to(device))


def loss_and_stats(model, lh, batch, depth, a, want_pred=False):
    ids, noisy, resp, valid, masked, w, isval, plen, len_t, kind = batch
    B, T = ids.shape
    attn = anneal_mask(resp, valid, 1.0)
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
        pred = logits.argmax(-1)
        ok = pred == tgt
        nonpad = tgt != PAD_ID
        kb = kind[bi]
        iv = isval[bi, ti]
        st = {}
        for k, name in enumerate(KINDS):
            sel = (kb == k) & nonpad
            st[f"{name}_acc"] = (int((ok & sel).sum()), int(sel.sum()))
        for k, name in ((0, "gen"), (1, "exact")):
            sel = (kb == k) & nonpad
            st[f"{name}_lit_acc"] = (int((ok & sel & ~iv).sum()), int((sel & ~iv).sum()))
            st[f"{name}_val_acc"] = (int((ok & sel & iv).sum()), int((sel & iv).sum()))
        sel = (kb == 0) & (tgt == EOS_ID)
        st["gen_eos_acc"] = (int((ok & sel).sum()), int(sel.sum()))
        lp = ll.argmax(-1)
        Lb = choose_len(ll, 0.9)
        st["len_acc"] = (int((lp == len_t).sum()), B)
        st["len_cov90"] = (int((Lb >= len_t).sum()), B)
        st["tok_ce"] = (float(loss_tok) * B, B)
        st["len_ce"] = (float(loss_len) * B, B)
    return loss, st, ((bi, ti, pred) if want_pred else None)


def fmt_train(r):
    return (f"gen {r['gen_acc']:.3f} (lit {r['gen_lit_acc']:.3f} val {r['gen_val_acc']:.3f} eos {r['gen_eos_acc']:.3f}) "
            f"exact {r['exact_acc']:.3f} (lit {r['exact_lit_acc']:.3f} val {r['exact_val_acc']:.3f}) "
            f"skel {r['skel_acc']:.3f} std {r['std_acc']:.3f} len-acc {r['len_acc']:.3f} len-cov@.9 {r['len_cov90']:.3f} "
            f"tok-ce {r['tok_ce']:.3f} len-ce {r['len_ce']:.3f}")


# ----------------------------------------------------------------------------- dev metrics
@torch.no_grad()
def slot_accuracy(model, lh, rows, depth, a, device):
    """skel t=1 (all value tokens masked, literals visible), teacher forced: slot-exact / token acc;
    plus length head argmax exact and q.9 coverage on the same rows."""
    gen = torch.Generator().manual_seed(7)
    sk = a.skel_t1
    a.skel_t1 = 1.0
    n_slot = ok_slot = n_tok = ok_tok = 0
    len_ok = len_cov = 0
    for i in range(0, len(rows), 16):
        rs = rows[i:i + 16]
        batch = make_batch(rs, [2] * len(rs), gen, a, device)
        _, _, (bi, ti, pred) = loss_and_stats(model, lh, batch, depth, a, want_pred=True)
        ids, noisy, resp, valid, masked, w, isval, plen, len_t, kind = batch
        P = torch.full(ids.shape, -1, dtype=torch.long)
        P[bi.cpu(), ti.cpu()] = pred.cpu()
        ids_c, isv_c = ids.cpu(), isval.cpu()
        for b, r in enumerate(rs):
            base = int(plen[b])
            sv = r["seg_isval"]
            p = 0
            while p < len(sv):
                if not sv[p]:
                    p += 1
                    continue
                q = p
                while q < len(sv) and sv[q]:
                    q += 1
                g = ids_c[b, base + p:base + q]
                pr = P[b, base + p:base + q]
                n_slot += 1; ok_slot += int(bool((g == pr).all()))
                n_tok += q - p; ok_tok += int((g == pr).sum())
                p = q
        ll = lh(R.R3.prompt_hidden_last(model, [r["prompt_ids"] for r in rs], depth, device)).float()
        lt = torch.tensor([min(N_LEN - 1, r["seg_len"]) for r in rs], device=ll.device)
        len_ok += int((ll.argmax(-1) == lt).sum()); len_cov += int((choose_len(ll, 0.9) >= lt).sum())
    a.skel_t1 = sk
    return {"slot_exact": ok_slot / max(1, n_slot), "slot_tok": ok_tok / max(1, n_tok), "n_slots": n_slot,
            "len_argmax": len_ok / len(rows), "len_cov90": len_cov / len(rows)}


def plan_metrics(model, lh, rows, tok, device, mode, margin, depth):
    """S=1 decode with the real r4 decoder (contig, copy + range): structure decisions of the plan."""
    opts = R.Opts(layout="contig", copy=True, num_mode="range", max_calls=2)
    lm = "exact" if mode == "exact" else "head"
    outs = []
    for i in range(0, len(rows), 16):
        outs += R.decode_batch4(model, lh, rows[i:i + 16], 1, tok, device, opts, layout="contig", fill="slot",
                                score="sum", exit_depth=depth, len_mode=lm, len_q=0.9, len_margin=margin, max_calls=2)
    agg = defaultdict(int)
    npar = nref = 0
    for r, o in zip(rows, outs):
        d = plan_decisions(o["plan_text"], r["calls"])
        for k, v in d.items():
            agg[k] += int(v)
        calls = D.parse_call(o["text"] + D.TOOL_CALL_END if D.TOOL_CALL_END not in o["text"] else o["text"])
        agg["exact"] += int(D.calls_match(calls, r["calls"]))
        if len(r["calls"]) == 2:
            npar += 1; agg["par_ncalls"] += int(d["ncalls"])
        if not r["calls"]:
            nref += 1
            agg["false_call"] += int(bool(calls))
        else:
            agg["false_ref"] += int(calls == [])
        try:
            Ls = len(grammar_for(r["tools"], tok, 2).segment_tokens(calls)[0]) + 1 if calls is not None else -1
        except Exception:                                       # noqa: BLE001
            Ls = -1
        agg["Lstar_ok"] += int(Ls == r["seg_len"])
        agg["fwd"] += o["forwards"]; agg["pos"] += o["positions"]
    n = len(rows)
    res = {k: v / n for k, v in agg.items() if k not in ("par_ncalls",)}
    res["par_ncalls"] = agg["par_ncalls"] / max(1, npar)
    res["false_call"] = agg["false_call"]; res["false_ref"] = agg["false_ref"]
    return res


def fmt_plan(m):
    return (f"exact {m['exact']:.3f} ref {m['refusal']:.3f} (fc {m['false_call']} fr {m['false_ref']}) names {m['names']:.3f} "
            f"ncalls {m['ncalls']:.3f} par {m['par_ncalls']:.2f} struct {m['struct']:.3f} L* {m['Lstar_ok']:.3f} "
            f"pos {m['pos']:.1f}")


def even_rows(rows, n):
    rows = sorted(rows, key=lambda r: r["id"])
    N = len(rows)
    return [rows[round(i * N / n)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="ckpt/r3_diff8_s12000.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--max-hours", type=float, default=4.0)
    ap.add_argument("--time-probe", type=int, default=300)
    ap.add_argument("--reserve-min", type=float, default=25.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--len-lr-mult", type=float, default=10.0)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--p-gen", type=float, default=0.30)
    ap.add_argument("--p-exact", type=float, default=0.20)
    ap.add_argument("--p-skel", type=float, default=0.35)
    ap.add_argument("--skel-t1", type=float, default=0.5)
    ap.add_argument("--slack-gen", type=int, default=32)
    ap.add_argument("--w-struct", type=float, default=2.0)
    ap.add_argument("--pad-weight", type=float, default=0.5)
    ap.add_argument("--pad-near", type=int, default=4)
    ap.add_argument("--pad-far-weight", type=float, default=0.1)
    ap.add_argument("--len-weight", type=float, default=0.5)
    ap.add_argument("--w-refusal", type=float, default=2.0)
    ap.add_argument("--w-parallel", type=float, default=1.5)
    ap.add_argument("--p-aug", type=float, default=0.35)
    ap.add_argument("--aug-file", default="r5_aug.pt", help="file in cache/ (r5_aug.py output)")
    ap.add_argument("--start-step", type=int, default=0, help="resume numbering (optimizer state is NOT restored)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="train")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--dev-modes", default="q90,q90+8,exact")
    ap.add_argument("--fast-mode", default="q90+8")
    ap.add_argument("--full-every", type=int, default=1000)
    ap.add_argument("--heldout-modes", default="q90,q90+8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dev-sets", default="dev64,hc64")
    ap.add_argument("--save", default="ckpt/r5_diff8")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--done-file", default="ckpt/r5_train.DONE")
    ap.add_argument("--pad-T", type=int, default=64)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()

    def L(m):
        print(log_progress(m, tag=f"r5:{a.tag}"), flush=True)

    torch.manual_seed(a.seed); random.seed(a.seed)
    torch.set_num_threads(a.threads)
    gen = torch.Generator().manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.init)
    lh = LenHead(model.config.d_model)
    sd0 = torch.load(a.init, map_location="cpu")
    lh.load_state_dict(sd0["len_head"])
    lh = lh.to(dev)
    params = ladder_parameters(model, a.depth)
    train, src = load_split("train_r3", tok)
    dev_rows, _ = load_split("dev", tok)
    add_seg(train, tok); add_seg(dev_rows, tok)
    train = [r for r in train if r["seg_ok"]]
    aug = torch.load(os.path.join(CACHE, a.aug_file))
    n_aug0 = len(aug)
    add_seg(aug, tok)
    aug = [r for r in aug if r["seg_ok"] and r["seg_len"] < LMAX - 1]
    by_orig = defaultdict(list)
    for r in aug:
        by_orig[r["meta"]["orig"]].append(r)
    hc = build_examples("heldout_clean", tok)
    hc64 = even_rows(hc, 64)
    add_seg(hc64, tok)
    dev64 = dev_rows[:64]
    sets = {"dev64": dev64, "hc64": hc64}
    big = {"heldout_clean": sorted(hc, key=lambda r: r["id"]), "heldout_fresh": sorted(build_examples("heldout_fresh", tok), key=lambda r: r["id"])}
    for rows_ in big.values():
        add_seg(rows_, tok)
    kinds_of = [r["meta"].get("kind", "single") for r in train]
    wts = [a.w_refusal if k in REFUSAL_KINDS else a.w_parallel if k == "parallel" else 1.0 for k in kinds_of]
    cnt = defaultdict(float)
    for k, w_ in zip(kinds_of, wts):
        cnt["refusal" if k in REFUSAL_KINDS else k] += w_
    tot = sum(cnt.values())
    L(f"init={a.init} layout=contig(seg, r3) depth={a.depth} batch={a.batch} lr={a.lr} len_lr_mult={a.len_lr_mult} "
      f"warmup={a.warmup} steps<={a.steps} max_hours={a.max_hours} mix gen/exact/skel/std={a.p_gen}/{a.p_exact}/{a.p_skel}/"
      f"{1 - a.p_gen - a.p_exact - a.p_skel:.2f} skel_t1={a.skel_t1} slack_gen=U{{0..{a.slack_gen}}} w_struct={a.w_struct} "
      f"pad_weight={a.pad_weight} (first {a.pad_near}) far={a.pad_far_weight} len_weight={a.len_weight} "
      f"w_refusal={a.w_refusal} w_parallel={a.w_parallel} p_aug={a.p_aug} train_rows={len(train)} ({src}) "
      f"aug_rows={len(aug)}/{n_aug0} for {len(by_orig)} call rows; sampled share "
      f"{ {k: round(v / tot, 3) for k, v in cnt.items()} } dev64={len(dev64)} hc64={len(hc64)} "
      f"trainable={sum(p.numel() for p in params) + sum(p.numel() for p in lh.parameters()):,}")
    opt = torch.optim.AdamW([{"params": params, "mult": 1.0}, {"params": list(lh.parameters()), "mult": a.len_lr_mult}],
                            lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = [a.steps]

    def lr_at(step):
        s0 = a.start_step
        if step - s0 < a.warmup:
            return a.lr * (step - s0 + 1) / a.warmup
        prog = min(1.0, (step - s0 - a.warmup) / max(1, total[0] - s0 - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    curve = []
    layout = {"kind": "contig", "targets": "r3_common.add_seg (segment-wise, merges=False)",
              "len_head_target": "contiguous seg_len incl EOS", "plan_exact": "EOS visible at L-1, slack 0",
              "plan_gen": f"EOS masked, slack U{{0..{a.slack_gen}}}"}

    def save(path, step):
        keep = {id(p) for p in params}
        sd = {n: p.detach().cpu() for n, p in model.named_parameters() if id(p) in keep}
        torch.save({"state_dict": sd, "len_head": {k: v.cpu() for k, v in lh.state_dict().items()},
                    "args": vars(a), "layout": layout, "curve": curve, "step": step, "round": 5}, path)
        L(f"saved step {step} -> {path} ({(time.time() - t0) / 60:.1f} min)")

    def dev_eval(step, final=False, full=False, heldout=False):
        """fast (every log step): dev64 + hc64 length head / value slots / plan [q90+8];
        full (every --full-every and final): + modes q90, exact; heldout (checkpoints, final):
        all 300 rows of heldout_clean and heldout_fresh (development sets), plan S=1, q90 and q90+8."""
        model.eval()
        te = time.time()
        rec = {"step": step}
        modes = a.dev_modes.split(",") if (full or final) else [a.fast_mode]
        for sname in a.dev_sets.split(","):
            rows = sets[sname]
            sa = slot_accuracy(model, lh, rows, a.depth, a, dev)
            rec[f"{sname}_slots"] = sa
            parts = [f"{sname}: len argmax {sa['len_argmax']:.3f} cov@.9 {sa['len_cov90']:.3f} | value-slot exact "
                     f"{sa['slot_exact']:.3f} tok {sa['slot_tok']:.3f} (n {sa['n_slots']})"]
            for mode in modes:
                margin = int(mode.split("+")[1]) if "+" in mode else 0
                m = plan_metrics(model, lh, rows, tok, dev, "exact" if mode == "exact" else "head", margin, a.depth)
                rec[f"{sname}_{mode}"] = m
                parts.append(f"[{mode}] {fmt_plan(m)}")
            L(f"dev step {step}{' (final)' if final else ''} " + " ".join(parts))
        if heldout or final:
            for sname, rows in big.items():
                parts = []
                for mode in a.heldout_modes.split(","):
                    margin = int(mode.split("+")[1]) if "+" in mode else 0
                    m = plan_metrics(model, lh, rows, tok, dev, "exact" if mode == "exact" else "head", margin, a.depth)
                    rec[f"{sname}_{mode}"] = m
                    parts.append(f"[{mode}] {fmt_plan(m)}")
                L(f"heldout step {step}{' (final)' if final else ''} {sname} (300, dev set, plan S=1 = S=1 output) " + " ".join(parts))
        if a.device == "mps":
            torch.mps.empty_cache()
        rec["dev_s"] = time.time() - te
        curve.append(rec)
        model.train()
        return rec

    def draw():
        idx = rng.choices(range(len(train)), weights=wts, k=a.batch)
        rows = []
        for i in idx:
            r = train[i]
            if r["calls"] and r["id"] in by_orig and rng.random() < a.p_aug:
                r = rng.choice(by_orig[r["id"]])
            rows.append(r)
        return rows

    model.train()
    agg, run_loss, run_n = {}, 0.0, 0
    tprobe = None
    step = a.start_step
    total[0] = a.start_step + a.steps
    if not a.probe:
        dev_eval(step, full=True, heldout=(step == 0))
    t_train0 = time.time()
    while step < total[0]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * g["mult"]
        opt.zero_grad(set_to_none=True)
        rows = draw()
        u = torch.rand(len(rows), generator=gen).tolist()
        c1, c2, c3 = a.p_gen, a.p_gen + a.p_exact, a.p_gen + a.p_exact + a.p_skel
        kinds = [0 if x < c1 else 1 if x < c2 else 2 if x < c3 else 3 for x in u]
        batch = make_batch(rows, kinds, gen, a, dev)
        loss, st, _ = loss_and_stats(model, lh, batch, a.depth, a)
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
            te = time.time()
            dev_eval(step)
            L(f"PROBE fast dev eval {time.time() - te:.1f}s")
            return
        if step % a.log_every == 0 or step == total[0]:
            el = time.time() - t_train0
            r = {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in agg.items()}
            rec = {"step": step, "loss": run_loss / run_n, **r, "lr": lr_at(step - 1), "gn": float(gn),
                   "elapsed_min": (time.time() - t0) / 60}
            curve.append(rec)
            L(f"step {step}/{total[0]} loss {run_loss / run_n:.4f} {fmt_train(r)} lr {lr_at(step - 1):.2e} gn {float(gn):.2f} "
              f"{el / (step - a.start_step):.2f}s/step(incl dev) elapsed {(time.time() - t0) / 60:.1f}min "
              f"mps_drv {torch.mps.driver_allocated_memory() / 2**30 if a.device == 'mps' else 0:.1f}GB swap {swap_used_gb():.1f}GB")
            agg, run_loss, run_n = {}, 0.0, 0
            if step < total[0]:
                dev_eval(step, full=(step % a.full_every == 0), heldout=(a.save_every and step % a.save_every == 0))
        if a.max_hours and step == a.start_step + a.time_probe:
            sps = (time.time() - t_train0) / (step - a.start_step)                       # incl. the dev evals so far
            budget = a.max_hours * 3600 - (time.time() - t0) - a.reserve_min * 60
            fit = step + int(budget / sps)
            total[0] = min(a.start_step + a.steps, fit)
            L(f"time probe: {sps:.2f} s/step (incl. dev evals) over steps 1-{step} -> total steps {total[0]} "
              f"(requested {a.steps}, {fit} fit in {a.max_hours} h incl. {a.reserve_min} min reserve); cosine horizon {total[0]}")
        if a.save and a.save_every and step % a.save_every == 0 and step < total[0]:
            save(f"{a.save}_s{step}.pt", step)
        if a.max_hours and time.time() - t0 > a.max_hours * 3600 - 300:
            L(f"HARD STOP: wall clock {(time.time() - t0) / 3600:.2f} h near cap {a.max_hours} h at step {step}")
            break
    dev_eval(step, final=True)
    model.eval()
    final = None
    if a.save:
        final = f"{a.save}_s{step}.pt"
        save(final, step)
    append_result({"kind": "train", "round": 5, "tag": a.tag, "args": vars(a), "layout": layout, "curve": curve,
                   "minutes": (time.time() - t0) / 60, "final_step": step, "final_ckpt": final})
    if a.done_file:
        with open(a.done_file, "w") as f:
            json.dump({"status": "ok", "final_step": step, "final_ckpt": final, "minutes": (time.time() - t0) / 60,
                       "layout": layout, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    L(f"DONE {step} steps in {(time.time() - t0) / 60:.1f} min, final ckpt {final}")


if __name__ == "__main__":
    main()
