"""Round 6: M2 / M2-ptr head training on cached FROZEN r5_diff8_s4000 prompt states (r6_design.md 2.6), CPU.

  --arm m2     SchemaHead(widths=True)  733,715 params: n-calls CE + tool BCE + optional-key BCE + width CE
  --arm m2ptr  SchemaHead(values=True)  856,579 params: same structure terms + the pointer loss of 3.5
Data: the r5 mix through r6_common.Sampler (train_r3 + r5_aug, p_aug .35, refusal x2, parallel x1.5); states from
r6_feats (cache/r6_feats_<sha8 of the trunk>.pt).  AdamW lr 1e-3, wd 0.01, B 256, 3000 steps, constant lr (the
design names no schedule).  ncalls bias = log n-calls marginal of train_r3.  Checkpoints (r6_common.save_heads) at
1000, 2000, 3000 -> ckpt/r6_m2_heads_sNNNN.pt / ckpt/r6_m2ptr_sNNNN.pt; existing files are never overwritten.
Monitoring only (selection is r6_selection_rule.md, hc+hf exact from r6_eval): dev256 loss parts, structure
accuracy on dev / heldout_clean / heldout_fresh, width accuracy (M2, gold structure, unmasked argmax), and for
m2ptr the pure head decode exact.  heldout_fresh3 is never loaded.

The helpers below (Prep, row_loss, batch_loss, head_decode, evaluate) are shared with r6_train_m3.py.

usage: r6_train_heads.py --arm m2|m2ptr [--feats PATH] [--steps 3000] [--batch 256] [--threads 4] [--smoke]
  --smoke: print only (no progress.log / results.jsonl lines); for <= 30-step checks into a scratch --save.
"""
import argparse
import os
import time
from collections import Counter

import torch
import torch.nn.functional as F

import data as D
import r6_common as C
from common import HERE, CACHE, append_result
from diffusion import log_progress

TRUNK = "ckpt/r5_diff8_s4000.pt"
HEAD_PARAMS = {"m2": 733715, "m2ptr": 856579}
TRUNK_PARAMS = 52154848
EVAL_SETS = "dev,heldout_clean,heldout_fresh"


# ============================================================================ shared with r6_train_m3
class Prep:
    """Memoised per-row data (no model): slim layout (query, q_first, q_last, anchors), pointer candidates
    (words=True: the M3 language) and teacher-forced targets.  The full prompt_layout is not kept (RAM)."""

    def __init__(self, tok, words=True):
        self.tok, self.words, self.m = tok, words, {}

    def __call__(self, r):
        p = self.m.get(r["id"])
        if p is None:
            lay = C.prompt_layout(r, self.tok)
            cands = C.row_cands(r, self.tok, lay, self.words)
            p = {"lay": {k: lay[k] for k in ("query", "q_first", "q_last", "anchors")}, "cands": cands,
                 "tgt": C.row_targets(r, self.tok, cands)}
            self.m[r["id"]] = p
        return p


def row_loss(head, f, r, p):
    """{term: scalar} for one row (design 2.6 / 3.5), teacher-forced on the gold structure.  Terms a row does not
    have (no optional keys of gold tools, no slots, no reachable slot) are absent."""
    t, tools = p["tgt"], r["tools"]
    sl = C.struct_logits(head, f, tools)
    out = {"ncalls": F.cross_entropy(sl["ncalls"][None], torch.tensor([t["n_calls"]])),
           "tools": F.binary_cross_entropy_with_logits(sl["tool"], torch.tensor(t["tools"], dtype=torch.float))}
    if t["keys"]:
        ks = list(t["keys"])
        out["keys"] = F.binary_cross_entropy_with_logits(torch.stack([sl["key"][s] for s in ks]),
                                                         torch.tensor([float(t["keys"][s]) for s in ks]))
    slots = list(t["values"])
    if slots:
        z = C.slot_z(head, f, sl["u"], slots)
        if head.cfg["widths"]:
            # a gold value longer than n_width (16) tokens is outside every copy slot (M_STR 16): skipped, counted
            keep = [i for i, s in enumerate(slots) if t["widths"][s] <= head.cfg["n_width"]]
            if keep:
                w = torch.tensor([t["widths"][slots[i]] for i in keep])
                out["width"] = F.cross_entropy(C.width_logits_row(head, f, z[keep]), w - 1)
        if head.cfg["values"]:
            vs = C.value_scores_row(head, f, z, slots, p["cands"])
            terms = [-v.log_softmax(0)[t["pos"][s]].logsumexp(0) for v, s in zip(vs, slots) if t["pos"][s]]
            if terms:
                out["value"] = torch.stack(terms).mean()
    return out


def batch_loss(parts):
    """Sum over terms of the mean over the rows that have the term -> (loss, {term: float})."""
    keys = sorted({k for p in parts for k in p})
    means = {k: torch.stack([p[k] for p in parts if k in p]).mean() for k in keys}
    return sum(means.values()), {k: float(v.detach()) for k, v in means.items()}


def reach_counts(rows, prep, cnt):
    """Counts value slots by kind, how many have no positive candidate (skipped by the value loss) and how many
    have a gold width > 16 tokens (skipped by the width loss)."""
    for r in rows:
        p = prep(r)
        cnt["width>16"] += sum(w > C.N_WIDTH for w in p["tgt"]["widths"].values())
        for s, pos in p["tgt"]["pos"].items():
            k = p["cands"][s]["kind"]
            cnt[k] += 1
            cnt[k + "_miss"] += not pos


def reach_share(cnt):
    """(unreachable value slots, value slots) from reach_counts."""
    kinds = ("enum", "span", "num")
    return sum(cnt[k + "_miss"] for k in kinds), sum(cnt[k] for k in kinds)


def head_decode(head, f, r, p, tok):
    """Pure head decode (design 2.3 / 3.2-3.3): exact MAP structure over the AR-language-admissible set, then (values
    heads) the argmax candidate per slot; an empty candidate list renders a failed call."""
    tools = r["tools"]
    if "structs" not in p:
        p["structs"] = C.enum_structures(tools, C.admissible_fast(tools, p["lay"]["query"], tok))
    sl = C.struct_logits(head, f, tools)
    st = C.decode_structure(p["structs"], tools, sl)
    out = {"structure": st}
    if head.cfg["values"]:
        slots = C.slots_of(st)
        vals = {}
        if slots:
            vs = C.value_scores_row(head, f, C.slot_z(head, f, sl["u"], slots), slots, p["cands"])
            vals = C.choose_values(vs, slots, p["cands"])
        out["text"] = C.render_calls(st, vals)[1]
    return out


@torch.no_grad()
def evaluate(head, pairs, prep, tok):
    """pairs: iterable of (row, feats dict).  -> dict(n, loss terms, loss, struct, width_acc (m2), and for values heads:
    exact, failed (a decoded slot with no candidate -> failed call, by design), violations (other rows; 0 by
    construction))."""
    rows, parts, texts, ok_s, wc, wn, viol, failed = [], [], [], 0, 0, 0, 0, 0
    for r, f in pairs:
        p = prep(r)
        rows.append(r)
        parts.append(row_loss(head, f, r, p))
        d = head_decode(head, f, r, p, tok)
        ok_s += d["structure"] == C.canonical(p["tgt"]["structure"], r["tools"])
        if head.cfg["widths"] and any(w <= C.N_WIDTH for w in p["tgt"]["widths"].values()):
            slots = [x for x, w in p["tgt"]["widths"].items() if w <= C.N_WIDTH]
            sl = C.struct_logits(head, f, r["tools"])
            pred = C.width_logits_row(head, f, C.slot_z(head, f, sl["u"], slots)).argmax(-1) + 1
            wc += sum(int(a) == p["tgt"]["widths"][s] for a, s in zip(pred, slots))
            wn += len(slots)
        if "text" in d:
            texts.append(d["text"])
            if d["text"] == D.TOOL_CALL_START + D.TOOL_CALL_END:
                failed += 1
                continue
            viol += bool(C.R4.violations(d["text"], r["tools"], p["lay"]["query"], C.OPTS_CR, tok))
    loss, terms = batch_loss(parts)
    out = {"n": len(rows), "loss": float(loss), **terms, "struct": ok_s / len(rows)}
    if wn:
        out["width_acc"] = wc / wn
    if texts:
        out["exact"] = C.score_texts(rows, texts, tok)[0]["exact"]
        out["failed"], out["violations"] = failed, viol
    return out


def fmt(e):
    return " ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in e.items())


def save_paths(prefix, steps):
    return {s: f"{prefix}_s{s}.pt" for s in steps}


def check_free(paths, overwrite):
    """Checkpoints are never overwritten silently (they get hashed into the prereg)."""
    taken = [p for p in paths if os.path.exists(p)]
    assert overwrite or not taken, f"refusing to overwrite {taken} (pass --overwrite, or move them first)"


def make_logger(tag, smoke):
    return (lambda m: print(f"[{tag}] {m}", flush=True)) if smoke else (lambda m: print(log_progress(m, tag=tag), flush=True))


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["m2", "m2ptr"], required=True)
    ap.add_argument("--feats", default="", help="r6_feats cache (default cache/r6_feats_<sha8 of the trunk>.pt)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--save", default="", help="checkpoint prefix (default ckpt/r6_m2_heads | ckpt/r6_m2ptr)")
    ap.add_argument("--save-steps", default="1000,2000,3000")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sets", default=EVAL_SETS)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true", help="no progress.log / results.jsonl; rows limited to the cache")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    t0 = time.time()
    L = make_logger(f"r6:heads:{a.tag or a.arm}", a.smoke)
    tok = D.Tokenizer()
    trunk_abs = os.path.join(HERE, TRUNK)
    feats_path = a.feats or os.path.join(CACHE, f"r6_feats_{C.sha8(trunk_abs)}.pt")
    prefix = a.save or os.path.join(HERE, "ckpt", "r6_m2_heads" if a.arm == "m2" else "r6_m2ptr")
    saves = save_paths(prefix, [int(x) for x in a.save_steps.split(",") if x])
    check_free(saves.values(), a.overwrite)
    sets = [s for s in a.eval_sets.split(",") if s]
    assert "heldout_fresh3" not in sets, "no model touches heldout_fresh3 before the prereg (r6_design 5.2)"

    import r6_feats as RF
    cache = torch.load(feats_path, weights_only=False)
    assert cache["ckpt_sha8"] == C.sha8(trunk_abs), ("feature cache is not from the frozen trunk", cache["ckpt_sha8"])
    Fz = RF.Feats(cache)
    have = set(Fz.at)

    def rows_in_cache(split):
        rs = C.load_rows(split, tok)
        got = [r for r in rs if r["id"] in have]
        assert a.smoke or len(got) == len(rs), f"{split}: {len(rs) - len(got)} rows missing from {feats_path}"
        return got

    train, aug = rows_in_cache("train_r3"), rows_in_cache("r5_aug")
    evals = {s: [r for r in rows_in_cache(s) if r["seg_ok"]] for s in sets}
    sm = C.Sampler(train, aug, seed=a.seed)
    head = C.SchemaHead(widths=a.arm == "m2", values=a.arm == "m2ptr")
    n_head = sum(p.numel() for p in head.parameters())
    assert n_head == HEAD_PARAMS[a.arm], (n_head, HEAD_PARAMS[a.arm])
    head.set_prior([len(r["calls"]) for r in sm.train])
    prep = Prep(tok)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    L(f"arm={a.arm} head params {n_head:,} (trunk {TRUNK} frozen, {TRUNK_PARAMS:,}; +{n_head / TRUNK_PARAMS:.2%}) "
      f"feats={feats_path} ({len(have)} rows) train={len(sm.train)} aug={len(aug)} eval={ {s: len(v) for s, v in evals.items()} } "
      f"steps={a.steps} B={a.batch} lr={a.lr} wd={a.wd} (constant) seed={a.seed} saves={list(saves)} threads={a.threads}")

    curve = []

    def run_eval(step):
        te = time.time()
        rec = {"step": step}
        for s, rows in evals.items():
            rec[s] = evaluate(head, ((r, Fz.row(r["id"])) for r in rows), prep, tok)
            L(f"eval step {step} {s}: {fmt(rec[s])}")
        rec["eval_s"] = time.time() - te
        curve.append(rec)
        return rec

    run_eval(0)
    agg, n_agg, reach = Counter(), 0, Counter()
    tl = time.time()
    for step in range(1, a.steps + 1):
        rows = sm.draw(a.batch)
        reach_counts(rows, prep, reach)
        loss, terms = batch_loss([row_loss(head, Fz.row(r["id"]), r, prep(r)) for r in rows])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss), f"non-finite loss at step {step}"
        agg.update(terms); agg["loss"] += float(loss.detach()); n_agg += 1
        if step % a.log_every == 0 or step == a.steps:
            miss, tot = reach_share(reach)
            rs = f" unreachable slots {miss}/{tot} (span {reach['span_miss']}/{reach['span']}) width>16 {reach['width>16']}"
            L(f"step {step}/{a.steps} " + " ".join(f"{k} {v / n_agg:.4f}" for k, v in sorted(agg.items()))
              + f"{rs} {(time.time() - tl) / step:.3f}s/step elapsed {(time.time() - t0) / 60:.1f}min")
            curve.append({"step": step, **{k: v / n_agg for k, v in agg.items()}})
            agg, n_agg = Counter(), 0
        if (a.eval_every and step % a.eval_every == 0) or step in saves:
            run_eval(step)
        if step in saves:
            C.save_heads(saves[step], head, vars(a), step, TRUNK, curve=curve, feats=feats_path,
                         feats_sha8=cache["ckpt_sha8"])
            L(f"saved step {step} -> {saves[step]}")
    miss, tot = reach_share(reach)
    if head.cfg["values"] and tot >= 2000:                         # design 3.4: skipped share must stay < 3%
        assert miss / tot < 0.03, (miss, tot)
    if not a.smoke:
        append_result({"kind": "train", "round": 6, "tag": f"r6_heads_{a.tag or a.arm}", "args": vars(a), "curve": curve,
                       "minutes": (time.time() - t0) / 60, "ckpts": list(saves.values()), "reach": dict(reach)})
    L(f"DONE {a.steps} steps in {(time.time() - t0) / 60:.1f} min; ckpts {list(saves.values())}")
    return saves


if __name__ == "__main__":
    main()
