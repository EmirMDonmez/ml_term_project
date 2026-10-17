"""Round 5 task B checks of r5_decode.py without a model (CPU, 1 thread):
  (1) perfect logits (gold token log p 0, others -30; contiguous gold block, L_b = true length +
      U{0..6}) on every heldout_clean row, for every candidate configuration (S=1,2,3 x open
      none/copy/copy+num x start commit/mask x rerank 1/2/4): output == gold (300/300 expected:
      every heldout_clean gold is in the copy+range contig language);
  (2) random logits (heldout_clean + gold rows, random L_b 5..72): 0 constraint violations
      (independent validator r4_decode.violations), rounds <= S, no 'no valid completion';
  (3) identity with the r4 contig decoder (RowDecoder4, fill token == r3) when every r5 flag is off,
      on noisy-gold and random logits (texts and forward counts);
  (4) top-k structures: distinct signatures, candidate 1 == plain Viterbi, scores non-increasing and
      == the reconstructed path's own score (exact max-marginal check).
usage: .venv-torch/bin/python experiments/diffsan/test_r5.py [--n 300] [--rand 100] [--log]
"""
import argparse
import json
import random
import time
from collections import Counter

import torch

import data as D
import r4_decode as R4
import r5_decode as R5
from r3_common import load_split, add_seg
from diffusion import EOS_ID, PAD_ID, MASK_ID, log_progress

OPTS = R4.Opts(layout="contig")          # copy + range, the round-4 comparator constraints


def lp_from_block(block, V, noise=0.0, gen=None):
    lp = torch.full((len(block), V), -30.0)
    lp[torch.arange(len(block)), torch.tensor(block)] = 0.0
    if noise:
        lp = lp + noise * torch.randn(lp.shape, generator=gen)
    lp[:, MASK_ID] = float("-inf")
    return torch.log_softmax(lp, -1)


def run(d, fn):
    while not d.done:
        cv = d.pending()
        d.update([fn(c) for c in cv])
    return d.result()


CONFIGS = [R5.Dec5(S=S) for S in (1, 2, 3)]
CONFIGS += [R5.Dec5(S=S, open=o, open_start=st, open_prev=pv) for S in (2, 3) for o in ("copy", "copy+num")
            for st in ("commit", "mask") for pv in ("mask", "commit")]
CONFIGS += [R5.Dec5(S=S, open=o, open_start=st, open_where=w) for S in (2, 3, 4) for o in ("copy", "copy+num")
            for st in ("commit", "mask") for w in ("tail", "both")]
CONFIGS += [R5.Dec5(S=S, rerank=k, rr_sig=sg) for S in (2, 3) for k in (2, 4) for sg in ("struct", "align")]
CONFIGS += [R5.Dec5(S=S, rerank=k, rr_sig="align", rr_score=sc, rr_lam=(2.0 if sc == "mix" else 1.0), rr_fwd_all=fa, open=o, open_where="tail", open_start="mask")
            for S in (2, 3) for k in (2, 4, 8) for sc in ("all2", "mix") for fa in (False, True) for o in ("none", "copy")]
CONFIGS += [R5.Dec5(S=S, rerank=k, open=o, open_start=st, open_where=w) for w in ("first", "tail") for S in (2, 3) for k in (2, 4) for o in ("copy", "copy+num")
            for st in ("commit", "mask")]


def main(configs=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--rand", type=int, default=100)
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    tok = D.Tokenizer()
    V = tok.vocab_size
    rng = random.Random(0)
    gen = torch.Generator().manual_seed(0)
    rows, _ = load_split("heldout_clean", tok)
    rows = sorted(rows, key=lambda r: r["id"])[:a.n]
    gold_rows, _ = load_split("gold", tok)
    add_seg(rows, tok)
    out = {}

    # (1) perfect logits
    res = {}
    for dec in CONFIGS:
        cnt = Counter()
        t = 0.0
        for r in rows:
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            g = R4.get_grammar4(r["tools"], q, tok, OPTS)
            blk = g.target_block(r["calls"])
            rep = g.in_language(blk)
            L = len(blk) + rng.randint(0, 6)
            gold = (blk + [PAD_ID] * L)[:L]
            d = R5.RowDecoder5(g, L, dec, tok)
            t0 = time.process_time()
            _, text = run(d, lambda c: lp_from_block(gold, V))
            t += time.process_time() - t0
            ok = D.calls_match(D.parse_call(text + D.TOOL_CALL_END), r["calls"])
            cnt["rows"] += 1; cnt["representable"] += rep; cnt["exact"] += ok
            cnt["BUG_representable_but_wrong"] += rep and not ok
            cnt["rounds_gt_S"] += d.forwards > dec.S
            cnt["violations"] += bool(R4.violations(text, r["tools"], q, OPTS, tok))
        cnt["dec_ms_row"] = round(1e3 * t / len(rows), 1)
        res[dec.name()] = dict(cnt)
        print("perfect", dec.name(), dict(cnt), flush=True)
    out["perfect_logits"] = res

    # (2) random logits
    rr = rng.sample(rows, min(a.rand, len(rows))) + rng.sample(gold_rows, min(a.rand, len(gold_rows)))
    res = {}
    for dec in CONFIGS:
        cnt = Counter()
        for r in rr:
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            g = R4.get_grammar4(r["tools"], q, tok, OPTS)
            L = rng.randint(5, 72)
            d = R5.RowDecoder5(g, L, dec, tok)
            try:
                _, text = run(d, lambda c: torch.log_softmax(3.0 * torch.randn(len(c), V, generator=gen), -1))
            except AssertionError as e:                       # noqa: PERF203
                cnt["CRASH"] += 1
                print("crash", dec.name(), r["id"], e)
                continue
            v = R4.violations(text, r["tools"], q, OPTS, tok)
            cnt["rows"] += 1; cnt["violations"] += bool(v); cnt["calls"] += bool(D.parse_call(text + D.TOOL_CALL_END))
            cnt["rounds_gt_S"] += d.forwards > dec.S
            cnt["rr_changed"] += d.rr_changed
            for x in v:
                cnt["v_" + x.split(":")[0]] += 1
        res[dec.name()] = dict(cnt)
        print("random", dec.name(), dict(cnt), flush=True)
    out["random_logits"] = res

    # (3) identity with r4 contig (flags off)
    c = Counter()
    for r in rows[:150]:
        q = R4.query_of_prompt(r["prompt_ids"], tok)
        g = R4.get_grammar4(r["tools"], q, tok, OPTS)
        for S in (1, 2, 3):
            for mode in ("noisy", "random"):
                L = r["seg_len"] + rng.randint(0, 6) if mode == "noisy" else rng.randint(5, 60)
                seed = rng.randint(0, 10 ** 9)
                cache = {}

                def fn(canvas, step, mode=mode, seed=seed, L=L):
                    key = (step, tuple(canvas))
                    if key not in cache:
                        gg = torch.Generator().manual_seed(seed + step)
                        if mode == "noisy":
                            blk = g.target_block(r["calls"])
                            cache[key] = lp_from_block((blk + [PAD_ID] * 99)[:L], V, 2.0, gg)
                        else:
                            cache[key] = torch.log_softmax(3.0 * torch.randn(L, V, generator=gg), -1)
                    return cache[key]
                d4 = R4.RowDecoder4(g, g, L, S, tok, "token", "sum")
                while not d4.done:
                    d4.update(fn(d4.canvas(), d4.s))
                t4 = d4.result()[1]
                d5 = R5.RowDecoder5(g, L, R5.Dec5(S=S), tok)
                while not d5.done:
                    cv = d5.pending()
                    d5.update([fn(x, d5.s) for x in cv])
                t5 = d5.result()[1]
                c["cases"] += 1; c["identical"] += t4 == t5; c["fwd_identical"] += d4.forwards == d5.forwards
    out["r4_identity"] = dict(c)
    print("r4 identity", dict(c), flush=True)

    # (4) top-k structures (max-marginal reconstruction is exact)
    c = Counter()
    for r in rows[:100]:
        q = R4.query_of_prompt(r["prompt_ids"], tok)
        g = R4.get_grammar4(r["tools"], q, tok, OPTS)
        L = r["seg_len"] + rng.randint(0, 8)
        blk = g.target_block(r["calls"])
        lp = lp_from_block((blk + [PAD_ID] * 99)[:L], V, 3.0, gen)
        cmt = torch.full((L,), -1, dtype=torch.long)
        cmt[0] = blk[0]
        cands = R5.topk_structures(g, lp, cmt, 4)
        Em, Am = R5.fast_g(g).emissions(R5.clamp_lp(lp, cmt))
        best = g.viterbi(Em, Am)
        c["rows"] += 1
        c["n_cands"] += len(cands)
        c["best_equal"] += cands[0][0]["tokens"] == best["tokens"]
        sigs = [R5.signature(g, p) for p, _ in cands]
        c["distinct"] += len(set(sigs)) == len(sigs)
        c["monotone"] += all(cands[i][1] >= cands[i + 1][1] - 1e-4 for i in range(len(cands) - 1))
        ok = True
        for p, sc in cands:
            own = float(sum(Em[i, g.cls[e]] for i, e in enumerate(p["edges"])))
            toks = p["tokens"][:p["tokens"].index(EOS_ID)]
            ok &= abs(own - sc) < 1e-3 * max(1.0, abs(sc)) and g.accepts(toks, L)
        c["score_exact_and_accepted"] += ok
    out["topk"] = dict(c)
    print("topk", dict(c), flush=True)
    if a.log:
        bugs = sum(v["BUG_representable_but_wrong"] for v in out["perfect_logits"].values())
        exact = min(v["exact"] for v in out["perfect_logits"].values())
        viol = sum(v["violations"] for v in out["random_logits"].values())
        crash = sum(v.get("CRASH", 0) for v in out["random_logits"].values())
        print(log_progress(f"[test_r5] {len(CONFIGS)} configs: perfect-logit exact >= {exact}/{len(rows)} (bugs {bugs}); "
                           f"random-logit violations {viol}, crashes {crash}; r4 identity {c and out['r4_identity']}; "
                           f"topk {out['topk']}", tag="r5:B"))
    json.dump(out, open("test_r5.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
