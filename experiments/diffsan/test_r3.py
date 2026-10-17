"""Round 3 checks without a model (CPU):
  (1) oracle logits (gold segment token = log p 0, others -30) at L_b = true length + slack:
      every decoder (skel S=1..4, gram S=1..4) must return exactly the gold text;
  (2) random logits: every output must parse (grammar safety) and forwards <= S;
  (3) make_batch: blocks decode to the target, masks follow the noise type;
  (4) grammar CPU ms per row of the decoders (1 thread).
usage: .venv-torch/bin/python experiments/diffsan/test_r3.py [--n 192]
"""
import argparse
import random
import time
import types

import torch

import data as D
from r3_common import load_split, add_seg, grammar_for
from r3_decode import RowDecoder
from diffusion import EOS_ID, PAD_ID, MASK_ID


def oracle_lp(target_block, V, noise=0.0, gen=None):
    lp = torch.full((len(target_block), V), -30.0)
    lp[torch.arange(len(target_block)), torch.tensor(target_block)] = 0.0
    if noise:
        lp = lp + noise * torch.randn(lp.shape, generator=gen)
    lp[:, MASK_ID] = float("-inf")
    return torch.log_softmax(lp, -1)


def run(dec, lp_fn):
    while not dec.done:
        dec.update(lp_fn(dec))
    return dec.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=192)
    a = ap.parse_args()
    torch.set_num_threads(1)
    tok = D.Tokenizer()
    gold, _ = load_split("gold", tok)
    train, _ = load_split("train_r3", tok)
    rng = random.Random(0)
    rows = gold[:a.n] + rng.sample(train, a.n)
    add_seg(rows, tok)
    V = tok.vocab_size
    gen = torch.Generator().manual_seed(0)
    # warm the grammar cache outside the timers
    for r in rows:
        grammar_for(r["tools"], tok)
    # (1) oracle
    fails, cost = 0, {}
    for mode in ("skel", "gram"):
        for S in (1, 2, 3, 4):
            ms, fw = 0.0, 0
            for r in rows:
                slack = rng.randint(0, 6)
                blk = r["seg_ids"] + [EOS_ID] + [PAD_ID] * slack
                d = RowDecoder(grammar_for(r["tools"], tok), len(blk), mode, S, tok)
                _, text = run(d, lambda d: oracle_lp(blk, V))
                if text + D.IM_END != r["target"]:
                    fails += 1
                    if fails <= 5:
                        print("ORACLE MISMATCH", mode, S, repr(text), repr(r["target"]))
                ms += d.gram_s * 1e3; fw += d.forwards
            cost[(mode, S)] = (ms / len(rows), fw / len(rows))
            print(f"oracle {mode} S={S}: grammar {ms / len(rows):.1f} ms/row, fwd/row {fw / len(rows):.2f}", flush=True)
    print("oracle mismatches:", fails)
    # (2) random logits (noisy oracle and pure noise), wrong lengths too
    bad = 0
    for mode in ("skel", "gram"):
        for S in (1, 2, 4):
            for r in rows[::4]:
                Lb = rng.randint(5, 60)
                blk = (r["seg_ids"] + [EOS_ID] + [PAD_ID] * 80)[:Lb]
                noise = rng.choice([3.0, 30.0])
                d = RowDecoder(grammar_for(r["tools"], tok), Lb, mode, S, tok)
                resp, text = run(d, lambda d: oracle_lp(blk, V, noise, gen))
                calls = D.parse_call(text)
                if calls is None or d.forwards > S:
                    bad += 1
                    print("UNSAFE", mode, S, Lb, repr(text), d.forwards)
    print("grammar-unsafe outputs:", bad)
    # (3) make_batch
    from r3_train import make_batch
    args = types.SimpleNamespace(slack_max=24, slack_short=4, p_slack_short=0.5, pad_T=64, skel_t1=0.5, pad_weight=0.5)
    b = rows[a.n:a.n + 16]
    kinds = [0] * 5 + [1] * 6 + [2] * 5
    ids, noisy, resp, valid, masked, w, isval, plen, len_t, kind = make_batch(b, kinds, gen, args, torch.device("cpu"))
    for i, r in enumerate(b):
        blk = ids[i][resp[i]].tolist()
        n = r["seg_len"] - 1
        assert blk[:n] == r["seg_ids"] and blk[n] == EOS_ID and all(t == PAD_ID for t in blk[n + 1:]), i
        assert tok.decode(blk[:n]) == r["target"]
        m = masked[i][resp[i]]
        assert not m[0]
        k = int(kind[i])
        if k == 0:
            assert m[1:].all()
        if k == 1:
            assert not (m & ~isval[i][resp[i]]).any() and m.any()
        assert int(len_t[i]) == r["seg_len"]
        assert (noisy[i][masked[i]] == MASK_ID).all() and (noisy[i][~masked[i]] == ids[i][~masked[i]]).all()
    print("make_batch ok; kinds after fallback", kind.tolist())
    print("ALL OK" if fails == 0 and bad == 0 else "FAILURES")


if __name__ == "__main__":
    main()
