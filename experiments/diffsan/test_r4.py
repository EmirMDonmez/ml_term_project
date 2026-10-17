"""Round 4 task A checks without a model (CPU, 1 thread):
  (0) constraint CEILINGS per split: share of gold free-string values that are query spans (exact /
      casefold), of gold numbers in the schema range / mentioned in the query, and of rows whose gold
      block is in the r4 language (per option set);
  (1) copy tokenisation: every gold free-string value that is a query span has candidate token ids
      == the segment-wise value tokens of the training targets (Grammar.segment_tokens), and every
      candidate round-trips (decode(encode(span)) == span);
  (2) PAD layout target == constrained.skeleton_target(slot_len='max') (str_cap 16);
  (3) perfect logits (gold token log p 0, others -30) on every row, L_b = true length + U{0..6}:
      layouts contig / pad / hybrid, S=1,2,3, fill slot / iter / token, score sum / norm,
      num_mode range / appear: output == gold iff the gold block is in the language (the ceiling);
  (4) random logits: 0 constraint violations (independent validator r4_decode.violations), forwards <= S;
  (5) r3 reproduction: Opts(contig, copy off, num free) + fill token == r3_decode.RowDecoder on noisy
      oracle logits and on random logits (identical texts);
  (6) grammar CPU ms (build per query, decode per row).
usage: .venv-torch/bin/python experiments/diffsan/test_r4.py [--n 300] [--rand 100]
"""
import argparse
import json
import random
import sys
import time
from collections import Counter

import torch

import data as D
import constrained as CD
import r4_decode as R
from r3_common import load_split, add_seg, grammar_for
from r3_decode import RowDecoder
from diffusion import EOS_ID, PAD_ID, MASK_ID, log_progress


def lp_from_block(block, V, noise=0.0, gen=None):
    lp = torch.full((len(block), V), -30.0)
    lp[torch.arange(len(block)), torch.tensor(block)] = 0.0
    if noise:
        lp = lp + noise * torch.randn(lp.shape, generator=gen)
    lp[:, MASK_ID] = float("-inf")
    return torch.log_softmax(lp, -1)


def free_string(schema):
    return (R._literal_values(schema) is None and schema.get("type", "string") == "string")


def ceilings(rows, tok, name):
    c = Counter()
    for r in rows:
        q = R.query_of_prompt(r["prompt_ids"], tok)
        atoms = [(m.start(), m.end()) for m in R._ATOM.finditer(q)]
        spans = {q[a[0]:b[1]] for i, a in enumerate(atoms) for b in atoms[i:]}
        spans_cf = {s.casefold() for s in spans}
        qn = R.query_numbers(q)
        props = {t["name"]: (t.get("parameters") or {}).get("properties", {}) for t in r["tools"]}
        for call in r["calls"]:
            for k, v in (call.get("arguments") or {}).items():
                s = (props.get(call["name"]) or {}).get(k) or {}
                if free_string(s) and isinstance(v, str):
                    tag = "fmt_" if "format" in s else ""
                    c[tag + "str"] += 1
                    c[tag + "str_span_exact"] += v in spans
                    c[tag + "str_span_casefold"] += v.casefold() in spans_cf
                    if v.casefold() not in spans_cf:
                        c.setdefault("_miss", [])
                        if len(c["_miss"]) < 8:
                            c["_miss"].append((v, q))
                elif s.get("type") in ("integer", "number") and not isinstance(v, bool):
                    c["num"] += 1
                    c["num_in_range"] += R.in_range(v, s)
                    c["num_in_query"] += any(float(x) == float(v) for x, _ in qn)
                    c["num_in_query_words"] += any(float(x) == float(v) for x, _ in R.query_numbers(q, True))
    return dict(c)


def rep_rows(rows, tok, opts):
    ok = 0
    for r in rows:
        g = R.get_grammar4(r["tools"], R.query_of_prompt(r["prompt_ids"], tok), tok, opts)
        try:
            b = g.target_block(r["calls"])
            ok += g.in_language(b)
        except Exception:                                    # noqa: BLE001
            pass
    return ok


def run_dec(dec, lp_fn):
    while not dec.done:
        dec.update(lp_fn(dec))
    return dec.result()


def main():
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
    out = {}
    split_rows = {}
    for sp in ("heldout_clean", "gold", "gold_droidcall", "dev"):
        rows, _ = load_split(sp, tok)
        split_rows[sp] = rows
        out[f"ceiling_{sp}"] = ceilings(rows, tok, sp)
        mc = 4 if sp == "gold_droidcall" else 2
        for nm, o in (("r3", R.R3_OPTS), ("copy_range_contig", R.Opts(layout="contig")),
                      ("copy_range_pad", R.Opts(layout="pad")), ("copy_appear_pad", R.Opts(layout="pad", num_mode="appear")),
                      ("copy_range_pad_strcapq", R.Opts(layout="pad", str_cap="query"))):
            out[f"ceiling_{sp}"][f"rows_in_language_{nm}"] = (rep_rows(rows, tok, o.with_(max_calls=mc)), len(rows))
        print(sp, json.dumps(out[f"ceiling_{sp}"], ensure_ascii=False), flush=True)
    rows = split_rows["heldout_clean"][:a.n]
    add_seg(rows, tok)

    # (1) copy tokenisation
    c = Counter()
    for r in rows:
        q = R.query_of_prompt(r["prompt_ids"], tok)
        cands = dict(R.copy_spans(q, tok, CD.get_vocab(tok)))
        for text, ids in cands.items():
            c["cand"] += 1
            c["cand_roundtrip_fail"] += tok.decode(list(ids)) != text
        g = R.get_grammar4(r["tools"], q, tok, R.Opts(layout="contig"))
        try:
            toks, tags, vals = g.segment_tokens(r["calls"])
        except Exception:                                    # noqa: BLE001
            continue
        for uid, v in vals.items():
            if g.slots[uid]["kind"] != "copy":
                continue
            c["gold_copy_values"] += 1
            if v in cands:
                vt = [t for t, u in zip(toks, tags) if u == uid]
                c["gold_is_cand"] += 1
                c["tok_equal"] += list(cands[v]) == vt
    out["copy_tokenisation"] = dict(c)
    print("copy tokenisation", dict(c), flush=True)

    # (2) PAD layout == constrained.skeleton_target
    c = Counter()
    for r in rows:
        g = R.get_grammar4(r["tools"], R.query_of_prompt(r["prompt_ids"], tok), tok, R.Opts(layout="pad"))
        try:
            b = g.target_block(r["calls"])
        except Exception:                                    # noqa: BLE001
            continue
        st = CD.skeleton_target(r["calls"], r["tools"], tok, slot_len="max", L=0, max_calls=2, m_str=16, m_num=6, distinct=True)
        c["rows"] += 1
        c["equal"] += st == b
    out["pad_vs_skeleton_target"] = dict(c)
    print("pad layout vs skeleton_target", dict(c), flush=True)

    # (3) perfect logits
    res = {}
    configs = []
    for nm, o in (("range", R.Opts()), ("appear", R.Opts(num_mode="appear"))):
        configs += [(nm, o, "contig", "token", "sum", S) for S in (1, 2, 3)]
        configs += [(nm, o, "pad", f, sc, S) for S in (1, 2, 3) for f in ("slot", "iter", "token") for sc in ("sum", "norm")
                    if not (S == 1 and f != "slot")]
        configs += [(nm, o, "hybrid", f, "sum", S) for S in (2, 3) for f in ("slot", "token")]
    gms = Counter()
    for (nm, o, lay, fill, sc, S) in configs:
        k = f"{nm}/{lay}/{fill}/{sc}/S{S}"
        cnt = Counter()
        t_dec = 0.0
        for r in rows:
            q = R.query_of_prompt(r["prompt_ids"], tok)
            gp, gf = R.grammars_for(r["tools"], q, tok, o, lay)
            try:
                bp, bf = gp.target_block(r["calls"]), gf.target_block(r["calls"])
                rep = gp.in_language(bp) and gf.in_language(bf)
            except Exception:                                # noqa: BLE001
                rep = False
                bp = r["seg_ids"] + [EOS_ID]
            L = len(bp) + rng.randint(0, 6)
            dec = R.RowDecoder4(gp, gf, L, S, tok, fill, sc)

            def lp_fn(d):
                try:
                    blk = d.g.target_block(r["calls"])
                except Exception:                            # noqa: BLE001
                    blk = list(bp)
                blk = (blk + [PAD_ID] * d.L)[:d.L]
                return lp_from_block(blk, V)
            t0 = time.process_time()
            resp, text = run_dec(dec, lp_fn)
            t_dec += time.process_time() - t0
            ok = D.calls_match(D.parse_call(text + D.TOOL_CALL_END), r["calls"])
            cnt["rows"] += 1; cnt["representable"] += rep; cnt["exact"] += ok
            cnt["exact_on_representable"] += ok and rep
            cnt["BUG_representable_but_wrong"] += rep and not ok
            cnt["forwards_gt_S"] += dec.forwards > S
            cnt["violations"] += bool(R.violations(text, r["tools"], q, o, tok))
        cnt["dec_ms_row"] = round(1e3 * t_dec / len(rows), 1)
        res[k] = dict(cnt)
        print("perfect", k, dict(cnt), flush=True)
    out["perfect_logits"] = res

    # (4) random logits
    rr = rng.sample(split_rows["heldout_clean"], min(a.rand, 300)) + rng.sample(split_rows["gold"], min(a.rand, 192))
    res = {}
    for (nm, o, lay, fill, sc, S) in configs:
        k = f"{nm}/{lay}/{fill}/{sc}/S{S}"
        cnt = Counter()
        for r in rr:
            q = R.query_of_prompt(r["prompt_ids"], tok)
            gp, gf = R.grammars_for(r["tools"], q, tok, o, lay)
            L = rng.randint(5, 72)
            dec = R.RowDecoder4(gp, gf, L, S, tok, fill, sc)
            resp, text = run_dec(dec, lambda d: torch.log_softmax(3.0 * torch.randn(d.L, V, generator=gen), -1))
            v = R.violations(text, r["tools"], q, o, tok)
            cnt["rows"] += 1; cnt["violations"] += bool(v); cnt["calls"] += bool(D.parse_call(text + D.TOOL_CALL_END))
            cnt["forwards_gt_S"] += dec.forwards > S
            for x in v:
                cnt["v_" + x.split(":")[0]] += 1
        res[k] = dict(cnt)
        print("random", k, dict(cnt), flush=True)
    out["random_logits"] = res

    # (5) r3 reproduction (no model)
    c = Counter()
    for r in rows[:120]:
        q = R.query_of_prompt(r["prompt_ids"], tok)
        g3 = grammar_for(r["tools"], tok)
        g4 = R.get_grammar4(r["tools"], q, tok, R.R3_OPTS)
        for S in (1, 2, 3):
            for mode in ("noisy", "random"):
                L = r["seg_len"] + rng.randint(0, 6) if mode == "noisy" else rng.randint(5, 60)
                seed = rng.randint(0, 10**9)
                lps = {}

                def lp_fn(d, lps=lps, seed=seed, mode=mode, L=L):
                    key = (d.s, tuple(d.canvas()))
                    if key not in lps:
                        gg = torch.Generator().manual_seed(seed + d.s)
                        if mode == "noisy":
                            lps[key] = lp_from_block((r["seg_ids"] + [EOS_ID] + [PAD_ID] * 99)[:L], V, 2.0, gg)
                        else:
                            lps[key] = torch.log_softmax(3.0 * torch.randn(L, V, generator=gg), -1)
                    return lps[key]
                d3 = RowDecoder(g3, L, "skel", S, tok)
                t3 = run_dec(d3, lp_fn)[1]
                d4 = R.RowDecoder4(g4, g4, L, S, tok, "token", "sum")
                t4 = run_dec(d4, lp_fn)[1]
                c["cases"] += 1; c["identical"] += t3 == t4; c["fwd_identical"] += d3.forwards == d4.forwards
    out["r3_reproduction"] = dict(c)
    print("r3 reproduction", dict(c), flush=True)
    if a.log:
        bugs = sum(v["BUG_representable_but_wrong"] for v in out["perfect_logits"].values())
        viol = sum(v["violations"] for v in out["random_logits"].values())
        print(log_progress(f"[test_r4] perfect-logit bugs {bugs} over {len(out['perfect_logits'])} configs x {len(rows)} rows; "
                           f"random-logit violations {viol}; r3 reproduction {c['identical']}/{c['cases']}; "
                           f"copy tok equal {out['copy_tokenisation'].get('tok_equal')}/{out['copy_tokenisation'].get('gold_is_cand')}; "
                           f"pad==skeleton_target {out['pad_vs_skeleton_target']}", tag="r4:A"))
    json.dump(out, open("test_r4.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
