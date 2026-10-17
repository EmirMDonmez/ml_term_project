"""CPU unit tests for constrained.py (no checkpoint needed except --model).

    python test_constrained.py              # grammar / skeleton / parse-fail / accounting tests
    python test_constrained.py --model      # + sanity run of the round-1 diffusion checkpoint
                                            #   (skeleton & grammar, S in {1,2,4,8}, 32 gold rows)

Prints PASS/FAIL per test and exits non-zero on failure.
"""
import json
import os
import random
import sys
import time
import traceback

import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import constrained as C  # noqa: E402
from diffusion import EOS_ID, PAD_ID, MASK_ID  # noqa: E402

GOLD = os.path.join(D.ROOT, "data_dl", "diffsan", "gold_env_suite.jsonl")
TOK = D.Tokenizer()
ROWS = [json.loads(l) for l in open(GOLD)]
RESULTS = {}


def gold50():
    """50 gold rows spread over all envs/categories (every ~4th row) incl. all 2-call rows."""
    two = [r for r in ROWS if len(r["gold_calls"]) == 2]
    rest = [r for r in ROWS if len(r["gold_calls"]) != 2][::4]
    return (two + rest)[:50]


def check_calls(calls, tools):
    """Schema validity of a parsed call list (what 'by construction' promises)."""
    assert calls is not None, "parse failure"
    sch = {t["name"]: t for t in tools}
    names = [c["name"] for c in calls]
    assert len(set(names)) == len(names) and len(calls) <= 2, names
    for c in calls:
        assert c["name"] in sch, c
        p = sch[c["name"]].get("parameters") or {}
        props, req = list(p.get("properties") or {}), set(p.get("required") or [])
        keys = list(c["arguments"])
        assert set(keys) <= set(props) and req <= set(keys), (c, props, req)
        assert keys == [k for k in props if k in keys], ("schema order", keys)
        for k, v in c["arguments"].items():
            s = p["properties"][k]
            if "enum" in s:
                assert v in s["enum"], (k, v)
            t = s.get("type")
            if t == "integer":
                assert isinstance(v, int) and not isinstance(v, bool), (k, v)
            elif t == "number":
                assert isinstance(v, (int, float)) and not isinstance(v, bool), (k, v)
            elif t == "boolean":
                assert isinstance(v, bool), (k, v)
            elif t == "string":
                assert isinstance(v, str) and len(v) > 0, (k, v)


# ----------------------------------------------------------------------------- fake model
class FakeModel(nn.Module):
    """Deterministic random 'model': hidden state = f(token, position) -> peaky random logits.
    Same canvas => same logits, so mode equivalences can be tested exactly."""

    def __init__(self, V=8192, d=16, seed=0, scale=0.5, call_bias=0.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # call_bias > 0 pushes EOS/PAD/`[]` down so that random decoding produces calls
        self.bias = torch.zeros(V)
        if call_bias:
            self.bias[[EOS_ID, PAD_ID, D.TOOL_CALL_END_ID, D.IM_END_ID,
                       TOK.encode(D.TOOL_CALL_START + "[]")[-1]]] = -call_bias
        self.emb = nn.Parameter(torch.randn(V, d, generator=g), requires_grad=False)
        self.pos = nn.Parameter(torch.randn(4096, d, generator=g), requires_grad=False)
        self.W = nn.Parameter(torch.randn(d, V, generator=g) * scale, requires_grad=False)
        self.calls = 0

    def hidden(self, ids, attn_mask=None, exit_depth=None):
        self.calls += 1
        T = ids.shape[1]
        return self.emb[ids] + self.pos[:T][None]

    def unembed(self, h):
        return h @ self.W + self.bias


# ----------------------------------------------------------------------------- tests
def test_grammar_coverage():
    """All 192 gold rows: the segment-wise rendering (literal runs and values tokenized
    separately) decodes to the gold text; it is in both automata; the canonical SentencePiece
    tokenization is in the grammar-mode automaton (with boundary merges) -- and in the
    skeleton automaton (no merges) exactly when it equals the segment-wise one."""
    text_ok = tok_same = acc_seg = acc_can = acc_seg_sk = acc_can_sk = 0
    diffs = []
    for r in ROWS:
        g = C.get_grammar(r["tools"], TOK, merges=True)
        gs = C.get_grammar(r["tools"], TOK, merges=False)
        seg, tags, _ = gs.segment_tokens(r["gold_calls"])
        gold = D.render_target(r["gold_calls"])
        can = TOK.encode(gold)
        P = max(56, len(can) + 1, len(seg) + 1)
        text_ok += TOK.decode(seg) == gold
        tok_same += seg == can
        if seg != can:
            i = next(i for i, (x, y) in enumerate(zip(seg, can)) if x != y)
            diffs.append(TOK.sp.IdToPiece(can[i]))
        acc_seg += g.accepts(seg, P)
        acc_can += g.accepts(can, P)
        acc_seg_sk += gs.accepts(seg, P)
        acc_can_sk += gs.accepts(can, P)
    RESULTS["coverage"] = {"rows": len(ROWS), "text_roundtrip": text_ok, "segmentwise_eq_canonical": tok_same,
                           "canonical_merge_pieces": sorted(set(diffs)),
                           "grammar_accepts_segmentwise": acc_seg, "grammar_accepts_canonical": acc_can,
                           "skeleton_accepts_segmentwise": acc_seg_sk, "skeleton_accepts_canonical": acc_can_sk}
    print("   ", RESULTS["coverage"])
    assert text_ok == acc_seg == acc_can == acc_seg_sk == len(ROWS)
    assert acc_can_sk == tok_same


def _gold_path(g, ids, P):
    seq = list(ids) + [EOS_ID]
    seq += [PAD_ID] * (P - len(seq))
    lp = torch.full((P, g.vocab.V), C.NEG)
    lp[torch.arange(P), torch.tensor(seq)] = 0.0
    Em, Am = g.emissions(lp)
    path = g.viterbi(Em, Am)
    assert path is not None and path["tokens"] == seq
    return path, seq


def test_skeleton_roundtrip():
    """50 gold rows.  render(skeleton filled with gold values) == gold rendering:
      (a) slot_len='plan': skeleton = the gold call's structure (literal tokens visible, value
          slots MASK) built from the automaton path; filling the MASKs with the gold value tokens
          reproduces the skeleton automaton's rendering token-for-token, decodes to the gold
          text exactly, and is a valid projection under the skeleton edge mask.  Token identity
          with the CANONICAL SentencePiece ids is counted (differs only at `":<digit>` merges).
      (b) slot_len='max': value + PAD-filled slot layout (skeleton_target) round-trips the same
          way and decodes (PAD dropped) to the gold text."""
    n = canon_eq = 0
    lit_frac = []
    for r in gold50():
        gold = D.render_target(r["gold_calls"])
        can = TOK.encode(gold)
        g = C.get_grammar(r["tools"], TOK, merges=False)
        seg, tags, _ = g.segment_tokens(r["gold_calls"])
        P = max(56, len(seg) + 1)
        path, seq = _gold_path(g, seg, P)
        committed, em, segs = C.skeleton_from_path(g, path, "plan", P)
        # literal positions == exactly the non-value tokens of the rendering
        assert [t >= 0 for t in committed.tolist()[:len(seg)]] == [t is None for t in tags]
        filled = committed.clone()
        filled[committed < 0] = torch.tensor(seq)[committed < 0]
        assert filled.tolist() == seq, "plan skeleton fill != rendering"
        assert TOK.decode(C._finish(filled.tolist())) + D.IM_END == gold
        ok = g.project(torch.zeros(P, g.vocab.V), filled, em, need_conf=False)
        assert ok["tokens"] == seq
        canon_eq += seg == can
        lit_frac.append(sum(1 for t in tags if t is None) / len(seg))
        # max layout
        gm = C.get_grammar(r["tools"], TOK, slot_pad=True, merges=False)
        tgt = C.skeleton_target(r["gold_calls"], r["tools"], TOK, "max")
        assert TOK.decode(C._finish(tgt)) + D.IM_END == gold, "max layout text mismatch"
        pathm, seqm = _gold_path(gm, tgt[:tgt.index(EOS_ID)], len(tgt))
        cm, emm, _ = C.skeleton_from_path(gm, pathm, "max", len(tgt))
        fm = cm.clone()
        fm[cm < 0] = torch.tensor(seqm)[cm < 0]
        assert fm.tolist() == seqm == tgt
        n += 1
    RESULTS["skeleton_roundtrip"] = {"rows": n, "plan_fill_exact_vs_skeleton_rendering": n,
                                     "text_exact": n, "max_layout_exact": n,
                                     "token_identical_to_canonical_sentencepiece": canon_eq,
                                     "literal_token_fraction_mean": round(sum(lit_frac) / len(lit_frac), 3)}
    print("   ", RESULTS["skeleton_roundtrip"])
    assert n == 50


def test_parse_fail_zero_random_model():
    """Random peaky logits (FakeModel): every output of every mode parses and is schema-valid."""
    model = FakeModel()
    rows = ROWS[::3]
    n = 0
    cfgs = [("skeleton", "plan", 0, {}), ("skeleton", "plan", 2, {}), ("skeleton", "max", 2, {}),
            ("grammar", "plan", 1, {}), ("grammar", "plan", 4, {}),
            ("skeleton", "plan", 2, {"plan_rule": "joint", "commit_rule": "viterbi"}),
            ("skeleton", "plan", 2, {"plan_rule": "local"}),
            ("grammar", "plan", 3, {"commit_rule": "viterbi", "defer_tail": False})]
    stats = {}
    for mode, sl, S, kw in cfgs:
        for seed, bias in ((0, 0.0), (1, 6.0)):
            model = FakeModel(seed=seed, call_bias=bias)
            for i in range(0, len(rows), 8):
                b = rows[i:i + 8]
                prompts = [TOK.encode(D.render_prompt(r["tools"], r["query"], r.get("system")))[:40] for r in b]
                out = C.generate_constrained(model, prompts, [r["tools"] for r in b], 56, S, mode, sl, tok=TOK, **kw)
                for r, t in zip(b, out["text"]):
                    calls = D.parse_call(t)
                    check_calls(calls, r["tools"])
                    stats[len(calls)] = stats.get(len(calls), 0) + 1
                    n += 1
    RESULTS["parse_fail_random"] = {"outputs": n, "parse_fail": 0, "n_calls_hist": stats}
    print("   ", RESULTS["parse_fail_random"])
    assert stats.get(1, 0) > 50 and stats.get(2, 0) > 10 and stats.get(0, 0) > 10, "test must exercise 0/1/2 calls"


def test_forward_accounting_and_equivalence():
    """forwards_batch <= 1+S (skeleton) / <= S (grammar); every row >= 1; grammar S=1 output ==
    skeleton S=0 output (same single forward, same Viterbi path); counted model calls match."""
    model = FakeModel(seed=3, call_bias=6.0)
    b = ROWS[::12]
    prompts = [TOK.encode(D.render_prompt(r["tools"], r["query"], r.get("system")))[:40] for r in b]
    tools = [r["tools"] for r in b]
    rec = {}
    for mode, S in [("skeleton", 0), ("skeleton", 1), ("skeleton", 4), ("grammar", 1), ("grammar", 4)]:
        model.calls = 0
        out = C.generate_constrained(model, prompts, tools, 56, S, mode, tok=TOK)
        assert model.calls == out["forwards_batch"], (model.calls, out["forwards_batch"])
        lim = 1 + S if mode == "skeleton" else S
        assert out["forwards_batch"] <= lim and max(out["forwards_row"]) <= lim and min(out["forwards_row"]) >= 1
        for t, f, inf in zip(out["text"], out["forwards_row"], out["info"]):
            if mode == "skeleton" and D.parse_call(t) == []:
                assert f == 1, "refusal must cost exactly the plan forward"
            if mode == "skeleton" and S > 0:
                assert f <= 1 + min(S, inf["n_free_positions"]), (f, inf)
        rec[(mode, S)] = out
    g1 = C.generate_constrained(model, prompts, tools, 56, 1, "grammar", tok=TOK, merges=False)
    assert g1["text"] == rec[("skeleton", 0)]["text"], "grammar S=1 (same automaton) != skeleton S=0"
    RESULTS["accounting"] = {f"{m}_S{s}": {"forwards_batch": o["forwards_batch"],
                                           "forwards_row_mean": sum(o["forwards_row"]) / len(o["forwards_row"])}
                             for (m, s), o in rec.items()}
    print("   ", RESULTS["accounting"])


def test_plan_cache_identical():
    """plan_cache only saves wall time: identical outputs and identical forward counts."""
    model = FakeModel(seed=5, call_bias=6.0)
    b = ROWS[1::16]
    prompts = [TOK.encode(D.render_prompt(r["tools"], r["query"], r.get("system")))[:40] for r in b]
    tools = [r["tools"] for r in b]
    cache = {}
    a = C.generate_constrained(model, prompts, tools, 56, 2, "skeleton", tok=TOK, plan_cache=cache)
    model.calls = 0
    c = C.generate_constrained(model, prompts, tools, 56, 2, "skeleton", tok=TOK, plan_cache=cache)
    assert a["text"] == c["text"] and a["forwards_row"] == c["forwards_row"]
    assert model.calls == c["forwards_batch"] - 1        # the plan forward came from the cache
    g = C.generate_constrained(model, prompts, tools, 56, 1, "grammar", tok=TOK, plan_cache=cache, merges=False)
    s0 = C.generate_constrained(model, prompts, tools, 56, 0, "skeleton", tok=TOK)
    assert g["text"] == s0["text"]


def test_model_sanity():
    """Round-1 checkpoint ckpt/diff8_zero_masked.pt, 8L, CPU: S in {1,2,4,8} on 32 gold rows
    (every 6th row: all six envs) for skeleton(plan) and grammar.  Must parse 100%."""
    from common import load_model, build_examples
    from evaluate import score
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    model = load_model("zero_masked", torch.device("cpu"), os.path.join(HERE, "ckpt", "diff8_zero_masked.pt"))
    rows = build_examples("gold", TOK)[::6][:32]
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))
    batches = [rows[i:i + 8] for i in range(0, len(rows), 8)]
    cache = {}
    out = {}
    for mode in ("skeleton", "grammar"):
        for S in (1, 2, 4, 8):
            t0 = time.time()
            outs, fr, fb = [], [], 0
            for b in batches:
                o = C.generate_constrained(model, [r["prompt_ids"] for r in b], [r["tools"] for r in b], 56, S,
                                           mode, "plan", exit_depth=8, tok=TOK, plan_cache=cache)
                outs += [(resp, TOK.encode(t) + [EOS_ID]) for resp, t in zip(o["response"], o["text"])]
                fr += o["forwards_row"]; fb += o["forwards_batch"]
            res, _ = score(rows, outs, TOK, 56)
            out[f"{mode}_S{S}"] = {"exact": res["exact"], "names": res["names"], "parse_fail": res["parse_fail"],
                                   "forwards_row_mean": sum(fr) / len(fr), "wall_s": time.time() - t0}
            print("   ", mode, S, out[f"{mode}_S{S}"], flush=True)
            assert res["parse_fail"] == 0
    RESULTS["model_sanity"] = out


def main():
    tests = [test_grammar_coverage, test_skeleton_roundtrip, test_parse_fail_zero_random_model,
             test_forward_accounting_and_equivalence, test_plan_cache_identical]
    if "--model" in sys.argv:
        tests.append(test_model_sanity)
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    with open(os.path.join(HERE, "test_constrained.json"), "w") as f:
        json.dump({k: v for k, v in RESULTS.items()}, f, indent=1, default=str)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
