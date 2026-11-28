"""Round 6 self-checks (r6_design.md 6.2) for the shared layer: r6_common, r6_feats, the common.py branch.
Never touches heldout_fresh3.  Checks owned by other r6 files (8 AR|OS, 11 after training, 13 OS oracles)
live with them.

usage: test_r6.py [--checks 0,...,26 (default: all; 11 skips without trained heads)] [--equiv-rows 32] [--threads 4]
  0  common.py: build_examples output for every pre-existing split is identical to its cached .pt; the new
     heldout_fresh3 branch (data only, temp cache) gives 300 rows == cache/heldout_fresh3.pt
  1  prefill_states == R5.prefill_row (h_last, last_logits, KV, one cached forward), bit-exact on CPU
  2  token_spans / prompt text / anchors (6 envs, 200 train rows incl. non-ASCII); anchor states per env
  3  gold structure in enum_structures (train_r3, dev, hc, hf, fresh2); admissible_fast == grammar; counts
  4  render round-trip on all rows of train_r3/dev/hc/hf/fresh2 (+ fresh3, data only): gold tokens, calls_match,
     evaluate.score
  5  M2 skeleton on dev: literals == seg_ids, length, oracle pinned Viterbi == seg_ids + EOS (+ tail)
  6  slot_widths == candidate widths (copy, literal); range widths in 1..6 and cover train gold numbers
  7  copy_spans_pos == R4.copy_spans; fresh2 reach 172/186 (words) and 168/186; appear set == number_cands;
     train unreachable-string share < 3%; oracle pointer rendering exact + no violations
  9  SchemaHead params (733,715 / 856,579); decode_structure / values / grads on real states; ckpt formats
 10  M1 (r5_diff8_s4000, S1 + S2_rr4-align-l2-smix-fa) via load_r6 + prefill_states reproduces the round-5
     heldout_fresh2 texts (eval_r5_r5p_primary_fresh2_*.json) on the first --equiv-rows rows (300 = all)
 12  r6_feats (MPS, fp32, batched) vs CPU prefill_states on 32 train rows: max abs diff < 3e-5; with --m2-heads
     (after head training) the decoded structure and widths are identical from both feature sources
 14  Sampler == r5_train.draw logic (weights, aug share)
 15  build_heldout_fresh3 helpers on earlier sets only: reach pins, fresh2 quotas, 3-gram share 0.1091, novelty
 16  trainers (r6_train_heads / r6_train_m3): lr schedule == r5, save steps, pilot (vs curve min) + extension + selection rules, overwrite guard,
     Prep, row_loss == hand-computed terms (+ grads), width > 16 skipped, head_decode, m3_feats == row_feats(prefill)
 8  AR|OS: reduced grammar + refusal / early-close masks accept gold on >= 178/186 fresh2 call rows; 2-call walk
 11  (after training; --m2ptr-heads, --m3-ckpt) M2-ptr / M3 arms on 20 dev rows: no violations except failed calls
 13  OS oracles on dev: M1|OS (broadcast struct mask), M1|OSW (pin_row), M2|OSW return gold on one-hot logits
 21  r6_report: three-way rule, decision table, D1 stronger-AR comparator (missing unless both ARs), row-set
     guard of quantity(), struct_ok of right-structure failed renders (synthetic vectors)
 22  heldout_fresh3 guard in r6_eval / r6_bench / r6_guarded (before any model; only a frozen r6_prereg.md with
     the sha256 block passes); --reach fresh3 (data only) == 172/186
 23  every r6_eval arm on 8 dev rows with untrained heads; output contract; r4e_stats / r5e_primary_stats / r6_report
 24  r6_eval 'ar' == r4_constrained_ar copy_range and copy_appear (fresh2) and 'm1' == round-5 heldout_fresh texts,
     first --equiv-rows
 25  r6_bench M2 / M3 / AR on 3 heldout_fresh rows == the accuracy runs; errata: AR lead token fused into the prefill
     (AR forwards == the eval's), an M3 + AR run ends cleanly with strict JSON, engine + head ratios, no overwrite
 26  errata regressions (r6_ERRATA.md): gold call order of the OS skeleton (heldout_clean_0028 not crossed; crossed
     with --os-order canonical), decisions6 (failed render = call decision), AR|OSW automaton, gold-width pointer
     candidates, post-hoc quantities, label of H6c-5
 17  trainers end to end on CPU (3 / 2 steps, --smoke, temp dir): M2, M2-ptr, M3, AR6 checkpoints load with the
     design's param counts (+2% rule); AR6 pilot mode returns a verdict
"""
import argparse
import json
import os
import random
import tempfile
import time
from collections import Counter, defaultdict

import torch

import data as D
import r4_decode as R4
import r5_decode as R5
import r6_common as C
from common import build_examples, CACHE, DATA, HERE
from diffusion import EOS_ID, PAD_ID, MASK_ID

SCRATCH = "/private/tmp/claude-501"
SPLITS5 = ["train_r3", "dev", "heldout_clean", "heldout_fresh", "heldout_fresh2"]
tok = D.Tokenizer()
_ROWS, _MODEL = {}, {}


def rows_of(split):
    if split not in _ROWS:
        _ROWS[split] = C.load_rows(split, tok)
    return _ROWS[split]


def cpu_model():
    if "cpu" not in _MODEL:
        _MODEL["cpu"] = C.load_r6(os.path.join(HERE, "ckpt/r5_diff8_s4000.pt"), "cpu")
    return _MODEL["cpu"]


def say(n, msg):
    print(f"[check {n}] {msg}", flush=True)


def env_rows(rows):
    out = {}
    for r in rows:
        out.setdefault(C.env_key(r["tools"]), []).append(r)
    return out


# ----------------------------------------------------------------------------- 0
def check0():
    import common
    old = common.CACHE
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        common.CACHE = d
        try:
            for s in ["train", "gold", "gold_droidcall", "heldout_clean", "heldout_fresh", "heldout_fresh2"]:
                new, ref = common.build_examples(s, tok), torch.load(os.path.join(old, f"{s}.pt"))
                assert new == ref, s
                say(0, f"build_examples('{s}') == cache/{s}.pt ({len(new)} rows)")
            f3 = "absent"
            if os.path.exists(os.path.join(DATA, "heldout_fresh3.jsonl")):     # data only, never a model
                new = common.build_examples("heldout_fresh3", tok)
                assert len(new) == 300 and max(len(r["target_ids"]) for r in new) <= 54
                old3 = os.path.join(old, "heldout_fresh3.pt")
                assert not os.path.exists(old3) or torch.load(old3) == new
                f3 = f"{len(new)} rows, == cache/heldout_fresh3.pt" if os.path.exists(old3) else f"{len(new)} rows"
        finally:
            common.CACHE = old
    try:
        common.build_examples("no_such_split", tok)
        raise AssertionError("unknown split accepted")
    except ValueError:
        pass
    say(0, f"OK (old splits byte-identical, unknown split still raises; heldout_fresh3 branch: {f3})")


# ----------------------------------------------------------------------------- 1
def check1():
    model = cpu_model()[0]
    for r in rows_of("dev")[:3]:
        rv = {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}
        ca, h = R5.prefill_row(model, rv)
        cb, h_all = C.prefill_states(model, rv)
        assert h_all.shape == (1, 1 + len(r["prompt_ids"]), 768)
        assert torch.equal(h, h_all[:, -1]), "h_last differs"
        assert torch.equal(ca.last_logits, cb.last_logits), "last_logits differ"
        assert ca.length == cb.length and all(torch.equal(ca.K[l], cb.K[l]) and torch.equal(ca.V[l], cb.V[l]) for l in ca.K)
        cv = [[MASK_ID] * 12]
        assert torch.equal(R5.cached_forward(model, ca, cv)[0], R5.cached_forward(model, cb, cv)[0])
    say(1, "OK prefill_states h_last / last_logits / KV / cached forward bit-exact vs prefill_row (3 rows)")


# ----------------------------------------------------------------------------- 2
def _check_anchor_chars(lay, tools):
    text, sp = lay["text"], lay["spans"]

    def ends_in(i, name, after):
        c0, c1 = sp[i][1], sp[i][2]
        return any(text[c - len(name) + 1:c + 1] == name and text[c + 1:c + 1 + len(after)] == after for c in range(c0, c1))
    for key, i in lay["anchors"].items():
        if key[0] == "tool":
            assert ends_in(i, key[1], '"'), key
        elif key[0] == "key":
            assert ends_in(i, key[2], '":{'), key
        else:
            assert ends_in(i, key[3], '"'), key


def check2():
    train = rows_of("train_r3")
    src = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(DATA, "synth_env_prompts.jsonl"))}
    nonascii = [r for r in train if any(ord(c) > 127 for c in src[r["id"]]["query"])]
    rng = random.Random(0)
    sample = nonascii + rng.sample([r for r in train if r not in nonascii], 200 - len(nonascii))
    for r in sample:
        lay = C.prompt_layout(r, tok)                      # asserts ids == tok.encode(text) == prompt_ids
        s = src[r["id"]]
        assert lay["query"] == s["query"] and lay["system"] == s["system"].strip(), r["id"]
        assert lay["text"] == D.render_prompt(s["tools"], s["query"], s["system"])
        q = tok.decode(r["prompt_ids"][lay["q_first"]:lay["q_last"] + 1])
        assert s["query"] in q, (q, s["query"])
    say(2, f"token_spans/prompt text OK on {len(sample)} train rows ({len(nonascii)} non-ASCII queries)")
    envs = env_rows(train)
    assert len(envs) == 6
    model = cpu_model()[0]
    for e, rs in envs.items():
        lays = [C.prompt_layout(r, tok) for r in rs[:2]]
        _check_anchor_chars(lays[0], rs[0]["tools"])
        assert lays[0]["anchors"] == lays[1]["anchors"]
        n_enum = sum(k[0] == "enum" for k in lays[0]["anchors"])
        fs = [C.row_feats(C.prefill_states(model, r)[1], l) for r, l in zip(rs[:2], lays)]
        dev_ = max(float((fs[0]["anchors"][k] - fs[1]["anchors"][k]).abs().max()) for k in fs[0]["anchors"])
        assert dev_ < 1e-5, (e, dev_)
        say(2, f"env {rs[0]['meta'].get('env')}: {len(lays[0]['anchors'])} anchors ({n_enum} enum) unique+char-checked, "
               f"2-row state max diff {dev_:.1e}")
    say(2, "OK")


# ----------------------------------------------------------------------------- 3
def check3():
    for s in SPLITS5:
        rows = rows_of(s)
        n_out, pruned, per_env = 0, [], {}
        for r in rows:
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            gs = C.canonical(C.gold_structure(r["calls"], r["tools"]), r["tools"])
            full = C.enum_structures(r["tools"])
            if gs not in full:
                n_out += 1
                continue
            adm = C.admissible_fast(r["tools"], q, tok)
            st = C.enum_structures(r["tools"], adm)
            per_env.setdefault(r["meta"].get("env", "?"), (len(full), set()))[1].add(len(st))
            if gs not in st:
                pruned.append(r["id"])
        assert n_out == 0, (s, n_out)
        say(3, f"{s}: {len(rows)} rows, gold structure in enum_structures for all; pruned gold {len(pruned)} "
               f"{pruned[:5]}; per env |full| (|pruned set| range): "
               + ", ".join(f"{e} {a} ({min(b)}-{max(b)})" for e, (a, b) in sorted(per_env.items())))
    n = 0
    for s in SPLITS5[1:]:
        for r in rows_of(s):
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            g = R4.get_grammar4(r["tools"], q, tok, C.OPTS_CR)
            ga = C.admissible_from_grammar(g)
            fa = C.admissible_fast(r["tools"], q, tok)
            assert ga == fa, (r["id"], {k: (ga.get(k), fa.get(k)) for k in fa if ga.get(k) != fa.get(k)})
            n += 1
    say(3, f"admissible_fast == admissible_from_grammar (Grammar4 copy+range slot_widths) on {n} rows")
    g3 = C.grammar_for
    for e, rs in env_rows(rows_of("dev")).items():
        tools = rs[0]["tools"]
        g = g3(tools, tok)
        for st in C.enum_structures(tools):
            calls = [{"name": t, "arguments": {k: C._dummy(C._schema(tools, t, k)) for k in ks}} for t, ks in st]
            assert g.accepts(g.segment_tokens(calls)[0]), st
    say(3, "OK (every enumerated structure is in the r3 grammar language, 6 envs)")


# ----------------------------------------------------------------------------- 4
def check4():
    f3 = ["heldout_fresh3"] if os.path.exists(os.path.join(DATA, "heldout_fresh3.jsonl")) else []   # data only
    for s in SPLITS5 + f3:
        rows = rows_of(s)
        texts, bad = [], 0
        for r in rows:
            gs = C.gold_structure(r["calls"], r["tools"])
            vals = {(c["name"], k): v for c in r["calls"] for k, v in c["arguments"].items()}
            calls, text = C.render_calls(gs, vals)
            assert tok.encode(text + D.IM_END) == r["target_ids"], (r["id"], text)
            cc, ct = C.render_calls(C.canonical(gs, r["tools"]), vals)
            assert D.calls_match(cc, r["calls"])
            for (t, k), v in vals.items():
                sch = C._schema(r["tools"], t, k)
                if sch.get("type") in ("integer", "number"):
                    nv = C.number_value(v, sch)
                    assert D.calls_match([{"name": t, "arguments": {k: nv}}], [{"name": t, "arguments": {k: v}}])
                    assert sch.get("type") != "integer" or isinstance(nv, int)
            bad += not r["seg_ok"]
            texts.append(ct)
        res, _ = C.score_texts(rows, texts, tok)
        assert res["exact"] == 1.0 and res["parse_fail"] == 0, (s, res["exact"])
        say(4, f"{s}: {len(rows)} rows render -> gold target tokens exactly (gold order), canonical order exact 1.0 "
               f"under evaluate.score; seg_ok false rows {bad}")
    calls, text = C.render_calls((("x", ("a",)),), {("x", "a"): None})
    assert calls is None and D.parse_call(text) is None
    say(4, "OK (a missing value renders a parse failure)")


# ----------------------------------------------------------------------------- 5
def check5():
    n = n_in = 0
    for r in rows_of("dev"):
        q = R4.query_of_prompt(r["prompt_ids"], tok)
        g = R4.get_grammar4(r["tools"], q, tok, C.OPTS_CR)
        gs = C.gold_structure(r["calls"], r["tools"])
        w = C.row_targets(r, tok)["widths"]
        inl = g.accepts(r["seg_ids"])
        n += 1; n_in += inl
        for tail in (0, 8):
            cm, em, spans = C.skeleton(g, gs, w, tail)
            P = r["seg_len"] + tail
            assert cm.shape[0] == P, (r["id"], cm.shape[0], P)
            for p, (t, isv) in enumerate(zip(r["seg_ids"], r["seg_isval"])):
                assert (int(cm[p]) == -1) if isv else (int(cm[p]) == t), (r["id"], p)
            assert int(cm[r["seg_len"] - 1]) == EOS_ID and all(int(x) == PAD_ID for x in cm[r["seg_len"]:])
            assert sorted((C.uid_of(gs, r["tools"], (u[1], C.tool_keys(g.tools[u[1]])[0][u[2]])), wd)
                          for u, _, wd in spans) == sorted((u, wd) for u, _, wd in spans)
            if inl:
                seq = r["seg_ids"] + [EOS_ID] + [PAD_ID] * tail
                lp = torch.full((P, CD_V()), float("-inf"))
                lp[torch.arange(P), torch.tensor(seq)] = 0.0
                path = g.viterbi(*R5.fast_g(g).emissions(R5.clamp_lp(lp, cm)), em)
                assert path is not None and path["tokens"] == seq, r["id"]
    assert n_in >= 0.95 * n, (n_in, n)
    say(5, f"OK skeleton literals/length/EOS/tail on {n} dev rows x tail {{0,8}}; oracle pinned Viterbi == gold on "
           f"all {n_in} in-language rows ({n - n_in} gold blocks outside copy+range)")


def CD_V():
    import constrained as CD
    return CD.get_vocab(tok).V


# ----------------------------------------------------------------------------- 6
def check6():
    gold_w = defaultdict(set)
    for r in rows_of("train_r3"):
        if not r["seg_ok"] or not r["calls"]:
            continue
        for s, wd in C.row_targets(r, tok)["widths"].items():
            if C._schema(r["tools"], *s).get("type") in ("integer", "number"):
                gold_w[s].add(wd)
    kinds = Counter()
    seen = set()
    for r in rows_of("dev"):
        q = R4.query_of_prompt(r["prompt_ids"], tok)
        g = R4.get_grammar4(r["tools"], q, tok, C.OPTS_CR)
        for uid, info in g.slots.items():
            ws = C.slot_widths(g, uid)
            slot = (uid[1], info["key"])
            if info["kind"] in ("copy", "literal"):
                assert set(ws) == {len(x[1]) for x in info["cands"]}, (uid, ws)
            elif info["kind"] == "num_range":
                assert set(ws) <= set(range(1, 7)) and gold_w[slot] <= set(ws), (slot, ws, gold_w[slot])
                if slot not in seen:
                    seen.add(slot)
                    say(6, f"range slot {slot}: widths {ws}, train gold widths {sorted(gold_w[slot])}")
            else:
                assert ws == list(range(1, info["max_len"] + 1)), (uid, ws)
            kinds[info["kind"]] += 1
    say(6, f"OK on all slots of {len(rows_of('dev'))} dev grammars: {dict(kinds)}")


# ----------------------------------------------------------------------------- 7
def reach(rows, words):
    n = ok = 0
    for r in rows:
        if not r["calls"]:
            continue
        lay = C.prompt_layout(r, tok)
        t = C.row_targets(r, tok, C.row_cands(r, tok, lay, words))
        n += 1
        ok += all(t["pos"].values())
    return ok, n


def check7():
    for s in SPLITS5[1:]:
        for r in rows_of(s):
            q = R4.query_of_prompt(r["prompt_ids"], tok)
            mine = C.copy_spans_pos(q, tok)
            ref = R4.copy_spans(q, tok, R4.CD.get_vocab(tok), 16, True)
            assert [t for t, _ in mine] == [t for t, _ in ref], r["id"]
            assert all(q[a:b] == t for t, occ in mine for a, b in occ)
    say(7, "copy_spans_pos text list == R4.copy_spans (dev, hc, hf, fresh2)")
    f2 = rows_of("heldout_fresh2")
    rw, rn = reach(f2, True), reach(f2, False)
    say(7, f"fresh2 reach words=True {rw[0]}/{rw[1]}, words=False {rn[0]}/{rn[1]}")
    assert rw == (172, 186) and rn == (168, 186), (rw, rn)
    for s in ("heldout_clean", "heldout_fresh"):
        say(7, f"{s} reach words=True {reach(rows_of(s), True)}")
    m = 0
    for r in rows_of("dev"):
        q = R4.query_of_prompt(r["prompt_ids"], tok)
        lay = C.prompt_layout(r, tok)
        cands = C.row_cands(r, tok, lay)
        for (t, k), c in cands.items():
            if c["kind"] == "num":
                sch = C._schema(r["tools"], t, k)
                ref = {float(x) for x in R4.number_candidates(R4.query_numbers(q, True), sch)}
                assert {float(v) for v in c["values"]} == ref, (r["id"], t, k)
                m += 1
            if c["occ"]:
                for v, occ in zip(c["values"], c["occ"]):
                    for i, j in occ:
                        assert str(v) in tok.decode(r["prompt_ids"][i:j + 1]) or c["kind"] == "num", (v, i, j)
    say(7, f"number_cands value set == Grammar4 appear (num_words) candidates on {m} dev numeric slots")
    tot = miss = 0
    for r in rows_of("train_r3"):
        if not r["calls"] or not r["seg_ok"]:
            continue
        lay = C.prompt_layout(r, tok)
        cands = C.row_cands(r, tok, lay)
        for s, p in C.row_targets(r, tok, cands)["pos"].items():
            if cands[s]["kind"] == "span":
                tot += 1; miss += not p
    say(7, f"train_r3 unreachable string slots {miss}/{tot} = {miss / tot:.4f}")
    assert miss / tot < 0.03
    nr = 0
    for s in SPLITS5[1:]:
        rows = [r for r in rows_of(s) if r["calls"]]
        texts, keep = [], []
        for r in rows:
            lay = C.prompt_layout(r, tok)
            cands = C.row_cands(r, tok, lay)
            t = C.row_targets(r, tok, cands)
            if not all(t["pos"].values()):
                continue
            gs = C.canonical(t["structure"], r["tools"])
            sl = C.slots_of(gs)
            sc = [torch.tensor([1.0 if i in t["pos"][x] else 0.0 for i in range(len(cands[x]["values"]))]) for x in sl]
            calls, text = C.render_calls(gs, C.choose_values(sc, sl, cands))
            assert R4.violations(text, r["tools"], lay["query"], C.OPTS_CR, tok) == [], (r["id"], text)
            texts.append(text); keep.append(r)
        res, _ = C.score_texts(keep, texts, tok)
        assert res["exact"] == 1.0, (s, res["exact"])
        nr += len(keep)
    say(7, f"OK oracle-pointer rendering: exact 1.0 and 0 violations on {nr} reachable call rows (dev, hc, hf, fresh2)")


# ----------------------------------------------------------------------------- 9
def check9():
    h2, hp = C.SchemaHead(widths=True, values=False), C.SchemaHead(widths=False, values=True)
    n2, np_ = (sum(p.numel() for p in h.parameters()) for h in (h2, hp))
    assert (n2, np_) == (733715, 856579), (n2, np_)
    hb = C.SchemaHead(widths=True, values=True)
    hb.set_prior([len(r["calls"]) for r in rows_of("train_r3")])
    say(9, f"params M2 {n2:,}  M2-ptr/M3 {np_:,}; ncalls prior {hb.ncalls.bias.exp().tolist()}")
    # decode_structure semantics: confident oracle logits -> canonical gold structure
    for r in rows_of("dev"):
        tools = r["tools"]
        gs = C.canonical(C.gold_structure(r["calls"], tools), tools)
        used = {t: set(k) for t, k in gs}
        sl = {"ncalls": torch.tensor([10.0 if i == len(gs) else 0.0 for i in range(3)]),
              "tool": torch.tensor([10.0 if t["name"] in used else -10.0 for t in tools]),
              "key": {(t["name"], k): torch.tensor(10.0 if k in used.get(t["name"], ()) else -10.0)
                      for t in tools for k in C.tool_keys(t)[2]}}
        assert C.decode_structure(C.enum_structures(tools), tools, sl) == gs, r["id"]
    # real states: shapes, decode, grads
    model = cpu_model()[0]
    rs, kinds = [], set()                                   # rows until enum, span, num slots and an optional key are covered
    for r in rows_of("dev"):
        ks = {c["kind"] for c in C.row_cands(r, tok, C.prompt_layout(r, tok)).values()} if r["calls"] else set()
        new = {C._schema(r["tools"], c["name"], k).get("type", "s") + ("e" if "enum" in C._schema(r["tools"], c["name"], k) else "")
               for c in r["calls"] for k in c["arguments"]} - kinds
        if new and ks:
            rs.append(r); kinds |= new
        if len(rs) >= 8:
            break
    loss = 0
    for r in rs:
        lay = C.prompt_layout(r, tok)
        f = C.row_feats(C.prefill_states(model, r)[1], lay)
        cands = C.row_cands(r, tok, lay)
        sl = C.struct_logits(hb, f, r["tools"])
        st = C.decode_structure(C.enum_structures(r["tools"]), r["tools"], sl)
        assert st in C.enum_structures(r["tools"])
        t = C.row_targets(r, tok, cands)
        slots = list(t["values"])
        z = C.slot_z(hb, f, sl["u"], slots)
        wl = C.width_logits_row(hb, f, z)
        assert wl.shape == (len(slots), 16)
        q = lay["query"]
        g = R4.get_grammar4(r["tools"], q, tok, C.OPTS_CR)
        gsr = C.gold_structure(r["calls"], r["tools"])
        allowed = {s: C.slot_widths(g, C.uid_of(gsr, r["tools"], s)) for s in slots}
        w = C.choose_widths(wl, slots, allowed)
        assert all(w[s] in allowed[s] for s in slots)
        vs = C.value_scores_row(hb, f, z, slots, cands)
        assert all(v.shape == (len(cands[s]["values"]),) and torch.isfinite(v).all() for v, s in zip(vs, slots))
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        loss = loss + bce(sl["tool"], torch.tensor(t["tools"], dtype=torch.float)) \
            + sum(bce(sl["key"][s], torch.tensor(float(y))) for s, y in t["keys"].items()) \
            + torch.nn.functional.cross_entropy(sl["ncalls"][None], torch.tensor([t["n_calls"]])) \
            + sum(-(v.log_softmax(0)[t["pos"][s]].logsumexp(0)) for v, s in zip(vs, slots) if t["pos"][s]) \
            + torch.nn.functional.cross_entropy(wl, torch.tensor([t["widths"][s] - 1 for s in slots]))
    loss.backward()
    nog = [n for n, p in hb.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not nog, nog
    say(9, f"head forward/decode/backward OK on {len(rs)} dev rows (loss {float(loss.detach()):.3f})")
    # checkpoint formats
    from common import load_model
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        p3, pa, ph = (os.path.join(d, x) for x in ("m3.pt", "ar6.pt", "heads.pt"))
        C.save_m3(p3, model, hp, {"x": 1}, 7)
        C.save_ar6(pa, model, {"x": 1}, 7)
        C.save_heads(ph, h2, {"x": 1}, 7, "ckpt/r5_diff8_s4000.pt")
        ref = dict(model.named_parameters())
        for p in (p3, pa):
            m = load_model("zero_masked", "cpu", p)          # asserts no unexpected keys
            sd = torch.load(p)
            assert sum(v.numel() for v in sd["state_dict"].values()) == 52154848
            assert all(torch.equal(dict(m.named_parameters())[k], ref[k]) for k in list(sd["state_dict"])[:20])
        _, hh, lh, args = C.load_r6(p3)
        assert hh.cfg == hp.cfg and all(torch.equal(a, b) for a, b in zip(hh.state_dict().values(), hp.state_dict().values()))
        assert lh is None and args == {"x": 1}
        _, hh, lh, _ = C.load_r6(ph)
        assert hh.cfg["widths"] and lh is not None
    say(9, "OK checkpoint formats (M3, AR6 load via common.load_model; heads-only via load_r6 + trunk)")


# ----------------------------------------------------------------------------- 10
def check10(n_rows, threads):
    from r3_common import choose_len
    from r5_dev import parse_name
    torch.set_num_threads(threads)
    model, _, lh, _ = cpu_model()
    rows = rows_of("heldout_fresh2")[:n_rows]
    cfgs = ["S1", "S2_rr4-align-l2-smix-fa"]
    ref = {c: {x["id"]: x for x in json.load(open(os.path.join(HERE, f"eval_r5_r5p_primary_fresh2_{c}.json")))["rows"]}
           for c in cfgs}
    for c in cfgs:
        s = json.load(open(os.path.join(HERE, f"eval_r5_r5p_primary_fresh2_{c}.json")))["summary"]
        assert s["ckpt"] == "ckpt/r5_diff8_s4000.pt" and s["split"] == "heldout_fresh2" and s["len_q"] == 0.9
    opts = R4.Opts(layout="contig", num_mode="range")
    same = Counter()
    t0 = time.time()
    for r in rows:
        rv = {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}
        cache, h_all = C.prefill_states(model, rv)
        L = int(choose_len(lh(h_all[:, -1]).float(), 0.9)[0])
        memo = {}
        for c in cfgs:
            d = R5.make_decoder5(rv, L, parse_name(c), tok, opts)
            while not d.done:
                cv = d.pending()
                for x in dict.fromkeys(map(tuple, cv)):
                    if x not in memo:
                        memo[x] = R5.cached_forward(model, cache, [list(x)])[0]
                d.update([memo[tuple(x)] for x in cv])
            o = R5.out_dict(d, 0.0)
            rr = ref[c][r["id"]]
            ok = o["text"] == rr["text"] and o["forwards"] == rr["forwards"] and o["L_b"] == rr["L_b"]
            assert ok, (c, r["id"], o["text"], rr["text"])
            same[c] += 1
    say(10, f"OK M1 reproduces round-5 fresh2 texts/forwards/L_b: {dict(same)} of {len(rows)} rows "
            f"({time.time() - t0:.0f}s, {threads} threads)")


# ----------------------------------------------------------------------------- 12
def check12(m2_heads=""):
    import r6_feats as RF
    if not torch.backends.mps.is_available():
        say(12, "SKIP (no MPS)")
        return
    from common import load_model
    rows = rows_of("train_r3")[:32]
    mm = load_model("zero_masked", torch.device("mps"), os.path.join(HERE, "ckpt/r5_diff8_s4000.pt"))
    t0 = time.time()
    feats = RF.compute_feats(mm, rows, tok, torch.device("mps"), B=8)
    del mm
    torch.mps.empty_cache()
    Fz = RF.Feats(feats)
    model = cpu_model()[0]
    mx, pairs = Counter(), []
    for r in rows:
        lay = C.prompt_layout(r, tok)
        ref = C.row_feats(C.prefill_states(model, r)[1], lay)
        got = Fz.row(r["id"])
        assert got["q_first"] == ref["q_first"] and got["q"].shape == ref["q"].shape
        mx["h_last"] = max(mx["h_last"], float((got["h_last"] - ref["h_last"]).abs().max()))
        mx["q"] = max(mx["q"], float((got["q"] - ref["q"]).abs().max()))
        mx["anchors"] = max(mx["anchors"], max(float((got["anchors"][k] - ref["anchors"][k]).abs().max()) for k in ref["anchors"]))
        if m2_heads:                       # part 2 (after head training): same decoded structure and widths
            pairs.append((r, got, ref))
    say(12, f"MPS-batched fp32 feats vs CPU prefill_states on 32 train rows: max abs diff {dict(mx)}, "
            f"anchor_maxdev {feats['anchor_maxdev']:.1e} ({time.time() - t0:.0f}s)")
    assert max(mx.values()) < 3e-5, "feature parity failed: recompute r6_feats on CPU (design 6.2 check 12)"
    if m2_heads:
        import r6_decode as X
        head = C.load_head(torch.load(m2_heads, map_location="cpu"))
        nw = 0
        with torch.no_grad():
            for r, got, ref in pairs:
                adm = C.admissible_fast(r["tools"], R4.query_of_prompt(r["prompt_ids"], tok), tok)
                g = X.grammar(r, tok)
                out = []
                for f in (got, ref):
                    st, sl = X.head_structure(head, f, r["tools"], adm)
                    out.append((st, X.head_widths(head, f, sl["u"], g, st, r["tools"])))
                assert out[0] == out[1], ("structure / widths differ between feature sources", r["id"], out)
                nw += len(out[0][1] or {})
        say(12, f"part 2: {m2_heads}: decoded structure and widths identical from both sources on {len(pairs)} rows "
                f"({nw} widths)")
    say(12, "OK")


# ----------------------------------------------------------------------------- 14
def check14():
    train, aug = rows_of("train_r3"), rows_of("r5_aug")
    sm = C.Sampler(train, aug, seed=0)
    rows = sm.draw(20000)
    k = Counter("aug" if r["meta"].get("aug") else r["meta"].get("kind", "single") for r in rows)
    n_call = sum(1 for r in rows if r["calls"])
    w = Counter()
    for r, wt in zip(sm.train, sm.wts):
        w["refusal" if r["meta"].get("kind") in C.REFUSAL_KINDS else r["meta"].get("kind", "single")] += wt
    say(14, f"Sampler: {len(sm.train)} train (seg_ok), {len(aug)} aug rows; 20000 draws {dict(k)}; "
            f"aug share of call rows {k['aug'] / n_call:.3f}")
    assert all(r["seg_ok"] for r in rows)
    wc = sum(wt for r, wt in zip(sm.train, sm.wts) if r["calls"])
    exp = 0.35 * sum(wt for r, wt in zip(sm.train, sm.wts) if r["calls"] and r["id"] in sm.by_orig) / wc
    assert abs(k["aug"] / n_call - exp) < 0.02, (k["aug"] / n_call, exp)
    a, b = C.Sampler(train, aug, seed=1).draw(64), C.Sampler(train, aug, seed=1).draw(64)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    say(14, "OK")


# ----------------------------------------------------------------------------- 15 (build_heldout_fresh3 helpers)
def check15():
    """Pins the fresh3 builder's functions on the EARLIER sets only (never reads heldout_fresh3)."""
    import build_heldout_fresh3 as BF
    f2 = BF.rows_of("heldout_fresh2.jsonl")
    assert BF.reach_counts(f2, words=True)[:2] == (172, 186) and BF.reach_counts(f2, words=False)[:2] == (168, 186)
    assert BF.reach_counts(BF.rows_of("heldout_clean.jsonl"))[:2] == (186, 186)
    assert BF.quota_errors(f2) == [], BF.quota_errors(f2)                       # the quotas were counted on fresh2
    bad = [dict(r, gold_calls=r["gold_calls"][:1]) if len(r["gold_calls"]) == 2 else r for r in f2]
    assert len(BF.quota_errors(bad)) == 6                                       # dropping 2-call rows breaks every env
    seen = defaultdict(set)
    for r in BF.ref_pools()["train"]:
        seen[BF.tkey(r)].update(BF.ngrams(BF.WORDS.findall(r["query"].lower()), 3))
    g3 = [BF.gram_share(r["query"], seen[BF.tkey(r)], 3) for r in f2]
    assert round(sum(g3) / len(g3), 4) == 0.1091, sum(g3) / len(g3)            # design §5.1: fresh2 0.109
    assert BF.mask("Play Uptown Funk at 40", [{"arguments": {"q": "Uptown Funk"}}]) == "play <v> at <n>"
    tr = next(r for r in rows_of("train_r3") if r["calls"] and BF.free_values(r))
    fake = {"id": "x", "query": "q", "tools": tr["tools"], "gold_calls": tr["calls"]}
    assert BF.novelty_errors([fake]), "a train free-string value must be rejected"
    say(15, "OK: reach 172/168 (fresh2), 186 (hc); fresh2 meets its own quotas; fresh2 3-gram share 0.1091; "
            "novelty rejects a train value")


# ----------------------------------------------------------------------------- 16 (trainers: pure pieces)
def check16():
    """r6_train_heads / r6_train_m3 building blocks: schedule, save schedule, pilot and extension rules, overwrite
    guard, Prep, row_loss / batch_loss against hand-computed terms, head_decode, m3_feats == row_feats(prefill)."""
    import math
    import torch.nn.functional as F
    import r6_train_heads as H
    import r6_train_m3 as M
    # schedule = r5_train.lr_at (start_step 0)
    r5 = lambda s, lr, w, tot: lr * (s + 1) / w if s < w else lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - w) / max(1, tot - w)))))  # noqa: E731
    for s in (0, 1, 199, 200, 201, 1000, 2100, 3999, 4000, 7999):
        assert abs(M.lr_at(s, 1e-4, 200, 4000) - r5(s, 1e-4, 200, 4000)) < 1e-15
    assert abs(M.lr_at(3999, 1e-4, 200, 4000) - 1e-5) < 1e-9 and M.lr_at(0, 1e-4, 200, 4000) == 5e-7
    assert M.default_save_steps(4000) == [2000, 3000, 4000] and M.default_save_steps(8000) == list(range(1000, 8001, 1000))
    assert not M.pilot_verdict([4.8, 3.1, 2.0, 1.5]) and not M.pilot_verdict([1e-4, 0.02, 0.3])
    assert M.pilot_verdict([4.8, 3.0, 5.4]) and M.pilot_verdict([1.0, float("nan")]) and M.pilot_verdict([1.0, 0.5], finite=False)
    assert M.pilot_verdict([4.8, 1.0, 1.6]) and not M.pilot_verdict([4.8, 1.0, 1.4])     # vs the curve minimum, not step 0
    assert M.PILOT_SETS == ("heldout_clean", "heldout_fresh")
    assert M.extension_needed(0.50, 0.5201) and not M.extension_needed(0.50, 0.52) and not M.extension_needed(0.6, 0.5)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        fs = []
        for s, k in (("heldout_clean", 150), ("heldout_fresh", 90)):
            fs.append(os.path.join(d, s + ".json"))
            json.dump({"summary": {"split": s}, "rows": [{"exact": i < k} for i in range(300)]}, open(fs[-1], "w"))
        assert M.hchf_exact(fs) == 240 / 600
        assert M.select_best([("s1000_t0", .5), ("s1000_t8", .5), ("s2000_t0", .49)]) == "s1000_t0"
        assert M.select_best([("s2000", .40), ("s3000", .41), ("s4000", .41)]) == "s3000"
        assert M.select_best([("a", 0.1 + 0.2), ("b", 0.3)]) == "a"                  # float noise is a tie
        assert M.main(["--smoke", "--select", f"x={fs[0]},{fs[1]}", f"y={fs[1]},{fs[0]}"]) == "x"
        try:
            M.hchf_exact(fs[:1]); raise RuntimeError("hchf_exact accepted a single split")
        except AssertionError:
            pass
        open(os.path.join(d, "x_s2000.pt"), "w").close()
        p = H.save_paths(os.path.join(d, "x"), [2000, 3000])
        try:
            H.check_free(p.values(), False); raise RuntimeError("check_free allowed an overwrite")
        except AssertionError:
            pass
        H.check_free(p.values(), True)
    # batch_loss: per-term mean over the rows that have the term
    l, t = H.batch_loss([{"a": torch.tensor(1.0), "b": torch.tensor(4.0)}, {"a": torch.tensor(3.0)}])
    assert t == {"a": 2.0, "b": 4.0} and float(l) == 6.0
    # Prep + row_loss vs hand-computed terms on real CPU states; gradients reach every head parameter
    model = cpu_model()[0]
    prep = H.Prep(tok)
    rows = [r for r in rows_of("dev") if r["calls"]][:6] + [r for r in rows_of("dev") if not r["calls"]][:2]
    bce, ce = F.binary_cross_entropy_with_logits, F.cross_entropy
    for widths, values in ((True, False), (False, True)):
        torch.manual_seed(0)
        head = C.SchemaHead(widths=widths, values=values)
        parts = []
        for r in rows:
            lay, p = C.prompt_layout(r, tok), prep(r)
            assert p["lay"] == {k: lay[k] for k in ("query", "q_first", "q_last", "anchors")}
            f = C.row_feats(C.prefill_states(model, r)[1], lay)
            got = H.row_loss(head, f, r, p)
            t = C.row_targets(r, tok, C.row_cands(r, tok, lay))
            sl = C.struct_logits(head, f, r["tools"])
            ref = {"ncalls": ce(sl["ncalls"][None], torch.tensor([len(r["calls"])])),
                   "tools": bce(sl["tool"], torch.tensor(t["tools"], dtype=torch.float))}
            if t["keys"]:
                ref["keys"] = torch.stack([bce(sl["key"][s], torch.tensor(float(y))) for s, y in t["keys"].items()]).mean()
            slots = list(t["values"])
            if slots:
                z = C.slot_z(head, f, sl["u"], slots)
                if widths:
                    wl = C.width_logits_row(head, f, z)
                    ref["width"] = torch.stack([ce(wl[i][None], torch.tensor([t["widths"][s] - 1])) for i, s in enumerate(slots)]).mean()
                if values:
                    vs = C.value_scores_row(head, f, z, slots, p["cands"])
                    vt = [-torch.log(sum(v.softmax(0)[i] for i in t["pos"][s])) for v, s in zip(vs, slots) if t["pos"][s]]
                    if vt:
                        ref["value"] = torch.stack(vt).mean()
            assert set(got) == set(ref), (r["id"], set(got), set(ref))
            assert all(abs(float(got[k].detach()) - float(ref[k].detach())) < 1e-5 for k in ref), (r["id"], got, ref)
            d = H.head_decode(head, f, r, p, tok)
            assert d["structure"] in p["structs"]
            if values:
                failed = d["text"] == D.TOOL_CALL_START + D.TOOL_CALL_END
                assert failed or R4.violations(d["text"], r["tools"], p["lay"]["query"], C.OPTS_CR, tok) == [], d["text"]
            parts.append(got)
        loss, _ = H.batch_loss(parts)
        loss.backward()
        nog = [n for n, q in head.named_parameters() if q.grad is None or not torch.isfinite(q.grad).all()]
        assert not nog, nog
        say(16, f"row_loss == hand terms on {len(rows)} dev rows, grads reach all params (widths={widths}, values={values})")
    # a gold width > 16 is skipped by the width loss (only that slot)
    long = next(r for r in rows_of("train_r3") if r["seg_ok"] and r["calls"] and any(w > 16 for w in prep(r)["tgt"]["widths"].values()))
    lay = C.prompt_layout(long, tok)
    f = C.row_feats(C.prefill_states(model, long)[1], lay)
    hw = C.SchemaHead(widths=True)
    assert all(torch.isfinite(v) for v in H.row_loss(hw, f, long, prep(long)).values())
    # m3_feats (batched, right-padded to 64, gathered) == row_feats(prefill_states) on CPU
    rs = rows_of("dev")[:3] + rows_of("heldout_clean")[:2]
    with torch.no_grad():
        got = M.m3_feats(model, rs, [prep(r) for r in rs], torch.device("cpu"))
    mx = 0.0
    for r, g in zip(rs, got):
        ref = C.row_feats(C.prefill_states(model, r)[1], C.prompt_layout(r, tok))
        assert g["q_first"] == ref["q_first"] and g["q"].shape == ref["q"].shape and set(g["anchors"]) == set(ref["anchors"])
        mx = max(mx, float((g["h_last"] - ref["h_last"]).abs().max()), float((g["q"] - ref["q"]).abs().max()),
                 max(float((g["anchors"][k] - ref["anchors"][k]).abs().max()) for k in ref["anchors"]))
    assert mx < 3e-5, mx
    say(16, f"OK schedule / save steps / pilot / extension / overwrite guard; m3_feats vs prefill max diff {mx:.1e}")


# ----------------------------------------------------------------------------- 17 (trainers end to end, CPU, tiny)
def check17():
    """Each trainer runs a few CPU steps (--smoke: no shared logs), saves, and the checkpoint loads with the design's
    parameter counts (heads 733,715 / 856,579; trunk 52,154,848; every candidate within +2% of the AR trunk)."""
    import r6_feats as RF
    import r6_train_heads as H
    import r6_train_m3 as M
    from common import load_model
    model = cpu_model()[0]
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        tr = rows_of("train_r3")[:40]
        keep = {r["id"] for r in tr}
        aug = [r for r in rows_of("r5_aug") if r["meta"]["orig"] in keep]
        ev = {s: rows_of(s)[:6] for s in ("dev", "heldout_clean", "heldout_fresh")}
        feats = RF.compute_feats(model, tr + aug + [r for v in ev.values() for r in v], tok, torch.device("cpu"), 8)
        feats.update({"ckpt_sha8": C.sha8(os.path.join(HERE, "ckpt/r5_diff8_s4000.pt"))})
        fp = os.path.join(d, "feats.pt")
        torch.save(feats, fp)
        for arm, n_head in (("m2", 733715), ("m2ptr", 856579)):
            sv = H.main(["--arm", arm, "--feats", fp, "--steps", "3", "--batch", "16", "--save", os.path.join(d, arm),
                         "--save-steps", "3", "--eval-every", "0", "--log-every", "1", "--smoke"])
            m, hh, lh, args = C.load_r6(sv[3])
            assert sum(q.numel() for q in hh.parameters()) == n_head and hh.cfg["widths"] == (arm == "m2")
            assert lh is not None and args["arm"] == arm and torch.load(sv[3], weights_only=False)["trunk"] == H.TRUNK
            assert (52154848 + n_head) / 52154848 - 1 < (0.02 if arm == "m2" else 0.031)   # M2P is a contrast arm (+3.05%)
            say(17, f"{arm}: 3 steps, ckpt loads via load_r6 (+ trunk LenHead), head {n_head:,}")
        common = ["--device", "cpu", "--steps", "2", "--batch", "2", "--limit-train", "40", "--eval-limit", "3",
                  "--eval-batch", "3", "--save-steps", "2", "--log-every", "1", "--eval-every", "0", "--smoke"]
        init = load_model("zero_masked", "cpu", os.path.join(HERE, "ckpt/r2_ar8.pt"))
        ref = dict(init.named_parameters())
        for arm in ("m3", "ar6"):
            sv = M.main(common + ["--arm", arm, "--save", os.path.join(d, arm)])
            sd = torch.load(sv[2], weights_only=False)
            mm = load_model("zero_masked", "cpu", sv[2])                     # asserts no unexpected keys
            n_tr = sum(v.numel() for v in sd["state_dict"].values())
            assert n_tr == 52154848 and sd["step"] == 2 and sd["round"] == 6 and sd["args"]["arm"] == arm
            moved = sum(not torch.equal(dict(mm.named_parameters())[k], ref[k]) for k in sd["state_dict"])
            assert moved > 0, "no trunk tensor changed"
            if arm == "m3":
                _, hh, lh, _ = C.load_r6(sv[2])
                assert lh is None and sum(q.numel() for q in hh.parameters()) == 856579 and hh.cfg["values"]
                assert (n_tr + 856579) / 52154848 - 1 < 0.02
            else:
                assert "schema_head" not in sd and set(sd) >= {"state_dict", "args", "step"}
            say(17, f"{arm}: 2 CPU steps, ckpt loads via common.load_model, trunk {n_tr:,}, {moved} tensors moved")
        res = M.main(common + ["--arm", "ar6", "--pilot", "2"])
        assert len(res["dev_loss"]) == 2 and res["diverged"] is False and res["use_lr"] == 1e-4
    say(17, "OK")


# ----------------------------------------------------------------------------- 8, 11, 13, 21-25 (decoders / eval / report / bench)
_SMOKE = {}


def onehot(seq):
    lp = torch.full((len(seq), CD_V()), float("-inf"))
    lp[torch.arange(len(seq)), torch.tensor(seq)] = 0.0
    return lp


def os_rows(split):
    import r6_eval as E
    return [(r, p) for r in rows_of(split) for p in [E.os_member(r, tok)] if p is not None]


def check8():
    """AR|OS (design 5.4, 6.2 check 8): reduced grammar + masks accept the gold target on >= 178/186 fresh2 call rows;
    on the 2-call rows the walk never masks a gold token, no list-closing token is allowed before the 2nd call starts
    (where the unwrapped reduced CNFA does allow one), and the refusal token is masked."""
    import r6_decode as X
    import r6_eval as E
    assert X.list_state('<tool_call>[{"name":"a","arguments":{}}') == (1, False)
    assert X.list_state('<tool_call>[{"name":"a","arguments":{"x":"]}"}}]') == (1, True)
    assert X.list_state('<tool_call>[{"name":"a","arguments":{"x":"q\\"]"}}') == (1, False)
    assert X.list_state('<tool_call>[{"name":"a","arguments":{}},{"name":"b"') == (2, False)
    assert X.list_state("<tool_call>[]") == (0, True) and X.list_state("<tool_call>[{}]</tool_call>") == (1, True)
    rt = X.reduced_tools(rows_of("dev")[0]["tools"], E.gold_struct(rows_of("dev")[0]))
    assert all(set(t["parameters"]["required"]) == set(t["parameters"]["properties"]) for t in rt)
    calls = [r for r in rows_of("heldout_fresh2") if r["calls"]]
    acc = n2 = 0
    for r in calls:
        st = E.gold_struct(r)
        ok = X.gold_walk(X.ar_cn(r, tok, structure=st), r["target_ids"])
        acc += ok
        if not ok:
            continue
        cn = X.ar_cn(r, tok, structure=st)
        nodes, s, blocked = {cn.start}, {}, 0
        for p, t in enumerate(list(r["target_ids"]) + [EOS_ID]):
            m, pm = cn.allowed(nodes, s), cn.cn.allowed(nodes, s)
            assert bool(m[t]), (r["id"], p)
            if p == 1:
                assert bool(pm[cn.refusal]) and not bool(m[cn.refusal]), r["id"]
            started = X.list_state(tok.decode(cn.out))[0]
            if started < len(st):
                for u in (m & X.OSCN._CLOSE).nonzero().flatten().tolist():
                    k, closed = X.list_state(tok.decode(cn.out + [u]))
                    assert u not in (EOS_ID, X.IM_END_ID) and not (closed and k < len(st)), (r["id"], p, u)
                blocked += any(X.list_state(tok.decode(cn.out + [u]))[1]
                               for u in (pm & ~m & X.OSCN._CLOSE).nonzero().flatten().tolist())
            nodes, s = cn.step(nodes, s, t)
        if len(st) == 2:
            n2 += 1
            assert blocked >= 1, ("early-close mask never fired", r["id"])
    say(8, f"AR|OS gold accepted on {acc}/{len(calls)} fresh2 call rows; 2-call rows walked {n2}: gold never masked, "
           f"early close masked (and allowed by the plain reduced grammar), refusal masked")
    assert acc >= 178, acc
    say(8, "OK")


def check13():
    """OS oracles (6.2 check 13): on dev OS rows, one-hot gold logits -> M1|OS (broadcast struct mask, L > block) and
    M1|OSW (pin_row) and M2|OSW (gold widths fill) return the gold block; uniform logits keep the gold structure."""
    import r6_decode as X
    import r6_eval as E
    from r3_decode import _finish
    rs, texts = [], {"os": [], "osw": [], "fill": []}
    for r, path in os_rows("dev"):
        g, block, st = X.grammar(r, tok), path["tokens"], E.gold_struct(r)
        gold = _finish(block)
        cases = (("os", X.m1_os_decoder(g, path, len(block) + 3, tok), block + [PAD_ID] * 3),
                 ("osw", X.m1_osw_decoder(g, path, tok), block),
                 ("fill", X.fill_decoder(g, st, C.row_targets(r, tok)["widths"], 0, tok), block))
        for k, d, seq in cases:
            if not d.done:
                assert len(d.requests()[0]) == len(seq), (k, r["id"])
                d.update([onehot(seq)])
            resp, text = d.result()
            assert resp == gold, (k, r["id"], text)
            texts[k].append(text)
        for d in (X.m1_os_decoder(g, path, len(block) + 3, tok), X.m1_osw_decoder(g, path, tok)):
            d.update([torch.zeros(len(d.requests()[0]), CD_V())])         # uniform: the mask alone decides structure
            calls = D.parse_call(d.result()[1])
            assert calls is not None and C.canonical(C.gold_structure(calls, r["tools"]), r["tools"]) == \
                E.gold_struct(r, "canonical"), r["id"]
        short = X.m1_os_decoder(g, path, len(block) - 1, tok)
        assert short.done and short.result()[1] == X.FAILED and short.L_b == len(block) - 1
        rs.append(r)
    for k, t in texts.items():
        assert C.score_texts(rs, t, tok)[0]["exact"] == 1.0, k
    n_call = sum(bool(r["calls"]) for r in rows_of("dev"))
    say(13, f"OK M1|OS, M1|OSW, M2|OSW return gold on all {len(rs)} dev OS rows (of {n_call} call rows); uniform logits "
            f"keep the gold structure; a block longer than L_head fails")


def check21():
    """r6_report rules: three-way rule, decision table (first match, inconclusive), D1 stronger-AR comparator."""
    import r6_report as RP
    assert RP.three_way(True, 0.86, 1.0, 0.9) == "holds" and RP.three_way(True, 0.84, 1.0, 0.9) == "inconclusive"
    assert RP.three_way(False, 0.5, 0.89, 0.9) == "fails" and RP.three_way(False, 0.5, 0.95, 0.9) == "inconclusive"
    assert RP.three_way(True, -0.07, 0.1, -0.05) == "holds" and RP.three_way(False, -0.3, -0.06, -0.05) == "fails"
    for cols, ans in ((("holds", "holds", "holds"), "representation"), (("holds", "holds", "fails"), "width"),
                      (("holds", "fails", "inconclusive"), "fill"), (("fails", "holds", "fails"), "trunk"),
                      (("fails", "fails", "holds"), "both"), (("holds", "holds", "inconclusive"), "inconclusive"),
                      (("inconclusive", "fails", "holds"), "inconclusive"), (("holds", "missing", "holds"), "inconclusive"),
                      (("holds", "holds", "any"), "representation"), (("fails", "inconclusive", "any"), "inconclusive")):
        assert RP.decide(cols)[0] == ans, (cols, RP.decide(cols))
    ok_t, bad_t = '<tool_call>[]</tool_call>', '<tool_call>[{"name":"x","arguments":{}}]</tool_call>'

    def mk(k, n=100):
        return {f"r{i}": {"id": f"r{i}", "exact": i < k, "text": ok_t if i < k else bad_t, "gold": [], "cat": "x"}
                for i in range(n)}
    R = {"ar6": mk(60), "r2_ar8": mk(70), "m2": mk(63), "m3": mk(62)}
    P = RP.primary(R)
    assert P["comparator"] == "r2_ar8" and P["results"]["m2"]["verdict"] == "PASS" and P["results"]["m3"]["verdict"] == "FAIL"
    R["r2_ar8"] = mk(60)
    assert RP.stronger_ar(R) == "ar6" and RP.stronger_ar({"ar6": R["ar6"]}) is None    # D1 needs both ARs
    Pm = RP.primary({k: v for k, v in R.items() if k != "r2_ar8"})
    assert Pm["comparator"] is None and Pm["results"] == {} and Pm["missing"] == ["r2_ar8"]
    assert "missing" in RP.t_h6ab(Pm)[0]
    try:
        RP.stronger_ar({"ar6": R["ar6"], "r2_ar8": mk(60, 99)})
        raise RuntimeError("AR row sets differ but D1 comparator was chosen")
    except AssertionError:
        pass
    try:                                                         # arms on different row sets are refused
        RP.quantity({"m2": mk(63, 99), "ar6": R["ar6"]}, "q", "m2", "ar6", "ratio", 0.9)
        raise RuntimeError("quantity used the overlap of different row sets")
    except AssertionError:
        pass
    q = RP.quantity({"m2": mk(63, 99), "ar6": R["ar6"]}, "q", "m2", "ar6", "ratio", 0.9, ids=[f"r{i}" for i in range(50)])
    assert q["n"] == 50                                          # an explicit subset (H6c-4) is still allowed
    # struct_ok: a right decoded structure whose values failed to render counts (r6_eval.struct_ok_of)
    import r6_eval as E
    import r6_decode as X
    gold = [{"name": "a", "arguments": {"k": 1, "j": "x"}}]
    pr = {"exact": False, "text": X.FAILED, "gold": gold}
    assert E.struct_ok_of(pr, [["a", ["j", "k"]]]) and not E.struct_ok_of(pr, [["a", ["k"]]])
    assert not E.struct_ok_of(pr, [["b", ["j", "k"]]]) and not E.struct_ok_of(pr, None)
    assert E.struct_ok_of({"exact": False, "text": '<tool_call>[{"name":"a","arguments":{"k":2,"j":"x"}}]</tool_call>',
                           "gold": gold}, None)
    assert RP.struct_ok({"struct_ok": True, "exact": False, "text": X.FAILED, "gold": gold})
    assert not RP.struct_ok({"exact": False, "text": X.FAILED, "gold": gold})                    # r4/r5 files: stage()
    q = RP.quantity(R, "q", "m2", "ar6", "ratio", 0.9)
    assert q["verdict"] == "holds" and abs(q["point"] - 63 / 60) < 1e-12, q
    q = RP.quantity(R, "q", "m2", "ar6", "diff", 0.10, "struct")
    assert q["verdict"] == "fails" and abs(q["point"] - 0.03) < 1e-12, q
    assert RP.quantity(R, "q", "m2", "nope", "diff", 0.1)["verdict"] == "missing"
    say(21, "OK three-way rule, decision table, D1 comparator (stronger AR, AR6 on a tie, missing unless both ARs), "
            "quantities (row sets must match), struct_ok with failed renders")


def check22():
    """heldout_fresh3 guard: r6_eval / r6_bench refuse fresh3 (split, path, or a renamed copy by sha256) unless the
    prereg exists and is read-only, before loading any model; --reach is exempt and reproduces 172/186."""
    import shutil
    import r6_eval as E
    import r6_bench as RB
    f3 = os.path.join(DATA, "heldout_fresh3.jsonl")
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        p = os.path.join(d, "r6_prereg.md")
        good = f"# prereg\n\n## 6. sha256\n```\n{E.FRESH3_SHA}  heldout_fresh3.jsonl\n```\n"
        other = os.path.join(d, "prereg.md")                             # right content, wrong name
        open(other, "w").write(good)
        os.chmod(other, 0o444)
        for state, path in (("absent", p), ("writable", p), ("no sha block", p), ("sha above the block", p),
                            ("wrong name", other), ("selection rule", os.path.join(HERE, "r6_selection_rule.md")),
                            ("fresh3 src", os.path.join(HERE, "heldout_fresh3_src.py"))):
            if path == p and state != "absent":
                if os.path.exists(p):
                    os.chmod(p, 0o644)
                open(p, "w").write({"writable": good, "no sha block": f"# prereg {E.FRESH3_SHA}\n",
                                    "sha above the block": f"{E.FRESH3_SHA}\n## 6. sha256\n```\n```\n"}[state])
                if state != "writable":
                    os.chmod(p, 0o444)
            for split, rf in (("heldout_fresh3", ""), ("", f3)):
                try:
                    E.fresh3_guard(split, rf, path, False)
                    raise RuntimeError(f"guard let fresh3 through ({state})")
                except SystemExit:
                    pass
        os.chmod(p, 0o644)
        open(p, "w").write(good)
        os.chmod(p, 0o444)
        E.fresh3_guard("heldout_fresh3", "", p, False)
        E.fresh3_guard("", f3, p, False)
        os.chmod(p, 0o644)
        E.fresh3_guard("heldout_fresh3", "", os.path.join(d, "none.md"), True)
        E.fresh3_guard("heldout_fresh2", os.path.join(DATA, "heldout_fresh2.jsonl"), os.path.join(d, "none.md"), False)
        cp = os.path.join(d, "rows.jsonl")
        shutil.copy(f3, cp)
        assert E.is_fresh3("", cp) and not E.is_fresh3("dev", "")
        called = []
        orig_lm, orig_tok, orig_bm = E.load_models, E.D.Tokenizer, RB.B.main
        E.load_models = RB.B.main = E.D.Tokenizer = lambda *x, **k: called.append(1)
        try:
            for argv in (["--split", "heldout_fresh3"], ["--rows-file", cp]):
                try:
                    E.main(argv + ["--arms", "m2", "--tag", "x", "--no-log", "--out-dir", d, "--prereg", p])
                    raise RuntimeError("r6_eval ran on fresh3")
                except SystemExit:
                    pass
            orig_g = E.fresh3_guard        # r6_bench names r6_prereg.md itself; since the freeze (2026-11-26) the real
            E.fresh3_guard = lambda s, f, pre, reach: orig_g(s, f, p, reach)       # one passes, so test with the temp one
            try:
                RB.main(["--rows-file", cp, "--tag", "x", "--no-log"])
                raise RuntimeError("r6_bench ran on fresh3")
            except SystemExit:
                pass
            finally:
                E.fresh3_guard = orig_g
        finally:
            E.load_models, E.D.Tokenizer, RB.B.main = orig_lm, orig_tok, orig_bm
            os.chdir(HERE)
        assert not called, "a model / tokenizer was touched before the guard"
        import r6_guarded as G                       # the wrapper for scripts without a guard (r4 copy_range+vr)
        ran, orig_rp = [], G.runpy.run_path
        G.runpy.run_path = lambda *x, **k: ran.append(x)
        try:
            for argv in (["--split", "heldout_fresh3"], ["--split=heldout_fresh3"], ["--rows-file", cp]):
                for pre in (os.path.join(d, "none.md"), other):
                    try:
                        G.main(["r4_constrained_ar.py"] + argv + ["--cfg", "copy_range+vr"], prereg=pre)
                        raise RuntimeError(f"r6_guarded ran on fresh3 {argv}")
                    except SystemExit:
                        pass
            assert not ran
            os.chmod(p, 0o644)
            open(p, "w").write(good)
            os.chmod(p, 0o444)
            G.main(["r4_constrained_ar.py", "--split", "heldout_fresh3"], prereg=p)            # frozen prereg: runs
            G.main(["r4_constrained_ar.py", "--split", "heldout_fresh2"], prereg=os.path.join(d, "none.md"))
            assert len(ran) == 2 and ran[0][0].endswith("r4_constrained_ar.py")
        finally:
            G.runpy.run_path = orig_rp
            os.chdir(HERE)
    rep = E.main(["--reach", "--split", "heldout_fresh3", "--no-log", "--prereg", "/nonexistent"])
    assert (rep["call_rows"], rep["reach_words"], rep["reach_nowords"]) == (186, 172, 168), rep
    say(22, f"OK guard (absent / writable / wrong-name / no-sha-block prereg and the 444 selection rule refused, frozen r6_prereg.md accepted, renamed copy caught by sha256, no model loaded); "
            f"--reach fresh3 (data only) {rep}")


def smoke_ckpts():
    """Untrained M2 / M2-ptr heads and an M3 ckpt (r2_ar8 trunk + random pointer head) in a scratch temp dir."""
    if "dir" not in _SMOKE:
        from common import load_model
        _SMOKE["tmp"] = tempfile.TemporaryDirectory(dir=SCRATCH)
        d = _SMOKE["dir"] = _SMOKE["tmp"].name
        torch.manual_seed(0)
        C.save_heads(f"{d}/m2.pt", C.SchemaHead(widths=True), {"smoke": 1}, 0, "ckpt/r5_diff8_s4000.pt")
        C.save_heads(f"{d}/m2ptr.pt", C.SchemaHead(widths=False, values=True), {"smoke": 1}, 0, "ckpt/r5_diff8_s4000.pt")
        C.save_m3(f"{d}/m3.pt", load_model("zero_masked", "cpu", os.path.join(HERE, "ckpt/r2_ar8.pt")),
                  C.SchemaHead(widths=False, values=True), {"smoke": 1}, 0)
    d = _SMOKE["dir"]
    return ["--m2-heads", f"{d}/m2.pt", "--m2ptr-heads", f"{d}/m2ptr.pt", "--m3-ckpt", f"{d}/m3.pt"]


ALL_ARMS_SMOKE = ("m1,m2,m2p,m2ptr,m2lang,m3,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,os_ar,ar,fact,"
                  "osws_m2,osw_m2p,osw_ar")                                      # last three: errata arms


def check23():
    """Pipeline smoke with UNTRAINED heads: every r6_eval arm on 8 dev rows (2 refusal rows), output contract,
    then r4e_stats.compare, r5e_primary_stats.py and r6_report accept the files."""
    import subprocess
    import sys
    import r6_eval as E
    import r6_decode as X
    import r6_report as RP
    from r4e_stats import compare
    ck = smoke_ckpts()
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        t0 = time.time()
        w = E.main(["--split", "dev", "--every", "11", "--limit", "8", "--arms", ALL_ARMS_SMOKE, "--tag", "s",
                    "--no-log", "--out-dir", d, "--threads", "4"] + ck)
        rows = rows_of("dev")[::11][:8]
        assert sum(not r["calls"] for r in rows) >= 2
        os_ids = {r["id"] for r, _ in os_rows("dev") if r in rows}
        F = {n: json.load(open(p)) for n, p in w.items()}
        assert set(F) == (set(E.expand_arms(ALL_ARMS_SMOKE)) - {"m1"}) | {"m1_S1", "m1_S2_rr4-align-l2-smix-fa"}, sorted(F)
        for n, f in F.items():
            ids = [x["id"] for x in f["rows"]]
            sub = n.startswith(("os_", "osw_", "osws_", "fact_gold"))
            assert ids == [r["id"] for r in rows if not sub or r["id"] in os_ids], n
            for x in f["rows"]:
                assert {"exact", "text", "gold", "struct_ok", "forwards", "violations", "m3_reachable", "os"} <= set(x), n
                if x["text"] == X.FAILED:
                    assert x["violations"] == ["parse"] and not x["exact"], n
                elif n not in ("ar", "os_ar", "osw_ar"):
                    assert x["violations"] == [], (n, x["id"], x["violations"], x["text"])
                if n in ("m2", "m2lang", "cross", "os_m2", "osw_m2", "osws_m2") or n.endswith("_fill"):
                    assert x["forwards"] <= 1 and (x["forwards"] == 0) == (x["positions"] == 0), n
                if n in ("m2p", "m2ptr", "m3", "m3pruned", "os_m2p", "os_m3", "osw_m2p") or n.endswith(("_m2ptr", "_m3")):
                    assert x["forwards"] == 0, n
            s = f["summary"]
            assert s["n"] == len(ids) and abs(s["struct_acc"] - sum(x["struct_ok"] for x in f["rows"]) / len(ids)) < 1e-12
        for a_, b_ in (("m2", "fact_m2_fill"), ("m2p", "fact_m2_m2ptr"), ("m3", "fact_m3_m3"), ("cross", "fact_m3_fill"),
                       ("os_m2", "fact_gold_fill"), ("m2ptr", "fact_m2ptr_m2ptr"), ("os_m3", "fact_gold_m3")):
            assert [x["text"] for x in F[a_]["rows"]] == [x["text"] for x in F[b_]["rows"]], (a_, b_)
        c = compare(w["m2"], w["ar"])
        assert c["n"] == 8 and "noninf_p_one_sided" in c
        out = os.path.join(d, "primary.json")
        p = subprocess.run([sys.executable, "r5e_primary_stats.py", "--ar", w["ar"], "--diff", f"M2={w['m2']}",
                            "--diff", f"M3={w['m3']}", "--prereg", os.path.join(d, "none.md"), "--out", out],
                           cwd=HERE, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        pj = json.load(open(out))
        assert set(pj["results"]) == {"M2", "M3"} and all("verdict" in v for v in pj["results"].values())
        rargs = ["--dir", d, "--tag", "s", "--file", f"ar6={w['ar']}", "--file", f"r2_ar8={w['ar']}", "--file",
                 f"os_ar6={w['os_ar']}", "--file", f"osw_ar6={w['osw_ar']}", "--split", "dev", "--out", os.path.join(d, "t.md")]
        rep = RP.main(rargs)
        assert rep["primary"]["comparator"] == "ar6" and set(rep["decisions"]) >= {"M2", "M3"}
        assert all(q["verdict"] != "missing" for q in rep["h6c"].values()), rep["h6c"]
        assert all(q["verdict"] != "missing" for q in rep["posthoc"].values()), rep["posthoc"]      # errata arms
        md = open(os.path.join(d, "t.md")).read()
        assert "always refuse" in md and "per slot kind" in md and "width head + fill vs pointer" in md
        for fn, argv in ((RP.main, rargs), (E.main, ["--split", "dev", "--limit", "1", "--arms", "os_m2", "--tag", "s",
                                                     "--no-log", "--out-dir", d])):
            try:                                           # errata: existing results / eval files are never overwritten
                fn(argv)
                raise RuntimeError("an existing output file was overwritten")
            except AssertionError as e:
                assert "never overwritten" in str(e), e
    say(23, f"OK {len(F)} arm files on 8 dev rows ({len(os_ids)} OS rows) in {time.time() - t0:.0f}s; output contract, "
            f"named == factorial cells, compare / r5e_primary_stats / r6_report accept them "
            f"(M2 exact {F['m2']['summary']['exact']:.3f}, untrained)")


def check24(n_rows):
    """Equivalence of the r6_eval runners: 'ar' == r4_constrained_ar copy_range on heldout_fresh2 (texts, prefill-
    inclusive forwards, chunks; eval_r5p_car_fresh2_copy_range_SNone.json) and 'm1' == the round-5 heldout_fresh texts
    of r5_diff8_s4000 (eval_r5_r5e_verify_fresh_*.json: text, forwards, L_b) on the first n rows (design 5.2 step 2)."""
    import r6_eval as E
    refs = {"ar": "eval_r5p_car_fresh2_copy_range_SNone.json", "ar_ca": "eval_r5f_xcar_fresh2_copy_appear_SNone.json",
            "m1_S1": "eval_r5_r5e_verify_fresh_S1.json",
            "m1_S2_rr4-align-l2-smix-fa": "eval_r5_r5e_verify_fresh_S2_rr4-align-l2-smix-fa.json"}
    R = {k: json.load(open(os.path.join(HERE, f))) for k, f in refs.items()}
    for k, cfg in (("ar", "copy_range"), ("ar_ca", "copy_appear")):
        assert R[k]["summary"]["ckpt"] == "ckpt/r2_ar8.pt" and R[k]["summary"]["cfg"] == cfg
        assert R[k]["summary"]["split"] == "heldout_fresh2"
    for k in ("m1_S1", "m1_S2_rr4-align-l2-smix-fa"):
        assert R[k]["summary"]["ckpt"] == "ckpt/r5_diff8_s4000.pt" and R[k]["summary"]["split"] == "heldout_fresh"
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        common = ["--limit", str(n_rows), "--tag", "eq", "--no-log", "--out-dir", d]
        w = E.main(["--split", "heldout_fresh2", "--arms", "ar", "--threads", "1"] + common)
        w.update(E.main(["--split", "heldout_fresh2", "--arms", "ar", "--ar-cfg", "copy_appear", "--ar-name", "ar_ca",
                         "--threads", "1"] + common))
        w.update(E.main(["--split", "heldout_fresh", "--arms", "m1", "--threads", "4"] + common))
        n = Counter()
        for k, ref in R.items():
            rr = {x["id"]: x for x in ref["rows"]}
            for x in json.load(open(w[k]))["rows"]:
                y = rr[x["id"]]
                same = x["text"] == y["text"] and (
                    (x["forwards_incl_prefill"] == y["forwards"] and x["chunks"] == y["chunks"]) if k.startswith("ar")
                    else (x["forwards"] == y["forwards"] and x["L_b"] == y["L_b"]))
                assert same, (k, x["id"], x["text"], y["text"])
                n[k] += 1
    assert all(v == n_rows for v in n.values()), n
    say(24, f"OK r6_eval reproduces r4 constrained AR copy_range + copy_appear (fresh2) and round-5 M1 (heldout_fresh): {dict(n)} "
            f"({time.time() - t0:.0f}s)")


def check25():
    """r6_bench (r5_bench + 2 patches) on 3 heldout_fresh rows, CPU, 1 rep: M2 / M3 texts == r6_eval's, AR text ==
    the round-4 r2_ar8 copy_range eval (the patched prefill leaves the AR unchanged); engine cost 0 for M3."""
    import r6_eval as E
    import r6_bench as RB
    ck = dict(zip(*[iter(smoke_ckpts())] * 2))
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        w = E.main(["--split", "heldout_fresh", "--limit", "10", "--arms", "m2,m3", "--tag", "b", "--no-log",
                    "--out-dir", d] + smoke_ckpts())
        base = ["--device", "cpu", "--threads", "1", "--limit", "3", "--reps", "1", "--warmup-pass", "0",
                "--warmup-rows", "0", "--no-log", "--out-dir", d, "--steps", "1"]
        RB.main(base + ["--tag", "m2", "--diff-ckpt", "ckpt/r5_diff8_s4000.pt", "--diff-decoder", "r6_bench:m2_factory",
                        "--diff-cfg", json.dumps({"heads": ck["--m2-heads"], "tail": 0}), "--diff-name", "m2",
                        "--ref", f"m2_S1={w['m2']}", "--ref", "car_copy_range=eval_r4e_car_fresh_copy_range_SNone.json"])
        m3 = ["--diff-ckpt", ck["--m3-ckpt"], "--diff-decoder", "r6_bench:m3_factory", "--diff-cfg",
              json.dumps({"ckpt": ck["--m3-ckpt"]}), "--diff-name", "m3", "--ref", f"m3_S1={w['m3']}"]
        RB.main(base + ["--tag", "m3", "--ar-cfg", ""] + m3)
        # errata: an M3 run WITH the AR arm (0 forwards -> undefined ratios) ends cleanly and writes strict JSON
        b3a = RB.main(base + ["--tag", "m3ar", "--ref", "car_copy_range=eval_r4e_car_fresh_copy_range_SNone.json"] + m3)
        os.chdir(HERE)
        try:
            RB.main(base + ["--tag", "m3ar"] + m3)
            raise RuntimeError("an existing bench file was overwritten")
        except AssertionError as e:
            assert "never overwritten" in str(e), e
        finally:
            os.chdir(HERE)

        def strict(t):
            def bad(x):
                raise ValueError(x)
            return json.loads(open(os.path.join(d, f"r5_bench_{t}.json")).read(), parse_constant=bad)
        b2, b3, b3s = strict("m2"), strict("m3"), strict("m3ar")
    ref = {x["id"]: x for x in json.load(open(os.path.join(HERE, "eval_r4e_car_fresh_copy_range_SNone.json")))["rows"]}
    for b in (b2, b3s):                # errata: the forced AR lead token rides in the prefill, as in the accuracy decoder
        assert b["summary"]["ar_lead_fused"]
        v = b["summary"]["verification"]["car_copy_range"]
        assert v["rows"] == 3 and v["text_equal"] == 3 and v["forwards_equal"] == 3 and v["chunks_equal"] == 3, v
        for r in b["rows"]:
            assert r["car_copy_range"]["chunks"] == ref[r["id"]]["chunks"][1:], r["id"]
    sp = b3s["summary"]["m3_S1"]["speedup_vs_car_copy_range"]
    assert sp["forward_ms"]["ratio"] is None and all(e["ratio"] is None for e in sp["engine"].values())
    assert all(e["ratio"] > 0 and e["arm_ms"] > 0 for e in sp["engine_head"].values()) and sp["prefill_decode_ms"]["ratio"] > 0
    assert b3a["summary"]["m3_S1"]["fwd_row"] == 0
    for b, arms in ((b2, ("m2_S1", "car_copy_range")), (b3, ("m3_S1",)), (b3s, ("m3_S1",))):
        for a_ in arms:
            v = b["summary"]["verification"][a_]
            assert v["rows"] == 3 and v["text_equal"] == 3 and v["forwards_equal"] == 3, (a_, v)
    assert all(r["m3_S1"]["forwards"] == 0 and r["m3_S1"]["engine"]["t1b/cpu"]["ms"] == 0 for r in b3["rows"])
    assert all(r["m2_S1"]["forwards"] <= 1 for r in b2["rows"])
    say(25, f"OK r6_bench M2 / M3 / AR texts and forwards == accuracy runs on 3 rows; M2 decode "
            f"{b2['summary']['m2_S1']['decode_ms_row']:.1f} ms/row vs AR {b2['summary']['car_copy_range']['decode_ms_row']:.1f}")


def check26():
    """Errata regressions (r6_ERRATA.md)."""
    import argparse
    import r6_decode as X
    import r6_eval as E
    import r6_report as RP
    from r4e_report import decisions
    # 1. call order: the gold structure keeps gold (= query-mention) order, the order of the r5 diffusion targets
    r = next(x for x in rows_of("heldout_clean") if x["id"] == "heldout_clean_0028")
    st, can = E.gold_struct(r), E.gold_struct(r, "canonical")
    names = [t["name"] for t in r["tools"]]
    assert [t for t, _ in st] == [c["name"] for c in r["calls"]] and st != can and sorted(st) == sorted(can)
    assert [names.index(t) for t, _ in can] == sorted(names.index(t) for t, _ in can)
    model, _, lh, _ = cpu_model()
    texts = {}
    for order in ("gold", "canonical"):       # M2|OSW (gold structure + gold widths, one forward of the real r5 trunk)
        a = argparse.Namespace(os_order=order, tail=0, len_q=0.9)
        texts[order] = E.Row(a, {"r5": model, "lh": lh}, r, tok).cell("gold", "fill_goldw")["text"]
    ex = [bool(x["exact"]) for x in C.score_texts([r, r], [texts["gold"], texts["canonical"]], tok)[1]]
    assert ex == [True, False], (ex, texts)   # tool-list order writes each call's values into the other call
    got = {c["name"]: c["arguments"] for c in D.parse_call(texts["canonical"])}
    gold = {c["name"]: c["arguments"] for c in r["calls"]}
    assert sorted(got[t]["room"] for t in got) == sorted(gold[t]["room"] for t in gold) and \
        all(got[t]["room"] != gold[t]["room"] for t in gold), (got, gold)                       # crossed, not garbled
    sw = [x for x in rows_of("train_r3") if len(x["calls"]) == 2 and
          E.gold_struct(x) != E.gold_struct(x, "canonical")]
    n2 = sum(len(x["calls"]) == 2 for x in rows_of("train_r3"))
    assert 0.4 < len(sw) / n2 < 0.6, (len(sw), n2)                # the trunk saw both orders: canonical is not "the" order
    # 2. decisions6: a failed render is a call decision; rows without a decoded structure keep the text rule
    call = '<tool_call>[{"name":"a","arguments":{}}]</tool_call>'
    rows = [{"text": X.FAILED, "gold": [], "structure": [["a", []]], "render_failed": True},          # false call
            {"text": X.FAILED, "gold": [{"name": "a", "arguments": {}}], "structure": [["a", []]], "render_failed": True},
            {"text": '<tool_call>[{"name":"a"', "gold": [{"name": "a", "arguments": {}}]},             # AR truncation
            {"text": "<tool_call>[]</tool_call>", "gold": [], "structure": [], "render_failed": False},
            {"text": call, "gold": [], "structure": [["a", []]], "render_failed": False}]
    assert RP.decisions6(rows) == (2, 1, 2) and decisions(rows) == (2, 2, 1)
    assert RP.decisions6(rows[2:]) == decisions(rows[2:])
    # 3. AR|OSW: copy slots restricted to gold-width spans still accept gold; a wrong width rejects it
    n_ok = n_rej = n_ptr = 0
    for r, _ in os_rows("dev")[:60]:
        st, w = E.gold_struct(r), C.row_targets(r, tok)["widths"]
        if not X.gold_walk(X.ar_cn(r, tok, structure=st), r["target_ids"]):
            continue
        cn = X.ar_cn(r, tok, structure=st, widths=w)
        assert X.gold_walk(cn, r["target_ids"]), r["id"]
        n_ok += 1
        for c in cn.cn.cons.values():
            if isinstance(c, X.RC.SpanTrie):
                assert c.cands and len({len(ids) for _, ids in c.cands}) == 1, r["id"]
                try:                                           # no span of that width at all: CNFA has no live path
                    bad = X.ar_cn(r, tok, structure=st, widths={s: x + 1 for s, x in w.items()})
                    n_rej += not X.gold_walk(bad, r["target_ids"])
                except AssertionError:
                    n_rej += 1
                break
        # 4. gold-width pointer candidates: a subset that keeps a reachable gold value
        cands = C.row_cands(r, tok, C.prompt_layout(r, tok))
        gc = E.goldw_cands(r, cands, tok)
        for s, gv in C.row_targets(r, tok)["values"].items():
            assert gc[s]["values"] and set(map(repr, gc[s]["values"])) <= set(map(repr, cands[s]["values"])), (r["id"], s)
            assert all(len(x) == len(gc[s]["values"]) for x in gc[s].values() if isinstance(x, list)), (r["id"], s)
            if any(C.is_positive(cands[s]["kind"], v, gv) for v in cands[s]["values"]):
                assert any(C.is_positive(cands[s]["kind"], v, gv) for v in gc[s]["values"]), (r["id"], s)
                n_ptr += 1
    assert n_ok >= 30 and n_rej >= 10, (n_ok, n_rej)
    # 5. report: post-hoc quantities and the H6c-5 label
    ok_t = "<tool_call>[]</tool_call>"

    def mk(k, n=100):
        return {f"r{i}": {"id": f"r{i}", "exact": i < k, "text": ok_t if i < k else call, "gold": [], "cat": "x"}
                for i in range(n)}
    R = {"osw_m2": mk(72), "osw_ar6": mk(83), "os_ar6": mk(75), "os_m2": mk(44), "os_m2p": mk(57), "ar6": mk(50),
         "m2": mk(35), "m2p": mk(42), "m1_S2": mk(36), "m3": mk(48)}
    PH = RP.posthoc(R)
    assert abs(PH["H6c-3eq"]["point"] - 72 / 83) < 1e-12 and PH["H6c-3eq"]["verdict"] != "holds"
    assert PH["H6c-3str"]["verdict"] == "missing" and abs(PH["ptr|OS"]["point"] - 0.13) < 1e-12
    Q, _ = RP.h6c(R)
    assert abs(Q["H6c-3"]["point"] - 72 / 75) < 1e-12 and "width head + fill vs pointer" in Q["H6c-5"]["name"]
    assert RP.slot_kind({"enum": ["a"]}) == "enum" and RP.slot_kind({"type": "integer"}) == "number" and \
        RP.slot_kind({"type": "string"}) == "string" and RP.slot_kind({"type": "string", "format": "email"}) == "format"
    say(26, f"OK gold call order (heldout_clean_0028 exact in gold order, crossed in tool-list order; {len(sw)}/{n2} train "
            f"two-call rows are not in tool-list order), decisions6, AR|OSW accepts gold on {n_ok} dev OS rows and rejects "
            f"a wrong width on {n_rej}, gold-width pointer candidates keep gold ({n_ptr} slots), post-hoc quantities")


def check11(m2ptr_heads, m3_ckpt):
    """(after training) M3 and M2-ptr on 20 dev rows: violations == [] for every output that is not a failed call."""
    import r6_eval as E
    if not (m2ptr_heads and m3_ckpt):
        say(11, "SKIP (needs --m2ptr-heads and --m3-ckpt of the trained heads)")
        return
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        w = E.main(["--split", "dev", "--limit", "20", "--arms", "m2ptr,m3,os_m2p,os_m3", "--tag", "c11", "--no-log",
                    "--out-dir", d, "--m2ptr-heads", m2ptr_heads, "--m3-ckpt", m3_ckpt])
        bad, failed = [], Counter()
        for n, p in w.items():
            for x in json.load(open(p))["rows"]:
                failed[n] += x["violations"] == ["parse"]
                if x["violations"] and x["violations"] != ["parse"]:
                    bad.append((n, x["id"], x["violations"]))
    assert not bad, bad
    say(11, f"OK no violations (failed calls from empty candidate lists: {dict(failed)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", default="0,1,2,3,4,5,6,7,8,9,10,12,13,14,15,16,17,21,22,23,24,25,26,11")
    ap.add_argument("--equiv-rows", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--m2ptr-heads", default="", help="check 11 (after training)")
    ap.add_argument("--m3-ckpt", default="", help="check 11 (after training)")
    ap.add_argument("--m2-heads", default="", help="check 12 part 2 (after head training)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(SCRATCH, exist_ok=True)
    fns = {0: check0, 1: check1, 2: check2, 3: check3, 4: check4, 5: check5, 6: check6, 7: check7, 9: check9,
           10: lambda: check10(a.equiv_rows, a.threads), 12: lambda: check12(a.m2_heads), 14: check14, 15: check15, 16: check16, 17: check17,
           8: check8, 11: lambda: check11(a.m2ptr_heads, a.m3_ckpt), 13: check13, 21: check21, 22: check22, 23: check23,
           24: lambda: check24(a.equiv_rows), 25: check25, 26: check26}
    t0 = time.time()
    for n in [int(x) for x in a.checks.split(",") if x]:
        t = time.time()
        fns[n]()
        print(f"[check {n}] {time.time() - t:.0f}s", flush=True)
    print(f"ALL REQUESTED CHECKS PASSED ({a.checks}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
