"""Round 7 self-checks (r7_design.md 6.2).  Check numbers are the design's.  This file holds the checks of the shared
layer r7_common.py; the checks owned by r7_decode / r7_eval / r7_train / r7_report / r7_bench (9, 11-18, 21-24 and the
Row7 part of 19) are added to `CHECKS` by those files' implementers.

CPU only.  No model runs on heldout_fresh4 (checks 13 and 19 read its rows and build grammars: data only; check 13 also
hashes and copies the jsonl into scratch to test the guard) and no model runs on heldout_fresh3 (check 13 passes its
path to the guard; check 22 builds synthetic ids).  Scratch output goes to /private/tmp/claude-501/r7b/ only.

usage: test_r7.py [--checks 2,3,5,10,20,7,19,4,6,1,8,24,26,16,9,11,13,14,18,21,22,25,17,15,23,12 (default: all of this file)] [--threads 4] [--train-rows 0]
                  [--equiv-rows 0] [--m4-ckpt P --m5-ckpt P --m5f-heads P]
  1  joint forward (r5_diff8_s4000 contig, r4_diff8_pad_s2739 pad; 8 heldout_clean rows): feats_from_h ==
     C.row_feats(C.prefill_states) within 3e-5 (the states the heads read); every prompt-position state within 1e-4
     (mean < 1e-6; the design's 3e-5 holds at 1 and 4 threads, not at 8); fill_exact_t1 == its definition
  2  canonical blocks on train_r3, r5_aug, dev, hc, hf, fresh2: decode(seg_canon ids) == render_calls(tool-list order)
     + IM_END, slot widths == C.row_targets, calls unchanged as a set, at most 2 calls / distinct tools; reordered
     counts; PAD block == grammar_pad.target_block(canonical calls) minus EOS
  3  candidate widths on dev, hc, hf, fresh2: cand_width(gold value) == gold width for every gold slot (the one
     exception class, a gold integral float written "x.0", is pinned: 1 dev slot, 0 held out); every enum / copy
     pointer candidate has a width in C.slot_widths(g, uid)
  4  skeletons: on EVERY row of train_r3 / dev / hc / hf / fresh2 the M4 (contig) and the M5 (PAD) skeleton of the gold
     structure in tool-list order equals the training canvas, and filled with the gold value tokens it decodes to the
     gold call; with one-hot oracle logits the pinned Viterbi returns the gold text on every in-language row (tool-list
     order: all five splits; gold order, for the frozen fills: dev, hc, hf, fresh2); PAD-language rows == OS rows
  5  PAD grammar on dev: C.slot_widths(gp, uid) == [max_len] for every slot; admissible set == the contig grammar's;
     no split has a literal slot without enum (boolean / const)
  6  parameter counts 995,861 / 659,971 and totals <= +2%; save_r7 / load_r7 round trip (head class, flags, tensors,
     order, layout); C.load_r6 refuses an M4 file and loads an M5 file; no overwrite; wrong head for an arm refused
  7  batches (sampler draws, both layouts): masked positions are value positions only, literals and EOS visible, no
     tail, block == canonical view, rows without a slot unmasked, t1 masks every value position; tok_loss == a hand
     computation, exact flags, an all-refusal batch gives 0 and back-propagates; PadSampler leaves the main stream
     untouched
  8  gamma: feats_from_h values identical for gamma 1 and 0.1; d L_head / d h and a trunk parameter's gradient at
     gamma 0.1 == 0.1 x the ones at gamma 1
 10  ptr_widths: marg == top for a one-hot pointer; top skips an infeasible candidate; marg sums mass per width; empty
     or infeasible candidate list -> width-head fallback; empty feasible set -> None; no slots -> empty; with an
     untrained SchemaHead7 on dev rows every chosen width is feasible and builds a skeleton
 19  call order (shared-layer part): ORDER; enum_structures emits tool-list order; is_reordered 7 / 7 / 6 / 7 on hc /
     hf / fresh2 / fresh4; training canvas of reordered rows == decode skeleton in tool-list order and != gold order;
     the OS row set is the same in both orders on hc, hf, fresh4 (fresh4: 178 of 186, data only)
 20  round-7 head: new terms off == round-6 functions bit for bit; a round-6 head through the installed wrappers is
     unchanged; the round-6 width readout cannot count and its enum scorer cannot see the query, the round-7 ones
     can; hand-set gates on m tokens -> argmax width m (1..16); gradients reach w_eq and cnt through
     r6_train_heads.row_loss; C.load_head refuses a round-7 state dict
 16  trainers on CPU into a scratch directory (r7_train.py, r7_train_heads.py; about 5 min): backward_split == the two
     separate trunk gradients; M4 and M5 30 joint steps at B 2 (--smoke --limit-train 64 --eval-limit 8): finite
     losses, head trunk gradient > 0 at every log step and token trunk gradient > 0 at one, the checkpoint reloads
     through load_r7 with the design's parameter counts, the trunk moved away from its init, the reloaded checkpoint
     reproduces the logged LH / LT / FX / PX; a second run refuses to overwrite; a 3-step pilot writes strict JSON
     once and no checkpoint; M5F smoke feature cache + 6 head steps, 733,715 parameters on the r4 trunk; nothing is
     written to ckpt/, progress.log or results.jsonl.  (The r7_eval decode of a smoke checkpoint is r7_eval's check.)
 24  the frozen rules of r7_selection_rule.md 2-4 as pure functions, one case per branch: pilot_diverged (a / b / c,
     the 0.5 boundaries), decide_gamma (the 0.03 boundary, strict LH, one or both diverged), gamma_procedure (1e-4,
     5e-5, not trained), extension_needed7 (0.02 boundary, one negative dev set), select7 (ties: earlier checkpoint,
     then first knob; complete candidate sets); provenance of rule inputs; r7_train.main modes in a scratch directory
     (decision files written once; full-run, pilot and replicate-seed guards fire before any load); and the r7_train
     clause of check 13: freeze_guard on copies (writable file, hash missing, wrong name, missing, edited jsonl)
  9  pinned fill == pointer: on 50 dev rows with random logits a fill that can only write the pointer's values returns
     M4P's text (design 2.7; no model)
 11  PoE with a flat pointer == the Viterbi output, with a one-hot pointer == the pointer's value; K2: canvas 1 is M4's,
     the score rule, a tie keeps M4, a single candidate width == M4, s* is an enumerable slot (never the e-mail slot),
     log masses stay finite 200 logits below the top (width_logmass); M5-2F == M5 on oracle logits and keeps forward
     1's slot lengths whatever forward 2 says (no model)
 12  reference equivalence: r7_eval (r7_common imported, Row7) reproduces the round-6 dev texts of m2, m3 and AR6 on
     heldout_fresh, by --split and by --rows-file (--equiv-rows N: the first N rows)
 13  guards of r7_eval / r7_bench / r7_guarded: fresh4 (split name, file name, path, link, sha256) is refused unless a
     read-only file named r7_prereg.md carries the hash in its '## 6. sha256' block (tested in a temporary directory;
     the real r7_prereg.md is only looked at: "today" = refused until it is frozen); fresh3 refused always; --reach on
     fresh4 passes (data only) and returns the frozen composition.  (r7_train's clause is in check 24.)
     check13_bypass: another letter case, cut / reordered / renamed copies (content guard; no train or dev row is hit),
     a second --rows-file of the bench, and a checkpoint the frozen prereg does not hash are all refused before a
     model is loaded (the loaders are replaced by a function that raises)
 14  no overwrite: r7_eval refuses an existing eval file, r7_report an existing --out / --json (bench: check 23)
 15  every round-7 arm on 20 dev rows through r7_eval.main: no violation of the AR's copy + range language outside
     failed calls, fill forwards <= 1 (<= 2 for K2 / 2F, 0 for pointer arms), row and summary fields, M4P's text ==
     r6_train_heads.head_decode's on the M4 head.  --m4-ckpt / --m5-ckpt / --m5f-heads: a trained or smoke-trained
     checkpoint (the r7_eval clause of check 16); default: untrained heads on earlier trunks, written to scratch
 17  per-trunk forward memo: a canvas an M4 arm shares with the frozen r5 fill has two entries, (m4, canvas) and
     (r5, canvas), with different log-probs
 18  controls (no model): the gold string is among the gold-width candidates of every OS copy-string slot of hc + hf;
     goldw_str touches copy-string slots only; osws_unif == prod 1 / n_s; an osws plan given the gold widths of all
     slots == the osw plan
 19  (Row7 part) the arm registry: gold-structure arms in the order their trunk was trained on, head arms in tool-list
     order, the arms outside the convention are exactly m2, m5f, x_m3_pad (+ _oco); heldout_clean_0028 through Row7
     with the frozen r5 trunk: exact in gold order, crossed in tool-list order
 21  same oracle: on every OS row of hc + hf the slots the AR|OSW automaton restricts == the copy-string slots of
     goldw_str (read off the automaton), every restricted trie holds spans of the gold width only; it accepts the gold
     block and rejects a wrong width
 22  report rules on synthetic vectors: A* once on all rows (the call-row bar uses it also when the other AR is
     stronger there), integer point verdict, four-way labels, Holm per row set, floor and below-floor flag, claim
     table, both decision tables, lift rule, V, stratified pooled bootstrap (fresh3's at / on rows dropped by full
     id); every section of a report written from files carries the always-refuse line
 23  r7_bench on 3 heldout_clean rows (CPU, 1 rep, scratch): the six factories reproduce r7_eval's texts and forward
     counts, AR chunks == the eval's chunks[1:], the summary holds S1 / S2 / S3, strict JSON, no overwrite,
     r7_report.speed reads the file
 25  gold isolation (not in the design's list): every non-oracle arm decodes a row whose gold fields raise on access;
     an oracle arm's output does not change when the gold values are replaced by others that keep exactly its claimed
     oracle (structure / + copy-string token widths / + all token widths / call order), and such a replacement does
     move an arm with a larger oracle
 26  the chain helpers (not in the design's list; no model): r7_select.py on synthetic dev files applies the extension
     rule once and every selection through r7_train.main (after a rerun only the rerun's checkpoints are candidates;
     ties; an untrained arm is null); r7_make_prereg.py fills the template with no placeholder left, pastes the rule
     and the design word for word, the fresh4 guard refuses the file until it is read-only and named r7_prereg.md,
     verify catches an edited file, the addendum is refused once a seed's fresh4 eval exists
"""
import argparse
import os
import random
import tempfile
import time
from collections import Counter
from types import SimpleNamespace

import torch

import data as D
import constrained as CD
import r4_decode as R4
import r6_common as C
import r7_common as K
from common import HERE
from diffusion import EOS_ID, MASK_ID, PAD_ID, ladder_parameters
from r3_decode import _finish

SCRATCH = "/private/tmp/claude-501/r7b"
tok = D.Tokenizer()
_ROWS, _MEMO = {}, {}


def rows_of(split):
    if split not in _ROWS:
        _ROWS[split] = C.load_rows(split, tok)
    return _ROWS[split]


def say(n, msg):
    print(f"[check {n}] {msg}", flush=True)


def raises(fn, exc=(AssertionError, RuntimeError)):
    try:
        fn()
    except exc as e:
        return str(e) or type(e).__name__
    return None


def gold_vals(r):
    return {(c["name"], k): v for c in r["calls"] for k, v in (c.get("arguments") or {}).items()}


def canon_struct(r):
    return C.canonical(C.gold_structure(r["calls"], r["tools"]), r["tools"])


def onehot(seq):
    lp = torch.full((len(seq), CD.get_vocab(tok).V), float("-inf"))
    lp[torch.arange(len(seq)), torch.tensor(seq)] = 0.0
    return lp


def rand_feats(lay, gen, d=768):
    """Head inputs of the right shapes without a model."""
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    return {"h_last": r(d), "q": r(lay["q_last"] - lay["q_first"] + 1, d), "q_first": lay["q_first"],
            "anchors": {k: r(d) for k in lay["anchors"]}}


def joint(arm):
    """(model, rows, batch, h) of one joint forward at the arm's init on 8 heldout_clean rows (2 reordered, 1 refusal)."""
    if arm not in _MEMO:
        model = K.load_r7(os.path.join(HERE, K.INIT[arm]))[0]
        hc = rows_of("heldout_clean")
        ro = [r for r in hc if K.is_reordered(r)][:2]
        rows = ro + [r for r in hc if not r["calls"]][:1] + [r for r in hc if r["calls"] and not K.is_reordered(r)][:5]
        b = K.skel_batch(rows, tok, torch.Generator().manual_seed(1), K.LAYOUT[arm], "cpu")
        with torch.no_grad():
            h = K.trunk_hidden(model, b)
        _MEMO[arm] = (model, rows, b, h)
    return _MEMO[arm]


# ----------------------------------------------------------------------------- 1
def check1():
    from r6_train_heads import Prep
    prep = Prep(tok)
    for arm in ("m4", "m5"):
        model, rows, b, h = joint(arm)
        worst = wf = mean = 0.0
        fs = K.feats_from_h(h, b.plen, [prep(v) for v in b.rows])
        for i, r in enumerate(rows):
            _, h_all = C.prefill_states(model, r)
            assert h_all.shape[1] == b.plen[i]
            d = (h[i, :b.plen[i]] - h_all[0]).abs()
            worst, mean = max(worst, float(d.max())), max(mean, float(d.mean()))
            ref = C.row_feats(h_all, C.prompt_layout(r, tok))
            wf = max(wf, float((fs[i]["h_last"] - ref["h_last"]).abs().max()), float((fs[i]["q"] - ref["q"]).abs().max()),
                     max(float((fs[i]["anchors"][k] - ref["anchors"][k]).abs().max()) for k in ref["anchors"]))
            assert fs[i]["q_first"] == ref["q_first"] and list(fs[i]["anchors"]) == list(ref["anchors"])
        # the states the heads and the pointer read: the design's 3e-5.  All prompt positions: 1e-4, because one schema
        # position with |h| 1.3 differs by 1.1e-5 .. 3.2e-5 depending on the thread count (float order; mean 6e-8)
        assert wf < 3e-5 and worst < 1e-4 and mean < 1e-6, (arm, worst, wf, mean)
        # fill_exact_t1 == its definition (t = 1 batch of the slot rows, tok_loss row values)
        fx = K.fill_exact_t1(model, rows, tok, K.LAYOUT[arm], "cpu")
        slot = [r for r in rows if gold_vals(r)]
        bt = K.skel_batch(slot, tok, None, K.LAYOUT[arm], "cpu", t1=True)
        with torch.no_grad():
            _, info = K.tok_loss(model, K.trunk_hidden(model, bt), bt)
        assert fx["n"] == len(slot) == 7 and fx["skipped"] == 0 and fx["n_reordered"] == 2 and fx["n_same"] == 5
        assert abs(fx["lt"] - float(info["row_ce"].mean())) < 1e-4 and fx["fx"] == sum(info["exact"].tolist()) / len(slot)
        assert [p["id"] for p in fx["rows"]] == [r["id"] for r in slot] and not model.training
        say(1, f"{arm} ({K.INIT[arm]}): joint-forward prompt states == prefill_states, max |diff| {worst:.1e} "
               f"(mean {mean:.0e}; head inputs {wf:.1e}) on {len(rows)} rows, T {h.shape[1]}; fill_exact_t1 at init: LT {fx['lt']:.3f} FX {fx['fx']:.3f} "
               f"(reordered n={fx['n_reordered']} LT {fx['lt_reordered']:.2f}; same order n={fx['n_same']} LT {fx['lt_same']:.2f})")
    say(1, "OK")


# ----------------------------------------------------------------------------- 2
def check2():
    counts = {}
    for s in ("train_r3", "r5_aug", "dev", "heldout_clean", "heldout_fresh", "heldout_fresh2"):
        rows = rows_of(s)
        n_ro = n_pad = n_long = 0
        step = max(1, len(rows) // 200)
        for i, r in enumerate(rows):
            assert r["seg_ok"] and len(r["calls"]) <= 2 and len({c["name"] for c in r["calls"]}) == len(r["calls"]), r["id"]
            v = K.seg_canon(r, tok)
            st, vals = canon_struct(r), gold_vals(r)
            text = C.render_calls(st, vals)[1] + D.IM_END
            assert tok.decode(v["seg_ids"]) == text == v["target"] and v["target_ids"] == tok.encode(text), r["id"]
            assert v["seg_len"] == len(v["seg_ids"]) + 1 == len(v["seg_isval"]) + 1
            assert [c["name"] for c in v["calls"]] == [t for t, _ in st] and D.calls_match(v["calls"], r["calls"])
            ro = K.is_reordered(r)
            n_ro += ro
            assert (v is r) == (not ro) and K.seg_canon(r, tok) is v
            if ro:
                assert len(r["calls"]) == 2 and v["seg_ids"] != r["seg_ids"] and v["id"] == r["id"]
                w = C.row_targets(v, tok)["widths"]
                assert w == C.row_targets(r, tok)["widths"] and sum(v["seg_isval"]) == sum(w.values()), r["id"]
            if ro or i % step == 0:                              # PAD block: every reordered row + ~200 others
                pv = K.pad_canon(r, tok)
                assert pv is v
                if not pv["pad_ok"]:
                    continue
                n_pad += 1
                gp = K.grammar_pad(r, tok)
                assert pv["pad_ids"] + [EOS_ID] == gp.target_block(pv["calls"]), r["id"]
                assert [(w, k) for _, w, k, _ in pv["pad_slots"]] == \
                    [(gp.slots[C.uid_of(st, r["tools"], sl)]["max_len"], C.row_targets(r, tok)["widths"][sl]) for sl in C.slots_of(st)]
        if s in ("train_r3", "r5_aug"):
            n_long = sum(not K.pad_canon(r, tok)["pad_ok"] for r in rows)
        counts[s] = (n_ro, n_long)
        say(2, f"{s}: {len(rows)} rows, canonical block == tool-list render on all; reordered {n_ro}; PAD block == "
               f"target_block on {n_pad} rows" + (f"; not PAD-renderable {n_long}" if n_long else ""))
    # design 2.3 / 3.2 numbers
    assert counts["train_r3"] == (1119, 64) and counts["r5_aug"] == (1528, 14), counts
    assert [counts[s][0] for s in ("heldout_clean", "heldout_fresh", "heldout_fresh2")] == [7, 7, 6]
    say(2, "OK (train_r3 1119 reordered / 64 not PAD-renderable, r5_aug 1528 / 14: the design's counts)")


# ----------------------------------------------------------------------------- 3
def check3():
    import r6_decode as X
    for s in ("dev", "heldout_clean", "heldout_fresh", "heldout_fresh2"):
        n = Counter()
        for r in rows_of(s):
            tools = r["tools"]
            gw = C.row_targets(r, tok)["widths"]
            for sl, v in gold_vals(r).items():
                sch = C._schema(tools, *sl)
                # the one exception: a gold integral float in a number slot is written "70.0" by the target and 70 by
                # C.number_value / C.render_calls (what a pointer arm outputs; D.calls_match treats them as equal)
                x0 = isinstance(v, float) and v.is_integer() and sch.get("type") == "number"
                assert (K.cand_width(v, sch, tok) == gw[sl]) != x0, (r["id"], sl, v)
                n["gold slots"] += 1
                n["gold 'x.0' numbers (width differs)"] += x0
            g = X.grammar(r, tok)
            cands = C.row_cands(r, tok, C.prompt_layout(r, tok))
            pos = C.row_targets(r, tok, cands)["pos"]
            for sl, c in cands.items():
                sch = C._schema(tools, *sl)
                uid = ((sl[0],), sl[0], C.tool_keys(next(t for t in tools if t["name"] == sl[0]))[0].index(sl[1]))
                feas, ws = C.slot_widths(g, uid), K.cand_widths(c, sch, tok)
                kind = g.slots[uid]["kind"]
                assert ws == [len(tok.encode(K.value_text(v, sch))) for v in c["values"]]
                if kind in ("copy", "literal"):
                    assert set(ws) <= set(feas) and (kind != "literal" or set(ws) == set(feas)), (r["id"], sl)
                    n[kind + " cands"] += len(ws)
                else:
                    n[f"{kind} cands"] += len(ws)
                    n[f"{kind} cands outside F_s"] += sum(w not in feas for w in ws)
                if sl in pos and pos[sl]:
                    n["reachable gold slots"] += 1
                    n["first positive candidate has the gold width"] += ws[pos[sl][0]] == gw[sl]
        assert n["gold 'x.0' numbers (width differs)"] == (1 if s == "dev" else 0), s
        say(3, f"{s}: " + ", ".join(f"{k} {v}" for k, v in n.items()))
    say(3, "OK cand_width(gold value) == gold width on every gold slot (but 1 dev slot with a gold '50.0'); enum / copy "
           "candidate widths are feasible")


# ----------------------------------------------------------------------------- 4
def check4(train_rows):
    import r6_decode as X
    import r6_eval as E
    for s in ("dev", "heldout_clean", "heldout_fresh", "heldout_fresh2", "train_r3"):
        rows = rows_of(s)
        if s == "train_r3" and train_rows:
            rows = rows[::max(1, len(rows) // train_rows)]
        n = Counter()
        t0 = time.time()
        for r in rows:
            tools, vals = r["tools"], gold_vals(r)
            st = canon_struct(r)
            text = C.render_calls(st, vals)[1]
            assert D.calls_match(D.parse_call(text), r["calls"]), r["id"]
            widths = C.row_targets(r, tok)["widths"]
            v, g, gp = K.pad_canon(r, tok), X.grammar(r, tok), K.grammar_pad(r, tok)
            # ---- M4: contiguous skeleton == training canvas; gold value tokens in the MASKs decode to the gold call
            c4 = C.skeleton(g, st, widths, 0)[0].tolist()
            assert c4 == [-1 if iv else t for t, iv in zip(v["seg_ids"], v["seg_isval"])] + [EOS_ID], r["id"]
            assert tok.decode(_finish(v["seg_ids"] + [EOS_ID])) == text
            n["m4 skeleton"] += 1
            # ---- M5: PAD skeleton == PAD training canvas
            if v["pad_ok"]:
                sk = K.pad_skeleton(gp, st, tools)
                assert sk is not None and sk[0].tolist() == [-1 if i >= 0 else t for t, i in zip(v["pad_ids"], v["pad_slot"])] + [EOS_ID], r["id"]
                assert [w for _, _, w in sk[2]] == [w for _, w, _, _ in v["pad_slots"]]
                assert tok.decode(_finish(v["pad_ids"] + [EOS_ID])) == text
                n["m5 skeleton"] += 1
            if not r["calls"]:
                continue
            # ---- oracle logits -> pinned Viterbi, tool-list order (M4 / M5) and gold order (frozen fills)
            inl = g.accepts(v["seg_ids"])
            n["call rows"] += 1
            n["in language (contig, tool-list)"] += inl
            inp = v["pad_ok"] and gp.accepts(v["pad_ids"])
            n["in language (pad, tool-list)"] += inp
            assert inl == inp or not v["pad_ok"], (r["id"], inl, inp)
            cases = []
            if inl:
                cases.append((g, st, widths, v["seg_ids"] + [EOS_ID], text))
            if inp:
                cases.append((gp, st, K.pad_widths(gp, st, tools), v["pad_ids"] + [EOS_ID], text))
            if s != "train_r3":
                assert inl == (E.os_member(r, tok, "canonical") is not None) == (E.os_member(r, tok, "gold") is not None), r["id"]
                sg = C.gold_structure(r["calls"], tools)
                tg = C.render_calls(sg, vals)[1]
                if inl:
                    cases.append((g, sg, widths, r["seg_ids"] + [EOS_ID], tg))
                    cases.append((gp, sg, K.pad_widths(gp, sg, tools), gp.target_block(r["calls"]), tg))
                    n["gold-order oracles"] += 2
            for gg, ss, ww, block, want in cases:
                d = X.fill_decoder(gg, ss, ww, 0, tok)
                if not d.done:
                    assert len(d.requests()[0]) == len(block), r["id"]
                    d.update([onehot(block)])
                assert d.result()[1] == want and d.forwards <= 1, (r["id"], d.result()[1])
                n["oracle fills"] += 1
        say(4, f"{s}: {len(rows)} rows in {time.time() - t0:.0f}s: " + ", ".join(f"{k} {v}" for k, v in n.items()))
        assert n["m4 skeleton"] == len(rows)
        if s in ("heldout_clean", "heldout_fresh"):
            assert n["in language (contig, tool-list)"] == n["in language (pad, tool-list)"] and n["m5 skeleton"] == len(rows)
    assert R4.get_grammar4.__module__ == "r4_decode"
    say(4, "OK skeleton == training canvas on every row; oracle fills return the gold text; PAD-language rows == OS rows")


# ----------------------------------------------------------------------------- 5
def check5():
    import r6_decode as X
    kinds = Counter()
    for r in rows_of("dev"):
        g, gp = X.grammar(r, tok), K.grammar_pad(r, tok)
        assert set(g.slots) == set(gp.slots)
        for uid, info in gp.slots.items():
            ws = C.slot_widths(gp, uid)
            assert ws == ([info["max_len"]] if C.slot_widths(g, uid) else []), (r["id"], uid, ws)
            assert info["max_len"] == (6 if info["kind"].startswith("num") else 16 if info["kind"] in ("copy", "str_free")
                                       else max(len(x[1]) for x in info["cands"]))
            kinds[info["kind"]] += 1
        assert C.admissible_from_grammar(gp) == C.admissible_from_grammar(g) == C.admissible_fast(r["tools"], g.q, tok)
    seen = 0
    for s in ("train_r3", "r5_aug", "dev", "heldout_clean", "heldout_fresh", "heldout_fresh2", "heldout_fresh4"):
        for env in {C.env_key(r["tools"]): r["tools"] for r in rows_of(s)}.values():
            for t in env:
                for k in C.tool_keys(t)[0]:
                    sch = C._schema(env, t["name"], k)
                    assert CD._literal_values(sch) is None or "enum" in sch, (s, t["name"], k)
                    seen += 1
    say(5, f"OK PAD slot_widths == [max_len] on all slots of {len(rows_of('dev'))} dev grammars {dict(kinds)}; same "
           f"admissible set as the contig grammar; no boolean / const slot in {seen} (split, tool, key) schemas")


# ----------------------------------------------------------------------------- 6
def check6():
    os.makedirs(SCRATCH, exist_ok=True)
    n6 = sum(p.numel() for p in C.SchemaHead(widths=True, values=True).parameters())
    assert n6 == 930323 and K.HEAD_M4 == n6 + 256 * 256 + 2 and K.LIMIT == 53197944
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        for arm, total in (("m4", 53150709), ("m5", 52814819)):
            model = joint(arm)[0] if arm in _MEMO else K.load_r7(os.path.join(HERE, K.INIT[arm]))[0]
            head = K.make_head(arm)
            head.set_prior([0, 1, 1, 2])
            n = K.param_counts(model, head)
            assert n == {"trunk": K.TRUNK_PARAMS, "head": K.HEAD_PARAMS[arm], "total": total, "rel": total / K.TRUNK_PARAMS - 1}
            assert n["total"] <= 1.02 * K.TRUNK_PARAMS and n["total"] <= K.LIMIT
            path = os.path.join(d, f"r7_{arm}_s1.pt")
            K.save_r7(path, model, head, arm, {"smoke": True}, 1)
            assert "overwrite" in raises(lambda: K.save_r7(path, model, head, arm, {}, 1))
            other = K.make_head("m5" if arm == "m4" else "m4")
            assert raises(lambda: K.save_r7(path + "x", model, other, arm, {}, 1)) and not os.path.exists(path + "x")
            m2, h2, lh, info = K.load_r7(path)
            assert type(h2) is (K.SchemaHead7 if arm == "m4" else C.SchemaHead) and lh is None
            assert (h2.cfg["widths"], h2.cfg["values"]) == ((True, True) if arm == "m4" else (False, False))
            assert all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), h2.state_dict().values()))
            assert info["round"] == 7 and info["arm"] == arm and info["order"] == "canonical" == K.ORDER[arm] \
                and info["layout"] == K.LAYOUT[arm] and info["step"] == 1 and info["params"] == n and info["args"] == {"smoke": True}
            p1, p2 = ladder_parameters(model, 8), ladder_parameters(m2, 8)
            assert len(p1) == len(p2) and all(torch.equal(a, b) for a, b in zip(p1, p2))
            if arm == "m4":
                err = raises(lambda: C.load_r6(path))
                assert err and "cnt" in err and "w_eq.weight" in err, err
            else:
                _, h6, _, _ = C.load_r6(path)
                assert type(h6) is C.SchemaHead and all(torch.equal(a, b) for a, b in zip(head.state_dict().values(), h6.state_dict().values()))
            say(6, f"{arm}: head {n['head']:,} + trunk {n['trunk']:,} = {n['total']:,} (+{n['rel']:.3%} <= +2%); save_r7 / load_r7 "
                   f"round trip ({type(h2).__name__}, order {info['order']}, layout {info['layout']}); C.load_r6 "
                   + ("refuses it (strict keys)" if arm == "m4" else "loads it") + "; no overwrite; wrong head refused")
        hp = os.path.join(d, "r7_m5f_heads_s1.pt")                     # heads-only file (M5F = the round-6 M2 head recipe)
        C.save_heads(hp, C.SchemaHead(widths=True), {}, 1, K.INIT["m5"])
        _, h, lh, info = K.load_r7(hp)
        assert sum(p.numel() for p in h.parameters()) == K.HEAD_PARAMS["m5f"] and lh is not None and info["trunk"] == K.INIT["m5"]
    say(6, "OK (a heads-only file on the frozen r4 trunk loads with 733,715 head parameters and the trunk's LenHead)")


# ----------------------------------------------------------------------------- 7
def check7():
    train, aug = rows_of("train_r3"), rows_of("r5_aug")
    s4, s5 = C.Sampler(train, aug, 0), K.PadSampler(train, aug, 0, tok)
    gen = torch.Generator().manual_seed(0)
    n = Counter()
    for it in range(400):
        ra, rb = s4.draw(8), s5.draw(8)
        for a, b in zip(ra, rb):
            assert K.pad_canon(b, tok)["pad_ok"] and (a is b or not K.pad_canon(a, tok)["pad_ok"])
            n["replaced"] += a is not b
        if it >= 20:
            continue
        for layout, rows in (("contig", ra), ("pad", rb)):
            for t1 in (False, True):
                b = K.skel_batch(rows, tok, gen, layout, "cpu", t1=t1)
                assert b.ids.shape[1] % 64 == 0 and b.attn.shape == (8, 1, b.ids.shape[1], b.ids.shape[1])
                for i, v in enumerate(b.rows):
                    blk, isv = (v["seg_ids"], v["seg_isval"]) if layout == "contig" else (v["pad_ids"], [x >= 0 for x in v["pad_slot"]])
                    p, e = b.plen[i], b.plen[i] + len(blk)
                    assert b.ids[i, p:e].tolist() == blk and int(b.ids[i, e]) == EOS_ID and b.isval[i, p:e].tolist() == isv
                    assert int(b.valid[i].sum()) == e + 1 and not bool(b.isval[i, :p].any()) and not bool(b.isval[i, e:].any())
                    assert bool((b.ids[i, e + 1:] == PAD_ID).all())                    # no tail inside the valid part
                    m = b.masked[i]
                    assert not bool((m & ~b.isval[i]).any())                             # masked => value position
                    assert bool((b.noisy[i][m] == MASK_ID).all()) and bool((b.noisy[i][~m] == b.ids[i][~m]).all())
                    assert bool(m.any()) == any(isv), v["id"]                            # a slot row has a masked position
                    assert not t1 or bool((m == b.isval[i]).all())
                    assert not bool(b.attn[i, 0, :p, p:].any()) and bool(b.attn[i, 0, p:e + 1, p:e + 1].all())   # prompt never sees the block
                    n[f"{layout} rows"] += not t1
                    n[f"{layout} rows without a slot"] += (not t1) and not any(isv)
                    n[f"{layout} fully masked (t=1 draw)"] += (not t1) and any(isv) and bool((m == b.isval[i]).all())
    assert s5.main.rng.getstate() == s4.rng.getstate() and s5.replaced == n["replaced"] > 0
    assert R4.get_grammar4.__module__ == "r4_decode", "skel_batch must not leave r5_train's get_grammar4 behind"
    say(7, ", ".join(f"{k} {v}" for k, v in n.items()))
    # tok_loss against a hand computation (fake unembed = identity on a V-dim state)
    V = 512
    b = K.skel_batch([r for r in rows_of("dev") if gold_vals(r)][:3] + [r for r in rows_of("dev") if not r["calls"]][:1],
                     tok, gen, "contig", "cpu")
    b.ids = b.ids % V
    h = torch.randn(4, b.ids.shape[1], V, generator=gen)
    bi = b.masked[1].nonzero().flatten()
    h[1, bi - 1] = -20.0
    h[1, bi - 1, b.ids[1, bi]] = 20.0                                                     # row 1: every masked target right
    h.requires_grad_(True)
    fake = SimpleNamespace(unembed=lambda x: x)
    L, info = K.tok_loss(fake, h, b)
    want = []
    for i in range(4):
        ps = b.masked[i].nonzero().flatten().tolist()
        if ps:
            want.append(sum(float(-torch.log_softmax(h[i, p - 1].detach(), -1)[b.ids[i, p]]) for p in ps) / len(ps))
    assert len(want) == 3 and info["has"].tolist() == [True, True, True, False]
    assert abs(float(L.detach()) - sum(want) / 3) < 1e-4 and torch.allclose(info["row_ce"][:3], torch.tensor(want), atol=1e-4)
    assert info["exact"].tolist() == [False, True, False, False] and float(info["row_ce"][3]) == 0.0
    L.backward()
    assert bool(torch.isfinite(h.grad).all()) and float(h.grad[3].abs().sum()) == 0.0 and float(h.grad[0].abs().sum()) > 0
    # all-refusal batch
    b0 = K.skel_batch([r for r in rows_of("dev") if not r["calls"]][:4], tok, gen, "pad", "cpu")
    h0 = torch.randn(4, b0.ids.shape[1], 8, requires_grad=True)
    L0, i0 = K.tok_loss(None, h0, b0)
    L0.backward()
    assert not bool(b0.masked.any()) and float(L0.detach()) == 0.0 and not bool(i0["has"].any()) and float(h0.grad.abs().sum()) == 0.0
    say(7, "OK masked positions are value positions only, literals / EOS visible, no tail, t1 masks all values; tok_loss == "
           "hand computation; all-refusal batch -> 0 with a finite (zero) gradient; PadSampler leaves the main stream untouched")


# ----------------------------------------------------------------------------- 8
def check8():
    from r6_train_heads import Prep, row_loss, batch_loss
    model, rows, b, h = joint("m4")
    prep = Prep(tok)
    preps = [prep(v) for v in b.rows]
    torch.manual_seed(0)
    head = K.make_head("m4")
    hd = h.clone().requires_grad_(True)
    fs, gr = {}, {}
    for gamma in (1.0, 0.1):
        fs[gamma] = K.feats_from_h(hd, b.plen, preps, gamma)
        loss = batch_loss([row_loss(head, f, v, p) for f, v, p in zip(fs[gamma], b.rows, preps)])[0]
        gr[gamma] = torch.autograd.grad(loss, hd)[0]
    for a, c in zip(fs[1.0], fs[0.1]):
        assert torch.equal(a["h_last"], c["h_last"]) and torch.equal(a["q"], c["q"]) \
            and all(torch.equal(a["anchors"][k], c["anchors"][k]) for k in a["anchors"])
    assert float(gr[1.0].abs().max()) > 0 and torch.allclose(gr[0.1], 0.1 * gr[1.0], rtol=1e-4, atol=1e-12)
    # the same through the trunk, on 2 rows and one early trunk parameter
    b2 = K.skel_batch(rows[:2], tok, torch.Generator().manual_seed(2), "contig", "cpu")
    p2 = [prep(v) for v in b2.rows]
    w = ladder_parameters(model, 8)[-1]
    gw = {}
    for gamma in (1.0, 0.1):
        f2 = K.feats_from_h(K.trunk_hidden(model, b2), b2.plen, p2, gamma)
        loss = batch_loss([row_loss(head, f, v, p) for f, v, p in zip(f2, b2.rows, p2)])[0]
        gw[gamma] = torch.autograd.grad(loss, w)[0]
    assert float(gw[1.0].abs().max()) > 0 and torch.allclose(gw[0.1], 0.1 * gw[1.0], rtol=1e-3, atol=1e-10)
    say(8, f"OK feats identical for gamma 1 / 0.1; dL_head/dh ratio 0.1 (|g| {float(gr[1.0].norm()):.3g}); trunk parameter "
           f"gradient ratio {float(gw[0.1].norm() / gw[1.0].norm()):.4f}")


# ----------------------------------------------------------------------------- 10
def check10():
    import r6_decode as X
    feas = list(range(1, 17))
    assert K.width_mass(torch.tensor([1.0, 0.9, 0.9, 5.0]), [1, 2, 2, 17], feas).keys() == {1, 2}
    m = K.width_mass(torch.tensor([1.0, 0.9, 0.9, 5.0]), [1, 2, 2, 17], feas)
    assert abs(sum(m.values()) - 1) < 1e-6 and m[2] > m[1] and K.width_mass(torch.zeros(1), [17], feas) == {}
    # a real grammar: one dev row with a free-string slot
    r = next(r for r in rows_of("dev") if any(X.grammar(r, tok).slots[C.uid_of(canon_struct(r), r["tools"], s)]["kind"] == "copy"
                                              for s in C.slots_of(canon_struct(r))))
    g, st, tools = X.grammar(r, tok), canon_struct(r), r["tools"]
    s = next(s for s in C.slots_of(st) if g.slots[C.uid_of(st, tools, s)]["kind"] == "copy")
    sch = C._schema(tools, *s)
    long_ = " ".join(["word"] * 40)
    assert K.cand_width(long_, sch, tok) > 16
    wl = torch.zeros(1, 16)
    wl[0, 2] = 1.0                                                                          # width head prefers 3

    def run(values, scores, wsrc):
        cands = {s: {"kind": "span", "values": values, "occ": [[(0, 0)]] * len(values)}}
        return K.ptr_widths(g, st, tools, [s], cands, [torch.tensor(scores)], wl, tok, wsrc)
    one, two = "a", "alpha beta gamma"
    w1, w2 = K.cand_width(one, sch, tok), K.cand_width(two, sch, tok)
    assert w1 != w2
    for wsrc in ("top", "marg"):                                                            # one-hot pointer: marg == top
        assert run([one, two, long_], [0.0, 50.0, 0.0], wsrc) == ({s: w2}, {s: two}, {s: "ptr"})
        assert run([long_, one], [9.0, 0.0], wsrc) == ({s: w1}, {s: one}, {s: "ptr"})      # the infeasible top is skipped
        assert run([], [], wsrc) == ({s: 3}, {s: None}, {s: "head"})                        # empty list -> width head
        assert run([long_], [1.0], wsrc) == ({s: 3}, {s: None}, {s: "head"})                # nothing feasible -> width head
        assert K.ptr_widths(g, st, tools, [], {}, None, None, tok, wsrc) == ({}, {}, {})
    two_b = "delta epsilon zeta"
    assert K.cand_width(two_b, sch, tok) == w2
    assert run([one, two, two_b], [1.0, 0.9, 0.9], "top")[0] == {s: w1}
    assert run([one, two, two_b], [1.0, 0.9, 0.9], "marg")[:2] == ({s: w2}, {s: two})       # mass 2 x .9 beats 1 x 1.0
    assert run([one, two], [0.0, 0.0], "top")[1] == {s: one}                                # ties -> first candidate
    uid = C.uid_of(st, tools, s)
    empty = SimpleNamespace(slots={uid: {"entry": [], "exits": [], "max_len": 16}}, tag=[], src=[], dst=[])
    assert C.slot_widths(empty, uid) == [] and \
        K.ptr_widths(empty, st, tools, [s], {s: {"kind": "span", "values": [one]}}, [torch.zeros(1)], wl, tok)[0] is None
    assert raises(lambda: run([one], [0.0], "best"))
    # untrained round-7 head on dev rows (random features): feasible widths, a buildable skeleton, top == M4P's choice
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    head = K.make_head("m4").eval()
    n = Counter()
    with torch.no_grad():
        for r in [r for r in rows_of("dev") if gold_vals(r)][:40]:
            lay = C.prompt_layout(r, tok)
            f, g, st, tools = rand_feats(lay, gen), X.grammar(r, tok), canon_struct(r), r["tools"]
            slots, cands = C.slots_of(st), C.row_cands(r, tok, lay)
            z = C.slot_z(head, f, head.context(f["h_last"]), slots)
            ps, wl = C.value_scores_row(head, f, z, slots, cands), C.width_logits_row(head, f, z)
            m4p = C.choose_values(ps, slots, cands)
            for wsrc in ("top", "marg"):
                widths, ptr, src = K.ptr_widths(g, st, tools, slots, cands, ps, wl, tok, wsrc)
                assert widths is not None and set(widths) == set(slots) == set(ptr) == set(src)
                for i, sl in enumerate(slots):
                    F_s = C.slot_widths(g, C.uid_of(st, tools, sl))
                    sch = C._schema(tools, *sl)
                    assert widths[sl] in F_s
                    if src[sl] == "ptr":
                        assert K.cand_width(ptr[sl], sch, tok) == widths[sl]
                        if wsrc == "top" and m4p[sl] is not None and K.cand_width(m4p[sl], sch, tok) in F_s:
                            assert ptr[sl] == m4p[sl]
                    else:
                        assert ptr[sl] is None and not any(w in F_s for w in K.cand_widths(cands[sl], sch, tok))
                    n[f"{wsrc} {src[sl]}"] += 1
                d = X.fill_decoder(g, st, widths, 0, tok)
                assert d.done or sum(t == MASK_ID for t in d.requests()[0]) <= sum(widths.values())
    say(10, f"OK ptr_widths rules on a real grammar; untrained head on 40 dev rows: {dict(n)}")


# ----------------------------------------------------------------------------- 19 (shared-layer part)
def check19():
    import r6_decode as X
    import r6_eval as E
    assert K.ORDER == {"m4": "canonical", "m5": "canonical", "r5": "gold", "r4pad": "gold"}
    for s in ("heldout_clean", "heldout_fresh"):                       # the decoder's structures are in tool-list order
        for tools in {C.env_key(r["tools"]): r["tools"] for r in rows_of(s)}.values():
            assert all(st == C.canonical(st, tools) for st in C.enum_structures(tools))
    want = {"heldout_clean": 7, "heldout_fresh": 7, "heldout_fresh2": 6, "heldout_fresh4": 7}
    f4 = ["heldout_fresh4_0030", "heldout_fresh4_0080", "heldout_fresh4_0179", "heldout_fresh4_0180", "heldout_fresh4_0228",
          "heldout_fresh4_0230", "heldout_fresh4_0278"]
    for s, k in want.items():
        rows = rows_of(s)
        ro = [r for r in rows if K.is_reordered(r)]
        assert len(ro) == k and all(len(r["calls"]) == 2 for r in ro) and sum(len(r["calls"]) == 2 for r in rows) == 18, (s, len(ro))
        assert sum(bool(r["calls"]) for r in rows) == 186
        if s == "heldout_fresh4":
            assert [r["id"][-4:] for r in ro] == [x[-4:] for x in f4], [r["id"] for r in ro]
            continue                                                   # fresh4: data only, no canvas needed
        for layout in ("contig", "pad"):
            b = K.skel_batch(ro, tok, None, layout, "cpu", t1=True)
            for i, r in enumerate(ro):
                g = X.grammar(r, tok) if layout == "contig" else K.grammar_pad(r, tok)
                w = C.row_targets(r, tok)["widths"]
                sk = lambda st: (C.skeleton(g, st, w, 0) if layout == "contig" else K.pad_skeleton(g, st, r["tools"]))[0]  # noqa: E731
                canvas = b.noisy[i, b.plen[i]:int(b.valid[i].sum())].tolist()
                dec = [MASK_ID if t < 0 else t for t in sk(canon_struct(r)).tolist()]
                gold = [MASK_ID if t < 0 else t for t in sk(C.gold_structure(r["calls"], r["tools"])).tolist()]
                assert canvas == dec and canvas != gold, (s, layout, r["id"])
    n_os = {}
    for s in ("heldout_clean", "heldout_fresh", "heldout_fresh4"):     # grammar + data only
        a = [E.os_member(r, tok, "gold") is not None for r in rows_of(s)]
        c = [E.os_member(r, tok, "canonical") is not None for r in rows_of(s)]
        assert a == c, s
        n_os[s] = sum(a)
    assert n_os["heldout_fresh4"] == 178, n_os
    say(19, f"OK ORDER; enum_structures in tool-list order; reordered two-call rows {want}; training canvas of reordered "
            f"rows == tool-list skeleton (!= gold-order skeleton), both layouts; OS rows identical in both orders {n_os}")


# ----------------------------------------------------------------------------- 20
def check20():
    from r6_train_heads import Prep, row_loss, batch_loss, evaluate
    K.assert_installed()
    assert C.value_scores_row._r6.__module__ == "r6_common" and C.width_logits_row._r6.__module__ == "r6_common"
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    h6, h7 = C.SchemaHead(widths=True, values=True), K.SchemaHead7()
    assert sum(p.numel() for p in h7.parameters()) == K.HEAD_M4 == 995861 and h7.cfg["head"] == "r7"
    assert set(h7.state_dict()) - set(h6.state_dict()) == {"cnt", "w_eq.weight"} and h7.cnt.tolist() == [0.0, -4.0]
    r = next(r for r in rows_of("dev") if any("enum" in C._schema(r["tools"], *s) for s in gold_vals(r)) and len(gold_vals(r)) >= 2)
    prep = Prep(tok)
    p = prep(r)
    f = rand_feats(p["lay"], gen)
    slots, cands = list(p["tgt"]["values"]), p["cands"]
    ie = [i for i, s in enumerate(slots) if cands[s]["kind"] == "enum"]
    with torch.no_grad():
        h7.load_state_dict(h6.state_dict(), strict=False)
        z = C.slot_z(h7, f, h7.context(f["h_last"]), slots)
        # (a) new terms off -> the round-6 functions, bit for bit; a round-6 head through the wrappers is unchanged
        h7.w_eq.weight.zero_()
        h7.cnt[1] = -1e9
        v6, w6 = K._R6_VALUE(h6, f, z, slots, cands), K._R6_WIDTH(h6, f, z)
        assert all(torch.equal(a, b) for a, b in zip(v6, C.value_scores_row(h7, f, z, slots, cands)))
        assert torch.equal(w6, C.width_logits_row(h7, f, z))
        assert all(torch.equal(a, b) for a, b in zip(v6, C.value_scores_row(h6, f, z, slots, cands)))
        assert torch.equal(w6, C.width_logits_row(h6, f, z))
        # (b) the round-6 width readout cannot count (query duplicated -> same logits); the round-7 one can
        h7.cnt[1] = 0.0
        f2 = dict(f, q=torch.cat([f["q"], f["q"]]))
        d6 = float((K._R6_WIDTH(h6, f, z) - K._R6_WIDTH(h6, f2, z)).abs().max())
        d7 = float((C.width_logits_row(h7, f, z) - C.width_logits_row(h7, f2, z)).abs().max())
        assert d6 < 1e-6 < 1e-2 < d7, (d6, d7)
        assert torch.allclose(K.soft_count(h7, f2, z), 2 * K.soft_count(h7, f, z), rtol=1e-5)
        # (c) the round-6 enum scorer has no path to the query; the round-7 one has
        torch.nn.init.normal_(h7.w_eq.weight, std=0.02)
        f3 = dict(f, q=torch.randn(f["q"].shape, generator=gen))
        e6 = max(float((K._R6_VALUE(h6, f, z, slots, cands)[i] - K._R6_VALUE(h6, f3, z, slots, cands)[i]).abs().max()) for i in ie)
        a7, b7 = C.value_scores_row(h7, f, z, slots, cands), C.value_scores_row(h7, f3, z, slots, cands)
        e7 = max(float((a7[i] - b7[i]).abs().max()) for i in ie)
        assert e6 == 0.0 and e7 > 1e-3, (e6, e7)
        assert all(torch.equal(a7[i], v6[i]) for i in range(len(slots)) if i not in ie)       # span / number scores untouched
        # (d) hand-set gates on m tokens -> argmax width m: tokens +q0 open the gate, tokens -q0 close it
        hc = K.SchemaHead7()
        hc.anc.bias.zero_(); hc.width.weight.zero_(); hc.width.bias.zero_()
        hc.cnt[0], hc.cnt[1] = 0.0, 5.0
        q0 = torch.randn(768, generator=gen)
        zc = torch.randn(1, 256, generator=gen)
        s = float(hc.w_q(zc) @ hc.anchor(q0)) / 16.0
        hc.w_q.weight.mul_(40.0 / s)                                                             # gate logit = +-40
        for m in range(1, 17):
            fq = {"q": torch.stack([q0] * m + [-q0] * (20 - m))}
            assert abs(float(K.soft_count(hc, fq, zc)) - m) < 1e-4
            assert int(C.width_logits_row(hc, fq, zc).argmax(-1)) + 1 == m, m
    # (e) gradients reach the new parameters through the round-6 loss; evaluate runs on the new head
    h7 = K.make_head("m4")
    loss, terms = batch_loss([row_loss(h7, f, r, p)])
    loss.backward()
    assert {"ncalls", "tools", "width", "value"} <= set(terms)
    assert float(h7.w_eq.weight.grad.abs().sum()) > 0 and float(h7.cnt.grad.abs().sum()) > 0
    rs = [x for x in rows_of("dev") if gold_vals(x)][:6]
    ev = evaluate(h7.eval(), ((x, rand_feats(prep(x)["lay"], gen)) for x in rs), prep, tok)
    assert ev["n"] == 6 and {"width_acc", "exact", "struct", "value", "width"} <= set(ev) and ev["violations"] == 0
    # (f) the strict round-6 loader refuses a round-7 head
    err = raises(lambda: C.load_head({"head_cfg": h7.cfg, "schema_head": h7.state_dict()}))
    assert err and "cnt" in err and "w_eq.weight" in err
    say(20, f"OK terms off == round 6 bit for bit; round-6 head unchanged through the wrappers; query duplicated: width "
            f"logits move {d6:.1e} (r6) vs {d7:.2f} (r7); query replaced: enum scores move {e6:.1f} (r6) vs {e7:.2f} (r7); "
            f"count argmax == m for m = 1..16; gradients reach w_eq / cnt; C.load_head refuses the r7 head")


CHECKS = {1: check1, 2: check2, 3: check3, 5: check5, 6: check6, 7: check7, 8: check8, 10: check10, 19: check19, 20: check20}


# ----------------------------------------------------------------------------- 16, 24 (r7_train.py, r7_train_heads.py)
def _appended(path, size):
    with open(path, "rb") as f:
        f.seek(size)
        return f.read().decode("utf-8", "replace")


def check16(steps=30):
    """Trainers end to end on CPU, scratch outputs only (--smoke --out-dir): M4 and M5 `steps` joint steps at B 2, an M4
    pilot, the M5F feature cache + head run.  The r7_eval decode of a smoke checkpoint is r7_eval's own check."""
    import r6_train_heads as H
    import r7_train as T
    import r7_train_heads as TH
    from common import RESULTS
    from diffusion import PROGRESS_LOG
    # backward_split == the two separate gradients, and leaves the gradient of the sum
    w, v = torch.nn.Parameter(torch.tensor([1.0, -2.0])), torch.nn.Parameter(torch.tensor([0.5]))
    f_tok, f_head = (lambda: (w ** 2).sum() * 3), (lambda: (w * torch.tensor([1.0, 4.0])).sum() * 0.1 + v.sum())
    nt, nh = T.backward_split(f_head(), f_tok(), [w])
    gt, gh = torch.autograd.grad(f_tok(), w)[0], torch.autograd.grad(f_head(), w)[0]
    assert abs(nt - float(gt.norm())) < 1e-6 and abs(nh - float(gh.norm())) < 1e-6 and torch.allclose(w.grad, gt + gh) \
        and float(v.grad) == 1.0
    logs = {p: os.path.getsize(p) for p in (PROGRESS_LOG, RESULTS)}
    ck_before = set(os.listdir(os.path.join(HERE, "ckpt")))
    hc, hf = rows_of("heldout_clean")[:8], rows_of("heldout_fresh")[:8]
    prep = H.Prep(tok)
    cpu = torch.device("cpu")
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        for arm, gamma in (("m4", "1.0"), ("m5", "0.1")):
            argv = ["--arm", arm, "--smoke", "--out-dir", d, "--device", "cpu", "--gamma", gamma, "--steps", str(steps),
                    "--save-steps", str(steps), "--batch", "2", "--log-every", str(max(1, steps // 3)), "--eval-every", "0",
                    "--eval-sets", "heldout_clean,heldout_fresh", "--eval-limit", "8", "--limit-train", "64", "--tag", "t16"]
            t = time.time()
            path = T.main(argv)[steps]
            dt = time.time() - t
            assert os.path.dirname(path) == d and os.path.basename(path) == f"r7_{arm}_s{steps}.pt"
            assert "overwrite" in raises(lambda: T.main(argv))                              # never overwrites a checkpoint
            sd = torch.load(path, map_location="cpu")
            model, head, lh, info = K.load_r7(path)
            total = {"m4": 53150709, "m5": 52814819}[arm]
            assert info["params"] == K.param_counts(model, head) and info["params"]["head"] == K.HEAD_PARAMS[arm] \
                and info["params"]["total"] == total <= K.LIMIT and lh is None
            assert type(head) is (K.SchemaHead7 if arm == "m4" else C.SchemaHead) and info["round"] == 7 and info["arm"] == arm \
                and info["order"] == "canonical" and info["layout"] == K.LAYOUT[arm] and info["step"] == steps
            assert sd["gamma"] == float(gamma) and sd["lr"] == 1e-4 and sd["seed"] == 0 and sd["init"] == K.INIT[arm] \
                and sd["init_sha8"] == C.sha8(os.path.join(HERE, K.INIT[arm])) and sd["args"]["gamma"] == float(gamma)
            # the trunk moved away from the init, the head away from its prior
            init = joint(arm)[0] if arm in _MEMO else K.load_r7(os.path.join(HERE, K.INIT[arm]))[0]
            p0, p1 = ladder_parameters(init, 8), ladder_parameters(model, 8)
            moved = [float((a - b).detach().abs().max()) for a, b in zip(p0, p1)]
            assert len(p0) == len(p1) and sum(m > 0 for m in moved) > 0.9 * len(moved), (arm, sum(m > 0 for m in moved), len(moved))
            fresh = K.make_head(arm)
            fresh.set_prior([len(r["calls"]) for r in C.Sampler(rows_of("train_r3")[:64], [], 0).train])
            assert not torch.equal(fresh.ncalls.bias, head.ncalls.bias)
            if arm == "m4":
                assert not torch.equal(head.cnt, fresh.cnt) and float(head.w_eq.weight.detach().abs().sum()) > 0
            # the logged curve: finite losses, both trunk gradient norms positive
            steps_log = [c for c in sd["curve"] if "gn_trunk_tok" in c]
            evs = [c for c in sd["curve"] if "eval_s" in c]
            assert len(steps_log) >= 3 and [c["step"] for c in evs] == [0, steps]
            for c in steps_log:
                assert all(map(T._fin, (c["L_head"], c["L_tok"], c["loss"], c["gn"]))) and c["gn_trunk_tok"] >= 0 and c["gn_trunk_head"] > 0, c
            assert max(c["gn_trunk_tok"] for c in steps_log) > 0            # 0 at a log step whose 2 rows have no value slot
            assert set(evs[0]["pilot"]) == {"LH", "LT", "FX", "PX"} and evs[0]["fill"]["n"] > 0
            # the reloaded checkpoint gives the monitoring numbers the trainer logged just before saving
            rec = T.measure(model, head, arm, {"heldout_clean": hc, "heldout_fresh": hf}, prep, tok, cpu, steps)
            for k in ("LH", "LT", "FX", "PX"):
                assert abs(rec["pilot"][k] - evs[-1]["pilot"][k]) < 2e-3, (arm, k, rec["pilot"][k], evs[-1]["pilot"][k])
            say(16, f"{arm}: {steps} CPU steps (B 2) in {dt:.0f}s, {steps_log[-1]['s_per_step']:.2f} s/step; checkpoint reloads with "
                    f"head {info['params']['head']:,}, total {total:,}; {sum(m > 0 for m in moved)}/{len(moved)} trunk tensors moved "
                    f"(max |diff| {max(moved):.1e}); trunk grad norms token {max(c['gn_trunk_tok'] for c in steps_log):.1f} head {steps_log[-1]['gn_trunk_head']:.1f}; "
                    f"reloaded LH {rec['pilot']['LH']:.3f} LT {rec['pilot']['LT']:.3f} FX {rec['pilot']['FX']:.3f} PX {rec['pilot']['PX']:.3f} == logged")
        # pilot mode: 3 steps, measured at 0 / 1 / 2 / 3, written once, strict JSON, verdict from the written values
        argv = ["--arm", "m4", "--smoke", "--out-dir", d, "--device", "cpu", "--pilot", "3", "--gamma", "0.1", "--batch", "2",
                "--log-every", "1", "--eval-limit", "12", "--limit-train", "64", "--tag", "t16"]
        res = T.main(argv)
        pj = os.path.join(d, "r7_pilot_m4_g0.1_lr0.0001.json")
        import json
        back = json.load(open(pj), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert back == json.loads(json.dumps(res)) and back["s"] == [0, 1, 2, 3] and back["finite"] and back["horizon"] == 4000
        assert all(len(back[k]) == 4 and all(x == round(x, 6) for x in back[k]) for k in ("LH", "LT", "FX", "PX"))
        assert back["diverged"] == T.pilot_diverged(back)
        assert sorted(f for f in os.listdir(d) if f.endswith(".pt")) == [f"r7_m4_s{steps}.pt", f"r7_m5_s{steps}.pt"]      # no pilot checkpoint
        assert "overwrite" in raises(lambda: T.main(argv))
        say(16, f"m4 pilot smoke: LH {back['LH']} LT {back['LT']} FX {back['FX']} PX {back['PX']} -> "
                f"{'DIVERGED' if back['diverged'] else 'stable'}; file written once, strict JSON")
        # M5F: feature cache of the frozen r4 trunk, then the round-6 M2 head recipe on it
        fp = TH.main(["--smoke", "--out-dir", d, "--make-feats", "--device", "cpu", "--limit", "24"])
        assert fp == os.path.join(d, "feats.pt") and "overwrite" in raises(lambda: TH.main(["--smoke", "--out-dir", d, "--make-feats", "--device", "cpu"]))
        cache = torch.load(fp, weights_only=False)
        assert cache["ckpt_sha8"] == C.sha8(os.path.join(HERE, K.INIT["m5"])) == "02d9b614" and len(cache["ids"]) == 120
        hp = TH.main(["--smoke", "--out-dir", d, "--steps", "6"])[6]
        assert H.TRUNK == "ckpt/r5_diff8_s4000.pt" and os.path.basename(hp) == "r7_m5f_heads_s6.pt"      # constant restored
        _, h5, lh, info = K.load_r7(hp)
        assert type(h5) is C.SchemaHead and (h5.cfg["widths"], h5.cfg["values"]) == (True, False) and lh is not None \
            and sum(p.numel() for p in h5.parameters()) == K.HEAD_PARAMS["m5f"] == 733715 and info["trunk"] == K.INIT["m5"]
        assert raises(lambda: TH.main(["--steps", "6"])) and raises(lambda: TH.main(["--smoke", "--out-dir", d, "--eval-sets", "heldout_fresh4"]))
        assert TH.feats_path() == os.path.join(HERE, "cache", "r6_feats_02d9b614.pt")
        say(16, "m5f: smoke feature cache (120 rows, r4 trunk sha8 02d9b614) + 6 head steps; heads-only checkpoint loads through "
                "load_r7 with 733,715 parameters on the r4 trunk; r6_train_heads.TRUNK restored")
    new = "".join(_appended(p, n) for p, n in logs.items())
    assert "r7:m4:t16" not in new and "r7:m5:t16" not in new and "r7_m5f" not in new and "r7_m4_t16" not in new, "a smoke run wrote to the shared logs"
    assert not [f for f in set(os.listdir(os.path.join(HERE, "ckpt"))) - ck_before if f.startswith("r7_")]
    say(16, "OK (nothing written to ckpt/, progress.log or results.jsonl)")


def check24():
    """The frozen rules as pure functions, one case per branch of r7_selection_rule.md 2-4, and the trainer's guards."""
    import json
    import shutil
    import r7_train as T
    P = lambda LH, LT, PX, FX=(0, 0, 0, 0.5), finite=True: {"s": [0, 100, 200, 300], "LH": list(LH), "LT": list(LT), "PX": list(PX),  # noqa: E731
                                                            "FX": list(FX), "finite": finite}
    ok = P([5, 4, 3.9, 3.8], [1, 0.5, 0.4, 0.4], [0, .3, .35, .4])
    # --- pilot_diverged: (a) non-finite, (b) LT alone, (c) the sum while the head decode does not improve
    assert not T.pilot_diverged(ok)
    assert T.pilot_diverged(dict(ok, finite=False)) and T.pilot_diverged(dict(ok, LT=[1, 0.5, None, 0.4])) \
        and T.pilot_diverged(dict(ok, LH=[5, 4, float("nan"), 3.8])) and T.pilot_diverged(dict(ok, LT=[1, 0.5], LH=[5, 4], PX=[0, .3], s=[0, 100]))
    assert not T.pilot_diverged(dict(ok, LT=[1, 0.2, 0.5, 0.7]))                       # final = min + 0.5 exactly: not (b)
    assert T.pilot_diverged(dict(ok, LT=[1, 0.2, 0.5, 0.700001]))                      # (b)
    c = P([5, 3.0, 3.2, 3.6], [1, 0.5, 0.4, 0.45], [0, .30, .32, .30])                 # sum ends 0.55 above its minimum
    assert T.pilot_diverged(c) and round(c["LT"][-1] - min(c["LT"]), 6) <= 0.5         # (c), and (b) did not fire
    assert not T.pilot_diverged(dict(c, PX=[0, .30, .32, .31]))                        # head decode still improving: overconfidence
    assert T.pilot_diverged(dict(c, PX=[0, .30, .32, .29]))
    assert not T.pilot_diverged(dict(c, LH=[5, 3.0, 3.2, 3.55]))                       # sum = min + 0.5 exactly: not (c)
    # --- decide_gamma
    div = dict(ok, finite=False)
    g = lambda fx, lh: P([5, 4, 3.9, lh], [1, 0.5, 0.4, 0.4], [0, .3, .35, .4], FX=[0, .1, .2, fx])  # noqa: E731
    assert T.decide_gamma(g(0.50, 3.0), g(0.53, 3.1)) == 1.0                           # FX exactly 0.03 below, LH lower
    assert T.decide_gamma(g(0.50, 3.0), g(0.530001, 3.1)) == 0.1                       # FX more than 0.03 below
    assert T.decide_gamma(g(0.60, 3.1), g(0.50, 3.1)) == 0.1                           # LH not strictly lower
    assert T.decide_gamma(g(0.60, 3.2), g(0.50, 3.1)) == 0.1
    assert T.decide_gamma(g(0.60, 3.0), g(0.50, 3.1)) == 1.0
    assert T.decide_gamma(div, ok) == 0.1 and T.decide_gamma(ok, div) == 1.0 and T.decide_gamma(div, div) is None
    # --- gamma_procedure (rule 3 steps 1-5)
    a10, a01, b10, b01 = (1.0, 1e-4), (0.1, 1e-4), (1.0, 5e-5), (0.1, 5e-5)
    assert T.gamma_procedure({a10: g(.6, 3.0), a01: g(.5, 3.1)}) == {"status": "chosen", "gamma": 1.0, "lr": 1e-4}
    assert T.gamma_procedure({a10: g(.6, 3.0), a01: g(.5, 3.1), b10: div, b01: div})["lr"] == 1e-4       # 5e-5 files are not read then
    assert T.gamma_procedure({a10: ok}) == {"status": "pilots_needed", "lr": 1e-4} == T.gamma_procedure({})
    assert T.gamma_procedure({a10: div, a01: ok}) == {"status": "chosen", "gamma": 0.1, "lr": 1e-4}
    assert T.gamma_procedure({a10: div, a01: div}) == {"status": "pilots_needed", "lr": 5e-5}
    assert T.gamma_procedure({a10: div, a01: div, b10: ok, b01: div}) == {"status": "chosen", "gamma": 1.0, "lr": 5e-5}
    assert T.gamma_procedure({a10: div, a01: div, b10: g(.4, 3.0), b01: g(.5, 2.9)}) == {"status": "chosen", "gamma": 0.1, "lr": 5e-5}
    assert T.gamma_procedure({a10: div, a01: div, b10: div, b01: div}) == {"status": "not_trained"}
    # --- extension_needed7
    E = lambda hc, hf: {"all": (hc + hf) / 2, "hc": hc, "hf": hf}  # noqa: E731
    assert T.extension_needed7(E(.50, .50), E(.54, .52))
    assert not T.extension_needed7(E(.50, .50), E(.52, .52))                           # exactly 0.02
    assert not T.extension_needed7(E(.50, .50), E(.57, .49))                           # mean +0.03, heldout_fresh negative
    assert not T.extension_needed7(E(.50, .50), E(.56, .50)) and not T.extension_needed7(E(.50, .50), E(.49, .57))
    # --- select7: criterion E, ties to the earlier checkpoint, then to the first knob; input order is irrelevant
    full = lambda e: [(f"s{s}_{k}", e.get(f"s{s}_{k}", 0.4)) for s in (4000, 2000, 3000) for k in ("marg", "top")]  # noqa: E731
    assert T.select7("m4", full({}))[0] == "s2000_top"
    assert [c[0] for c in T.select7("m4", full({}))[1]] == ["s2000_top", "s2000_marg", "s3000_top", "s3000_marg", "s4000_top", "s4000_marg"]
    assert T.select7("m4", full({"s2000_marg": .5, "s3000_top": .5}))[0] == "s2000_marg"
    assert T.select7("m4", full({"s3000_marg": .5, "s3000_top": .5, "s4000_top": .5}))[0] == "s3000_top"
    assert T.select7("m4", full({"s4000_marg": .5 + 1e-12, "s3000_marg": .5}))[0] == "s3000_marg"      # 9 decimals
    assert T.select7("m4", full({"s4000_marg": .51, "s3000_marg": .5}))[0] == "s4000_marg"
    assert T.select7("m5", [(f"s{s}_{k}", .3) for s in range(8000, 1000, -1000) for k in ("norm", "sum")])[0] == "s2000_sum"
    assert T.select7("m5f", [("s3000", .4), ("s1000", .4), ("s2000", .39)])[0] == "s1000"
    assert T.select7("m4p", [("s3000", .4), ("s4000", .4), ("s2000", .39)])[0] == "s3000"
    assert T.select7("m4k2", [("s3000_mean", .4), ("s3000_sum", .4)])[0] == "s3000_sum"
    assert raises(lambda: T.select7("m4", full({})[:5])) and raises(lambda: T.select7("m4", [("s2000_sum", .4)])) \
        and raises(lambda: T.select7("m5f", [("s1000_top", .4)])) and raises(lambda: T.select7("m5f", [("s1000", .4), ("s2000", .4)])) \
        and raises(lambda: T.select7("m4k2", [("s3000_sum", .4), ("s4000_mean", .4)])) and raises(lambda: T.select7("m4", full({}) + full({})))
    ref = T.m3_reference()
    assert not ref or abs(ref[4000]["heldout_clean"][1] - 0.6033) < 1e-3, ref.get(4000)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        # --- the modes through main, in a scratch directory (no model is loaded by any of these calls)
        def ev(name, split, k):
            p = os.path.join(d, name)
            json.dump({"summary": {"split": split}, "rows": [{"exact": i < k} for i in range(300)]}, open(p, "w"))
            return p
        f3, f4 = f"{ev('a_hc', 'heldout_clean', 150)},{ev('a_hf', 'heldout_fresh', 150)}", f"{ev('b_hc', 'heldout_clean', 165)},{ev('b_hf', 'heldout_fresh', 153)}"
        assert T.exact_parts(f4.split(",")) == {"all": 318 / 600, "hc": 0.55, "hf": 0.51}
        assert raises(lambda: T.exact_parts([f3.split(",")[0]] * 2))
        base = ["--smoke", "--out-dir", d]
        assert T.main(["--arm", "m5", *base, "--select", f"s3000_sum={f3}", f"s2000_norm={f3}", f"s4000_sum={f4}"]) == "s4000_sum"
        assert T.main(["--arm", "m5", *base, "--select", f"s3000_sum={f3}", f"s2000_norm={f3}"]) == "s2000_norm"
        assert raises(lambda: T.main(["--arm", "m4k2", *base, "--decide-gamma"]))                           # not a trained arm
        assert "missing" in raises(lambda: T.main(["--arm", "m4", *base, "--steps", "8000", "--device", "cpu"]))   # no gamma decision yet
        assert T.main(["--arm", "m4", *base, "--decide-extension", f3, f4]) is True
        assert json.load(open(os.path.join(d, "r7_extension_m4.json")))["rerun"] is True
        assert "overwrite" in raises(lambda: T.main(["--arm", "m4", *base, "--decide-extension", f3, f4]))   # applied once
        assert T.main(["--arm", "m5", *base, "--decide-extension", f4, f3]) is False
        assert T.main(["--arm", "m4", *base, "--decide-gamma"]) == {"status": "pilots_needed", "lr": 1e-4}
        for (gm, lr), p in {a10: div, a01: div}.items():
            json.dump(p, open(T.pilot_path(d, "m4", gm, lr), "w"))
        assert T.main(["--arm", "m4", *base, "--decide-gamma"]) == {"status": "pilots_needed", "lr": 5e-5}
        assert not os.path.exists(os.path.join(d, "r7_gamma_m4.json"))                                      # no file before the decision is final
        for (gm, lr), p in {b10: g(.6, 3.0), b01: g(.5, 3.1)}.items():
            json.dump(p, open(T.pilot_path(d, "m4", gm, lr), "w"))
        assert T.main(["--arm", "m4", *base, "--decide-gamma"]) == {"status": "chosen", "gamma": 1.0, "lr": 5e-5}
        dec = json.load(open(os.path.join(d, "r7_gamma_m4.json")))
        assert (dec["status"], dec["gamma"], dec["lr"]) == ("chosen", 1.0, 5e-5) and dec["pilots"]["g1_lr0.0001"]["diverged"] is True
        assert "overwrite" in raises(lambda: T.main(["--arm", "m4", *base, "--decide-gamma"]))
        # full-run guards, all before any row or model is loaded (not --smoke; --no-log and a scratch --out-dir)
        run = ["--arm", "m4", "--out-dir", d, "--no-log", "--device", "cpu"]
        assert "fixes gamma" in raises(lambda: T.main([*run, "--gamma", "0.1"]))                              # the gamma not chosen is never trained
        assert "fixes gamma" in raises(lambda: T.main([*run, "--lr", "1e-4"]))
        assert "fixed by" in raises(lambda: T.main([*run, "--batch", "4"])) and "fixed by" in raises(lambda: T.main([*run, "--steps", "5000"]))
        assert "fixed by" in raises(lambda: T.main([*run, "--seed", "3"])) and "fixed by" in raises(lambda: T.main([*run, "--limit-train", "8"]))
        assert "missing" in raises(lambda: T.main(["--arm", "m5", "--out-dir", d, "--no-log", "--device", "cpu"]))       # m5 has no decision
        os.remove(os.path.join(d, "r7_extension_m4.json"))
        assert "rule 4" in raises(lambda: T.main([*run, "--steps", "8000"]))
        import r7_train_heads as TH
        for bad in ("heldout_fresh4", "heldout_fresh3", "dev,heldout_fresh2", "dev,heldout_FRESH4", "Heldout_Fresh3", "dev"):
            assert "test set" in raises(lambda: T.main([*run, "--eval-sets", bad])), bad               # a full run: the default sets only
        for bad in ("heldout_fresh4", "dev,heldout_FRESH4", "Heldout_Fresh3", "heldout_FRESH2"):       # --smoke: before any load
            assert "test set" in raises(lambda: T.main(["--arm", "m4", *base, "--gamma", "1.0", "--device", "cpu", "--eval-sets", bad])), bad
            assert "test set" in raises(lambda: TH.main(["--smoke", "--out-dir", d, "--eval-sets", bad])), bad
        pil = ["--arm", "m5", "--out-dir", d, "--no-log", "--device", "cpu", "--pilot"]
        assert "pilot is" in raises(lambda: T.main([*pil, "200", "--gamma", "1.0"])) and "pilot is" in raises(lambda: T.main([*pil, "300", "--gamma", "0.5"]))
        assert "pilot is" in raises(lambda: T.main([*pil, "300", "--gamma", "1.0", "--lr", "2e-4"])) \
            and "pilot is" in raises(lambda: T.main([*pil, "300", "--gamma", "1.0", "--seed", "1"]))
        assert "5e-5 pilot" in raises(lambda: T.main([*pil, "300", "--gamma", "1.0", "--lr", "5e-5"]))        # no DIVERGED 1e-4 pilots of m5
        assert "--gamma" in raises(lambda: T.main([*pil, "300"]))
        assert "smoke" in raises(lambda: T.main(["--arm", "m4", "--smoke", "--decide-gamma"]))               # --smoke needs --out-dir
        # --- provenance: a rule input must be the r7_eval file of the arm, knob and checkpoint its label names
        def ev7(name, split, k, arm_, **kw):
            p = os.path.join(d, name)
            json.dump({"summary": {"kind": "r7_eval", "split": split, "arm": arm_, **kw}, "rows": [{"exact": i < k} for i in range(300)]}, open(p, "w"))
            return p
        p1 = ev7("p1", "heldout_clean", 150, "m4_top", m4_ckpt="ckpt/r7_m4_s3000.pt")
        assert T.provenance("m4", p1, 3000, "top") == "r7_m4_s3000.pt"
        assert raises(lambda: T.provenance("m4", p1, 4000, "top")) and raises(lambda: T.provenance("m4", p1, 3000, "marg")) \
            and raises(lambda: T.provenance("m5", p1, 3000, "sum")) and raises(lambda: T.provenance("m4p", p1, 3000, None))
        T.provenance("m4", ev7("p2", "heldout_fresh", 1, "m4", wsrc="marg", m4_ckpt="/x/ckpt/r7_m4x_s8000.pt"), 8000, "marg")
        p3 = ev7("p3", "heldout_fresh", 1, "m5f", m5f_heads="ckpt/r7_m5f_heads_s1000.pt")
        T.provenance("m5f", p3, 1000, None)
        assert raises(lambda: T.provenance("m4p", p3, 1000, None)) and raises(lambda: T.provenance("m4", f3.split(",")[0], 3000, "top"))
        real = ["--out-dir", d, "--no-log"]                                                                   # not --smoke: the checks are on
        E5 = lambda s, hc, hf, x="": ",".join(ev7(f"m5{x}_{s}_{sp[8:]}", sp, k, "m5_sum", m5_ckpt=f"ckpt/r7_m5{x}_s{s}.pt")  # noqa: E731
                                              for sp, k in (("heldout_clean", hc), ("heldout_fresh", hf)))
        e3, e4 = E5(3000, 150, 150), E5(4000, 160, 151)
        os.remove(os.path.join(d, "r7_extension_m5.json"))
        assert "not the r7_eval file" in raises(lambda: T.main(["--arm", "m5", *real, "--decide-extension", f3, f4]))
        assert "not the r7_eval file" in raises(lambda: T.main(["--arm", "m5", *real, "--decide-extension", e4, e3]))       # steps swapped
        assert "not the r7_eval file" in raises(lambda: T.main(["--arm", "m4", *real, "--decide-extension", e3, e4]))       # another arm's files
        assert "second extension" in raises(lambda: T.main(["--arm", "m5", *real, "--decide-extension", E5(3000, 1, 1, "x"), E5(4000, 9, 9, "x")]))
        assert T.main(["--arm", "m5", *real, "--decide-extension", e3, e4]) is False                           # +0.0183: no rerun
        assert "not the r7_eval file" in raises(lambda: T.main(["--arm", "m5", *real, "--select", f"s3000_norm={e3}"]))     # a sum file as norm
        assert "missing" in raises(lambda: T.main(["--arm", "m5", *real, "--select", f"s3000_sum={e3}", f"s4000_sum={e4}"]))  # incomplete set
        # rules 2 and 4 on a hand-typed list: the rerun's checkpoints after a rerun, the 4000-step run's without one, never a mix
        nm = lambda x, steps: [f"r7_m4{x}_s{n}.pt" for n in steps]  # noqa: E731
        T.same_run("m4", nm("", (2000, 3000, 4000)) * 2, {"rerun": False})
        T.same_run("m4p", nm("x", range(2000, 8001, 1000)), {"rerun": True})
        T.same_run("m4k2", nm("x", (6000,)) * 2, {"rerun": True}), T.same_run("m4k2", nm("", (3000,)), {"rerun": False})
        assert "other run" in raises(lambda: T.same_run("m4", nm("", (2000, 3000, 4000)), {"rerun": True}))           # the old run after a rerun
        assert "other run" in raises(lambda: T.same_run("m4", nm("x", (2000, 3000)) + nm("", (4000,)), {"rerun": True}))   # a mix
        assert "other run" in raises(lambda: T.same_run("m4", nm("x", (2000, 3000, 4000)), {"rerun": False}))
        assert "other run" in raises(lambda: T.same_run("m4k2", nm("", (3000,)), {"rerun": True}))
        assert raises(lambda: T.same_run("m4", nm("x", (2000, 3000, 4000)), {"rerun": True}))                         # the rerun's first three only
        S5 = lambda x: [f"s{n}_{k}=" + ",".join(ev7(f"m5{x}_{n}_{k}_{sp[8:]}", sp, 100 + n // 1000, f"m5_{k}", m5_ckpt=f"ckpt/r7_m5{x}_s{n}.pt")  # noqa: E731
                                                for sp in ("heldout_clean", "heldout_fresh")) for n in (2000, 3000, 4000) for k in ("sum", "norm")]
        assert T.main(["--arm", "m5", *real, "--select", *S5("")]) == "s4000_sum"                              # r7_extension_m5.json: no rerun
        assert "other run" in raises(lambda: T.main(["--arm", "m5", *real, "--select", *S5("x")]))
        os.rename(os.path.join(d, "r7_extension_m5.json"), os.path.join(d, "ext_m5.json"))
        assert "decided before the selection" in raises(lambda: T.main(["--arm", "m5", *real, "--select", *S5("")]))
        os.rename(os.path.join(d, "ext_m5.json"), os.path.join(d, "r7_extension_m5.json"))
        # a replicate seed follows the horizon of seed 0's selected run; --decide-gamma reads real pilot files only
        assert "replicate seed" in raises(lambda: T.main([*run, "--seed", "1"]))                               # no extension decision yet
        json.dump({"rerun": True}, open(os.path.join(d, "r7_extension_m4.json"), "w"))
        assert "replicate seed" in raises(lambda: T.main([*run, "--seed", "2"]))                               # 4000 after an 8000-step rerun
        assert "r7_primary.json" in raises(lambda: T.main([*run, "--seed", "2", "--steps", "8000"]))            # seeds come after the primary run
        json.dump(ok, open(T.pilot_path(d, "m5", 1.0, 1e-4), "w"))
        assert "is not a 300-step" in raises(lambda: T.main(["--arm", "m5", *real, "--decide-gamma"]))
        # --- freeze_guard on copies (never chmod the real files)
        T.freeze_guard()                                                                                      # the real files are frozen
        j, s, rule = os.path.join(d, "heldout_fresh4.jsonl"), os.path.join(d, "heldout_fresh4_src.py"), os.path.join(d, "r7_selection_rule.md")
        shutil.copyfile(T.FRESH4, j)
        open(s, "w").write("# src\n")

        def setup(rule_path=rule, text=None, modes=(0o444, 0o444, 0o444)):
            for p in (j, s, rule, rule_path):
                if os.path.exists(p):
                    os.chmod(p, 0o644)
            open(rule_path, "w").write(text if text is not None else f"{T.sha256(j)}\n{T.sha256(s)}\n")
            for p, m in zip((j, s, rule_path), modes):
                os.chmod(p, m)
            return lambda: T.freeze_guard(j, s, rule_path)

        refused = lambda fn: raises(fn, SystemExit) or ""  # noqa: E731
        assert T.sha256(j) == K.FRESH4_SHA and refused(setup()) == ""
        assert "writable" in refused(setup(modes=(0o644, 0o444, 0o444))) and "writable" in refused(setup(modes=(0o444, 0o644, 0o444))) \
            and "writable" in refused(setup(modes=(0o444, 0o444, 0o644)))
        assert "is not in" in refused(setup(text=f"{T.sha256(j)}\n")) and "is not in" in refused(setup(text=f"{T.sha256(s)}\n"))
        other = os.path.join(d, "r7_prereg_template.md")
        assert "not named" in refused(setup(rule_path=other))
        os.chmod(rule, 0o644); os.remove(rule)
        assert "missing" in refused(lambda: T.freeze_guard(j, s, rule))
        os.chmod(j, 0o644)
        open(j, "a").write("\n")                                                                              # an edited test set, even if the rule lists its hash
        assert "not the frozen file" in refused(setup())
    say(24, "OK pilot_diverged (a / b / c, the 0.5 boundaries), decide_gamma (the 0.03 boundary, strict LH, one or both diverged), "
            "gamma_procedure (1e-4, 5e-5, not trained), extension_needed7 (0.02 boundary, one negative dev set), select7 (ties: "
            "earlier checkpoint, then first knob; complete candidate sets only; same_run: the rerun's checkpoints iff a rerun, "
            "no mix); main: decision files written once, full-run and pilot guards fire before any load (test sets in any "
            "letter case, seeds only after r7_primary.json); freeze_guard (writable, hash missing, wrong name, missing, edited file)")


CHECKS.update({16: check16, 24: check24})



# ============================================================================ r7_decode / r7_eval / r7_report / r7_bench
# Design checks 9, 11-15, 17, 18, the Row7 part of 19, 21-23, and 25 (gold isolation: not in the design's list).
# Checks 12, 15, 17, 19 (Row7 part), 23 and 25 load models (CPU); none of them touches heldout_fresh3 / heldout_fresh4.
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

OPT = SimpleNamespace(equiv_rows=0, m4_ckpt="", m5_ckpt="", m5f_heads="")      # main() fills it from the command line
M2H, M2P, M3C = "ckpt/r6_m2_heads_s1000.pt", "ckpt/r6_m2ptr_s1000.pt", "ckpt/r6_m3_s4000.pt"
AR6, R2 = "ckpt/r6_ar6_s2000.pt", "ckpt/r2_ar8.pt"
R7_FILL = ["m4", "m4_top", "m4_marg", "m4w", "m4poe", "m5", "m5_sum", "m5_norm", "m5f", "x_m3_pad", "m5f_oco",
           "x_m3_pad_oco", "os_m4", "osh_m4", "osw_m4", "osws_m4", "osws_m2", "os_m5", "os_m5f", "os_m5f_canon"]   # <= 1 forward
R7_TWO = ["m4k2", "m4k2_sum", "m4k2_mean", "m5_2f", "os_m5_2f"]                                                  # <= 2
R7_ZERO = ["m4p", "m4p_pruned", "os_m4p", "osws_m4p", "osws_m3", "osws_m2p"]                                     # 0


def smoke7():
    """{--m4-ckpt, --m5-ckpt, --m5f-heads}: the checkpoints given on the command line, else smoke files in scratch:
    untrained heads on EARLIER trunks than the frozen fills (m4 = r5_diff8_s2000, m5 = r4_diff8_pad_s2000), so an M4 /
    M5 forward differs from the frozen r5 / r4 one (check 17), and untrained M2-recipe heads for M5F."""
    d = os.path.join(SCRATCH, "sm", "ck")
    os.makedirs(d, exist_ok=True)
    out = {}
    torch.manual_seed(0)
    for arm, trunk in (("m4", "ckpt/r5_diff8_s2000.pt"), ("m5", "ckpt/r4_diff8_pad_s2000.pt")):
        p = getattr(OPT, f"{arm}_ckpt") or os.path.join(d, f"r7_{arm}_smoke.pt")
        if not os.path.exists(p):
            head = K.make_head(arm)
            head.set_prior([0, 1, 1, 1, 2])
            K.save_r7(p, K.load_r7(os.path.join(HERE, trunk))[0], head, arm, {"smoke": True, "trunk_from": trunk}, 0)
        out[f"--{arm}-ckpt"] = p
    p = OPT.m5f_heads or os.path.join(d, "r7_m5f_heads_smoke.pt")
    if not os.path.exists(p):
        h = C.SchemaHead(widths=True)
        h.set_prior([0, 1, 1, 1, 2])
        C.save_heads(p, h, {"smoke": True}, 0, "ckpt/r4_diff8_pad_s2739.pt")
    out["--m5f-heads"] = p
    return out


def flat(d):
    return [x for kv in d.items() for x in kv]


def models7():
    """(args namespace, r7_eval model dict) with every trunk and head of the round-7 arm registry, loaded once."""
    import r6_eval as E
    import r7_eval as E7
    if "M7" not in _MEMO:
        ck = smoke7()
        a = argparse.Namespace(m4_ckpt=ck["--m4-ckpt"], m5_ckpt=ck["--m5-ckpt"], m5f_heads=ck["--m5f-heads"],
                               pad_ckpt="ckpt/r4_diff8_pad_s2739.pt", m1_ckpt="ckpt/r5_diff8_s4000.pt", m2_heads=M2H,
                               m2ptr_heads=M2P, m3_ckpt=M3C, ar_ckpt=R2, engram_mode="zero_masked", wsrc="top",
                               score="sum", k2="sum", tail=0, len_q=0.9, ar_cfg="copy_range", max_new=56,
                               os_order="gold", oracle_call_order=False)
        os.chdir(HERE)
        _MEMO["M7"] = (a, E7.load_models7(a, {"r5", "m2", "m2ptr", "m3", "ar", "m4", "m5", "r4pad", "m5f"}))
        assert E.sha256(os.path.join(HERE, a.m1_ckpt)) != E.sha256(a.m4_ckpt)
    return _MEMO["M7"]


def exits(fn):
    """The SystemExit message of fn(), or None."""
    return raises(fn, SystemExit)


def rand_lp(n, gen):
    return torch.log_softmax(torch.randn(n, CD.get_vocab(tok).V, generator=gen), -1)


def os_rows7(split, order="gold"):
    import r6_eval as E
    k = ("os", split, order)
    if k not in _MEMO:
        _MEMO[k] = [r for r in rows_of(split) if E.os_member(r, tok, order) is not None]
    return _MEMO[k]


# ----------------------------------------------------------------------------- 9
def check9():
    """Pinned fill == pointer (design 2.7): a fill that can only write the pointer's values returns M4P's text."""
    import r6_decode as X
    import r7_decode as Y
    gen = torch.Generator().manual_seed(9)
    torch.manual_seed(9)
    head = K.make_head("m4").eval()
    n = Counter()
    with torch.no_grad():
        for r in [r for r in rows_of("dev") if gold_vals(r)]:
            if n["rows"] == 50:
                break
            lay = C.prompt_layout(r, tok)
            f, g, st, tools = rand_feats(lay, gen), X.grammar(r, tok), canon_struct(r), r["tools"]
            cands, u = C.row_cands(r, tok, lay), head.context(f["h_last"])
            vals = X.ptr_values(head, f, u, st, cands)
            w = {s: None if v is None else K.cand_width(v, C._schema(tools, *s), tok) for s, v in vals.items()}
            if any(x is None or x not in C.slot_widths(g, C.uid_of(st, tools, s)) for s, x in w.items()):
                n["skipped: a pointer value with no width in F_s"] += 1
                continue
            d = Y.fill7(g, st, w, tok)
            if d.done:                                 # every slot forced by its width (one enum value of that width)
                n["no open position"] += 1
            else:
                Y.pin_values(d, vals, tools, tok).update([rand_lp(len(d.c), gen)])
            want = Y.m4_values(head, f, u, st, r, lay, tok, "m4p", cands=cands).result()[1]
            assert d.forwards <= 1 and d.result()[1] == want == X.ptr_decoder(st, vals, tok).result()[1], \
                (r["id"], d.result()[1], want)
            assert D.parse_call(want) is not None
            n["rows"] += 1
    assert n["rows"] == 50, n
    say(9, f"OK pinned fill == M4P text on 50 dev rows with random logits ({dict(n)})")


# ----------------------------------------------------------------------------- 11
def check11():
    """PoE with a flat pointer == Viterbi, PoE with a one-hot pointer == the pointer; K2 rules; M5-2F == M5 on oracle
    logits and keeps forward 1's slot lengths whatever forward 2 says.  No model."""
    import r6_decode as X
    import r7_decode as Y
    gen = torch.Generator().manual_seed(11)
    torch.manual_seed(11)
    head = K.make_head("m4").eval()
    n = Counter()
    with torch.no_grad():
        for r in [r for r in rows_of("dev") if gold_vals(r)][:60]:
            lay = C.prompt_layout(r, tok)
            f, g, st, tools = rand_feats(lay, gen), X.grammar(r, tok), canon_struct(r), r["tools"]
            cands, u = C.row_cands(r, tok, lay), head.context(f["h_last"])
            p = Y.plan_widths(head, f, u, g, st, tools, cands, tok, "ptr", "top")
            assert p.widths is not None and set(p.src.values()) <= {"ptr", "head"}
            d0 = Y.fill7(g, st, p.widths, tok)
            lp = rand_lp(len(d0.c), gen)
            if d0.done:
                n["no open position"] += 1
                continue
            d0.update([lp])
            # --- PoE
            flat_ = SimpleNamespace(**{**vars(p), "ps": [torch.zeros_like(x) for x in p.ps]})
            d1 = Y.fill7(g, st, p.widths, tok, Y.poe_post(flat_, tools, cands, tok))
            d1.update([lp])
            assert d1.tokens == d0.tokens, r["id"]
            hot = []
            for s, x in zip(p.slots, p.ps):
                h1 = torch.zeros_like(x)
                if p.src[s] == "ptr":
                    h1[next(i for i, v in enumerate(cands[s]["values"]) if v is p.ptr[s])] = 1e4
                hot.append(h1)
            d2 = Y.fill7(g, st, p.widths, tok, Y.poe_post(SimpleNamespace(**{**vars(p), "ps": hot}), tools, cands, tok))
            d2.update([lp])
            got = Y.slot_tokens(d2)
            for s in p.slots:
                enum = g.slots[C.uid_of(st, tools, s)]["cands"] is not None
                if p.src[s] == "ptr" and enum:
                    assert got[s] == Y.value_ids(p.ptr[s], C._schema(tools, *s), tok), (r["id"], s)
                    n["poe slots moved to the pointer"] += got[s] != Y.slot_tokens(d0)[s]
                else:
                    assert got[s] == Y.slot_tokens(d0)[s], (r["id"], s)
            assert d2.forwards == 1 and R4.violations(d2.result()[1], tools, lay["query"], C.OPTS_CR, tok) == []
            # --- K2
            alt = Y.k2_alt(p, g, tools, cands, tok)
            dk = Y.m4_fill(p, g, tools, cands, tok, "m4k2", "sum")
            if alt is None:
                assert isinstance(dk, Y.Shot7) and dk.canvas() == Y.fill7(g, st, p.widths, tok).canvas()
                n["k2 == m4 (no second width)"] += 1
            else:
                s, w2, m, v2 = alt
                assert isinstance(dk, Y.K2) and w2 != p.widths[s] and w2 in C.slot_widths(g, C.uid_of(st, tools, s))
                assert K.cand_width(v2, C._schema(tools, *s), tok) == w2 and abs(sum(math.exp(x) for x in m.values()) - 1) < 1e-5
                assert g.slots[C.uid_of(st, tools, s)]["cands"] is not None      # s* is an enumerable slot (design 2.7)
                a_, b_ = dk.shots
                assert a_.canvas() == Y.fill7(g, st, p.widths, tok).canvas() and b_.plan.widths == {**p.widths, s: w2}
                lps = []
                while not dk.done:
                    req = dk.requests()
                    assert len(req) == 1
                    lps.append(lp if len(req[0]) == len(lp) else rand_lp(len(req[0]), gen))
                    dk.update([lps[-1]])
                assert a_.tokens == d0.tokens                      # canvas 1 is M4's canvas
                sc = [a_.score() + m[p.widths[s]], b_.score() + m[w2]]
                assert dk.scores() == sc and dk.best() is (a_ if sc[0] >= sc[1] else b_)
                assert dk.result() == dk.best().result() and dk.forwards == a_.forwards + b_.forwards <= 2
                km = Y.K2([a_, b_], dk.logm, True, s, dk.ws)
                assert km.scores() == [a_.score(True) + dk.logm[0], b_.score(True) + dk.logm[1]]
                assert Y.K2([a_, a_], [0.0, 0.0], False, s, dk.ws).best() is a_          # a tie keeps M4's canvas
                n["k2 with two canvases"] += 1
                n["k2 picked the second width"] += dk.best() is b_
                # pointer scores 200 logits apart: a float32 width mass is exactly 0.0, its log must stay finite
                far = SimpleNamespace(**{**vars(p), "ps": [torch.arange(len(x), dtype=torch.float) * -200.0 for x in p.ps]})
                df = Y.m4_fill(far, g, tools, cands, tok, "m4k2")
                assert isinstance(df, Y.K2) and all(math.isfinite(x) for x in df.logm), (r["id"], df.logm)
                i_ = far.slots.index(df.slot)
                mass = K.width_mass(far.ps[i_], K.cand_widths(cands[df.slot], C._schema(tools, *df.slot), tok),
                                    C.slot_widths(g, C.uid_of(st, tools, df.slot)))
                n["k2 canvases whose width mass is 0.0 in float32"] += min(mass[w] for w in df.ws) == 0.0
            # K2 with a single candidate width == M4
            one = {s: {k: [x[i] for i, w in enumerate(K.cand_widths(cands[s], C._schema(tools, *s), tok)) if w == p.widths[s]]
                       if isinstance(x, list) else x for k, x in cands[s].items()} if p.src.get(s) == "ptr" else cands[s]
                   for s in cands}
            p1 = Y.plan_widths(head, f, u, g, st, tools, one, tok, "ptr", "top")
            assert Y.k2_alt(p1, g, tools, one, tok) is None and isinstance(Y.m4_fill(p1, g, tools, one, tok, "m4k2"), Y.Shot7)
            n["rows"] += 1
    assert n["rows"] >= 40 and n["k2 with two canvases"] >= 10 and n["poe slots moved to the pointer"] >= 5, n
    assert n["k2 canvases whose width mass is 0.0 in float32"] >= 5, n
    lm, t2 = K.width_logmass(torch.tensor([0.0, -200.0]), [1, 2], [1, 2]), torch.tensor([0.3, -1.0, 2.0, 0.5])
    assert K.width_mass(torch.tensor([0.0, -200.0]), [1, 2], [1, 2]) == {1: 1.0, 2: 0.0} and lm[1] == 0.0 and abs(lm[2] + 200) < 1e-4
    assert K.width_logmass(t2, [1, 2, 3, 2], [1, 3]).keys() == {1, 3} and K.width_logmass(t2, [1, 2], []) == {}
    assert all(abs(math.exp(v) - K.width_mass(t2, [4, 2, 4, 9], [2, 4, 9])[w]) < 1e-6 for w, v in K.width_logmass(t2, [4, 2, 4, 9], [2, 4, 9]).items())
    # an e-mail slot (str_free: the fill writes a free string) is never s*, however flat its pointer is
    r = next(r for r in rows_of("heldout_clean") if r["id"] == "heldout_clean_0252")
    lay = C.prompt_layout(r, tok)
    with torch.no_grad():
        f, g, st, tools = rand_feats(lay, gen), X.grammar(r, tok), canon_struct(r), r["tools"]
        cands = C.row_cands(r, tok, lay)
        p = Y.plan_widths(head, f, head.context(f["h_last"]), g, st, tools, cands, tok, "ptr", "top")
    em = ("create_contact", "email")
    assert p.src[em] == "ptr" and g.slots[C.uid_of(st, tools, em)]["kind"] == "str_free" and g.slots[C.uid_of(st, tools, em)]["cands"] is None
    flat_ = []
    for s_, x in zip(p.slots, p.ps):                       # every other slot one-hot on its value, the e-mail slot flat:
        h1 = torch.zeros_like(x)                           # the e-mail slot has the smallest top width mass
        if s_ != em and p.src[s_] == "ptr":
            h1[next(i for i, v in enumerate(cands[s_]["values"]) if v is p.ptr[s_])] = 50.0
        flat_.append(h1)
    pe = SimpleNamespace(**{**vars(p), "ps": flat_})
    we = K.width_mass(flat_[p.slots.index(em)], K.cand_widths(cands[em], C._schema(tools, *em), tok), C.slot_widths(g, C.uid_of(st, tools, em)))
    alt = Y.k2_alt(pe, g, tools, cands, tok)
    assert len(we) >= 2 and max(we.values()) < 0.9 and (alt is None or (alt[0] != em and max(alt[2].values()) > math.log(0.99))), (we, alt)
    # --- M5-2F
    for r in [r for r in os_rows7("heldout_clean", "canonical") if gold_vals(r)][:60]:
        v, gp, st, tools = K.pad_canon(r, tok), K.grammar_pad(r, tok), canon_struct(r), r["tools"]
        if not v["pad_ok"]:
            continue
        block, want = v["pad_ids"] + [EOS_ID], C.render_calls(st, gold_vals(r))[1]
        for score in ("sum", "norm"):
            d1, d2 = Y.m5_decoder(gp, st, tools, tok, score), Y.m5_decoder(gp, st, tools, tok, score, two=True)
            for d in (d1, d2):
                while not d.done:
                    assert len(d.requests()[0]) == len(block)
                    d.update([onehot(block)])
            assert d1.result()[1] == d2.result()[1] == want and d1.forwards <= 1 and d2.forwards <= 2, (r["id"], score)
        d3 = Y.m5_decoder(gp, st, tools, tok, two=True)              # forward 2 is random: the lengths of forward 1 stay
        if not d3.done:
            d3.update([onehot(block)])
            if not d3.done:
                assert sum(t == PAD_ID for t in d3.requests()[0]) == sum(w - d3.k[uid] for uid, _, w in d3.spans) > 0
                d3.update([rand_lp(len(block), gen)])
                n["2f second forwards"] += 1
            assert all(sum(t != PAD_ID for t in d3.tokens[s:s + w]) == d3.k[uid] for uid, s, w in d3.spans), r["id"]
            assert {s: len(x) for s, x in Y.slot_tokens(d3).items()} == {s: len(x) for s, x in Y.slot_tokens(d1).items()}
        n["2f rows"] += 1
    assert n["2f rows"] >= 40 and n["2f second forwards"] >= 20, n
    say(11, f"OK PoE (flat pointer == Viterbi, one-hot pointer == the pointer's value), K2 (canvas 1 == M4, score rule, "
            f"single width == M4, s* is an enumerable slot and never the e-mail slot, log masses finite where the float32 mass "
            f"is 0.0), M5-2F == M5 on oracle logits and keeps forward 1's lengths: {dict(n)}")


# ----------------------------------------------------------------------------- 12
def check12():
    """Reference equivalence: r7_eval (r7_common imported, Row7) reproduces the texts of the existing round-6 dev files
    of m2, m3 and AR6 on heldout_fresh, by --split and by --rows-file (--equiv-rows N: the first N rows; 0 = all 300)."""
    import r7_eval as E7
    from common import DATA
    ref = {"m2": "eval_r6_r6d_m2_s1000_t0_heldout_fresh_m2.json", "m3": "eval_r6_r6d_m3_4k_s4000_heldout_fresh_m3.json",
           "ar6": "eval_r6d_ar6_4k_s2000_heldout_fresh_copy_range_SNone.json"}
    n, th = OPT.equiv_rows, torch.get_num_threads()
    try:
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            for how in (["--split", "heldout_fresh"], ["--rows-file", os.path.join(DATA, "heldout_fresh.jsonl")]):
                base = how + ["--tag", how[0][2:5], "--no-log", "--out-dir", d] + (["--limit", str(n)] if n else [])
                w = E7.main(base + ["--arms", "m2,m3", "--m2-heads", M2H, "--m3-ckpt", M3C, "--threads", str(th)])
                w.update(E7.main(base + ["--arms", "ar", "--ar-ckpt", AR6, "--ar-name", "ar6", "--threads", "1"]))
                for name, f in ref.items():
                    want = {x["id"]: x["text"] for x in json.load(open(os.path.join(HERE, f)))["rows"]}
                    got = json.load(open(w[name]))
                    assert got["summary"]["kind"] == "r7_eval" and len(got["rows"]) == (n or 300), name
                    bad = [x["id"] for x in got["rows"] if x["text"] != want[x["id"]]]
                    assert not bad, (how[0], name, bad[:5])
    finally:
        torch.set_num_threads(th)
    say(12, f"OK r7_eval reproduces the round-6 dev texts of m2, m3 and AR6 on {n or 300} heldout_fresh rows, by --split "
            "and by --rows-file")


# ----------------------------------------------------------------------------- 13
def check13():
    """Guards of r7_eval / r7_bench / r7_guarded.  The prereg files are made in a temporary directory; the real
    r7_prereg.md is only looked at (never created, changed or needed).  No model is loaded."""
    import shutil
    import r7_bench as B7
    import r7_eval as E7
    import r7_guarded as G7
    from common import DATA
    f4 = os.path.join(DATA, "heldout_fresh4.jsonl")
    assert E7.FRESH4_SHA == K.FRESH4_SHA and E7.E.sha256(f4) == K.FRESH4_SHA and not os.access(f4, os.W_OK)
    block = f"# prereg\n\n## 6. sha256\n\n{K.FRESH4_SHA}  data_dl/diffsan/heldout_fresh4.jsonl\n"
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        pre = os.path.join(d, "r7_prereg.md")
        link, copy, other = (os.path.join(d, x) for x in ("rows_a.jsonl", "rows_b.jsonl", "rows_c.jsonl"))
        os.symlink(f4, link)
        shutil.copyfile(f4, copy)
        shutil.copyfile(os.path.join(DATA, "heldout_clean.jsonl"), other)
        named = os.path.join(d, "my_fresh4_rows.jsonl")
        assert E7.is_fresh4("heldout_fresh4", "") and E7.is_fresh4("", f4) and E7.is_fresh4("", link) and \
            E7.is_fresh4("", copy) and E7.is_fresh4("", named)                     # name, path, realpath, sha256, file name
        assert not E7.is_fresh4("heldout_clean", "") and not E7.is_fresh4("", other) and not E7.is_fresh4("heldout_fresh2", "")
        hits = [("heldout_fresh4", ""), ("", f4), ("", link), ("", copy), ("", named)]
        g = lambda sp, rf, p: exits(lambda: E7.guard(sp, rf, p))  # noqa: E731
        for sp, rf in hits:                                                        # 1. no prereg at all
            assert "missing" in g(sp, rf, pre), (sp, rf)
        open(pre, "w").write(block)                                                # 2. right content, still writable
        assert all("writable" in g(sp, rf, pre) for sp, rf in hits)
        os.chmod(pre, 0o444)                                                       # 3. frozen with the hash: passes
        assert all(g(sp, rf, pre) is None for sp, rf in hits)
        os.chmod(pre, 0o644)
        open(pre, "w").write(f"# prereg\n{K.FRESH4_SHA}\n\n## 6. sha256\n\n(no hash here)\n")
        os.chmod(pre, 0o444)                                                       # 4. frozen, hash not in the block
        assert all("no '## 6. sha256' block" in g(sp, rf, pre) for sp, rf in hits)
        os.chmod(pre, 0o644)
        for nm in ("r7_selection_rule.md", "r7_prereg_template.md", "r6_prereg.md", "prereg.md"):   # 5. another name
            p = os.path.join(d, nm)
            open(p, "w").write(block)
            os.chmod(p, 0o444)
            assert "not named r7_prereg.md" in g("heldout_fresh4", "", p), nm
            os.chmod(p, 0o644)
        for nm in ("r7_selection_rule.md", "r7_prereg_template.md"):               # the real files cannot stand in
            assert "not named r7_prereg.md" in g("heldout_fresh4", "", os.path.join(HERE, nm)), nm
        assert K.FRESH4_SHA in open(os.path.join(HERE, "r7_selection_rule.md")).read()
        # 6. today (the real default path): refused unless the lead has frozen r7_prereg.md
        real = os.path.join(HERE, "r7_prereg.md")
        today = g("heldout_fresh4", "", "r7_prereg.md")
        assert (today is None) == (os.path.exists(real) and not os.access(real, os.W_OK) and K.FRESH4_SHA in
                                   open(real).read().split("## 6. sha256", 1)[-1]), today
        # 7. the scripts themselves stop before any model is loaded (prereg path = the missing temporary one)
        os.remove(pre)
        ev = lambda *x: exits(lambda: E7.main(list(x) + ["--arms", "m4", "--tag", "x", "--no-log", "--out-dir", d], prereg=pre))  # noqa: E731
        with contextlib.redirect_stderr(io.StringIO()):                            # argparse: there is no --prereg option
            assert raises(lambda: E7.main(["--split", "dev", "--arms", "osws_unif", "--tag", "x", "--prereg", pre]), SystemExit) == "2"
        assert "REFUSED: heldout_fresh4" in ev("--split", "heldout_fresh4") and "REFUSED: heldout_fresh4" in ev("--rows-file", copy)
        cwd = os.getcwd()
        try:                                       # a path relative to experiments/diffsan given from another cwd is
            os.chdir(d)                            # resolved before the guard looks at it (the scripts chdir there)
            for nm in ("heldout_clean.jsonl", "heldout_fresh4.jsonl"):
                rel = os.path.join("..", "..", "data_dl", "diffsan", nm)
                assert not os.path.exists(rel) and E7.abs_rows(rel) == os.path.join(HERE, rel) and os.path.isfile(E7.abs_rows(rel))
            assert "REFUSED: heldout_fresh4" in ev("--rows-file", rel) and E7.is_fresh4("", E7.abs_rows(rel))
            assert E7.abs_rows("rows_b.jsonl") == os.path.realpath(copy) or os.path.samefile(E7.abs_rows("rows_b.jsonl"), copy)
            assert E7.abs_rows(copy) == copy and E7.abs_rows("") == "" and E7.abs_rows("nope.jsonl") == os.path.abspath("nope.jsonl")
        finally:
            os.chdir(cwd)
        bn = ["--tag", "x", "--no-log", "--out-dir", d, "--device", "cpu"]
        assert "REFUSED: heldout_fresh4" in exits(lambda: B7.main(bn, prereg=pre))                 # the bench default
        assert "REFUSED: heldout_fresh4" in exits(lambda: B7.main(bn + ["--rows-file", copy], prereg=pre))
        gd = ["r4_constrained_ar.py", "--cfg", "copy_range+vr", "--tag", "x"]
        assert "REFUSED: heldout_fresh4" in exits(lambda: G7.main(gd + ["--split", "heldout_fresh4"], prereg=pre))
        assert "REFUSED: heldout_fresh4" in exits(lambda: G7.main(gd + [f"--rows-file={copy}"], prereg=pre))
        # 8. heldout_fresh3: refused always, also with a frozen r7_prereg.md and the frozen r6_prereg.md
        open(pre, "w").write(block)
        os.chmod(pre, 0o444)
        f3 = os.path.join(DATA, "heldout_fresh3.jsonl")
        for sp, rf in (("heldout_fresh3", ""), ("", f3)):
            assert "heldout_fresh3 is not run in round 7" in g(sp, rf, pre)
            assert "heldout_fresh3 is not run in round 7" in g(sp, rf, os.path.join(HERE, "r6_prereg.md"))
            assert "heldout_fresh3" in exits(lambda: E7.guard(sp, rf, pre, reach=True))             # --reach too
        assert "heldout_fresh3" in exits(lambda: E7.main(["--split", "heldout_fresh3", "--arms", "m3", "--tag", "x"], prereg=pre))
        assert "heldout_fresh3" in exits(lambda: B7.main(bn + ["--rows-file", f3], prereg=pre))
        assert "heldout_fresh3" in exits(lambda: G7.main(gd + ["--split", "heldout_fresh3"], prereg=pre))
        os.chmod(pre, 0o644)
        os.remove(pre)
        check13_bypass(d, pre, block, f4, f3, copy, other, bn, gd)
    os.chdir(cwd)
    # 9. --reach is exempt (data only, no model): the frozen composition and ceilings of r7_fresh4_freeze.md
    rep = E7.main(["--reach", "--split", "heldout_fresh4"])
    assert (rep["rows"], rep["call_rows"], rep["refusal_rows"], rep["os_subset"], rep["reach_words"], rep["reach_nowords"]) == \
        (300, 186, 114, 178, 172, 168), rep
    assert rep["os_same_in_both_orders"] and rep["two_call_rows"] == 18 and len(rep["reordered_rows"]) == 7
    assert abs(rep["always_refuse"] - 0.38) < 1e-12
    say(13, f"OK fresh4 refused by split name, file name (any letter case), path, link, sha256 and content (cut, reordered, "
            f"renamed copies; a second --rows-file of the bench) unless a read-only r7_prereg.md carries the hash in its "
            f"'## 6. sha256' block (r7_eval, r7_bench, r7_guarded; another file name never passes), and then only with "
            f"checkpoints hashed in that block or in a read-only addendum; today "
            f"{'REFUSED' if today else 'allowed: r7_prereg.md is frozen'}; fresh3 refused always; --reach on fresh4 (data "
            f"only): OS {rep['os_subset']}, PAD-language {rep['os_pad']} (== OS: {rep['os_pad_equals_os']}), format-slot rows "
            f"{rep['fmt_slot_rows']}, set (b) {rep['set_b']}")


def check13_bypass(d, pre, block, f4, f3, copy, clean, bn, gd):
    """The ways round the guards found by the review of 2026-11-27, each refused before a model is loaded: another
    letter case (this volume is case-insensitive), a cut / reordered / renamed copy (content guard), a second
    --rows-file for the bench, and a checkpoint that the frozen prereg does not hash.  No model is loaded: where a
    guard is expected to PASS, the loader behind it is replaced by a function that raises "LOADS"."""
    import r7_bench as B7
    import r7_eval as E7
    import r7_guarded as G7
    lines = open(f4).read().split("\n")[:-1]
    assert len(lines) == 300
    cut, rev, nonl, txt = (os.path.join(d, x) for x in ("rows_d.jsonl", "rows_e.jsonl", "rows_g.jsonl", "rows_h.txt"))
    open(cut, "w").write("\n".join(lines[:150]) + "\n")
    open(rev, "w").write("\n".join(lines[::-1]) + "\n")
    open(nonl, "w").write("\n".join(lines))
    shutil.copyfile(f4, txt)
    cut3 = os.path.join(d, "rows_i.jsonl")
    open(cut3, "w").write("\n".join(open(f3).read().split("\n")[:40]) + "\n")
    # --- letter case
    for sp in ("heldout_FRESH4", "Heldout_Fresh4"):
        assert E7.is_fresh4(sp, "") and "missing" in exits(lambda: E7.guard(sp, "", pre))
    assert E7.is_fresh4("", os.path.join(d, "MY_FRESH4_ROWS.JSONL")) and E7.is_fresh3("heldout_FRESH3", "") and \
        E7.is_fresh3("", os.path.join(d, "Heldout_Fresh3.jsonl")) and not E7.is_fresh3("heldout_fresh2", "") and not E7.is_fresh3("", clean)
    assert "heldout_fresh3" in exits(lambda: E7.guard("heldout_FRESH3", "", pre))
    # --- content: a frozen prompt makes a file a test set, whatever it is called
    hold = lambda path: K.holds_frozen(K.row_prompts(path, tok), tok)  # noqa: E731
    assert [hold(x) for x in (cut, rev, nonl, txt, f4)] == [["heldout_fresh4"]] * 5 and hold(cut3) == ["heldout_fresh3"] == hold(f3)
    assert hold(clean) == [] and hold(os.path.join(HERE, "ckpt", "r6_m2_heads_s1000.pt")) == [] and hold(os.path.join(d, "nope")) == []
    for sp in ("train_r3", "r5_aug", "dev", "heldout_clean", "heldout_fresh", "heldout_fresh2"):       # no dev or train row is refused
        assert K.holds_frozen([r["prompt_ids"] for r in rows_of(sp)], tok) == [], sp
    assert not any(E7.is_fresh4("", x) for x in (cut, rev, nonl))                                       # names and hashes do not see them
    ev = lambda *x, **kw: raises(lambda: E7.main(list(x) + ["--tag", "x", "--no-log", "--out-dir", d], prereg=pre), (SystemExit, RuntimeError))  # noqa: E731
    keep = E7.load_models7, G7.runpy.run_path, sys.argv, torch.get_num_threads()

    def loads(*a, **k):
        raise RuntimeError("LOADS")
    E7.load_models7 = G7.runpy.run_path = loads
    try:
        for x in (("--split", "heldout_FRESH4"), ("--split", "Heldout_Fresh4"), ("--rows-file", cut), ("--rows-file", rev),
                  ("--rows-file", nonl), ("--rows-file", txt)):
            assert "REFUSED: heldout_fresh4" in ev(*x, "--arms", "m4", "--m4-ckpt", "none.pt"), x
        assert "heldout_fresh3" in ev("--rows-file", cut3, "--arms", "m3") and "heldout_fresh3" in ev("--split", "heldout_FRESH3", "--arms", "m3")
        assert ev("--rows-file", clean, "--limit", "2", "--arms", "m4", "--m4-ckpt", os.path.join(HERE, "ckpt", "r6_m2_heads_s1000.pt")) == "LOADS"
        # --- r7_guarded: any letter case, any suffix, content
        g7 = lambda *x: raises(lambda: G7.main(gd + list(x), prereg=pre), (SystemExit, RuntimeError, AssertionError))  # noqa: E731
        up = os.path.join(os.path.dirname(f4), "HELDOUT_FRESH4.JSONL")
        for x in (("--split", "heldout_FRESH4"), ("--rows-file", txt), ("--rows-file", rev), (f"--rows-file={cut}",)) + \
                ((("--rows-file", up),) if os.path.exists(up) else ()):
            assert "REFUSED: heldout_fresh4" in g7(*x), x
        assert "heldout_fresh3" in g7("--split", "Heldout_FRESH3") and "heldout_fresh3" in g7("--rows-file", cut3)
        assert g7("--rows-file", clean) == "LOADS"                                                      # a dev file passes through
        # --- r7_bench: r5_bench's argparse takes the last --rows-file, =PATH and abbreviations
        b7 = lambda *x: raises(lambda: B7.main(bn + list(x), prereg=pre), (SystemExit, RuntimeError))  # noqa: E731
        for x in (("--rows-file", clean, "--rows-file", copy), ("--rows-file", clean, f"--rows-file={copy}"),
                  ("--rows-file", clean, "--rows-fil", copy), ("--rows-file", clean, "--rows-file", cut)):
            assert "REFUSED: heldout_fresh4" in b7(*x), x
        assert "heldout_fresh3" in b7("--rows-file", clean, "--rows-file", f3) and "heldout_fresh3" in b7("--rows-file", clean, f"--rows-file={cut3}")
        # --- a frozen prereg admits fresh4, not any checkpoint (r7_eval.prereg_binds)
        fake, fake2 = os.path.join(d, "r7_m4_s9.pt"), os.path.join(d, "r7_m4_seed1_s9.pt")
        open(fake, "w").write("a checkpoint the prereg hashes")
        open(fake2, "w").write("a seed checkpoint")
        h1, h2 = E7.E.sha256(fake), E7.E.sha256(fake2)
        add = os.path.join(d, "r7_prereg_addendum.md")

        def freeze(text):
            if os.path.exists(pre):
                os.chmod(pre, 0o644)
            open(pre, "w").write(text)
            os.chmod(pre, 0o444)
        freeze(block + f"{h1}  ckpt/r7_m4_s9.pt\n\n## 7. notes\n\n{h2} is not in the block\n")
        E7.prereg_binds({"m4_ckpt": h1}, pre)
        assert "not registered" in exits(lambda: E7.prereg_binds({"m4_ckpt": h1, "ar_ckpt": h2}, pre))
        m4 = lambda c, rf=cut: ev("--rows-file", rf, "--arms", "m4", "--m4-ckpt", c)  # noqa: E731
        assert m4(fake) == "LOADS" and "not registered" in m4(fake2)
        open(add, "w").write(f"## sha256\n\n{h2}  ckpt/r7_m4_seed1_s9.pt\n")
        assert "not registered" in m4(fake2)                                                            # a writable addendum does not count
        os.chmod(add, 0o444)
        assert m4(fake2) == "LOADS" and m4(fake2, rev) == "LOADS"
        os.chmod(add, 0o644)
        os.remove(add)
        assert "not registered" in g7("--rows-file", txt, "--ckpt", fake2) and g7("--rows-file", txt, "--ckpt", fake) == "LOADS"
        assert "name the checkpoint" in g7("--split", "heldout_fresh4")
        assert "not registered" in b7("--rows-file", clean, "--rows-file", cut, "--ar-ckpt", fake2)     # at r5_bench's load_model
        assert ev("--rows-file", clean, "--limit", "2", "--arms", "m4", "--m4-ckpt", fake2) == "LOADS"  # dev rows: any checkpoint
    finally:
        E7.load_models7, G7.runpy.run_path, sys.argv = keep[:3]
        torch.set_num_threads(keep[3])
        B7.RB.B.HERE = HERE                       # r6_bench --out-dir leaves r5_bench pointing at the scratch directory
        os.chdir(HERE)
        if os.path.exists(pre):
            os.chmod(pre, 0o644)


# ----------------------------------------------------------------------------- 14
def check14():
    """No overwrite: a second r7_eval run with the same tag and a second report with the same --out / --json raise
    (bench: check 23).  osws_unif loads no model."""
    import r7_eval as E7
    import r7_report as RP7
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        av = ["--split", "dev", "--limit", "12", "--arms", "osws_unif", "--tag", "ow", "--no-log", "--out-dir", d]
        w = E7.main(av)
        j = json.load(open(w["osws_unif"]))
        assert j["summary"]["kind"] == "r7_eval" and 0 < j["summary"]["expected_exact"] <= 1 and all(0 < x["p"] <= 1 for x in j["rows"])
        before = open(w["osws_unif"]).read()
        err = raises(lambda: E7.main(av))
        assert err and "never overwritten" in err and open(w["osws_unif"]).read() == before
        out, js = os.path.join(d, "t.md"), os.path.join(d, "t.json")
        with contextlib.redirect_stdout(io.StringIO()):
            RP7.main(["--dir", d, "--tag", "ow", "--out", out, "--json", js])
            for keep in ((out, None), (None, js)):
                err = raises(lambda: RP7.main(["--dir", d, "--tag", "ow", "--out", keep[0] or out + "2", "--json", keep[1] or js + "2"]))
                assert err and "never overwritten" in err, keep
        assert not os.path.exists(out + "2") and not os.path.exists(js + "2")
    say(14, "OK r7_eval refuses an existing eval file, r7_report an existing --out / --json")


# ----------------------------------------------------------------------------- 15
def check15():
    """Every round-7 arm on 20 dev rows through r7_eval.main (smoke or trained checkpoints): the output is in the
    AR's copy + range language (R4.violations == [], failed calls apart), fill forwards within the stated limits,
    M4P's text == r6_train_heads.head_decode's on the M4 head, row and summary fields, memo cleared per row."""
    import r7_eval as E7
    from r6_train_heads import Prep, head_decode
    ck = smoke7()
    arms = R7_FILL + R7_TWO + R7_ZERO + ["osws_unif", "os_m2_canon", "osw_m2_canon", "m2_oco"]
    assert set(E7.ARMS7) | set(E7.VARIANT) == set(arms), set(E7.ARMS7) ^ (set(arms) - set(E7.VARIANT))
    th = torch.get_num_threads()
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        w = E7.main(["--split", "dev", "--limit", "20", "--arms", ",".join(arms), "--tag", "c15", "--no-log", "--out-dir", d,
                     "--m2-heads", M2H, "--m2ptr-heads", M2P, "--m3-ckpt", M3C, "--threads", str(th)] + flat(ck))
        J = {n: json.load(open(p)) for n, p in w.items()}
    assert set(J) == set(arms)
    failed = Counter()
    for n, j in J.items():
        s = j["summary"]
        assert s["kind"] == "r7_eval" and s["arm"] == n and s["order"] == E7.order_of(n) and s["oracle"] == E7.is_oracle(n)
        if n == "osws_unif":
            continue
        lim = 0 if n in R7_ZERO else 2 if n in R7_TWO else 1
        assert s["n"] == (20 if not E7.is_subset(n) else J["os_m4"]["summary"]["n"]) and s["os_dropped"] in (None, 0), (n, s["n"])
        for x in j["rows"]:
            assert x["forwards"] <= lim, (n, x["id"], x["forwards"])
            assert {"reordered", "fmt_slot", "gold_widths", "struct_ok", "m3_reachable", "os", "exact", "text", "gold"} <= set(x)
            failed[n] += x["violations"] == ["parse"]
            assert x["violations"] in ([], ["parse"]), (n, x["id"], x["violations"])
            assert (x["violations"] == ["parse"]) == (x["text"] == "<tool_call></tool_call>"), (n, x["id"])
            if n in ("m4", "m4_top", "m4_marg", "m4poe", "os_m4", "osws_m4") and x["forwards"] and x["violations"] == []:
                assert x["slots"] and all({"slot", "kind", "w", "src", "fill"} <= set(y) for y in x["slots"]), (n, x["id"])
                assert all(("agree" in y) == (y["src"] == "ptr") for y in x["slots"])
    assert max(x["forwards"] for x in J["os_m5_2f"]["rows"]) == 2 and max(x["forwards"] for x in J["os_m4"]["rows"]) == 1
    # the summary names the knob the arm was DECODED with (None: no such knob) and the hash of every checkpoint it loaded
    knobs = {n: tuple(J[n]["summary"][k] for k in ("wsrc", "score", "k2")) for n in arms if n != "osws_unif"}
    assert (knobs["m4"], knobs["m4_marg"], knobs["m4k2_mean"], knobs["m4k2"]) == (("top", None, None), ("marg", None, None), ("top", None, "mean"), ("top", None, "sum"))
    assert (knobs["m5_norm"], knobs["m5"], knobs["os_m5f"], knobs["x_m3_pad"], knobs["m5_2f"]) == ((None, "norm", None),) + ((None, "sum", None),) * 4
    assert knobs["m4p"] == knobs["m4w"] == knobs["m2_oco"] == knobs["osws_m3"] == knobs["osw_m4"] == (None, None, None)
    assert all(J[n]["summary"][k] in (None, J[n]["summary"]["spec"].get(k) or v) for n in E7.ARMS7 if n != "osws_unif"
               for k, v in (("wsrc", "top"), ("score", "sum"), ("k2", "sum")))
    sha = {k: E7.E.sha256(os.path.join(HERE, v) if not os.path.isabs(v) else v) for k, v in
           {"m4_ckpt": ck["--m4-ckpt"], "m5_ckpt": ck["--m5-ckpt"], "m5f_heads": ck["--m5f-heads"], "m3_ckpt": M3C,
            "pad_ckpt": "ckpt/r4_diff8_pad_s2739.pt", "m1_ckpt": "ckpt/r5_diff8_s4000.pt", "m2_heads": M2H}.items()}
    cs = lambda n: J[n]["summary"]["ckpt_sha256"]  # noqa: E731
    assert cs("m4") == cs("m4p") == cs("os_m4") == {"m4_ckpt": sha["m4_ckpt"]} and cs("m5_2f") == {"m5_ckpt": sha["m5_ckpt"]}
    assert cs("m5f") == {k: sha[k] for k in ("m5f_heads", "pad_ckpt")} and cs("x_m3_pad") == {k: sha[k] for k in ("pad_ckpt", "m3_ckpt")}
    assert cs("m2_oco") == {k: sha[k] for k in ("m1_ckpt", "m2_heads")} and cs("osws_unif") == {} and cs("os_m5f") == {"pad_ckpt": sha["pad_ckpt"]}
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:    # a fixed-knob arm run under the other command-line knob
        w = E7.main(["--split", "dev", "--limit", "8", "--arms", "os_m5f", "--score", "norm", "--tag", "c15n", "--no-log", "--out-dir", d,
                     "--threads", str(th)])
        s5 = json.load(open(w["os_m5f"]))
        assert not [x for x in os.listdir(d) if x.endswith(".tmp")]
    assert s5["summary"]["score"] == s5["summary"]["spec"]["score"] == "sum" and \
        [x["text"] for x in s5["rows"]] == [x["text"] for x in J["os_m5f"]["rows"][:len(s5["rows"])]]
    assert all(x["widths"] == x["gold_widths"] for x in J["osw_m4"]["rows"])
    # M4P == the pure head decode of round 6 on the same states
    a, M = models7()
    prep = Prep(tok)
    for r, x in zip(rows_of("dev")[:20], J["m4p"]["rows"]):
        rc = E7.Row7(a, M, r, tok)
        h, f = rc.head("m4")
        with torch.no_grad():
            hd = head_decode(h, f, r, prep(r), tok)
        assert x["id"] == r["id"] and hd["text"] == x["text"] and [[t, list(k)] for t, k in hd["structure"]] == x["structure"], r["id"]
        rc.free()
        assert set(rc.shared) <= {"lay"} and not rc.fmemo and not rc.vars
    assert R4.get_grammar4.__module__ == "r4_decode"
    say(15, f"OK {len(arms)} round-7 arms on 20 dev rows: no violation outside failed calls ({sum(failed.values())} failed "
            f"renders: {dict((k, v) for k, v in failed.items() if v)}), forwards within limits, M4P == head_decode")


# ----------------------------------------------------------------------------- 17
def check17():
    """Per-trunk forward memo: a canvas that an M4 arm shares with the frozen r5 fill gets its own forward."""
    import r7_eval as E7
    a, M = models7()
    n = Counter()
    for r in [r for r in os_rows7("dev") if gold_vals(r) and not K.is_reordered(r)][:20]:
        rc = E7.Row7(a, M, r, tok)
        o4, o2 = E7.arm_out7("osw_m4", rc), E7.arm_out7("osw_m2", rc)
        if not o4["forwards"]:
            n["no forward"] += 1
            continue
        assert o4["forwards"] == o2["forwards"] == 1 and o4["widths"] == o2["widths"]
        both = [c for t, c in rc.fmemo if t == "m4" and ("r5", c) in rc.fmemo]
        assert len(both) == 1 and len(rc.fmemo) == 2, (r["id"], list(rc.fmemo))
        l4, l2 = rc.fmemo[("m4", both[0])], rc.fmemo[("r5", both[0])]
        fin = torch.isfinite(l4) & torch.isfinite(l2)
        assert float((l4[fin] - l2[fin]).abs().max()) > 1e-3, r["id"]
        assert rc.forward(list(both[0])) is l2 and rc.forward(list(both[0]), "m4") is l4          # default trunk = r5 (round-6 code)
        assert E7.arm_out7("osw_m2_canon", rc)["text"] == o2["text"] and len(rc.fmemo) == 2       # variants share the memo
        n["shared canvases"] += 1
        n["texts differ"] += o4["text"] != o2["text"]
    assert n["shared canvases"] >= 12, n
    say(17, f"OK forward memo keyed by (trunk, canvas): {dict(n)}")


# ----------------------------------------------------------------------------- 18
def check18():
    """Equal-information controls and the osws oracle (no model): the gold string is among the gold-width candidates on
    every OS copy-string slot; goldw_str touches copy-string slots only; osws_unif = prod 1/n_s; an osws arm given the
    gold widths of ALL slots is the osw arm."""
    import r6_decode as X
    import r6_eval as E
    import r6_report as RP
    import r7_decode as Y
    gen = torch.Generator().manual_seed(18)
    torch.manual_seed(18)
    head = K.make_head("m4").eval()
    n = Counter()
    for split in ("heldout_clean", "heldout_fresh"):
        for r in os_rows7(split):
            lay = C.prompt_layout(r, tok)
            g, st, tools, cands = X.grammar(r, tok), E.gold_struct(r), r["tools"], C.row_cands(r, tok, lay)
            gw_all, vals = C.row_targets(r, tok)["widths"], gold_vals(r)
            gw, gc = Y.goldw_str(r, g, st, cands, tok)
            copy = Y.copy_slots(g, st, tools)
            assert sorted(gw) == sorted(copy) and all(gw[s] == gw_all[s] for s in gw), r["id"]
            assert all(RP.slot_kind(C._schema(tools, *s)) == "string" for s in copy)
            p = 1.0
            for s in C.slots_of(st):
                if s not in gw:
                    assert gc[s] is cands[s], (r["id"], s)                       # enum / number / format: untouched
                    continue
                ws = K.cand_widths(gc[s], C._schema(tools, *s), tok)
                assert ws and set(ws) == {gw[s]} and vals[s] in gc[s]["values"], (r["id"], s)
                assert set(gc[s]["values"]) <= set(cands[s]["values"]) and \
                    len(gc[s]["values"]) == sum(w == gw[s] for w in K.cand_widths(cands[s], C._schema(tools, *s), tok))
                p /= len(ws)
                n["copy-string slots"] += 1
                n["... with one gold-width candidate"] += len(ws) == 1
            u_ = Y.unif_p(gw, gc)
            assert abs(u_ - p) < 1e-12 and (u_ == 1.0) == all(len(gc[s]["values"]) == 1 for s in gw), r["id"]
            n["rows"] += 1
            n["rows with unif == 1"] += u_ == 1.0
            if n["rows"] % 6 or not gw_all:
                continue
            # an osws plan with gold widths on all slots == the osw plan; with string widths only, the rest is the pointer's
            f = rand_feats(lay, gen)
            with torch.no_grad():
                u = head.context(f["h_last"])
                base = Y.plan_widths(head, f, u, g, st, tools, cands, tok, "ptr", "top")
                s_all = Y.plan_widths(head, f, u, g, st, tools, cands, tok, "ptr", "top", gw_all)
                s_str = Y.plan_widths(head, f, u, g, st, tools, cands, tok, "ptr", "top", gw)
                s_hd = Y.plan_widths(head, f, u, g, st, tools, None, tok, "head", "top", gw)
                hw = X.head_widths(head, f, u, g, st, tools)
            osw = Y.plan_widths(None, None, None, g, st, tools, None, tok, "gold", goldw=gw_all)
            assert s_all.widths == osw.widths == gw_all and set(s_all.src.values()) == {"gold"}
            assert s_str.widths == {**base.widths, **gw} and s_hd.widths == {**hw, **gw}
            assert all(s_str.src[s] == ("gold" if s in gw else base.src[s]) for s in base.slots)
            d1, d2 = Y.fill7(g, st, s_all.widths, tok), Y.fill7(g, st, osw.widths, tok)
            assert d1.canvas() == d2.canvas()
            if not d1.done:
                lp = rand_lp(len(d1.c), gen)
                d1.update([lp])
                d2.update([lp])
            assert d1.result() == d2.result()
            n["osws(all) == osw plans"] += 1
    assert n["rows"] == len(os_rows7("heldout_clean")) + len(os_rows7("heldout_fresh")) and n["osws(all) == osw plans"] >= 50, n
    say(18, f"OK controls on hc + hf OS rows: {dict(n)}")


# ----------------------------------------------------------------------------- 19 (Row7 part)
def check19_row7():
    """Call order through the arm registry and Row7 (design 1.6 a): the order every arm lays its skeleton out in; with
    the frozen r5 trunk heldout_clean_0028 is exact in gold order and crossed in tool-list order."""
    import r6_eval as E
    import r7_eval as E7
    out = set()
    for arm, sp in E7.ARMS7.items():
        o = E7.order_of(arm)
        if not sp["trunk"]:
            assert o is None, arm                                               # pointer arms / osws_unif: no skeleton
        elif sp["st"] == "gold":
            assert o == (sp.get("order") or K.ORDER[sp["trunk"]]), arm          # gold structure: the trunk's trained order
            assert ("order" in sp) == arm.endswith("_canon")
        else:
            assert o == "canonical", arm                                        # a head predicts no order
            if K.ORDER[sp["trunk"]] != "canonical":
                out.add(arm)
    assert out == {"m5f", "x_m3_pad", "m5f_oco", "x_m3_pad_oco"}, out            # + round-6 m2: the arms outside the convention
    assert [E7.order_of(x) for x in ("m2", "m2_oco", "os_m2", "osw_m2", "os_m2_canon", "osw_m2_canon", "os_m1", "os_m3", "osw_m2p", "m3", "ar")] == \
        ["canonical", "canonical", "gold", "gold", "canonical", "canonical", "gold", None, None, None, None]
    assert all(E7.is_oracle(x) for x in list(E7.VARIANT) + ["os_ar", "osw_ar", "os_m1", "os_m2", "m5f_oco"]) and \
        not any(E7.is_oracle(x) for x in ("m4", "m4p", "m5", "m5_2f", "m5f", "x_m3_pad", "m2", "m3", "ar", "m1", "m4k2"))
    a, M = models7()
    r = next(x for x in rows_of("heldout_clean") if x["id"] == "heldout_clean_0028")
    assert K.is_reordered(r)
    rc = E7.Row7(a, M, r, tok)
    o = {arm: E7.arm_out7(arm, rc) for arm in ("osw_m2", "osw_m2_canon", "os_m5f", "os_m5f_canon", "osw_m4", "os_m5")}
    gold, can = [[t, list(k)] for t, k in E.gold_struct(r)], [[t, list(k)] for t, k in E.gold_struct(r, "canonical")]
    assert [o[x]["structure"] for x in o] == [gold, can, gold, can, can, can] and gold != can
    ex = [bool(x["exact"]) for x in C.score_texts([r, r], [o["osw_m2"]["text"], o["osw_m2_canon"]["text"]], tok)[1]]
    assert ex == [True, False], (ex, o["osw_m2"]["text"], o["osw_m2_canon"]["text"])
    got = {c["name"]: c["arguments"] for c in D.parse_call(o["osw_m2_canon"]["text"])}
    gv = {c["name"]: c["arguments"] for c in r["calls"]}
    assert all(got[t]["room"] != gv[t]["room"] for t in gv) and sorted(got[t]["room"] for t in got) == sorted(gv[t]["room"] for t in gv)
    assert rc.variant() is rc and rc.variant("canonical").order == "canonical" and rc.variant("canonical").shared is rc.shared
    say(19, f"OK arm registry: gold-structure arms in their trunk's trained order, head arms in tool-list order (outside the "
            f"convention: m2 and {sorted(out)}); heldout_clean_0028 through Row7: exact in gold order, crossed in tool-list order")


# ----------------------------------------------------------------------------- 21
def check21():
    """Same oracle on both sides (design 1.6 b): on every OS row of hc and hf the slots the AR|OSW automaton restricts
    (RowConstraints.str of the reduced schema) are the copy-string slots of goldw_str; the automaton accepts the gold
    block and rejects it when the widths are wrong."""
    import r6_decode as X
    import r6_eval as E
    import r7_decode as Y
    n = Counter()
    for split in ("heldout_clean", "heldout_fresh"):
        for r in os_rows7(split):
            g, tools = X.grammar(r, tok), r["tools"]
            cands = C.row_cands(r, tok, C.prompt_layout(r, tok))
            for order in ("gold", "canonical"):
                st = E.gold_struct(r, order)
                gw, _ = Y.goldw_str(r, g, st, cands, tok)
                assert sorted(gw) == sorted(Y.copy_slots(g, st, tools)) == Y.ar_copy_slots(r, tok, st), (r["id"], order)
            n["rows"] += 1
            n["rows with a copy-string slot"] += bool(gw)
            w = C.row_targets(r, tok)["widths"]
            if not gw or n["walked"] >= 80 or not X.gold_walk(X.ar_cn(r, tok, structure=st), r["target_ids"]):
                continue
            cn = X.ar_cn(r, tok, structure=st, widths=w)
            tries = {(cn.g.slots[uid]["tool"], cn.g.slots[uid]["key"]): c for uid, c in cn.cn.cons.items()
                     if isinstance(c, X.RC.SpanTrie)}                           # the slots the automaton itself restricts
            assert sorted(tries) == sorted(gw) and all({len(i) for _, i in c.cands} == {gw[s]} for s, c in tries.items()), r["id"]
            assert X.gold_walk(cn, r["target_ids"]), r["id"]                    # gold widths: the gold block is accepted
            n["walked"] += 1
            try:                                                                # every string one token wider: rejected
                n["wrong width rejected"] += not X.gold_walk(X.ar_cn(r, tok, structure=st, widths={s: x + 1 for s, x in w.items()}),
                                                             r["target_ids"])
            except AssertionError:                                              # no span of that width: no live path
                n["wrong width rejected"] += 1
    assert n["walked"] >= 60 and n["wrong width rejected"] == n["walked"], n
    say(21, f"OK AR-side restricted slots == copy-string slots of goldw_str on every OS row of hc + hf, both call orders; "
            f"AR|OSW accepts gold and rejects a wrong width: {dict(n)}")


# ----------------------------------------------------------------------------- 22
def _mk(right, calls, n=20):
    """Synthetic eval rows r00..: the first `calls` are call rows; `right` = set of indices that are exact."""
    call = [{"name": "a", "arguments": {"k": "v"}}]
    return {f"r{i:02d}": {"id": f"r{i:02d}", "exact": i in right, "gold": call if i < calls else [], "cat": "x",
                          "text": "<tool_call>" + D.compact((call if i < calls else []) if i in right else
                                                            ([] if i < calls else call)) + "</tool_call>"}
            for i in range(n)}


def check22():
    """Report rules on synthetic vectors: A* chosen once on all rows (also for the call-row bar, when the other AR is
    stronger there), integer point verdict, four-way labels, Holm per row set, floor, claim table, decision tables,
    lift rule, value-path condition, stratified pooled bootstrap; every section of a report carries the floor."""
    import r6_report as RP
    import r7_report as RP7
    # 20 rows, 10 call rows (r00..r09) + 10 refusals.  ar6: 4 call + 10 refusal = 14; r2_ar8: 8 call + 5 refusal = 13.
    R = {"ar6": _mk(set(range(4)) | set(range(10, 20)), 10), "r2_ar8": _mk(set(range(8)) | set(range(10, 15)), 10),
         "m4": _mk(set(range(4)) | set(range(10, 19)), 10),            # 13 all (>= 12.6), 4 call (>= 3.6 of ar6; < 7.2 of r2)
         "m5": _mk(set(range(2)) | set(range(10, 20)), 10),            # 12 all (< 12.6) FAIL, 2 call FAIL
         "m3": _mk(set(range(10, 17)), 10)}                            # 7 < the floor of 10
    P = RP7.primary7(R)
    assert P["comparator"] == "ar6" and P["other"] == "r2_ar8" and RP.stronger_ar(R) == "ar6"
    m4, m5 = P["results"]["m4"], P["results"]["m5"]
    assert (m4["all"]["right"], m4["all"]["right_ar"], m4["all"]["verdict"]) == (13, 14, "PASS")
    assert (m4["call"]["right"], m4["call"]["right_ar"], m4["call"]["n"], m4["call"]["verdict"]) == (4, 4, 10, "PASS")   # ar6's 4, not r2_ar8's 8
    assert m4["vs"]["r2_ar8"]["call"]["right_ar"] == 8 and m4["vs"]["r2_ar8"]["call"]["verdict"] == "FAIL"
    assert "comparator-sensitive" in m4["flags"] and m4["call"]["comparator"] == m4["all"]["comparator"] == "ar6"
    assert (m5["all"]["verdict"], m5["call"]["verdict"]) == ("FAIL", "FAIL") and m4["hypothesis"] == "H7a" and m5["hypothesis"] == "H7b"
    for k in ("all", "call"):                                          # Holm over {m4, m5}, per row set
        ps = [P["results"][m][k]["noninf_p"] for m in ("m4", "m5")]
        assert [P["results"][m][k]["noninf_p_holm"] for m in ("m4", "m5")] == RP7.holm(ps)
    assert RP7.floor_of(R) == (10, 20) and "below always-refuse" in RP7.bars(R, "m3", "ar6", ["ar6", "r2_ar8"])["flags"]
    assert "below always-refuse" not in m5["flags"] and "always refuse: 10/20 = 0.500" in RP7.floor_text(R)
    # integer point verdict: 9 of 10 passes exactly at the bar (a float product would depend on rounding)
    Rb = {"ar6": _mk(set(range(10)), 20, 20), "r2_ar8": _mk(set(range(9)), 20, 20), "m4": _mk(set(range(1, 10)), 20, 20),
          "m5": _mk(set(range(2, 10)), 20, 20)}
    Pb = RP7.primary7(Rb)["results"]
    assert (Pb["m4"]["all"]["right"], Pb["m4"]["all"]["verdict"], Pb["m5"]["all"]["right"], Pb["m5"]["all"]["verdict"]) == (9, "PASS", 8, "FAIL")
    assert RP7.primary7({"ar6": _mk({0}, 2, 4), "r2_ar8": _mk({1}, 2, 4)})["comparator"] == "ar6"      # tie -> AR6
    # ... and it does: at 108 against 120 of 300 the float test of r4e_stats.paired (r7_primary.json) says FAIL
    R3 = {"ar6": _mk(set(range(120)), 300, 300), "m4": _mk(set(range(108)), 300, 300)}
    b3 = RP7.bar(R3, "m4", "ar6")
    assert (b3["right"], b3["right_ar"], b3["verdict"]) == (108, 120, "PASS") and RP7.bar(dict(R3, m4=_mk(set(range(107)), 300, 300)), "m4", "ar6")["verdict"] == "FAIL"
    assert RP7.paired(RP.vec(R3["m4"], sorted(R3["m4"])), RP.vec(R3["ar6"], sorted(R3["ar6"])), bar=0.9)["pass_point"] is False
    # same-width baseline: 1 / n_same is the fill's chance level on copy / enum slots only (a number slot: 1.0)
    call = [{"name": "t", "arguments": {"a": "x y", "n": 7}}]
    sw = {"r0": {"id": "r0", "struct_ok": True, "gold": call, "text": "<tool_call>" + D.compact(call) + "</tool_call>",
                 "gold_widths": {"t.a": 2, "t.n": 1},
                 "slots": [{"slot": "t.a", "kind": "copy", "w": 2, "src": "ptr", "n_same": 4, "agree": True},
                           {"slot": "t.n", "kind": "num_range", "w": 1, "src": "ptr", "n_same": 1, "agree": True},
                           {"slot": "t.z", "kind": "copy", "w": 3, "src": "head"}]}}
    assert RP7.same_width(sw) == {"n": 2, "fill_acc": 1.0, "uniform": 0.625}
    assert RP7.same_width(sw, ("copy", "literal")) == {"n": 1, "fill_acc": 1.0, "uniform": 0.25}
    # bound7: a fresh4 file must be the selected checkpoint and knob; other splits are checked in a dry-run directory only
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        def fl(name, split, **summ):
            json.dump({"summary": {"arm": name, "split": split, **summ}, "rows": []}, open(os.path.join(d, name + split), "w"))
            return os.path.join(d, name + split)
        sel = {"smoke": False, "m4": {"sha256": "A", "wsrc": "marg"}, "m5": {"sha256": "B", "score": "norm"}, "m5f": {"sha256": "C", "score": "sum"},
               "m4p_star": {"sha256": "S"}, "m4k2": {"k2": "mean"}}
        f4_ = "heldout_fresh4"
        m4s = dict(ckpt_sha256={"m4_ckpt": "A"}, wsrc="marg", score=None, k2=None)
        good = {"m4": fl("m4", f4_, **m4s), "m5": fl("m5", f4_, ckpt_sha256={"m5_ckpt": "B"}, wsrc=None, score="norm", k2=None),
                "m4k2": fl("m4k2", f4_, **dict(m4s, k2="mean")), "m4p_star": fl("m4p_star", f4_, ckpt_sha256={"m4_ckpt": "S"}, wsrc=None),
                "m5f": fl("m5f", f4_, ckpt_sha256={"m5f_heads": "C", "pad_ckpt": "P"}, score="sum"),
                "m3": fl("m3", f4_, ckpt_sha256={"m3_ckpt": "M"}, wsrc=None, score=None, k2=None), "ar6_vr": fl("ar6_vr", f4_)}
        assert RP7.bound7(good, sel) == ["m4", "m5", "m4k2", "m4p_star", "m5f"]
        for n, summ in (("m4", dict(m4s, wsrc="top")), ("m4", dict(m4s, ckpt_sha256={"m4_ckpt": "S"})), ("m4", dict(m4s, ckpt_sha256={})),
                        ("m4k2", dict(m4s, k2="sum")), ("m5", dict(ckpt_sha256={"m5_ckpt": "B"}, score="sum")),
                        ("m5f", dict(ckpt_sha256={"m5f_heads": "X"}, score="sum")), ("m4p_star", dict(ckpt_sha256={"m4_ckpt": "A"}))):
            assert raises(lambda: RP7.bound7({n: fl(n + "_bad", "Heldout_FRESH4", **summ)}, sel)), (n, summ)
            assert RP7.bound7({n: fl(n + "_dev", "heldout_clean", **summ)}, sel) == []                   # a dev file is not bound ...
            assert raises(lambda: RP7.bound7({n: fl(n + "_dev", "heldout_clean", **summ)}, dict(sel, smoke=True)))   # ... the dry run's is
    assert RP7.primary7({"ar6": R["ar6"], "m4": R["m4"]})["comparator"] is None                        # needs both ARs
    # four-way label
    assert [RP7.four_way(*x) for x in ((True, 0.85, 1.1), (True, 0.849, 1.1), (False, 0.7, 0.9), (False, 0.7, 0.899))] == \
        ["pass-holds", "pass-inconclusive", "fail-inconclusive", "fails"]
    assert m4["all"]["label"] == RP7.four_way(True, *m4["all"]["ci"]) and "on all 20 rows" in m4["all"]["sentence"] and \
        "on the 10 call rows" in m4["call"]["sentence"]
    # claim table (design 1.3)
    B = lambda a_, c_, fl=(): {"all": {"verdict": "x", "pass": a_, "label": "L", "ratio": 0.95, "ci": [0.8, 1.1]},  # noqa: E731
                               "call": {"pass": c_, "label": "Lc", "ratio": 0.7, "ci": [0.5, 0.9], "n": 10}, "flags": list(fl)}
    kinds = [RP7.claim("M4", B(True, True), True)["kind"], RP7.claim("M4", B(True, True), False)["kind"],
             RP7.claim("M4", B(True, False), True)["kind"], RP7.claim("M4", B(False, True), True)["kind"],
             RP7.claim("M5", B(True, True))["kind"], RP7.claim("M5", B(True, False))["kind"], RP7.claim("M5", B(False, False))["kind"],
             RP7.claim("M4", B(True, True, ["below always-refuse"]), True)["kind"]]
    assert kinds == ["pass", "head/pointer pass", "refusal-row pass", "fail", "pass", "refusal-row pass", "fail", "below-floor"], kinds
    assert "A diffusion SAN reaches" in RP7.claim("M4", B(True, True), True)["text"]
    assert "head and pointer decisions" in RP7.claim("M4", B(True, True), None)["text"]
    assert "head and pointer decisions" in RP7.claim("M4", B(True, False), False, 0.12)["text"] and \
        "head and pointer" not in RP7.claim("M4", B(True, False), True)["text"] and \
        "carried by refusal decisions" in RP7.claim("M5", B(True, False))["text"] and "head and pointer" not in RP7.claim("M5", B(True, True))["text"]
    assert "refuses every request" in RP7.claim("M5", B(False, False, ["below always-refuse"]))["text"]
    # decision tables (design 1.4), first match wins; an undecided needed cell -> inconclusive
    d4 = lambda *c: RP7.decide7(RP7.DEC_M4, c)["answer"]  # noqa: E731
    d5 = lambda *c: RP7.decide7(RP7.DEC_M5, c + ("any",))["answer"]  # noqa: E731
    assert [d4("holds", "holds", "holds"), d4("holds", "holds", "fails"), d4("holds", "fails", "holds"), d4("fails", "holds", "holds"),
            d4("holds", "inconclusive", "fails"), d4("fails", "missing", "missing")] == \
        ["values", "width", "fill", "structure", "inconclusive", "structure"]
    assert [d5("holds", "holds"), d5("holds", "fails"), d5("fails", "holds"), d5("fails", "fails"), d5("inconclusive", "fails")] == \
        ["enough", "boundary", "structure", "both", "inconclusive"]
    assert RP.DECISION[0][1] == "representation"                                   # r6_report's table is put back
    # lift rule and three-way quantity; row sets that differ are read on the intersection
    up, dn = _mk(set(range(16)), 20, 20), _mk(set(range(4)), 20, 20)
    L = {"os_m4": up, "osh_m4": dn, "os_m2": dict(list(up.items())[:15])}
    assert RP7.lift(L, "x", "os_m4", "osh_m4")["verdict"] == "up" and RP7.lift(L, "x", "osh_m4", "os_m4")["verdict"] == "down"
    assert RP7.lift(L, "x", "os_m4", "os_m4")["verdict"] == "unresolved" and RP7.lift(L, "x", "os_m4", "nope")["verdict"] == "missing"
    q = RP7.lift(L, "x", "os_m4", "os_m2")
    assert q["n"] == 15 and "row sets differ" in q["flag"]
    # value-path condition V
    assert RP7.value_path({"m4": up, "m4p": dn}, {"H7c-3": {"verdict": "fails"}})[0] is True
    assert RP7.value_path({"m4": dn, "m4p": up}, {"H7c-3": {"verdict": "holds"}})[0] is True
    assert RP7.value_path({"m4": up, "m4p": up}, {"H7c-3": {"verdict": "inconclusive"}})[0] is False
    assert RP7.value_path({}, {})[0] is None
    # pooled bootstrap, stratified by set; the at / on rows are dropped by full id
    a_, b_ = ([1] * 30 + [0] * 70, [1] * 40 + [0] * 60), ([1] * 45 + [0] * 5, [1] * 45 + [0] * 5)
    pr = RP7.pooled_ratio([a_, b_])
    assert (pr["n"], pr["right"], pr["right_ar"], pr["pass"]) == (150, 75, 85, False) and pr == RP7.pooled_ratio([a_, b_])
    assert pr["ci"][0] < 75 / 85 < pr["ci"][1] and RP7.pooled_ratio([b_])["ci"] == [1.0, 1.0]
    f3 = {n: {"heldout_fresh3_" + k[1:].zfill(4): dict(v, id="heldout_fresh3_" + k[1:].zfill(4)) for k, v in rows.items()}
          for n, rows in R.items()}
    f3 = {n: {**rows, "heldout_fresh3_0107": dict(rows["heldout_fresh3_0000"], id="heldout_fresh3_0107")} for n, rows in f3.items()}
    f4 = {n: {**rows, "heldout_fresh4_0107": dict(rows["r00"], id="heldout_fresh4_0107")} for n, rows in R.items()}
    pa, pb = RP7.pooled([f3, f4]), RP7.pooled([f3, f4], RP7.FRESH3_AT_ON)
    assert pa["comparator"] == "ar6" and pa["quantities"]["m3 / ar6, all rows"]["n"] == 42 and \
        pb["quantities"]["m3 / ar6, all rows"]["n"] == 41 and pb["quantities"]["m3 / ar6, call rows"]["n"] == 21   # fresh4_0107 stays
    assert abs(pa["always_refuse"] - 20 / 42) < 1e-12
    # a report from files: every section carries the floor; verdicts in the JSON; no model, no split
    with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
        osr = {"os_ar6": up, "osw_ar6": up, "os_r2_ar8": dn, "osw_r2_ar8": dn, "os_m4": dn, "osh_m4": dn, "osws_m4": up, "osw_m4": up,
               "os_m5": up, "os_m5f": dn, "osw_m2": up, "os_m2": dn, "osws_m4p": dn, "m4p": R["m5"], "m4w": R["m5"], "m5_2f": R["m5"],
               "m4k2": R["m4"], "x_m3_pad": R["m3"], "x_m3_pad_oco": R["m4"]}
        for n, rows in {**R, **osr}.items():
            json.dump({"summary": {"arm": n}, "rows": list(rows.values())}, open(os.path.join(d, f"eval_r7_syn_{n}.json"), "w"))
        with contextlib.redirect_stdout(io.StringIO()):
            out = RP7.main(["--dir", d, "--tag", "syn", "--out", os.path.join(d, "t.md"), "--json", os.path.join(d, "t.json")])
            # the report of chain B step 9.4: only the ARs, references and M4 + M5 exist; with r7_selected.json it is bound
            d9 = os.path.join(d, "s9")
            os.makedirs(d9)
            for n in ("ar6", "r2_ar8", "m3", "m4", "m5"):
                json.dump({"summary": {"arm": n, "split": "heldout_fresh4", "ckpt_sha256": {f"{n}_ckpt": n.upper()}, "wsrc": "top" if n == "m4" else None,
                                       "score": "sum" if n == "m5" else None}, "rows": list(R[n].values())}, open(os.path.join(d9, f"eval_r7_p_{n}.json"), "w"))
            sel9 = {"smoke": False, "m4": {"sha256": "M4", "wsrc": "top"}, "m5": {"sha256": "M5", "score": "sum"}, "m5f": {"sha256": "x"}}
            json.dump(sel9, open(os.path.join(d9, "r7_selected.json"), "w"))
            o9 = RP7.main(["--dir", d9, "--tag", "p", "--json", os.path.join(d9, "v.json")])
            json.dump(dict(sel9, m4={"sha256": "M4", "wsrc": "marg"}), open(os.path.join(d9, "r7_selected.json"), "w"))
            assert "not the selected configuration" in raises(lambda: RP7.main(["--dir", d9, "--tag", "p", "--json", os.path.join(d9, "w.json")]))
        v9 = json.load(open(os.path.join(d9, "v.json")))
        assert o9["selected_config_checked"] == ["m4", "m5"] and v9["primary"]["comparator"] == "ar6" and out["selected_config_checked"] is None
        assert (v9["primary"]["results"]["m4"]["all"]["verdict"], v9["primary"]["results"]["m4"]["call"]["verdict"],
                v9["primary"]["results"]["m5"]["all"]["verdict"]) == ("PASS", "PASS", "FAIL") and v9["secondaries"]["m4w"]["all"]["verdict"] == "missing"
        md = open(os.path.join(d, "t.md")).read()
        js = json.load(open(os.path.join(d, "t.json")))
    secs = md.split("\n## ")[1:]
    assert len(secs) >= 12 and all("always refuse" in s for s in secs), [s.split("\n")[0] for s in secs if "always refuse" not in s]
    assert "| always refuse | 20 | 0.500 |" in md and "| always refuse | 0.000 | 0.000 |" in md
    assert js["primary"]["comparator"] == "ar6" and js["always_refuse"] == [10, 20] and out["claims"]["M4"]["kind"] == "head/pointer pass"
    assert js["h7c"]["H7c-2'"]["verdict"] == "holds" and js["h7c"]["H7c-3"]["verdict"] == "fails" and js["h7c"]["H7c-4"]["verdict"] == "holds"
    assert js["h7c"]["H7c-3"].get("flag", "").startswith("comparator-sensitive")       # r2_ar8|OS is weaker: holds there
    assert js["decisions"]["M4"]["cols"][1:] == ["holds", "fails"] and js["continuity"]["osw_m4/os"]["verdict"].startswith("no verdict")
    assert js["lifts"]["L4"]["verdict"] == "up" and js["lifts"]["L3"]["verdict"] == "holds" and js["lifts"]["L9"]["verdict"] == "up"
    assert "order-sensitive" in js["secondaries"]["x_m3_pad"]["flags"] and "below always-refuse" in js["secondaries"]["x_m3_pad"]["flags"]
    assert js["h7c6"]["all"]["verdict"] == "FAIL" and js["overall"] == ""                # M4 passes: no "both fail" sentence
    say(22, "OK A* once on all rows (call-row bar uses it also when the other AR is stronger there), integer verdict (PASS at 108 "
            "of 120 where the float test fails), same-width baseline per slot kind, bound7 (fresh4 files == r7_selected.json), "
            "the step-9.4 report from the primary files alone, four-way "
            "labels, Holm per row set, floor and below-floor flag, claim table, decision tables, lift rule, V, pooled "
            f"bootstrap; {len(secs)} report sections all carry the always-refuse line")


# ----------------------------------------------------------------------------- 23
def check23():
    """r7_bench on 3 heldout_clean rows, CPU, 1 rep, scratch: every factory reproduces r7_eval's texts and forward
    counts; the AR chunks equal the eval's chunks[1:]; the M4 run with an AR holds S1, S2 and S3; strict JSON;
    no overwrite; r7_report.speed reads the files."""
    import r7_bench as B7
    import r7_eval as E7
    import r7_report as RP7
    from common import DATA
    ck, rf, th = smoke7(), os.path.join(DATA, "heldout_clean.jsonl"), torch.get_num_threads()
    arms = {"m4": "m4", "m4w": "m4", "m4p": "m4", "m4k2": "m4", "m5": "m5", "m5_2f": "m5"}
    try:
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            w = E7.main(["--rows-file", rf, "--limit", "10", "--arms", ",".join(arms) + ",ar", "--ar-name", "r2_ar8", "--ar-ckpt", R2,
                         "--tag", "b", "--no-log", "--out-dir", d, "--threads", "1"] + flat(ck))
            base = ["--device", "cpu", "--threads", "1", "--limit", "3", "--reps", "1", "--warmup-pass", "0", "--warmup-rows", "0",
                    "--no-log", "--out-dir", d, "--steps", "1", "--rows-file", rf]
            run = lambda n, extra: B7.main(base + ["--tag", n, "--diff-ckpt", ck[f"--{arms[n]}-ckpt"], "--diff-decoder",  # noqa: E731
                                                  f"r7_bench:{n}_factory", "--diff-cfg", json.dumps({"ckpt": ck[f"--{arms[n]}-ckpt"]}),
                                                  "--diff-name", n, "--ref", f"{n}_S1={w[n]}"] + extra)
            ar = ["--ar-ckpt", R2, "--ref", f"car_copy_range={w['r2_ar8']}"]
            run("m4", ar)
            for n in list(arms)[1:]:
                run(n, ["--ar-cfg", ""])
            err = raises(lambda: run("m4", ar))
            assert err and "never overwritten" in err
            err = raises(lambda: B7.main(base + ["--tag", "x", "--diff-ckpt", ck["--m5-ckpt"], "--diff-decoder", "r7_bench:m4_factory",
                                                 "--diff-cfg", json.dumps({"ckpt": ck["--m4-ckpt"]})]))
            assert err and "must be the same checkpoint" in err                       # head of one model, trunk of another
            os.chdir(HERE)

            def strict(t):
                def bad(x):
                    raise ValueError(x)
                return json.loads(open(os.path.join(d, f"r5_bench_{t}.json")).read(), parse_constant=bad)
            Bn = {n: strict(n) for n in arms}
            S = RP7.speed([os.path.join(d, "r5_bench_m4.json")])
            ref = {x["id"]: x for x in json.load(open(w["r2_ar8"]))["rows"]}
    finally:
        torch.set_num_threads(th)
        os.chdir(HERE)
        B7.RB.B.HERE = HERE                           # r6_bench --out-dir leaves r5_bench pointing at the scratch directory
    lim = {"m4": 1, "m4w": 1, "m4p": 0, "m4k2": 2, "m5": 1, "m5_2f": 2}
    for n, b in Bn.items():
        v = b["summary"]["verification"][f"{n}_S1"]
        assert v["rows"] == 3 and v["text_equal"] == 3 and v["forwards_equal"] == 3, (n, v)
        assert all(r[f"{n}_S1"]["forwards"] <= lim[n] for r in b["rows"]), n
        assert b["summary"]["arms"][f"{n}_S1"]["resolved"]["decoder"] == f"r7 {n}"
    b = Bn["m4"]
    assert b["summary"]["ar_lead_fused"]
    v = b["summary"]["verification"]["car_copy_range"]
    assert v["rows"] == 3 and v["text_equal"] == 3 and v["forwards_equal"] == 3 and v["chunks_equal"] == 3, v
    assert all(r["car_copy_range"]["chunks"] == ref[r["id"]]["chunks"][1:] for r in b["rows"])
    sp = b["summary"]["m4_S1"]["speedup_vs_car_copy_range"]
    assert sp["decode_ms"]["ratio"] > 0 and sp["prefill_decode_ms"]["ratio"] > 0 and sp["engine_head"]["t1b/cpu"]["ratio"] > 0   # S1, S2, S3
    assert len(S) == 1 and S[0]["arm"] == "m4_S1" and S[0]["ar"] == "car_copy_range" and set(S[0]["claims"]) == {"S1", "S2", "S3"}
    assert abs(S[0]["S3"]["ms"]["ratio"] - sp["engine_head"]["t1b/cpu"]["ratio"]) < 1e-9 and set(S[0]["S3"]) == {"ms", "ms_fl20", "ms_fl8"}
    assert S[0]["S3"]["ms_fl8"]["ratio"] <= S[0]["S3"]["ms_fl20"]["ratio"] <= S[0]["S3"]["ms"]["ratio"]       # full logits cost the fill only
    assert len(RP7.t_speed(S)) == 3 and R4.get_grammar4.__module__ == "r4_decode"
    say(23, f"OK r7_bench: six factories == r7_eval texts and forwards on 3 rows; AR chunks == eval chunks[1:]; M4 vs AR S1 "
            f"{sp['decode_ms']['ratio']:.2f}x, S2 {sp['prefill_decode_ms']['ratio']:.2f}x, S3 {sp['engine_head']['t1b/cpu']['ratio']:.2f}x "
            "(smoke timing, 3 rows); strict JSON; no overwrite")


# ----------------------------------------------------------------------------- 25
class Poison(dict):
    """A row whose gold fields raise when read: only the prompt view (id, tools, prompt_ids) is readable."""

    def __getitem__(self, k):
        if k not in ("id", "tools", "prompt_ids"):
            raise AssertionError(f"gold field {k!r} was read")
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        return self[k]


def regold(r, how):
    """A copy of row r with the same gold structure and call order but other gold VALUES:
      any   every value replaced (a string by a request span of another token width when there is one)
      str   copy-string slots: another request span of the SAME token width; every other slot replaced freely
      all   every slot: another value of the SAME token width (kept when there is none)
    -> (row, number of values that changed, number of copy-string values that changed)."""
    import r6_decode as X
    g, st, tools = X.grammar(r, tok), C.gold_structure(r["calls"], r["tools"]), r["tools"]
    cands, gw = C.row_cands(r, tok, C.prompt_layout(r, tok)), C.row_targets(r, tok)["widths"]
    calls, n, nc = [], 0, 0
    for c in r["calls"]:
        args = {}
        for k, v in c["arguments"].items():
            s = (c["name"], k)
            sch = C._schema(tools, *s)
            copy = g.slots[C.uid_of(st, tools, s)]["kind"] == "copy"
            same = how == "all" or (how == "str" and copy)
            if "enum" in sch:
                pool = [x for x in sch["enum"] if x != v]
            elif sch.get("type") in ("integer", "number"):
                pool = [x for x in (v + dv for dv in (1, -1, 2, -2, 3, -3, 5, -5, 10, -10)) if R4.in_range(x, sch)]
            else:
                pool = [x for x in cands[s]["values"] if x.casefold() != v.casefold()] if cands[s]["kind"] == "span" else []
                if not same:
                    pool = [x for x in pool if K.cand_width(x, sch, tok) != gw[s]] or pool
            if same:
                pool = [x for x in pool if K.cand_width(x, sch, tok) == gw[s]]
            args[k] = pool[0] if pool else v
            n += bool(pool)
            nc += bool(pool) and copy
        calls.append({"name": c["name"], "arguments": args})
    r2 = dict(r, calls=calls)
    w2 = C.row_targets(r2, tok)["widths"]
    assert C.gold_structure(calls, tools) == st and (how != "all" or w2 == gw) and \
        (how != "str" or all(w2[s] == gw[s] for s in gw if g.slots[C.uid_of(st, tools, s)]["kind"] == "copy"))
    return r2, n, nc


def check25():
    """Gold isolation.  (1) No gold reaches a non-oracle arm: every such arm decodes a row whose gold fields raise on
    access.  (2) An oracle arm receives what it claims and nothing more: its output does not change when the gold
    values are replaced by other values that keep exactly the claimed oracle (structure; + the token widths of the
    copy-string slots; + all token widths; gold call order), and the replacement does change an arm with a larger
    oracle.  Round-6 os_m1 / osw_m1 are left out: they pin the gold PATH by design (r6_design 5.4)."""
    import r6_decode as X
    import r6_eval as E
    import r7_decode as Y
    import r7_eval as E7
    a, M = models7()
    non = [x for x in list(E7.ARMS7) + list(E7.VARIANT) + sorted(E7.R6_ARMS - {"m1"}) if not E7.is_oracle(x)]
    assert set(non) == {"m4", "m4_top", "m4_marg", "m4w", "m4p", "m4p_pruned", "m4poe", "m4k2", "m4k2_sum", "m4k2_mean", "m5", "m5_sum",
                        "m5_norm", "m5_2f", "m5f", "x_m3_pad", "ar", "m2", "m2p", "m2ptr", "m3", "m3pruned"}, non
    hc = rows_of("heldout_clean")
    rows = [r for r in hc if K.is_reordered(r)][:2] + [r for r in hc if not r["calls"]][:2] + \
        [r for r in hc if r["calls"] and not K.is_reordered(r)][:6]
    n = Counter()
    for r in rows:
        rc, rp = E7.Row7(a, M, r, tok), E7.Row7(a, M, Poison(r), tok)
        assert raises(lambda: rp.r["calls"]) and raises(lambda: rp.r.get("target_ids")) and rp.rv == rc.rv
        for arm in non:
            assert E7.arm_out7(arm, rp) == E7.arm_out7(arm, rc), (r["id"], arm)
            n["non-oracle decodes on a poisoned row"] += 1
        for cfg in E.M1_CONFIGS.split(","):
            x, y = E7.arm_out7("m1", rp, cfg), E7.arm_out7("m1", rc, cfg)
            assert x["text"] == y["text"] and x["response"] == y["response"], (r["id"], cfg)
        assert raises(lambda: E7.arm_out7("os_m4", E7.Row7(a, M, Poison(r), tok)))            # an oracle arm does read gold
    claims = {"any": ["os_m4", "osh_m4", "os_m4p", "os_m5", "os_m5_2f", "os_m5f", "os_m5f_canon", "os_m2", "os_m2_canon", "os_m2p",
                      "os_m3", "os_ar", "m2_oco", "m5f_oco", "x_m3_pad_oco"],                                  # structure (or order) only
              "str": ["osws_m4", "osws_m4p", "osws_m3", "osws_m2p", "osws_m2", "osws_unif", "osw_ar"],          # + copy-string widths
              "all": ["osw_m4", "osw_m2", "osw_m2_canon", "osw_m2p"]}                                           # + all widths
    assert {x for v in claims.values() for x in v} | {"os_m1", "osw_m1"} == \
        {x for x in list(E7.ARMS7) + list(E7.VARIANT) + sorted(E7.R6_ARMS) if E7.is_oracle(x)}
    moved = Counter()
    osr = [r for r in os_rows7("heldout_clean") if gold_vals(r)]
    has = lambda r: bool(Y.copy_slots(X.grammar(r, tok), E.gold_struct(r), r["tools"]))  # noqa: E731
    pick = [r for r in osr if has(r)][::7][:8] + [r for r in osr if not has(r)][::20][:3] + [r for r in osr if K.is_reordered(r)][:2]
    for r in pick:
        rc = E7.Row7(a, M, r, tok)
        for how, arms in claims.items():
            r2, k, kc = regold(r, how)
            if not k:
                continue
            n[f"rows regolded ({how})"] += 1
            n[f"copy-string values replaced ({how})"] += kc
            rc2 = E7.Row7(a, M, r2, tok)
            for arm in arms:
                x, y = E7.arm_out7(arm, rc2), E7.arm_out7(arm, rc)
                if arm == "osw_ar":                    # its row RECORDS every gold width; the automaton reads the
                    x, y = dict(x, widths=None), dict(y, widths=None)          # copy-string ones only (check 21)
                assert x == y, (r["id"], how, arm)
                n["oracle outputs unchanged"] += 1
            for big in {"any": ("osw_m4", "osws_m4p", "osws_m3", "osws_m2", "osw_m2p"), "str": ("osw_m4", "osw_m2p"), "all": ()}[how]:
                moved[(how, big)] += E7.arm_out7(big, rc2) != E7.arm_out7(big, rc)       # the replacement is not a no-op
    assert n["rows regolded (any)"] >= 10 and n["rows regolded (str)"] >= 10 and n["rows regolded (all)"] >= 8, n
    assert n["copy-string values replaced (str)"] >= 6 and n["copy-string values replaced (all)"] >= 6, n
    assert moved[("any", "osw_m4")] >= 3 and moved[("any", "osws_m4p")] + moved[("any", "osws_m3")] + moved[("any", "osws_m2")] >= 3, moved
    # the _oco arms get the gold call ORDER: a head structure with gold's tool set comes out in gold order, any other unchanged
    for r in [r for r in hc if len(r["calls"]) == 2]:
        rc = E7.Row7(a, M, r, tok)
        st, so = rc.structure("m2"), rc.variant(oco=True).structure("m2")
        gold = [c["name"] for c in r["calls"]]
        if sorted(t for t, _ in st) == sorted(gold):
            assert [t for t, _ in so] == gold and sorted(so) == sorted(st)
            n["oco: head tool set == gold's"] += 1
            n["oco: order changed"] += so != st
        else:
            assert so == st
    assert n["oco: order changed"] >= 1, n
    say(25, f"OK gold isolation: {dict(n)}; a replacement moved a larger-oracle arm on {dict((f'{h}:{b}', v) for (h, b), v in moved.items())} rows")


CHECKS.update({9: check9, 11: check11, 12: check12, 13: check13, 14: check14, 15: check15, 17: check17, 18: check18,
               19: lambda _shared=CHECKS[19]: (_shared(), check19_row7()), 21: check21, 22: check22, 23: check23, 25: check25})


# ----------------------------------------------------------------------------- 26
def check26():
    """r7_select.py and r7_make_prereg.py on synthetic chain outputs in a scratch directory (no model, no real
    checkpoint): the extension decision and every selection go through r7_train.main; after a rerun the candidates are
    the rerun's only; ties go to the earlier checkpoint, then the first knob; an untrained arm is null; the prereg has
    no placeholder left, pastes the rule and the design word for word, is refused by the fresh4 guard until it is
    read-only and named r7_prereg.md; verify catches a changed file; the addendum is refused after a seed's fresh4 eval."""
    import shutil
    import r7_eval as E7
    import r7_make_prereg as MP
    import r7_select as S
    import r7_train as T
    keep = T.exact_parts
    text = "## 1. A\na\n### 1.1 B\nb\n## 2. C\nc\n"
    assert MP.section(text, "## 1. ") == "## 1. A\na\n### 1.1 B\nb" and MP.section(text, "### 1.1 ") == "### 1.1 B\nb"
    assert MP.demote(text).startswith("#### 1. A\na\n##### 1.1 B") and raises(lambda: MP.section(text, "## 3. "))
    assert MP.sub1("a <x> b", "<x>", "y") == "a y b" and raises(lambda: MP.sub1("a b", "<x>", "y")) and raises(lambda: MP.sub1("<x><x>", "<x>", "y"))
    assert MP.setline("p 1\nq 2", "q", "z") == "p 1\nz" and raises(lambda: MP.setline("p 1\np 2", "p", "z"))
    rule = open(os.path.join(HERE, "r7_selection_rule.md"), encoding="utf-8").read()
    assert MP.section(rule, "## 5. ").startswith("## 5. Comparator rule") and "## 6." not in MP.section(rule, "## 5. ")

    def ev(d, tag, name, split, right, n=300, call=186, **summ):
        rows = [{"id": f"{split}_{i:04d}", "exact": i < right, "gold": [{"name": "t"}] if i < call else []} for i in range(n)]
        json.dump({"summary": {"kind": "r7_eval", "arm": name, "split": split, **summ}, "rows": rows},
                  open(os.path.join(d, f"eval_r7_{tag}_{name}.json"), "w"))

    def dev(d, run, step, name, hc, hf, **summ):
        field, c = ("m5f_heads", f"r7_m5f_heads_s{step}.pt") if name == "m5f" else (f"{name[:2]}_ckpt", f"r7_{run}_s{step}.pt")
        if os.path.exists(os.path.join(d, c)):                 # r7_eval.write7: the hash of the checkpoint the arm loaded
            summ = {"ckpt_sha256": {field: MP.sha256(os.path.join(d, c))}, **summ}
        for sp, k in (("heldout_clean", hc), ("heldout_fresh", hf)):
            ev(d, f"r7d_{run}_s{step}_{sp}", name, sp, k, **summ)

    def ckpt(d, name, step):
        torch.save({"step": step, "gamma": 1.0, "lr": 1e-4, "seed": 0, "init": "ckpt/x.pt", "curve": [
            {"step": step, "L_head": 1.5, "L_tok": 0.25, "gn_trunk_tok": 3.0, "gn_trunk_head": 2.0, "s_per_step": 1.0},
            {"step": step, "fill": {"lt": 0.5, "fx": 0.75, "lt_reordered": 2.0, "lt_same": 0.25}}]}, os.path.join(d, name))

    pil = lambda: {"s": [0, 100, 200, 300], "LH": [5, 4, 3.5, 3.0], "LT": [0.5, 0.5, 0.5, 0.5], "FX": [0.5] * 4, "PX": [0.1, 0.2, 0.3, 0.4],  # noqa: E731
                   "LT_reordered": [5.0] * 4, "finite": True, "diverged": False}
    try:
        with tempfile.TemporaryDirectory(dir=SCRATCH) as d:
            sm = ["--dir", d, "--ckpt-dir", d, "--smoke"]
            for arm in ("m4", "m5"):
                json.dump({"status": "chosen", "gamma": 1.0, "lr": 1e-4, "arm": arm, "pilots": {"g1_lr0.0001": pil(), "g0.1_lr0.0001": pil()}},
                          open(os.path.join(d, f"r7_gamma_{arm}.json"), "w"))
            # M4: 4000 - 3000 = +0.01 on the first knob -> no rerun; the best E is shared by s3000_marg, s4000_top, s4000_marg
            for n, (top, marg, ptr) in {2000: (150, 150, 140), 3000: (156, 159, 141), 4000: (159, 159, 150)}.items():
                ckpt(d, f"r7_m4_s{n}.pt", n)
                dev(d, "m4", n, "m4_top", top, top), dev(d, "m4", n, "m4_marg", marg, marg), dev(d, "m4", n, "m4p", ptr, ptr)
            # M5: +0.05 and positive on both sets -> rerun; the 4000-step run's files are then not candidates
            for n, k in {2000: 100, 3000: 120, 4000: 135}.items():
                dev(d, "m5", n, "m5_sum", k, k), dev(d, "m5", n, "m5_norm", 299, 299)
            for n in range(2000, 8001, 1000):
                ckpt(d, f"r7_m5x_s{n}.pt", n)
                dev(d, "m5x", n, "m5_sum", 130, 130), dev(d, "m5x", n, "m5_norm", 140 if n == 6000 else 131, 131)
            for n, k in {1000: 90, 2000: 80, 3000: 90}.items():
                ckpt(d, f"r7_m5f_heads_s{n}.pt", n)
                dev(d, "m5f", n, "m5f", k, k)
            assert S.main(["ext", "--arm", "m4"] + sm) is False and S.main(["ext", "--arm", "m5"] + sm) is True
            assert raises(lambda: S.main(["ext", "--arm", "m4"] + sm))                       # the rule is applied once
            old = open(os.path.join(d, "r7_m4_s2000.pt"), "rb").read()     # a checkpoint trained again after its dev evals
            open(os.path.join(d, "r7_m4_s2000.pt"), "ab").write(b"x")
            assert "Move the eval files" in raises(lambda: S.main(["base"] + sm)) and not os.path.exists(os.path.join(d, "r7_selected_base.json"))
            open(os.path.join(d, "r7_m4_s2000.pt"), "wb").write(old)
            b = S.main(["base"] + sm)
            assert (b["m4"]["label"], b["m4"]["run"], b["m4"]["horizon"], b["m4"]["wsrc"]) == ("s3000_marg", "m4", 4000, "marg")
            assert b["m4"]["ckpt"].endswith("r7_m4_s3000.pt") and b["m4"]["sha256"] == MP.sha256(b["m4"]["ckpt"])
            assert (b["m5"]["label"], b["m5"]["run"], b["m5"]["horizon"], b["m5"]["steps"]) == ("s6000_norm", "m5x", 8000, list(range(2000, 8001, 1000)))
            assert b["m5f"]["label"] == "s1000" and b["m4p_star"]["label"] == "s4000" and b["m4"]["train"]["LT_reordered"] == 2.0
            assert raises(lambda: S.main(["base"] + sm)) and raises(lambda: S.main(["final"] + sm))   # no overwrite; K2 files missing
            dev(d, "m4", 3000, "m4k2_sum", 160, 160), dev(d, "m4", 3000, "m4k2_mean", 160, 160)
            dev(d, "m4", 3000, "m4w", 120, 120), dev(d, "m4", 3000, "m4poe", 158, 158), dev(d, "m5x", 6000, "m5_2f", 139, 139)
            f = S.main(["final"] + sm)
            assert f["m4k2"]["k2"] == "sum" and abs(f["dev"]["m5_2f"]["all"] - 139 / 300) < 1e-9 and f["dev"]["m4p"] == b["m4p_star"]["candidates"]["s3000"]
            # ---- the prereg
            for n in MP.ZERO:
                for sp in T.PILOT_SETS:
                    ev(d, f"r7z_{sp}", n, sp, 100)
            for sp in T.PILOT_SETS:
                json.dump({"summary": {"expected_exact": 0.5}, "rows": [{"id": "x", "p": 0.5}] * 4}, open(os.path.join(d, f"eval_r7_r7z_{sp}_osws_unif.json"), "w"))
            assert MP.counts(os.path.join(d, "eval_r7_r7z_heldout_clean_m3.json")) == (100, 300, 100, 186)
            json.dump({"rows": 300, "call_rows": 186, "refusal_rows": 114, "os_subset": 178, "os_same_in_both_orders": True, "os_pad": 178,
                       "reach_words": 172, "reach_nowords": 168, "os_and_reach": 170, "fmt_slot_rows": 6, "reordered_rows": list("abcdefg"),
                       "two_call_rows": 18, "set_b": 285}, open(os.path.join(d, "r7_reach_fresh4.json"), "w"))
            MP.dev_facts(d, True)
            out = MP.prereg(d, True)
            doc = open(out, encoding="utf-8").read()
            assert doc.count("## 6. sha256") == 1 and "@@" not in doc and "<!--" not in doc and "TEMPLATE" not in doc
            for x in ("#### 5. Comparator rule", "##### 1.3 What may be claimed", "##### 1.6 Conventions", "##### 5.6 Speed", "r7_m4_s3000.pt",
                      "RERUN, 8000 steps", "r7_m5x_s6000.pt", "`wsrc` = marg", "`k2` = sum", "OS rows 178/186", "set (b) of H7c-5 has 285 rows",
                      "Minimum detectable gap", K.FRESH4_SHA):
                assert x in doc, x
            assert MP.section(rule, "## 6. ").split("\n", 1)[1] in doc and raises(lambda: MP.prereg(d, True))      # word for word; no overwrite
            g = lambda p: raises(lambda: E7.fresh4_guard("heldout_fresh4", "", p, False), SystemExit)  # noqa: E731
            assert "writable" in g(out)
            os.chmod(out, 0o444)
            assert g(out) is None and MP.verify(out, False) > 60
            other = os.path.join(d, "r7_prereg_copy.md")
            shutil.copy(out, other)
            assert "not named" in g(other)
            open(os.path.join(d, "r7_dev_facts.md"), "a").write("edited\n")
            assert "changed" in raises(lambda: MP.verify(out, False))
            # ---- an arm that rule 3 step 5 leaves untrained
            d2 = os.path.join(d, "nt")
            shutil.copytree(d, d2, ignore=shutil.ignore_patterns("r7_selected*", "r7_prereg*", "nt"))
            json.dump({"status": "not_trained", "arm": "m5", "pilots": {}}, open(os.path.join(d2, "r7_gamma_m5.json"), "w"))
            b2 = S.main(["base", "--dir", d2, "--ckpt-dir", d2, "--smoke"])
            f2 = S.main(["final", "--dir", d2, "--ckpt-dir", d2, "--smoke"])
            assert b2["m5"] is None and f2["m4"]["label"] == "s3000_marg" and "m5_2f" not in f2["dev"]
            assert "NOT TRAINED (rule 3 step 5)" in open(MP.prereg(d2, True), encoding="utf-8").read()
            # ---- the addendum
            for k in (1, 2):
                ckpt(d, f"r7_m4_seed{k}_s3000.pt", 3000)
                dev(d, f"m4_seed{k}", 3000, "m4", 150 + k, 150)
            MP.addendum(d, d, True)
            add = os.path.join(d, "r7_prereg_addendum.md")
            assert MP.verify(add, True) == 2 and "r7_m4_seed2_s3000.pt" in open(add).read()
            os.remove(add)
            ev(d, "r7p_seed1", "m4", "heldout_clean", 1)
            assert "BEFORE" in raises(lambda: MP.addendum(d, d, True))
    finally:
        T.exact_parts = keep                                   # r7_select --smoke swaps it for the run
        os.chdir(HERE)
    say(26, "OK r7_select: extension once, rerun candidates only, ties (s3000_marg, s1000), untrained arm null; r7_make_prereg: no "
            "placeholder left, rule and design pasted word for word, guard refuses until read-only and named r7_prereg.md, verify "
            "catches an edited file, addendum refused after a seed's fresh4 eval")


CHECKS.update({26: check26})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", default="2,3,5,10,20,7,19,4,6,1,8,24,26,16,9,11,13,14,18,21,22,25,17,15,23,12")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--train-rows", type=int, default=0, help="check 4: about N evenly spaced train_r3 rows (0 = all)")
    ap.add_argument("--equiv-rows", type=int, default=0, help="check 12: the first N heldout_fresh rows (0 = all 300)")
    ap.add_argument("--m4-ckpt", default="", help="checks 15 / 17 / 19 / 23 / 25: an r7_train checkpoint (default: scratch smoke files)")
    ap.add_argument("--m5-ckpt", default="")
    ap.add_argument("--m5f-heads", default="")
    a = ap.parse_args()
    OPT.__dict__.update(equiv_rows=a.equiv_rows, m4_ckpt=a.m4_ckpt, m5_ckpt=a.m5_ckpt, m5f_heads=a.m5f_heads)
    torch.set_num_threads(a.threads)
    random.seed(0)
    os.makedirs(SCRATCH, exist_ok=True)
    fns = {**CHECKS, 4: lambda: check4(a.train_rows)}
    t0 = time.time()
    for n in [int(x) for x in a.checks.split(",") if x]:
        t = time.time()
        fns[n]()
        print(f"[check {n}] {time.time() - t:.0f}s", flush=True)
    print(f"ALL REQUESTED CHECKS PASSED ({a.checks}) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
