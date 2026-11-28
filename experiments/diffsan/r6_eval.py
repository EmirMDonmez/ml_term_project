"""Round 6 accuracy runner (r6_design.md 5.2-5.4).  CPU, batch 1, one prompt prefill per row and trunk.

Arms (--arms, comma list):
  m1          M1 = r5 decoder on --m1-ckpt, configs --m1-configs (identical loop to r5e_primary.py)
  m2 m2p m2ptr m2lang m3 m3pruned cross      named cells (structure source x value filler, below)
  os_m2 osw_m2 os_m2p os_m3                  oracle-structure cells (OS subset only)
  os_m1 osw_m1                               M1|OS (L_head, broadcast struct mask) / M1|OSW (gold length, pin_row)
  os_ar       AR|OS on --ar-ckpt (reduced grammar, refusal + early close masked); file name os_<ar-name>
  osw_ar      AR|OSW (errata, post hoc): AR|OS with every copy slot restricted to request spans of the gold token
              width (the oracle M2|OSW gets); file name osw_<ar-name>
  osws_m2     errata, post hoc: gold structure, gold widths for copy-string slots only, width head elsewhere x fill
  osw_m2p     errata, post hoc: gold structure x M2-ptr pointer restricted to candidates of the gold token width
  ar          full constrained AR (r4_constrained_ar copy_range decode); file name <ar-name>
  fact        all 15 factorial cells fact_<src>_<fill>, src in m1 m2 m2ptr m3 gold, fill in fill m2ptr m3
Cells: m2 = m2 x fill, m2p = m2 x m2ptr, m2ptr = m2ptr x m2ptr, m3 = m3 x m3, cross = m3 x fill,
  m2lang = m2 x fill in the M2-lang grammar (appear numbers with words, email copy), m3pruned = m3 heads with
  candidate-based pruning x m3, os_* = gold x ..., osw_m2 = gold structure + gold widths x fill.
  fill = M2 width head + ONE diffusion forward of the frozen r5 trunk (tail --tail); m2ptr / m3 = pointer heads
  on their own trunk's prefill.  Structure 'm1' = the M1 S1 output parsed.
Gold is read only by the scorer and by the gold-structure arms (OS subset = call rows whose gold block
is in the Grammar4 copy+range language).
ERRATA 2026-11-26 (r6_ERRATA.md): the gold structure and the parsed M1 structure keep their own call order
(--os-order gold, the default): the r5 trunk was trained on targets in gold = query-mention order, so a skeleton in
tool-list order crosses the values of two-call rows whose mention order differs.  --os-order canonical reproduces
the round-6 files as run (tags r6p / r6s2).  --oracle-call-order (diagnostic) also puts a HEAD structure in gold call
order when its tool set equals gold's: an upper bound for a structure head that predicts the order.
heldout_fresh3 GUARD: refused unless --prereg is r6_prereg.md, exists, is read-only and holds the '## 6. sha256' block
with the fresh3 hash, except --reach (data only).  r6_guarded.py applies the same guard to other scripts.

usage: r6_eval.py --split dev --arms m2,m3,os_m2 --m2-heads H --m2ptr-heads P --m3-ckpt M --tag T [--ar-ref AR.json]
       r6_eval.py --reach --split heldout_fresh3        (M3 reach + OS subset size; loads no model)
writes <out-dir>/eval_r6_<tag>_<arm>.json (summary + rows, the r5e_primary row fields + structure, widths,
struct_ok, render_failed, forwards, m3_reachable, os), results.jsonl kind r6_eval and progress.log [r6:<log-tag>] unless --no-log.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

import torch

import data as D
import r4_constrained_ar as RA
import r4_decode as R4
import r5_decode as R5
import r6_common as C
import r6_decode as X
from common import append_result, load_model, DATA, HERE
from diffusion import EOS_ID, log_progress
from evaluate import score
from r3_common import add_seg, choose_len
from r4e_report import stage
from r6_report import decisions6 as decisions
from r5_dev import parse_name, str_anatomy, paired

FRESH3_SHA = "24b2d18c551ea6a00af9e546a4883b4ba5db182071ae1c0d2825927d62c1ad56"
M1_CONFIGS = "S1,S2_rr4-align-l2-smix-fa"
SRCS, FILLS = ("m1", "m2", "m2ptr", "m3", "gold"), ("fill", "m2ptr", "m3")
NAMED = {"m2": ("m2", "fill"), "m2p": ("m2", "m2ptr"), "m2ptr": ("m2ptr", "m2ptr"), "m3": ("m3", "m3"),
         "cross": ("m3", "fill"), "m2lang": ("m2", "fill_lang"), "m3pruned": ("m3pruned", "m3"),
         "os_m2": ("gold", "fill"), "osw_m2": ("gold", "fill_goldw"), "os_m2p": ("gold", "m2ptr"),
         "os_m3": ("gold", "m3"), "osws_m2": ("gold", "fill_goldw_str"), "osw_m2p": ("gold", "m2ptr_goldw")}
NAMED.update({f"fact_{s}_{f}": (s, f) for s in SRCS for f in FILLS})
OTHER = {"m1", "os_m1", "osw_m1", "os_ar", "osw_ar", "ar"}
SUBSET_ARMS = {"os_m1", "osw_m1", "os_ar", "osw_ar"}        # + every cell with src 'gold'


# ============================================================================ fresh3 guard
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def is_fresh3(split, rows_file):
    if split and "fresh3" in split:
        return True
    if rows_file:
        p = os.path.realpath(rows_file)
        return ("fresh3" in os.path.basename(p) or p == os.path.realpath(os.path.join(DATA, "heldout_fresh3.jsonl"))
                or sha256(p) == FRESH3_SHA)
    return False


def fresh3_guard(split, rows_file, prereg, reach):
    """Design 5.2 step 4: no model touches heldout_fresh3 before r6_prereg.md is frozen: the file must be named
    r6_prereg.md, exist, be read-only, and carry the runbook step-10 '## 6. sha256' block with the fresh3 hash
    (so another read-only file, e.g. r6_selection_rule.md, cannot stand in for it)."""
    if reach or not is_fresh3(split, rows_file):
        return
    p = prereg if os.path.isabs(prereg) else os.path.join(HERE, prereg)
    why = ("not named r6_prereg.md" if os.path.basename(p) != "r6_prereg.md" else "missing" if not os.path.exists(p)
           else "writable" if os.access(p, os.W_OK) else "")
    if not why:
        text = open(p, encoding="utf-8").read()
        why = "" if "## 6. sha256" in text and FRESH3_SHA in text.split("## 6. sha256", 1)[1] else \
            "no '## 6. sha256' block with the fresh3 hash"
    if why:
        raise SystemExit(f"REFUSED: heldout_fresh3 needs the frozen pre-registration r6_prereg.md ({p}: {why})")


# ============================================================================ rows
def load_eval_rows(split, rows_file, tok):
    if not rows_file:
        return C.load_rows(split, tok)             # train_r3 / dev (r3 load_split) or common.build_examples, sorted
    rows = sorted(RA.load_rows(argparse.Namespace(rows_file=rows_file, split=None), tok), key=lambda r: r["id"])
    add_seg(rows, tok)
    return rows


def gold_struct(r, order="gold"):
    """Gold structure in gold call order (errata: the order of the r5 diffusion targets); order='canonical' =
    tool-list order, as round 6 was run.  Every structure comparison in this file is order-insensitive."""
    st = C.gold_structure(r["calls"], r["tools"])
    return C.canonical(st, r["tools"]) if order == "canonical" else st


def goldw_cands(r, cands, tok):
    """Pointer candidates restricted to the gold token width of each gold slot (the oracle fill_goldw gets).  A slot
    with no candidate of that width keeps its full list."""
    gw = C.row_targets(r, tok)["widths"]

    def width(s, v):
        calls = [{"name": c["name"], "arguments": {k: (v if (c["name"], k) == s else x) for k, x in c["arguments"].items()}}
                 for c in r["calls"]]
        try:
            return C.row_targets({"tools": r["tools"], "calls": calls}, tok)["widths"].get(s)
        except (AssertionError, KeyError, ValueError):
            return None
    out = dict(cands)
    for s, w in gw.items():
        keep = [i for i, v in enumerate(cands[s]["values"]) if width(s, v) == w]
        if keep:
            out[s] = {k: [x[i] for i in keep] if isinstance(x, list) else x for k, x in cands[s].items()}
    return out


def gold_values(r):
    return {(c["name"], k): v for c in r["calls"] for k, v in c["arguments"].items()}


def struct_ok_of(pr, structure):
    """struct_ok (design 1): stage() is exact or 'structure right, a value wrong'.  A row whose DECODED structure
    (heads / gold) equals the gold one but whose values could not be rendered (FAILED: an empty M3 candidate list,
    no Viterbi path, no width) is struct_ok too, since structure means refusal + tool multiset + per-call key sets;
    it stays not exact.  Arms without a decoded structure (ar, m1) fall back to stage() only."""
    if pr["text"] == X.FAILED and structure is not None:
        key = lambda xs: sorted((t, tuple(sorted(k))) for t, k in xs)  # noqa: E731
        return key(structure) == key((c["name"], c["arguments"]) for c in pr["gold"])
    return stage(pr) in ("exact", "structure right, a value wrong")


def os_member(r, tok, order="gold"):
    """Call row whose gold block is in the Grammar4 copy+range language -> its oracle path, else None."""
    if not r["calls"]:
        return None
    calls, _ = C.render_calls(gold_struct(r, order), gold_values(r))
    return X.os_path(X.grammar(r, tok), calls)


def m3_reachable(r, tok, lay=None, words=True):
    if not r["calls"]:
        return True
    lay = lay or C.prompt_layout(r, tok)
    return all(C.row_targets(r, tok, C.row_cands(r, tok, lay, words))["pos"].values())


def reach_report(rows, tok):
    calls = [r for r in rows if r["calls"]]
    rw = [m3_reachable(r, tok) for r in calls]
    rn = [m3_reachable(r, tok, words=False) for r in calls]
    os_ = [os_member(r, tok) is not None for r in calls]
    ref = len(rows) - len(calls)
    return {"rows": len(rows), "call_rows": len(calls), "reach_words": sum(rw), "reach_nowords": sum(rn),
            "ceiling_words": (sum(rw) + ref) / len(rows), "ceiling_nowords": (sum(rn) + ref) / len(rows),
            "os_subset": sum(os_), "os_and_reach": sum(a and b for a, b in zip(os_, rw))}


# ============================================================================ models
def load_models(a, need):
    M = {}
    if need & {"r5", "m2", "m2ptr"}:
        M["r5"], _, M["lh"], _ = C.load_r6(a.m1_ckpt)
    for k, path in (("m2", a.m2_heads), ("m2ptr", a.m2ptr_heads)):
        if k in need:
            assert path, f"--{k}-heads is required for these arms"
            sd = torch.load(path, map_location="cpu")
            assert os.path.basename(sd["trunk"]) == os.path.basename(a.m1_ckpt), (path, sd["trunk"], a.m1_ckpt)
            M[k] = C.load_head(sd)
    if "m3" in need:
        assert a.m3_ckpt, "--m3-ckpt is required for these arms"
        M["m3_trunk"], M["m3"], _, _ = C.load_r6(a.m3_ckpt)
        assert M["m3"] is not None and M["m3"].cfg["values"], "M3 ckpt has no pointer SchemaHead"
    if "ar" in need:
        M["ar"] = load_model(a.engram_mode, torch.device("cpu"), a.ar_ckpt)
    for k in ("m2", "m2ptr"):
        if k in M:
            assert M[k].cfg["widths" if k == "m2" else "values"], (k, M[k].cfg)
    return M


def needs(arms):
    need = set()
    for arm in arms:
        if arm in ("m1", "os_m1", "osw_m1"):
            need.add("r5")
        elif arm in ("os_ar", "osw_ar", "ar"):
            need.add("ar")
        else:
            src, fill = NAMED[arm]
            need |= {"m1": {"r5"}, "gold": set(), "m3pruned": {"m3"}}.get(src, {src})
            need |= {"r5"} if fill == "fill_goldw" else {"m2", "r5"} if fill.startswith("fill") else {fill.split("_")[0]}
    return need


# ============================================================================ one row
class Row:
    """Lazily computed, memoised per-row state shared by every arm (one prefill per trunk)."""

    def __init__(self, a, M, r, tok):
        self.a, self.M, self.r, self.tok = a, M, r, tok
        self.rv = {"id": r["id"], "tools": r["tools"], "prompt_ids": r["prompt_ids"]}      # prompt view
        self.memo, self.fmemo = {}, {}
        self.order = getattr(a, "os_order", "gold")

    def get(self, k, fn):
        if k not in self.memo:
            self.memo[k] = fn()
        return self.memo[k]

    # -- prompt-only state
    @property
    def lay(self):
        return self.get("lay", lambda: C.prompt_layout(self.rv, self.tok))

    @property
    def g(self):
        return self.get("g", lambda: X.grammar(self.rv, self.tok))

    @property
    def adm(self):
        return self.get("adm", lambda: C.admissible_fast(self.rv["tools"], self.lay["query"], self.tok))

    @property
    def cands(self):
        return self.get("cands", lambda: C.row_cands(self.rv, self.tok, self.lay))

    def prefill(self, trunk):
        def run():
            cache, h_all = C.prefill_states(self.M[trunk], self.rv)
            return cache, h_all, C.row_feats(h_all, self.lay)
        return self.get(("prefill", trunk), run)

    def forward(self, canvas):
        k = tuple(canvas)
        if k not in self.fmemo:
            self.fmemo[k] = R5.cached_forward(self.M["r5"], self.prefill("r5")[0], [list(canvas)])[0]
        return self.fmemo[k]

    def run(self, d):
        while not d.done:
            d.update([self.forward(cv) for cv in d.requests()])
        return d

    @property
    def L_head(self):
        return self.get("L", lambda: int(choose_len(self.M["lh"](self.prefill("r5")[1][:, -1]).float(), self.a.len_q)[0]))

    # -- M1 (r5e_primary loop)
    def m1(self, name):
        def run():
            t0 = time.process_time()
            d = R5.make_decoder5(self.rv, self.L_head, parse_name(name), self.tok, X.OPTS_CR)
            b = time.process_time() - t0
            self.run(_Pending(d))
            return R5.out_dict(d, b)
        return self.get(("m1", name), run)

    # -- structures
    def head(self, k):
        return self.M[k], self.prefill("m3_trunk" if k == "m3" else "r5")[2]

    def structure(self, src):
        def run():
            tools = self.rv["tools"]
            if src == "gold":
                return gold_struct(self.r, self.order)
            if src == "m1":                                 # M1's own call order (errata), unless --os-order canonical
                calls = D.parse_call(self.m1("S1")["text"])
                return None if calls is None else gold_struct({"calls": calls, "tools": tools}, self.order)
            adm = self.adm
            if src == "m3pruned":
                adm = {s: ok and bool(self.cands[s]["values"]) for s, ok in adm.items()}
            h, f = self.head("m3" if src == "m3pruned" else src)
            with torch.no_grad():
                st = X.head_structure(h, f, tools, adm)[0]
            gold = [c["name"] for c in self.r["calls"]]
            if getattr(self.a, "oracle_call_order", False) and sorted(t for t, _ in st) == sorted(gold):
                st = tuple(sorted(st, key=lambda c: gold.index(c[0])))
            return st
        return self.get(("struct", src), run)

    # -- value fillers -> decoder dict
    def cell(self, src, fill):
        def run():
            st = self.structure(src)
            if st is None:
                return _out(X.text_done(X.FAILED, self.tok), None, None)
            tools = self.rv["tools"]
            if fill.startswith("fill"):
                g = X.grammar(self.rv, self.tok, X.OPTS_LANG) if fill == "fill_lang" else self.g
                if fill.startswith("fill_goldw"):
                    w = C.row_targets(self.r, self.tok)["widths"]
                    assert all(w[s] in C.slot_widths(g, C.uid_of(st, tools, s)) for s in w), self.r["id"]
                if fill == "fill_goldw_str":               # gold widths for copy-string slots only (errata)
                    h, f = self.head("m2")
                    with torch.no_grad():
                        hw = X.head_widths(h, f, h.context(f["h_last"]), g, st, tools)
                    w = hw and {s: w[s] if g.slots[C.uid_of(st, tools, s)]["kind"] in ("copy", "str_free") else hw[s]
                                for s in w}
                elif fill != "fill_goldw":
                    h, f = self.head("m2")
                    with torch.no_grad():
                        w = X.head_widths(h, f, h.context(f["h_last"]), g, st, tools)
                d = self.run(X.fill_decoder(g, st, w, self.a.tail, self.tok))
                return _out(d, st, w)
            h, f = self.head(fill.split("_")[0])
            cands = goldw_cands(self.r, self.cands, self.tok) if fill.endswith("_goldw") else self.cands
            with torch.no_grad():
                vals = X.ptr_values(h, f, h.context(f["h_last"]), st, cands)
            return _out(X.ptr_decoder(st, vals, self.tok), st, None)
        return self.get(("cell", src, fill), run)

    # -- OS arms with their own decoders
    def os_path(self):
        return self.get("os_path", lambda: os_member(self.r, self.tok, self.order))

    def os_m1(self, pinned):
        def run():
            p = self.os_path()
            d = X.m1_osw_decoder(self.g, p, self.tok) if pinned else X.m1_os_decoder(self.g, p, self.L_head, self.tok)
            return _out(self.run(d), gold_struct(self.r, self.order), None)
        return self.get(("os_m1", pinned), run)

    def ar(self, os_, goldw=False):
        def run():
            st = gold_struct(self.r, self.order) if os_ else None
            w = C.row_targets(self.r, self.tok)["widths"] if goldw else None
            cn = X.ar_cn(self.rv, self.tok, self.a.ar_cfg, st, widths=w)
            d = X.ar_decode(self.M["ar"], self.rv, cn, self.a.max_new)
            o = _out(d, st, w)
            o.update({"forwards_incl_prefill": d.forwards_incl_prefill, "chunks": d.chunks, "forced": d.forced,
                      "os_masked": getattr(cn, "masked", 0)})
            return o
        return self.get(("ar", os_, goldw), run)


class _Pending:
    """RowDecoder5 seen through the requests() protocol."""

    def __init__(self, d):
        self.d = d

    @property
    def done(self):
        return self.d.done

    def requests(self):
        return self.d.pending()

    def update(self, lps):
        self.d.update(lps)


def _out(d, structure, widths):
    resp, text = d.result()
    return {"response": resp, "text": text, "forwards": d.forwards, "positions": d.positions, "L_b": d.L_b,
            "structure": None if structure is None else [[t, list(k)] for t, k in structure],
            "widths": None if widths is None else {f"{t}.{k}": w for (t, k), w in widths.items()}}


def arm_rows(arm, rows, rowctx):
    subset = arm in SUBSET_ARMS or (arm in NAMED and NAMED[arm][0] == "gold")
    return [i for i, r in enumerate(rows) if not subset or rowctx[i].os_path() is not None]


def arm_out(arm, rc, cfg=None):
    if arm == "m1":
        return rc.m1(cfg)
    if arm in ("os_m1", "osw_m1"):
        return rc.os_m1(arm == "osw_m1")
    if arm in ("os_ar", "osw_ar", "ar"):
        return rc.ar(arm != "ar", arm == "osw_ar")
    return rc.cell(*NAMED[arm])


def opts_of(arm):
    return X.OPTS_LANG if arm == "m2lang" else X.OPTS_CR


# ============================================================================ main
def expand_arms(spec):
    out = []
    for x in [s for s in spec.split(",") if s]:
        out += [f"fact_{s}_{f}" for s in SRCS for f in FILLS] if x == "fact" else [x]
    bad = [x for x in out if x not in NAMED and x not in OTHER]
    assert not bad, f"unknown arms {bad}"
    return list(dict.fromkeys(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="")
    ap.add_argument("--rows-file", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--reach", action="store_true", help="data only: M3 reach and OS subset (guard-exempt)")
    ap.add_argument("--prereg", default="r6_prereg.md")
    ap.add_argument("--m1-ckpt", default="ckpt/r5_diff8_s4000.pt")
    ap.add_argument("--m1-configs", default=M1_CONFIGS)
    ap.add_argument("--m2-heads", default="")
    ap.add_argument("--m2ptr-heads", default="")
    ap.add_argument("--m3-ckpt", default="")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--ar-name", default="ar")
    ap.add_argument("--ar-cfg", default="copy_range")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--tail", type=int, default=0, help="M2 fill PAD tail (dev knob {0, 8})")
    ap.add_argument("--os-order", default="gold", choices=("gold", "canonical"),
                    help="call order of the gold / M1 structure; canonical = tool-list order, round 6 as run (errata)")
    ap.add_argument("--oracle-call-order", action="store_true",
                    help="diagnostic: head structures in gold call order when the tool set equals gold's (errata)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1, help="every k-th row (before --limit; smoke)")
    ap.add_argument("--ar-ref", default="", help="AR eval json on the same split (paired stats in the summary)")
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--no-log", action="store_true", help="no progress.log / results.jsonl (smoke)")
    ap.add_argument("--log-tag", default="eval")
    a = ap.parse_args(argv)
    assert bool(a.split) != bool(a.rows_file), "give exactly one of --split / --rows-file"
    fresh3_guard(a.split, a.rows_file, a.prereg, a.reach)          # before any model is loaded
    os.chdir(HERE)
    log = (lambda m: print(m, flush=True)) if a.no_log else \
        (lambda m: print(log_progress(m, tag=f"r6:{a.log_tag}"), flush=True))  # noqa: E731
    torch.set_num_threads(a.threads)
    tok = D.Tokenizer()
    rows = load_eval_rows(a.split, a.rows_file, tok)
    rows = rows[::a.every][:a.limit or None]
    split = a.split or a.rows_file
    if a.reach:
        rep = reach_report(rows, tok)
        print(json.dumps({"split": split, **rep}), flush=True)
        return rep
    assert a.tag, "--tag is required"
    arms = expand_arms(a.arms)
    m1cfg = [x for x in a.m1_configs.split(",") if x]
    files = [(arm, c) for arm in arms for c in (m1cfg if arm == "m1" else [None])]
    name_of = lambda arm, c: {"ar": a.ar_name, "os_ar": f"os_{a.ar_name}", "osw_ar": f"osw_{a.ar_name}"}.get(arm, arm) + \
        (f"_{c}" if c else "")  # noqa: E731
    old = [p for p in (os.path.join(a.out_dir, f"eval_r6_{a.tag}_{name_of(*k)}.json") for k in files) if os.path.exists(p)]
    assert not old, f"eval files are never overwritten, use a new --tag: {old}"
    M = load_models(a, needs(arms))
    log(f"[{a.tag}] r6 eval split={split} rows={len(rows)} arms={arms} m1={a.m1_ckpt} m2={a.m2_heads} "
        f"m2ptr={a.m2ptr_heads} m3={a.m3_ckpt} ar={a.ar_ckpt} tail={a.tail} threads={a.threads} device=cpu "
        f"os_order={a.os_order} oracle_call_order={a.oracle_call_order}")
    ctx = [Row(a, M, r, tok) for r in rows]
    sel = {(arm, c): arm_rows(arm, rows, ctx) for arm, c in files}
    outs = {k: {} for k in files}
    t0 = time.time()
    for i, rc in enumerate(ctx):
        for k in files:
            if i in sel[k]:
                outs[k][i] = arm_out(k[0], rc, k[1])
        rc.memo = {k: v for k, v in rc.memo.items() if k in ("os_path", "lay")}   # free caches / states
        rc.fmemo = {}
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    ar = None
    if a.ar_ref:
        ar = {x["id"]: int(bool(x["exact"])) for x in json.load(open(a.ar_ref))["rows"]}
    written = {}
    for arm, c in files:
        idx = sel[(arm, c)]
        name = name_of(arm, c)
        written[name] = write_eval(a, arm, name, [rows[i] for i in idx], [outs[(arm, c)][i] for i in idx],
                                   [ctx[i] for i in idx], tok, split, ar, log)
    log(f"[{a.tag}] done: {len(rows)} rows x {len(files)} arms, wall {time.time() - t0:.0f}s")
    return written


def write_eval(a, arm, name, rows, o, ctx, tok, split, ar, log):
    N = len(rows)
    res, per_row = score(rows, [(x["response"], tok.encode(x["text"] + D.IM_END) + [EOS_ID]) for x in o], tok, 56)
    nviol = 0
    for pr, x, r, rc in zip(per_row, o, rows, ctx):
        v = R4.violations(x["text"], r["tools"], R4.query_of_prompt(r["prompt_ids"], tok), opts_of(arm), tok)
        nviol += bool(v)
        assert pr["text"] == x["text"], (name, r["id"])               # decode(response) is the rendered text
        pr.update({k: v_ for k, v_ in x.items() if k not in ("response", "text")})
        pr.update({"violations": v, "struct_ok": struct_ok_of(pr, x.get("structure")),
                   "render_failed": x["text"] == X.FAILED and x.get("structure") is not None,
                   "m3_reachable": m3_reachable(r, tok, rc.lay), "os": rc.os_path() is not None})
    st = Counter(stage(pr) for pr in per_row)
    ok, fr, fc = decisions(per_row)
    rec = {"kind": "r6_eval", "tag": a.tag, "arm": name, "cell": NAMED.get(arm), "split": split, "n": N,
           "m1_ckpt": a.m1_ckpt, "m2_heads": a.m2_heads, "m2ptr_heads": a.m2ptr_heads, "m3_ckpt": a.m3_ckpt,
           "ar_ckpt": a.ar_ckpt if arm in ("ar", "os_ar", "osw_ar") else None, "tail": a.tail, "len_q": a.len_q,
           "os_order": a.os_order, "oracle_call_order": a.oracle_call_order,
           "exact": res["exact"], "names": res["names"], "parse_fail": res["parse_fail"],
           "by_category": res["by_category"],
           "forwards_row": sum(x["forwards"] for x in o) / N, "positions_row": sum(x["positions"] for x in o) / N,
           "zero_forward_rows": sum(x["forwards"] == 0 for x in o),
           "struct_acc": sum(pr["struct_ok"] for pr in per_row) / N,
           "stages": dict(st), "refusal_decision": [ok, fr, fc], "str_anatomy": str_anatomy(per_row),
           "violation_rows": nviol}
    if ar is not None:
        rec["vs_ar"] = paired([int(pr["exact"]) for pr in per_row], [ar[pr["id"]] for pr in per_row])
        rec["ar_ref"] = a.ar_ref
    if not a.no_log:
        append_result(rec)
    path = os.path.join(a.out_dir, f"eval_r6_{a.tag}_{name}.json")
    with open(path, "w") as f:
        json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)
    log(f"[{a.tag}] {name}: n {N} exact {res['exact']:.3f} struct {rec['struct_acc']:.3f} viol {nviol} "
        f"pf {res['parse_fail']:.3f} fwd {rec['forwards_row']:.2f}"
        + (f" ratio vs AR {rec['vs_ar']['ratio']:.3f}" if ar is not None and rec["vs_ar"]["ratio"] == rec["vs_ar"]["ratio"] else ""))
    return path


if __name__ == "__main__":
    main(sys.argv[1:])
