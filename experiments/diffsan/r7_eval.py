"""Round 7 accuracy runner (r7_design.md 1.6, 5.1-5.4).  CPU, batch 1, one prompt prefill per row and trunk.
Round-6 arms are run by r6_eval's own code on a Row7 (r6_eval.py is imported, not edited); round-7 arms are below.

Arms (--arms, comma list).  Structure source x width source x value writer [fill trunk]:
  m4 (--wsrc) m4_top m4_marg   M4 head x pointer widths x ONE fill forward                    [m4]
  m4w                          M4 head x M4 width head x fill                                 [m4]
  m4p m4p_pruned               M4 head x the pointer's own values (pruned: candidate-based structure pruning)
  m4poe                        M4 + fill log-probs x pointer log-probs per candidate          [m4]
  m4k2 (--k2) m4k2_sum m4k2_mean   M4 + second width of the least confident slot, two forwards    [m4]
  m5 (--score) m5_sum m5_norm  M5 head x PAD skeleton x ONE fill forward                      [m5]
  m5_2f                        M5, forward 1 commits the PAD boundaries, forward 2 the values [m5]
  m5f, x_m3_pad                heads on the frozen r4 trunk / r6_m3 heads x frozen r4 PAD fill [r4pad]
  m5f_oco x_m3_pad_oco m2_oco  the same (and round-6 m2) with the HEAD structure put in gold call order when its
                               tool set equals gold's: labelled upper bound (design 1.6 a)
 gold structure (OS subset only), laid out in the order the fill trunk was TRAINED on (K.ORDER):
  os_m4 osh_m4 osw_m4 osws_m4  pointer widths / width head / gold widths of all slots / of the copy-string slots [m4]
  os_m4p osws_m4p              M4 pointer values; with the copy-string candidates restricted to the gold width
  os_m5 os_m5_2f               PAD skeleton x M5 fill                                         [m5]
  os_m5f                       PAD skeleton x frozen r4 fill, gold order                      [r4pad]
  osws_m3 osws_m2p osws_m2     round-6 pointers / round-6 fill at gold string widths (equal-information controls)
  osws_unif                    no model: uniform choice among gold-width candidates of the copy-string slots
  os_m5f_canon os_m2_canon osw_m2_canon   frozen fills in tool-list order (round 6 as run): order-artefact diagnostics
 round 6, unchanged code (r6_eval.arm_out):
  ar os_ar osw_ar (--ar-ckpt, --ar-name)   m1 m2 m2p m2ptr m3 m3pruned os_m2 osw_m2 os_m2p osw_m2p os_m3 os_m1 osw_m1
Gold is read only by the scorer, by the gold-structure arms (structure; + widths for osw / osws) and by the _oco
arms (gold call order only).  test_r7 check 25 holds every arm to that (os_m1 / osw_m1 pin the gold path, r6 design).

GUARDS.  heldout_fresh4 is refused unless r7_prereg.md (exactly that name, in this directory; main(prereg=...) is for
the tests, there is no command-line option) exists, is read-only and carries a '## 6. sha256' block with the fresh4
hash; --reach is exempt (data only).  heldout_fresh3 is refused always.  A test set is recognised by split name or
file name (any letter case), realpath or sha256 before anything is loaded, and by CONTENT once the rows are loaded
(guard_rows: a row with a frozen prompt, so a cut, reordered or renamed copy is caught), always before a model is
loaded.  On heldout_fresh4 every checkpoint the arms load must be hashed in that sha256 block or in a read-only
r7_prereg_addendum.md next to it (prereg_binds); r7_report.py checks the knobs against r7_selected.json.
Eval files are never overwritten and are written through a temporary name (a killed run leaves no cut file).

usage: r7_eval.py --split heldout_clean --arms m4_top,m4_marg,m4p --m4-ckpt ckpt/r7_m4_s4000.pt --tag T
       r7_eval.py --reach --split heldout_fresh4          (data only)
writes <out-dir>/eval_r7_<tag>_<arm>.json = the r6_eval file (summary + rows in the round-5/6 row format) plus round-7
fields: rows reordered, fmt_slot, gold_widths, slots (M4 fills), k2; summary kind r7_eval, spec, checkpoints,
ckpt_sha256 {argument: sha256 of every checkpoint the arm loaded}, the knobs the arm was DECODED with (wsrc / score /
k2; None when the arm has no such knob), order, floor.  results.jsonl kind r7_eval and progress.log [r7:<log-tag>] unless --no-log or --out-dir.
"""
import argparse
import json
import os
import sys
import tempfile
import time

import torch

import data as D
import r4_decode as R4
import r5_decode as R5
import r6_common as C
import r6_decode as X
import r6_eval as E
import r7_common as K
import r7_decode as Y
from common import append_result, DATA, HERE
from diffusion import log_progress

FRESH4_SHA = K.FRESH4_SHA
HEADS = {"m2": ("m2", "r5"), "m2ptr": ("m2ptr", "r5"), "m3": ("m3", "m3_trunk"),          # head -> (M key, its trunk)
         "m4": ("h:m4", "m4"), "m5": ("h:m5", "m5"), "m5f": ("h:m5f", "r4pad")}


def _arm(st, val, trunk=None, hd=None, w=None, **kw):
    return dict(st=st, val=val, trunk=trunk, hd=hd, w=w, **kw)


# st: structure source (a head of HEADS, or 'gold');  val: fill | poe | k2 (M4-family fill on `trunk`), ptr (pointer
# values of head `hd`), pad | pad2 (PAD skeleton, one / two forwards on `trunk`), unif;  w: width source of a fill
# (ptr | head | gold);  gw='str': the osws oracle;  order: a gold structure's call order when it is not K.ORDER[trunk]
ARMS7 = {
    "m4": _arm("m4", "fill", "m4", "m4", "ptr"), "m4_top": _arm("m4", "fill", "m4", "m4", "ptr", wsrc="top"),
    "m4_marg": _arm("m4", "fill", "m4", "m4", "ptr", wsrc="marg"), "m4w": _arm("m4", "fill", "m4", "m4", "head"),
    "m4p": _arm("m4", "ptr", hd="m4"), "m4p_pruned": _arm("m4", "ptr", hd="m4", pruned=True),
    "m4poe": _arm("m4", "poe", "m4", "m4", "ptr"), "m4k2": _arm("m4", "k2", "m4", "m4", "ptr"),
    "m4k2_sum": _arm("m4", "k2", "m4", "m4", "ptr", k2="sum"), "m4k2_mean": _arm("m4", "k2", "m4", "m4", "ptr", k2="mean"),
    "m5": _arm("m5", "pad", "m5"), "m5_sum": _arm("m5", "pad", "m5", score="sum"),
    "m5_norm": _arm("m5", "pad", "m5", score="norm"), "m5_2f": _arm("m5", "pad2", "m5"),
    "m5f": _arm("m5f", "pad", "r4pad", score="sum"), "x_m3_pad": _arm("m3", "pad", "r4pad", score="sum"),
    "m5f_oco": _arm("m5f", "pad", "r4pad", score="sum", oco=True),
    "x_m3_pad_oco": _arm("m3", "pad", "r4pad", score="sum", oco=True),
    "os_m4": _arm("gold", "fill", "m4", "m4", "ptr"), "osh_m4": _arm("gold", "fill", "m4", "m4", "head"),
    "osw_m4": _arm("gold", "fill", "m4", None, "gold", gw="all"), "osws_m4": _arm("gold", "fill", "m4", "m4", "ptr", gw="str"),
    "os_m4p": _arm("gold", "ptr", hd="m4"), "osws_m4p": _arm("gold", "ptr", hd="m4", gw="str"),
    "osws_m3": _arm("gold", "ptr", hd="m3", gw="str"), "osws_m2p": _arm("gold", "ptr", hd="m2ptr", gw="str"),
    "osws_m2": _arm("gold", "fill", "r5", "m2", "head", gw="str"), "osws_unif": _arm("gold", "unif", gw="str"),
    "os_m5": _arm("gold", "pad", "m5"), "os_m5_2f": _arm("gold", "pad2", "m5"),
    "os_m5f": _arm("gold", "pad", "r4pad", score="sum"),
    "os_m5f_canon": _arm("gold", "pad", "r4pad", score="sum", order="canonical"),
}
VARIANT = {"os_m2_canon": ("os_m2", "canonical", False), "osw_m2_canon": ("osw_m2", "canonical", False),
           "m2_oco": ("m2", "gold", True)}                       # round-6 cell under another (os_order, oracle_call_order)
R6_ARMS = {"ar", "os_ar", "osw_ar", "m1", "m2", "m2p", "m2ptr", "m3", "m3pruned", "os_m2", "osw_m2", "os_m2p", "osw_m2p",
           "os_m3", "os_m1", "osw_m1"}
_SHARED = ("lay", "g", "gp", "adm", "cands", "L")                # prompt-only memo entries, shared with variants


def order_of(arm):
    """Call order of the structure an arm lays out: 'canonical' (tool-list) | 'gold' | None (no skeleton)."""
    if arm in VARIANT:                                           # an _oco arm lays out a HEAD structure
        return "canonical" if VARIANT[arm][2] else VARIANT[arm][1]
    if arm in ARMS7:
        sp = ARMS7[arm]
        if not sp["trunk"]:
            return None
        return sp.get("order") or (K.ORDER[sp["trunk"]] if sp["st"] == "gold" else "canonical")
    src, fill = E.NAMED.get(arm, (None, ""))                     # round-6 cells: only a fill has a skeleton
    return "gold" if arm in ("os_m1", "osw_m1") else None if not fill.startswith("fill") else \
        "gold" if src in ("gold", "m1") else "canonical"


def is_oracle(arm):
    """Gold reaches the decoder: a gold structure, or the gold call order (_oco)."""
    if arm in VARIANT:
        return True
    if arm in ARMS7:
        return ARMS7[arm]["st"] == "gold" or bool(ARMS7[arm].get("oco"))
    return arm in E.SUBSET_ARMS or E.NAMED.get(arm, ("",))[0] == "gold"


# ============================================================================ guards (design 5.1, 5.2 step 4)
def is_fresh4(split, rows_file):
    """By name (any letter case: this volume is case-insensitive and cache/<split>.pt is opened by name), realpath
    or sha256.  A copy with other bytes is caught by guard_rows once its rows are loaded."""
    if split and "fresh4" in split.casefold():
        return True
    if rows_file:
        p = os.path.realpath(rows_file)
        return ("fresh4" in os.path.basename(p).casefold() or p == os.path.realpath(os.path.join(DATA, "heldout_fresh4.jsonl"))
                or (os.path.isfile(p) and E.sha256(p) == FRESH4_SHA))
    return False


def fresh4_guard(split, rows_file, prereg, reach):
    """No model touches heldout_fresh4 before r7_prereg.md is frozen (the logic of r6_eval.fresh3_guard): the file
    must be named r7_prereg.md, exist, be read-only and carry a '## 6. sha256' block with the fresh4 hash, so
    r7_selection_rule.md or r7_prereg_template.md cannot stand in for it."""
    if reach or not is_fresh4(split, rows_file):
        return
    p = prereg if os.path.isabs(prereg) else os.path.join(HERE, prereg)
    why = ("not named r7_prereg.md" if os.path.basename(p) != "r7_prereg.md" else "missing" if not os.path.exists(p)
           else "writable" if os.access(p, os.W_OK) else "")
    if not why:
        text = open(p, encoding="utf-8").read()
        why = "" if "## 6. sha256" in text and FRESH4_SHA in text.split("## 6. sha256", 1)[1] else \
            "no '## 6. sha256' block with the fresh4 hash"
    if why:
        raise SystemExit(f"REFUSED: heldout_fresh4 needs the frozen pre-registration r7_prereg.md ({p}: {why})")


def is_fresh3(split, rows_file):
    """r6_eval.is_fresh3 for any letter case and for a path that need not exist (the round-6 function is
    case-sensitive and hashes the file unconditionally)."""
    if "fresh3" in (split or "").casefold() or (rows_file and "fresh3" in os.path.basename(os.path.realpath(rows_file)).casefold()):
        return True
    return bool(rows_file) and os.path.isfile(os.path.realpath(rows_file)) and E.is_fresh3("", rows_file)


def refuse_fresh3(split, rows_file):
    """Design 5.1 / decision 6: no round-7 script runs on heldout_fresh3, whatever r6_prereg.md says."""
    if is_fresh3(split, rows_file):
        raise SystemExit("REFUSED: heldout_fresh3 is not run in round 7 (r7_design.md 5.1); its round-6 eval files "
                         "are re-read by r7_report.py")


def guard(split, rows_file, prereg, reach=False):
    refuse_fresh3(split, rows_file)
    fresh4_guard(split, rows_file, prereg, reach)


def guard_rows(rows, tok, prereg, reach=False):
    """The same guards by CONTENT, on loaded rows and before any model is loaded: a row whose prompt is a frozen
    heldout_fresh3 / heldout_fresh4 prompt makes the run a fresh3 / fresh4 run whatever the split or file is called.
    -> the names of the frozen sets the rows touch."""
    hit = K.holds_frozen([r["prompt_ids"] for r in rows], tok)
    if "heldout_fresh3" in hit:
        refuse_fresh3("heldout_fresh3", "")
    if "heldout_fresh4" in hit:
        fresh4_guard("heldout_fresh4", "", prereg, reach)
    return hit


# need key (needs7) -> the command-line argument that names its checkpoint file
CKPT = {"m4": "m4_ckpt", "m5": "m5_ckpt", "m5f": "m5f_heads", "r4pad": "pad_ckpt", "r5": "m1_ckpt", "m2": "m2_heads",
        "m2ptr": "m2ptr_heads", "m3": "m3_ckpt", "ar": "ar_ckpt"}


def ckpt_args(need):
    """The checkpoint arguments a set of need keys loads (E.load_models loads the r5 trunk for every M2 head)."""
    need = set(need) | ({"r5"} if set(need) & {"m2", "m2ptr"} else set())
    return [f for k, f in CKPT.items() if k in need]


def ckpt_hashes(a, need):
    """{argument: sha256} of every checkpoint file the arms load; paths as the loaders read them (cwd = HERE)."""
    return {f: E.sha256(getattr(a, f)) for f in ckpt_args(need) if getattr(a, f)}


def prereg_binds(hashes, prereg):
    """A frozen r7_prereg.md admits heldout_fresh4, not any model: every checkpoint in use must be hashed in its
    '## 6. sha256' block (the selected M4 / M5 / M5F / M4P* files and the fixed references) or in a read-only
    r7_prereg_addendum.md next to it (M4 seeds 1-2).  An unselected candidate, or a retrained file, is refused."""
    p = prereg if os.path.isabs(prereg) else os.path.join(HERE, prereg)
    text = open(p, encoding="utf-8").read().split("## 6. sha256", 1)[1].split("\n## ", 1)[0]
    add = os.path.join(os.path.dirname(p), "r7_prereg_addendum.md")
    if os.path.exists(add) and not os.access(add, os.W_OK):
        text += open(add, encoding="utf-8").read()
    bad = {f: h[:12] for f, h in hashes.items() if h not in text}
    if bad:
        raise SystemExit(f"REFUSED: heldout_fresh4 runs only checkpoints hashed in {p} (or its read-only addendum); "
                         f"not registered: {bad}")


def abs_rows(p):
    """A --rows-file as an absolute path: relative to the cwd if it exists there, else to experiments/diffsan (the
    scripts chdir there before they open it).  The guards and the loader then see the same file."""
    if not p or os.path.isabs(p):
        return p
    c = [os.path.abspath(p), os.path.join(HERE, p)]
    return next((q for q in c if os.path.isfile(q)), c[0])


def assert_cache(split, rows, tok):
    """common.build_examples reuses cache/<split>.pt blindly: every loaded row must equal its jsonl row, and the
    fresh4 jsonl must still be the frozen file."""
    p = os.path.join(DATA, f"{split}.jsonl")
    if not split.startswith("heldout_") or not os.path.exists(p):
        return
    assert "fresh4" not in split.casefold() or E.sha256(p) == FRESH4_SHA, "heldout_fresh4.jsonl is not the frozen file"
    src = {x["id"]: x for x in map(json.loads, open(p))}
    assert len(src) == len(rows), (split, len(src), len(rows))
    for r in rows:
        x = src[r["id"]]
        assert r["calls"] == x["gold_calls"] and r["tools"] == x["tools"] and \
            r["prompt_ids"] == tok.encode(D.render_prompt(x["tools"], x["query"], x.get("system"))), ("stale cache", r["id"])


# ============================================================================ data-only facts
def fmt_slot(r):
    """A gold slot of the row is a format string (e-mail ...): str_free in the AR language, a span for a pointer."""
    return any("format" in (C._schema(r["tools"], c["name"], k) or {}) for c in r["calls"] for k in c["arguments"])


def reach7(rows, tok):
    """r6_eval.reach_report + the data-defined row sets of design 1.1 / 1.6 / 5.4 (no model)."""
    rep = E.reach_report(rows, tok)
    calls = [r for r in rows if r["calls"]]
    canon = lambda r: C.render_calls(E.gold_struct(r, "canonical"), E.gold_values(r))[0]  # noqa: E731
    os_ = [E.os_member(r, tok) is not None for r in calls]
    os_c = [E.os_member(r, tok, "canonical") is not None for r in calls]
    pad = [X.os_path(K.grammar_pad(r, tok), canon(r)) is not None for r in calls]
    two = [r for r in calls if len(r["calls"]) == 2]
    rep.update({"os_same_in_both_orders": os_ == os_c, "os_pad": sum(pad), "os_pad_equals_os": pad == os_,
                "fmt_slot_rows": sum(fmt_slot(r) for r in calls), "two_call_rows": len(two),
                "reordered_rows": [r["id"] for r in two if K.is_reordered(r)],
                "set_b": sum(E.m3_reachable(r, tok) and not fmt_slot(r) for r in rows),
                "refusal_rows": len(rows) - len(calls), "always_refuse": (len(rows) - len(calls)) / len(rows)})
    return rep


# ============================================================================ models
def needs7(arms):
    need = set()
    for arm in arms:
        if arm in ARMS7:
            sp = ARMS7[arm]
            for k in (sp["st"], sp["hd"]):
                if k in HEADS:
                    need |= {k, HEADS[k][1]}
            need |= {sp["trunk"]} if sp["trunk"] else set()
        else:
            need |= E.needs([VARIANT[arm][0] if arm in VARIANT else arm])
    return need


def load_models7(a, need):
    M = E.load_models(a, need & {"r5", "m2", "m2ptr", "m3", "ar"})
    for arm in ("m4", "m5"):
        if arm in need:
            path = getattr(a, f"{arm}_ckpt")
            assert path, f"--{arm}-ckpt is required for these arms"
            M[arm], M[f"h:{arm}"], _, info = K.load_r7(path)
            h = M[f"h:{arm}"]
            assert h is not None and isinstance(h, K.SchemaHead7) == (arm == "m4"), (path, type(h).__name__)
            assert info.get("arm", arm) == arm and info.get("order", "canonical") == K.ORDER[arm], (path, info.get("arm"))
            assert (h.cfg["widths"], h.cfg["values"]) == ((True, True) if arm == "m4" else (False, False)), h.cfg
    if "r4pad" in need:
        M["r4pad"] = C.load_r6(a.pad_ckpt)[0]
    if "m5f" in need:
        assert a.m5f_heads, "--m5f-heads is required for these arms"
        sd = torch.load(a.m5f_heads, map_location="cpu")
        assert os.path.basename(sd["trunk"]) == os.path.basename(a.pad_ckpt), (a.m5f_heads, sd["trunk"], a.pad_ckpt)
        M["h:m5f"] = C.load_head(sd)
    return M


# ============================================================================ one row
class Row7(E.Row):
    """r6_eval.Row with (1) the forward memo keyed by (trunk, canvas): without the trunk an M4 arm would reuse the
    frozen r5 log-probs of a canvas it shares with M2; (2) head / prefill lookup by trunk; (3) the call order of a
    gold structure taken per arm from K.ORDER[trunk]; (4) variants: the same row under another (os_order,
    oracle_call_order) for the round-6 _canon / _oco cells, sharing prefills, prompt-only memos and forwards."""

    def __init__(self, a, M, r, tok, base=None):
        super().__init__(a, M, r, tok)
        self.shared, self.fmemo, self.vars = (base.shared, base.fmemo, {}) if base else ({}, {}, {})

    def get(self, k, fn):
        d = self.shared if k in _SHARED or (isinstance(k, tuple) and k[0] in ("prefill", "m1")) else self.memo
        if k not in d:
            d[k] = fn()
        return d[k]

    def variant(self, os_order="gold", oco=False):
        k = (os_order, bool(oco))
        if k == ("gold", False):
            return self
        if k not in self.vars:
            self.vars[k] = Row7(argparse.Namespace(**{**vars(self.a), "os_order": os_order, "oracle_call_order": bool(oco)}),
                                self.M, self.r, self.tok, base=self)
        return self.vars[k]

    def free(self):
        self.memo = {k: v for k, v in self.memo.items() if k == "os_path"}
        for k in [k for k in self.shared if k != "lay"]:
            del self.shared[k]
        self.fmemo.clear()
        self.vars.clear()

    @property
    def gp(self):
        return self.get("gp", lambda: K.grammar_pad(self.rv, self.tok))

    def os_pad(self, order):
        """The gold block (calls in `order`) is in the PAD grammar's language (design 5.4: M5 gold-structure arms run
        on the intersection with the OS subset; expected to be all of it)."""
        return self.get(("os_pad", order), lambda: X.os_path(K.grammar_pad(self.rv, self.tok), C.render_calls(
            E.gold_struct(self.r, order), E.gold_values(self.r))[0]) is not None)

    def forward(self, canvas, trunk="r5"):
        k = (trunk, tuple(canvas))
        if k not in self.fmemo:
            self.fmemo[k] = R5.cached_forward(self.M[trunk], self.prefill(trunk)[0], [list(canvas)])[0]
        return self.fmemo[k]

    def run(self, d, trunk="r5"):
        while not d.done:
            d.update([self.forward(cv, trunk) for cv in d.requests()])
        return d

    def head(self, k):
        hk, trunk = HEADS[k]
        return self.M[hk], self.prefill(trunk)[2]

    def structure(self, src):
        """Head structures: r6_eval.Row.structure for any head of HEADS ('<head>pruned' = candidate-based pruning).
        The gold row is read only under oracle_call_order (the _oco variants)."""
        if src in ("gold", "m1"):
            return super().structure(src)

        def run():
            tools, adm = self.rv["tools"], self.adm
            if src.endswith("pruned"):
                adm = {s: ok and bool(self.cands[s]["values"]) for s, ok in adm.items()}
            h, f = self.head(src[:-6] if src.endswith("pruned") else src)
            with torch.no_grad():
                st = X.head_structure(h, f, tools, adm)[0]
            if getattr(self.a, "oracle_call_order", False):
                gold = [c["name"] for c in self.r["calls"]]
                if sorted(t for t, _ in st) == sorted(gold):
                    st = tuple(sorted(st, key=lambda c: gold.index(c[0])))
            return st
        return self.get(("struct", src), run)

    def cell7(self, arm):
        def run():
            sp, a, tok, tools = ARMS7[arm], self.a, self.tok, self.rv["tools"]
            if sp["st"] == "gold":
                st = E.gold_struct(self.r, order_of(arm) or "gold")
            else:
                st = self.variant(oco=sp.get("oco", False)).structure(sp["st"] + ("pruned" if sp.get("pruned") else ""))
            if sp["val"] in ("pad", "pad2"):
                d = Y.m5_decoder(self.gp, st, tools, tok, sp.get("score") or a.score, sp["val"] == "pad2")
                return E._out(self.run(d, sp["trunk"]), st, K.pad_widths(self.gp, st, tools))
            goldw, cands = None, None
            if sp.get("gw") == "all":
                goldw = C.row_targets(self.r, tok)["widths"]
            elif sp.get("gw") == "str":
                goldw, cands = Y.goldw_str(self.r, self.g, st, self.cands, tok)
            if goldw is not None:
                assert all(w in C.slot_widths(self.g, C.uid_of(st, tools, s)) for s, w in goldw.items()), self.r["id"]
            if sp.get("gw") == "str":                      # same oracle on both sides (design 1.6 b), per row
                assert sorted(goldw) == self.get(("ar_str", st), lambda: Y.ar_copy_slots(self.rv, tok, st)), self.r["id"]
            if sp["val"] == "unif":
                return {"p": Y.unif_p(goldw, cands), "n_cands": {f"{t}.{k}": len(cands[(t, k)]["values"]) for t, k in goldw}}
            h, f = self.head(sp["hd"]) if sp["hd"] else (None, None)
            u = None if h is None else h.context(f["h_last"])
            if sp["val"] == "ptr":
                with torch.no_grad():
                    vals = X.ptr_values(h, f, u, st, cands or self.cands)
                return E._out(X.ptr_decoder(st, vals, tok), st, None)
            kind = {"fill": "m4w" if sp["w"] == "head" else "m4", "poe": "m4poe", "k2": "m4k2"}[sp["val"]]
            d = Y.m4_values(h, f, u, st, self.rv, self.lay, tok, kind, sp.get("wsrc") or a.wsrc, sp.get("k2") or a.k2,
                            self.g, None if sp["w"] != "ptr" else self.cands, goldw, sp["w"])
            self.run(d, sp["trunk"])
            o = E._out(d, st, Y.chosen(d).plan.widths)
            if sp["w"] == "ptr":
                o["slots"] = Y.slot_report(d, tools, self.cands, tok)
            if isinstance(d, Y.K2):
                o["k2"] = {"slot": ".".join(d.slot), "widths": d.ws, "scores": d.scores(), "pick": d.shots.index(d.best())}
            return o
        return self.get(("cell7", arm), run)


def arm_out7(arm, rc, cfg=None):
    if arm in ARMS7:
        return rc.cell7(arm)
    if arm in VARIANT:
        base, order, oco = VARIANT[arm]
        return E.arm_out(base, rc.variant(order, oco), cfg)
    return E.arm_out(arm, rc, cfg)


def arm_rows7(arm, rows, ctx):
    """All rows, or the OS subset for a gold-structure arm; a gold-structure PAD arm also needs the gold block in the
    PAD language (summary field os_dropped; 0 on every split checked by test_r7 check 4)."""
    pad = arm in ARMS7 and ARMS7[arm]["st"] == "gold" and ARMS7[arm]["val"] in ("pad", "pad2")
    return [i for i in range(len(rows)) if not is_subset(arm) or
            (ctx[i].os_path() is not None and (not pad or ctx[i].os_pad(order_of(arm))))]


def is_subset(arm):
    """Run on the OS subset only: every gold-structure arm (an _oco arm is a head arm on all rows)."""
    if arm in ARMS7:
        return ARMS7[arm]["st"] == "gold"
    arm = VARIANT[arm][0] if arm in VARIANT else arm
    return arm in E.SUBSET_ARMS or E.NAMED.get(arm, ("",))[0] == "gold"


# ============================================================================ main
def expand_arms7(spec):
    out = list(dict.fromkeys(x for x in spec.split(",") if x))
    bad = [x for x in out if x not in ARMS7 and x not in VARIANT and x not in R6_ARMS]
    assert not bad, f"unknown arms {bad}"
    return out


def write7(a, arm, name, rows, o, ctx, tok, split, ar, log):
    """r6_eval.write_eval (scoring and the round-5/6 row format, unchanged) into a temporary directory, then the
    round-7 fields, then eval_r7_<tag>_<name>.json."""
    path = os.path.join(a.out_dir, f"eval_r7_{a.tag}_{name}.json")
    assert not os.path.exists(path), f"{path} exists: eval files are never overwritten"
    N, floor = len(rows), sum(not r["calls"] for r in rows) / max(1, len(rows))
    sp, used = ARMS7.get(arm) or {}, ckpt_args(needs7([arm]))      # the knobs as cell7 decodes with them
    base = {"kind": "r7_eval", "round": 7, "tag": a.tag, "arm": name, "split": split, "n": N, "spec": ARMS7.get(arm),
            "os_dropped": a.os_n - N if is_subset(arm) else None,
            "order": order_of(arm), "oracle": is_oracle(arm), "m4_ckpt": a.m4_ckpt, "m5_ckpt": a.m5_ckpt,
            "m5f_heads": a.m5f_heads, "pad_ckpt": a.pad_ckpt,
            "ckpt_sha256": {f: h for f, h in getattr(a, "ckpt_sha", {}).items() if f in used},
            "wsrc": (sp.get("wsrc") or a.wsrc) if sp.get("w") == "ptr" else None,
            "score": (sp.get("score") or a.score) if sp.get("val") in ("pad", "pad2") else None,
            "k2": (sp.get("k2") or a.k2) if sp.get("val") == "k2" else None, "always_refuse": floor}
    if arm == "osws_unif":
        rec = {**base, "expected_exact": sum(x["p"] for x in o) / max(1, N)}
        j = {"summary": rec, "rows": [{"id": r["id"], **x} for r, x in zip(rows, o)]}
        msg = f"[{a.tag}] {name}: n {N} expected exact {rec['expected_exact']:.3f} (no model)"
    else:
        with tempfile.TemporaryDirectory(dir=a.out_dir) as tmp:
            a6 = argparse.Namespace(**{**vars(a), "out_dir": tmp, "no_log": True})
            j = json.load(open(E.write_eval(a6, arm, name, rows, o, ctx, tok, split, ar, lambda m: None)))
        for pr, r in zip(j["rows"], rows):
            pr.update({"reordered": K.is_reordered(r), "fmt_slot": fmt_slot(r),
                       "gold_widths": {f"{t}.{k}": w for (t, k), w in C.row_targets(r, tok)["widths"].items()}})
        rec = j["summary"]
        rec.update({**base, "os_order": order_of(arm), "oracle_call_order": bool(ARMS7.get(arm, {}).get("oco")) or
                    (arm in VARIANT and VARIANT[arm][2]), "below_always_refuse": rec["exact"] < floor,
                    "fallback_rows": sum(any(s["src"] == "head" for s in pr.get("slots") or []) for pr in j["rows"])})
        msg = (f"[{a.tag}] {name}: n {N} exact {rec['exact']:.3f} struct {rec['struct_acc']:.3f} viol "
               f"{rec['violation_rows']} pf {rec['parse_fail']:.3f} fwd {rec['forwards_row']:.2f} order {rec['order']}"
               + (" BELOW always-refuse" if rec["below_always_refuse"] and not is_subset(arm) else ""))
    if a.log:
        append_result(rec)
    with open(path + ".tmp", "w") as f:                            # a killed run must not leave a cut eval file
        json.dump(j, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    log(msg)
    return path


def main(argv=None, prereg="r7_prereg.md"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="")
    ap.add_argument("--rows-file", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--reach", action="store_true", help="data only: OS subset, M3 reach, format rows, reordered rows")
    ap.add_argument("--m4-ckpt", default="")
    ap.add_argument("--m5-ckpt", default="")
    ap.add_argument("--m5f-heads", default="")
    ap.add_argument("--pad-ckpt", default="ckpt/r4_diff8_pad_s2739.pt", help="frozen PAD trunk of m5f / x_m3_pad")
    ap.add_argument("--wsrc", default="top", choices=("top", "marg"), help="M4 width source (dev knob)")
    ap.add_argument("--score", default="sum", choices=("sum", "norm"), help="M5 slot score (dev knob)")
    ap.add_argument("--k2", default="sum", choices=("sum", "mean"), help="M4-K2 canvas score (dev knob)")
    ap.add_argument("--m1-ckpt", default="ckpt/r5_diff8_s4000.pt")
    ap.add_argument("--m1-configs", default=E.M1_CONFIGS)
    ap.add_argument("--m2-heads", default="")
    ap.add_argument("--m2ptr-heads", default="")
    ap.add_argument("--m3-ckpt", default="")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--ar-name", default="ar")
    ap.add_argument("--ar-cfg", default="copy_range")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--len-q", type=float, default=0.9)
    ap.add_argument("--tail", type=int, default=0, help="round-6 M2 fill PAD tail (selected: 0)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--every", type=int, default=1, help="every k-th row (before --limit; smoke)")
    ap.add_argument("--ar-ref", default="", help="AR eval json on the same split (paired stats in the summary)")
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--no-log", action="store_true", help="no progress.log / results.jsonl (smoke)")
    ap.add_argument("--log-tag", default="eval")
    a = ap.parse_args(argv)
    assert bool(a.split) != bool(a.rows_file), "give exactly one of --split / --rows-file"
    a.rows_file = abs_rows(a.rows_file)
    guard(a.split, a.rows_file, prereg, a.reach)                   # before anything is loaded
    assert a.split == a.split.casefold(), f"split names are lower-case: {a.split}"
    a.out_dir = os.path.abspath(a.out_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    os.chdir(HERE)
    a.os_order, a.oracle_call_order = "gold", False                # per arm in round 7 (order_of / VARIANT)
    a.log = not a.no_log and a.out_dir == HERE
    log = (lambda m: print(log_progress(m, tag=f"r7:{a.log_tag}"), flush=True)) if a.log else \
        (lambda m: print(m, flush=True))  # noqa: E731
    assert R4.get_grammar4.__module__ == "r4_decode", "r5_train's cached get_grammar4 is installed"
    K.assert_installed()
    torch.set_num_threads(a.threads)
    tok = D.Tokenizer()
    rows = E.load_eval_rows(a.split, a.rows_file, tok)
    frozen = guard_rows(rows, tok, prereg, a.reach)                # by content, before any model is loaded
    assert_cache(a.split, rows, tok)
    rows = rows[::a.every][:a.limit or None]
    split = a.split or a.rows_file
    if a.reach:
        rep = reach7(rows, tok)
        print(json.dumps({"split": split, **rep}), flush=True)
        return rep
    assert a.tag, "--tag is required"
    arms = expand_arms7(a.arms)
    m1cfg = [x for x in a.m1_configs.split(",") if x]
    files = [(arm, c) for arm in arms for c in (m1cfg if arm == "m1" else [None])]
    name_of = lambda arm, c: {"ar": a.ar_name, "os_ar": f"os_{a.ar_name}", "osw_ar": f"osw_{a.ar_name}"}.get(arm, arm) + \
        (f"_{c}" if c else "")  # noqa: E731
    old = [p for p in (os.path.join(a.out_dir, f"eval_r7_{a.tag}_{name_of(*k)}.json") for k in files) if os.path.exists(p)]
    assert not old, f"eval files are never overwritten, use a new --tag: {old}"
    a.ckpt_sha = ckpt_hashes(a, needs7(arms))
    if "heldout_fresh4" in frozen:
        prereg_binds(a.ckpt_sha, prereg)
    M = load_models7(a, needs7(arms))
    log(f"[{a.tag}] r7 eval split={split} rows={len(rows)} arms={arms} m4={a.m4_ckpt} wsrc={a.wsrc} k2={a.k2} "
        f"m5={a.m5_ckpt} score={a.score} m5f={a.m5f_heads} pad={a.pad_ckpt} m1={a.m1_ckpt} m2={a.m2_heads} "
        f"m2ptr={a.m2ptr_heads} m3={a.m3_ckpt} ar={a.ar_ckpt} threads={a.threads} device=cpu")
    ctx = [Row7(a, M, r, tok) for r in rows]
    sel = {k: arm_rows7(k[0], rows, ctx) for k in files}
    a.os_n = sum(rc.os_path() is not None for rc in ctx) if any(is_subset(k[0]) for k in files) else 0
    outs = {k: {} for k in files}
    t0 = time.time()
    for i, rc in enumerate(ctx):
        for k in files:
            if i in sel[k]:
                outs[k][i] = arm_out7(k[0], rc, k[1])
        rc.free()
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    ar = None
    if a.ar_ref:
        ar = {x["id"]: int(bool(x["exact"])) for x in json.load(open(a.ar_ref))["rows"]}
    written = {}
    for arm, c in files:
        idx = sel[(arm, c)]
        name = name_of(arm, c)
        written[name] = write7(a, arm, name, [rows[i] for i in idx], [outs[(arm, c)][i] for i in idx],
                               [ctx[i] for i in idx], tok, split, ar, log)
    log(f"[{a.tag}] done: {len(rows)} rows x {len(files)} arms, wall {time.time() - t0:.0f}s")
    return written


if __name__ == "__main__":
    main(sys.argv[1:])
