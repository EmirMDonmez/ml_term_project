"""Round 7: joint training of M4 and M5 (r7_design.md 2.3-2.5, 3.2; every rule is r7_selection_rule.md 2-4).

One forward per batch over [BOS] + prompt + skeleton block in tool-list order (r7_common.skel_batch):
    L = L_head + 1.0 * L_tok
    L_head  r6_train_heads.row_loss / batch_loss on the prompt states of that forward, teacher-forced on the gold
            structure (m4: ncalls + tools + keys + width + value on the round-7 head, 995,861 parameters;
            m5: ncalls + tools + keys on the round-6 structure head, 659,971); the trunk gets gamma x its gradient
    L_tok   mean over the rows with a masked position of the row's mean CE (r7_common.tok_loss)
Fixed by the rule (asserted outside --smoke): init m4 ckpt/r5_diff8_s4000.pt, m5 ckpt/r4_diff8_pad_s2739.pt; rows
r6_common.Sampler(train_r3, r5_aug, seed) (m5: r7_common.PadSampler, replacements from seed + 1000); AdamW (0.9, 0.95),
wd 0, head lr x10, warmup 200, cosine to 10% over --steps, clip 1.0, B 8, pad_T 64, exit depth 8, threads 4,
mps.empty_cache every 10 steps.  Seeds: m4 0 (primary), 1, 2 (replicates); m5 0.
Checkpoints (r7_common.save_r7, never overwritten): ckpt/r7_<arm>_sNNNN.pt at 2000, 3000, 4000; the 8000-step extension
rerun ckpt/r7_<arm>x_sNNNN.pt every 1000; replicate seeds ckpt/r7_m4[x]_seed<k>_sNNNN.pt.
Every 100 steps both trunk gradient norms (token loss; head loss as it reaches the trunk, i.e. x gamma) are logged
(one extra backward).  Every 500 steps (monitoring, never selection): r6_train_heads.evaluate on dev / heldout_clean /
heldout_fresh from prompt-only forwards next to M3's logged value, LT / FX at t = 1 on hc + hf (reordered / same
order apart) and FX on the first 64 heldout_clean rows.

Guards
  freeze_guard   EVERY mode refuses to start unless data_dl/diffsan/heldout_fresh4.jsonl and heldout_fresh4_src.py are
                 read-only and their sha256 are in a read-only file named r7_selection_rule.md.
  no eval set whose name contains fresh3 / fresh4 / fresh2 (any letter case) and no eval row with a frozen fresh3 /
  fresh4 prompt or a fresh2 id; a full run monitors the default sets only (--eval-sets is for --smoke).
  a full run takes gamma and lr from r7_gamma_<arm>.json (written by --decide-gamma); the gamma not chosen cannot be
  trained.  --steps 8000 needs r7_extension_<arm>.json with rerun true; a replicate seed (m4 --seed 1 | 2) needs that
  file too and runs the horizon it names (8000 after a rerun, else 4000), and it needs r7_primary.json: the seeds
  are trained after the primary heldout_fresh4 run.  A pilot at 5e-5 needs both 1e-4 pilots
  DIVERGED.  Pilot and decision files are never overwritten.  No resume: a run that stops is started again from
  the init after its checkpoints were moved aside.
  rule inputs (outside --smoke): --decide-gamma reads only 300-step seed-0 pilot files of the arm; --select and
  --decide-extension take only r7_eval files whose summary names the arm, the knob and the checkpoint step of their
  label (`provenance`: summary kind r7_eval, arm, m4_ckpt | m5_ckpt | m5f_heads, wsrc | score | k2).  --select of
  m4 / m5 / m4p / m4k2 also reads r7_extension_<m4|m5>.json (`same_run`): after a rerun every candidate is one of the
  rerun's checkpoints r7_<arm>x_s2000..8000, without one none is.

Modes
  (default)            full run: --arm m4|m5 [--seed 0] [--steps 4000|8000]
  --pilot 300          the first 300 steps of the --steps schedule at --gamma G --lr LR, no checkpoint.  At 0 / 100 /
                       200 / 300 on hc + hf: LH, LT, FX, PX (r7_selection_rule.md 3), LT split by call order.  Writes
                       r7_pilot_<arm>_g<G>_lr<LR>.json (values rounded to 6 decimals; the verdict reads those).
  --decide-gamma       reads the arm's pilot files -> gamma and lr, or "run the 5e-5 pilots", or "arm not trained";
                       a final decision is written to r7_gamma_<arm>.json.
  --decide-extension S3000_FILES S4000_FILES   comma-separated hc + hf eval jsons of the first-knob decode (m4 wsrc =
                       top, m5 score = sum) -> r7_extension_<arm>.json (rerun iff rule 4).
  --select LABEL=HC_JSON,HF_JSON ...   labels sNNNN_<knob> (m4: top|marg, m5: sum|norm, m4k2: sum|mean) or sNNNN (m5f,
                       m4p).  Criterion E, ties to the earlier checkpoint, then to the first knob: the candidates are
                       put in that order here, whatever order they are given in.
  --smoke              print only; needs --out-dir (checkpoints and json files go there); lifts the fixed-value asserts
                       (--batch, --steps, --pilot, --gamma, --lr, --limit-train, --eval-limit).  Not the freeze guard.
  --out-dir DIR        checkpoints, pilot and decision files in DIR instead of ckpt/ and this directory
  --no-log             no progress.log / results.jsonl line

usage: r7_train.py --arm m4|m5 [--pilot 300 --gamma 1.0|0.1 --lr 1e-4] [--seed 0] [--steps 4000] [--device mps]
"""
import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter

import torch

import data as D
import r6_common as C
import r7_common as K
from common import HERE, DATA, RESULTS, load_model, append_result
from diffusion import ladder_parameters
from r6_train_heads import Prep, row_loss, batch_loss, evaluate, reach_counts, reach_share, fmt, save_paths, check_free, \
    make_logger
from r6_train_m3 import lr_at, default_save_steps, m3_feats, select_best

FRESH4 = os.path.join(DATA, "heldout_fresh4.jsonl")
FRESH4_SRC = os.path.join(HERE, "heldout_fresh4_src.py")
RULE = os.path.join(HERE, "r7_selection_rule.md")
PILOT_SETS = ("heldout_clean", "heldout_fresh")
PILOT_STEPS, SLACK, FX_TOL, EXT_MARGIN = 300, 0.5, 0.03, 0.02
GAMMAS, LRS = (1.0, 0.1), (1e-4, 5e-5)
BATCH, HEAD_LR_MULT, WARMUP, DEPTH, PAD_T = 8, 10.0, 200, 8, 64
SEEDS = {"m4": (0, 1, 2), "m5": (0,)}
KNOBS = {"m4": ("top", "marg"), "m5": ("sum", "norm"), "m5f": (), "m4p": (), "m4k2": ("sum", "mean")}
STEP_SETS = {"m4": ({2000, 3000, 4000}, set(range(2000, 8001, 1000))), "m5f": ({1000, 2000, 3000},)}
STEP_SETS["m5"] = STEP_SETS["m4p"] = STEP_SETS["m4"]
# --select arm -> (r7_eval arm name, summary field of its checkpoint, summary field of its knob, checkpoint stem)
EVAL = {"m4": ("m4", "m4_ckpt", "wsrc", "r7_m4x?"), "m5": ("m5", "m5_ckpt", "score", "r7_m5x?"), "m5f": ("m5f", "m5f_heads", None, "r7_m5f_heads"),
        "m4p": ("m4p", "m4_ckpt", None, "r7_m4x?"), "m4k2": ("m4k2", "m4_ckpt", "k2", "r7_m4x?")}


# ============================================================================ guard (design 5.1)
def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def freeze_guard(jsonl=FRESH4, src=FRESH4_SRC, rule=RULE):
    """Refuse to start unless the fresh4 jsonl and its source are read-only and both sha256 values stand in a
    read-only file named r7_selection_rule.md.  Reads the files as bytes; no model is involved."""
    why = []
    for p in (jsonl, src, rule):
        if not os.path.exists(p):
            why.append(f"{p} missing")
        elif os.access(p, os.W_OK):
            why.append(f"{p} is writable")
    if os.path.basename(rule) != "r7_selection_rule.md":
        why.append(f"{rule} is not named r7_selection_rule.md")
    if not why:
        text = open(rule, encoding="utf-8").read()
        if sha256(jsonl) != K.FRESH4_SHA:
            why.append(f"{jsonl} is not the frozen file ({K.FRESH4_SHA[:8]}...)")
        why += [f"sha256 of {p} is not in {rule}" for p in (jsonl, src) if sha256(p) not in text]
    if why:
        raise SystemExit("REFUSED: round-7 training needs the frozen heldout_fresh4 and r7_selection_rule.md: " + "; ".join(why))


# ============================================================================ rules (r7_selection_rule.md 2-4; test_r7 24)
def _fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def pilot_diverged(p):
    """Rule 3 on a WRITTEN pilot record {s, LH, LT, PX, finite} (lists over the measurement steps; index 1 is the
    rule's step 100, index -1 its step 300).  Differences are rounded to the 6 decimals the values are written with."""
    LH, LT, PX = p["LH"], p["LT"], p["PX"]
    if not p["finite"] or not (len(LH) == len(LT) == len(PX) == len(p["s"]) == 4) or not all(map(_fin, LH + LT)):
        return True                                                            # (a)
    if round(LT[-1] - min(LT), 6) > SLACK:
        return True                                                            # (b)
    tot = [a + b for a, b in zip(LH, LT)]
    return round(tot[-1] - min(tot), 6) > SLACK and PX[-1] <= PX[1]           # (c)


def decide_gamma(p10, p01):
    """Rule 3 steps 2-3 for the gamma 1.0 and the gamma 0.1 pilot of one learning rate -> 1.0 | 0.1 | None (both
    diverged)."""
    d10, d01 = pilot_diverged(p10), pilot_diverged(p01)
    if d10 or d01:
        return None if d10 and d01 else 0.1 if d10 else 1.0
    return 1.0 if round(p10["FX"][-1] - p01["FX"][-1], 6) >= -FX_TOL and p10["LH"][-1] < p01["LH"][-1] else 0.1


def gamma_procedure(pilots):
    """Rule 3 steps 1-5.  pilots: {(gamma, lr): record}.  -> {"status": "chosen", "gamma", "lr"} |
    {"status": "pilots_needed", "lr"} (the two pilots of that lr are not both there) | {"status": "not_trained"}."""
    for lr in LRS:
        if not all((g, lr) in pilots for g in GAMMAS):
            return {"status": "pilots_needed", "lr": lr}
        g = decide_gamma(pilots[(1.0, lr)], pilots[(0.1, lr)])
        if g is not None:
            return {"status": "chosen", "gamma": g, "lr": lr}
    return {"status": "not_trained"}


def exact_parts(files):
    """{"all", "hc", "hf"}: exact on the 600 rows and on each dev set, from eval jsons ({summary: {split}, rows})."""
    by = {}
    for f in files:
        d = json.load(open(f))
        by[d["summary"]["split"]] = [bool(r["exact"]) for r in d["rows"]]
    assert sorted(by) == sorted(PILOT_SETS) and all(len(v) == 300 for v in by.values()), {k: len(v) for k, v in by.items()}
    hc, hf = (sum(by[s]) for s in PILOT_SETS)
    return {"all": (hc + hf) / 600, "hc": hc / 300, "hf": hf / 300}


def extension_needed7(e3, e4):
    """Rule 4: rerun iff E_all(4000) - E_all(3000) > 0.02 (rounded to 9 decimals) and the difference is positive on
    heldout_clean and on heldout_fresh separately."""
    return round(e4["all"] - e3["all"], 9) > EXT_MARGIN and e4["hc"] - e3["hc"] > 0 and e4["hf"] - e3["hf"] > 0


def cand_key(arm, label):
    m = re.fullmatch(r"s(\d+)(?:_([a-z0-9]+))?", label)
    knobs = KNOBS[arm]
    assert m and (m[2] in knobs if knobs else m[2] is None), f"{arm}: label {label!r} is not sNNNN" + (f"_<{'|'.join(knobs)}>" if knobs else "")
    return int(m[1]), knobs.index(m[2]) if knobs else 0


def select7(arm, cands, complete=True):
    """Rule 2.  cands [(label, E)] in any order -> (selected label, the candidates in preference order: earlier
    checkpoint, then the first knob value).  complete: the candidate set must be the rule's (every knob at every
    step; m4 / m5 / m4p {2000, 3000, 4000} or the rerun's {2000..8000}; m5f {1000, 2000, 3000}; m4k2 one step)."""
    cands = sorted(cands, key=lambda c: cand_key(arm, c[0]))
    keys = [cand_key(arm, c[0]) for c in cands]
    assert len(set(keys)) == len(keys), "duplicate candidate"
    if complete:
        steps = {k[0] for k in keys}
        assert len(keys) == len(steps) * max(1, len(KNOBS[arm])), f"{arm}: a knob value is missing at some step"
        assert steps in STEP_SETS[arm] if arm in STEP_SETS else len(steps) == 1, (arm, sorted(steps))
    return select_best(cands), cands


def provenance(arm, f, step, knob):
    """The files a frozen rule reads are hand-typed lists: an eval json must be the r7_eval file of `arm` decoded with
    `knob` (None: the arm has no knob) from this arm's checkpoint of `step`.  -> the checkpoint's file name."""
    pre, ck, kf, stem = EVAL[arm]
    s = json.load(open(f))["summary"]
    name = os.path.basename(s.get(ck) or "")
    assert s.get("kind") == "r7_eval" and (s.get("arm") == (f"{pre}_{knob}" if knob else pre) or (s.get("arm") == pre and s.get(kf) == knob)) \
        and re.fullmatch(rf"{stem}_s{step}\.pt", name), \
        f"{f}: not the r7_eval file of {pre}{f' ({kf} {knob})' if knob else ''} at {stem}_s{step}.pt (arm {s.get('arm')!r}, {ck} {name!r})"
    return name


def same_run(arm, names, ext):
    """Rules 2 and 4 on a hand-typed --select list: after an extension rerun (`ext` = r7_extension_<m4|m5>.json) every
    candidate is a checkpoint of the rerun (r7_<arm>x_s*.pt, steps 2000..8000), without one none is; never a mix."""
    base = "m5" if arm == "m5" else "m4"
    bad = [n for n in names if n.startswith(f"r7_{base}x_") != bool(ext["rerun"])]
    assert not bad, f"{arm}: r7_extension_{base}.json says rerun {ext['rerun']}; these candidates are from the other run: {sorted(set(bad))}"
    if arm != "m4k2":
        steps = {int(re.search(r"_s(\d+)\.pt$", n)[1]) for n in names}
        assert steps == STEP_SETS[arm][1 if ext["rerun"] else 0], (arm, ext["rerun"], sorted(steps))


# ============================================================================ step helpers
def backward_split(l_head, l_tok, trunk):
    """Log steps (design 2.4), one extra backward: -> (|dL_tok / d trunk|, |dL_head / d trunk| as it reaches the trunk,
    i.e. x gamma).  Afterwards .grad holds the gradient of L_head + L_tok, as after a single backward of the sum."""
    l_tok.backward(retain_graph=True)
    g = [None if p.grad is None else p.grad.detach().clone() for p in trunk]
    n_tok = math.sqrt(sum(float((x ** 2).sum()) for x in g if x is not None))
    l_head.backward()
    n_head = math.sqrt(sum(float(((p.grad - x) ** 2).sum()) if x is not None else float((p.grad ** 2).sum())
                           for p, x in zip(trunk, g) if p.grad is not None))
    return n_tok, n_head


@torch.no_grad()
def measure(model, head, arm, evals, prep, tok, dev, step, batch=8):
    """Monitoring / pilot measurements at one step: per eval set r6_train_heads.evaluate on prompt-only forwards
    (r6_train_m3.m3_feats); on the heldout_clean + heldout_fresh rows among them r7_common.fill_exact_t1 ("fill":
    lt, fx, the reordered / same-order split) and fx_hc64.  -> record; record["pilot"] = {LH, LT, FX, PX} of rule 3
    when both pilot sets are there."""
    model.eval()
    rec = {"step": step}
    for s, rows in evals.items():
        def pairs(rows=rows):
            for i in range(0, len(rows), batch):
                rb = rows[i:i + batch]
                yield from zip(rb, m3_feats(model, rb, [prep(r) for r in rb], dev, DEPTH, PAD_T))
        rec[s] = evaluate(head, pairs(), prep, tok)
    ps = [r for s in PILOT_SETS for r in evals.get(s, [])]
    if ps:
        fx = K.fill_exact_t1(model, ps, tok, K.LAYOUT[arm], dev, DEPTH, batch)
        first = {r["id"] for r in evals.get("heldout_clean", [])[:64]}
        hit = [p["exact"] for p in fx.pop("rows") if p["id"] in first]
        rec["fill"] = dict(fx, fx_hc64=sum(hit) / len(hit) if hit else None, n_hc64=len(hit))
    if all(s in rec for s in PILOT_SETS):
        px = "exact" if arm == "m4" else "struct"
        rec["pilot"] = {"LH": sum(rec[s]["loss"] for s in PILOT_SETS) / 2, "LT": rec["fill"]["lt"], "FX": rec["fill"]["fx"],
                        "PX": sum(rec[s][px] for s in PILOT_SETS) / 2}
    if dev.type == "mps":
        torch.mps.empty_cache()
    model.train()
    return rec


def m3_reference():
    """{step: {set: (struct, exact)}} of round-6 M3's logged monitoring curve (results.jsonl, read only)."""
    out = {}
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            if '"r6_m3_train"' in line:
                out = {c["step"]: {s: (v["struct"], v.get("exact")) for s, v in c.items() if isinstance(v, dict) and "struct" in v}
                       for c in json.loads(line)["curve"] if "eval_s" in c}
    return out


def pilot_path(ddir, arm, gamma, lr):
    return os.path.join(ddir, f"r7_pilot_{arm}_g{gamma:g}_lr{lr:g}.json")


def load_pilots(ddir, arm):
    out = {}
    for g in GAMMAS:
        for lr in LRS:
            if os.path.exists(pilot_path(ddir, arm, g, lr)):
                out[(g, lr)] = json.load(open(pilot_path(ddir, arm, g, lr)))
    return out


def write_new(path, rec):
    assert not os.path.exists(path), f"refusing to overwrite {path}"
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, allow_nan=False)


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(KNOBS), required=True, help="training: m4 | m5; --select also m5f, m4p, m4k2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=None, help="pilot: 1.0 | 0.1; full run: read from r7_gamma_<arm>.json")
    ap.add_argument("--lr", type=float, default=None, help="pilot: 1e-4 | 5e-5 (default 1e-4); full run: from r7_gamma_<arm>.json")
    ap.add_argument("--steps", type=int, default=4000, help="schedule horizon: 4000, or 8000 for the extension rerun")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-steps", default="", help="smoke only; default 2000,3000,4000 (8000: every 1000)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-sets", default="dev,heldout_clean,heldout_fresh")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--decide-gamma", action="store_true")
    ap.add_argument("--decide-extension", nargs=2, metavar=("S3000_FILES", "S4000_FILES"))
    ap.add_argument("--select", nargs="+", metavar="LABEL=HC_JSON,HF_JSON")
    ap.add_argument("--limit-train", type=int, default=0, help="smoke only: first N train_r3 rows (+ their aug)")
    ap.add_argument("--eval-limit", type=int, default=0, help="smoke only: first N rows per eval set")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args(argv)
    assert not a.smoke or a.out_dir, "--smoke writes to a scratch --out-dir, never to ckpt/ or this directory"
    arm, ddir = a.arm, a.out_dir or HERE
    os.makedirs(ddir, exist_ok=True)
    mode = "pilot" if a.pilot else "gamma" if a.decide_gamma else "extension" if a.decide_extension else "select" if a.select else "train"
    L = make_logger(f"r7:{arm}:{a.tag or mode}", a.smoke or a.no_log)
    freeze_guard()
    absf = lambda fs: [f if os.path.isabs(f) else os.path.join(HERE, f) for f in fs.split(",")]  # noqa: E731

    if a.select:
        cands, names = [], []
        for x in a.select:
            lab, fs = x.split("=", 1)
            if not a.smoke:
                st, kn = cand_key(arm, lab)
                names += [provenance(arm, f, st, KNOBS[arm][kn] if KNOBS[arm] else None) for f in absf(fs)]
            cands.append((lab, exact_parts(absf(fs))["all"]))
        best, order = select7(arm, cands, complete=not a.smoke)
        if not a.smoke and arm != "m5f":
            efile = os.path.join(ddir, f"r7_extension_{'m5' if arm == 'm5' else 'm4'}.json")
            assert os.path.exists(efile), f"{efile} is not there: the extension rule (rule 4) is decided before the selection"
            same_run(arm, names, json.load(open(efile)))
        L(f"selection ({arm}, criterion E = hc+hf mean exact, ties -> earlier checkpoint, then first knob): "
          + " ".join(f"{lab} {e:.4f}" for lab, e in order) + f" -> SELECTED {best}")
        return best

    assert arm in K.INIT, f"--arm {arm} is a --select label only; trained arms are m4 and m5"
    if a.decide_extension:
        efile = os.path.join(ddir, f"r7_extension_{arm}.json")
        assert not os.path.exists(efile), f"refusing to overwrite {efile}: the extension rule is applied once"
        if not a.smoke:                                            # rule 4: the first-knob decode at s3000 and s4000
            for st, fs in zip((3000, 4000), a.decide_extension):
                for f in absf(fs):
                    provenance(arm, f, st, KNOBS[arm][0])
                    assert f"r7_{arm}x_" not in json.load(open(f))["summary"][EVAL[arm][1]], "there is no second extension"
        e3, e4 = (exact_parts(absf(x)) for x in a.decide_extension)
        need = extension_needed7(e3, e4)
        L(f"extension rule ({arm}): E_all s3000 {e3['all']:.4f} s4000 {e4['all']:.4f} diff {e4['all'] - e3['all']:+.4f}; "
          f"hc {e4['hc'] - e3['hc']:+.4f} hf {e4['hf'] - e3['hf']:+.4f} -> "
          + (f"RERUN from the init with --steps 8000 (ckpt/r7_{arm}x_sNNNN.pt; select among its 2000..8000)" if need
             else "no rerun (select among 2000 / 3000 / 4000)"))
        write_new(efile, {"arm": arm, "rerun": need, "s3000": e3, "s4000": e4, "files": a.decide_extension,
                   "rule": f"rerun iff round(E_all(4000) - E_all(3000), 9) > {EXT_MARGIN} and the difference is > 0 on heldout_clean and on heldout_fresh"})
        return need

    if a.decide_gamma:
        gfile = os.path.join(ddir, f"r7_gamma_{arm}.json")
        assert not os.path.exists(gfile), f"refusing to overwrite {gfile}: the decision is final"
        pilots = load_pilots(ddir, arm)
        for (g, lr), p in pilots.items():
            assert a.smoke or tuple(p.get(k) for k in ("arm", "gamma", "lr", "seed", "horizon", "steps", "s")) == (arm, g, lr, 0, 4000, PILOT_STEPS, [0, 100, 200, 300][:len(p.get("s", []))]), \
                f"{pilot_path(ddir, arm, g, lr)} is not a 300-step seed-0 pilot of {arm} at gamma {g:g}, lr {lr:g}"
        res = gamma_procedure(pilots)
        for (g, lr), p in sorted(pilots.items(), reverse=True):
            L(f"pilot {arm} gamma {g:g} lr {lr:g}: LH {p['LH']} LT {p['LT']} FX {p['FX']} PX {p['PX']} finite {p['finite']} -> "
              + ("DIVERGED" if pilot_diverged(p) else "stable"))
        if res["status"] == "pilots_needed":
            L(f"gamma rule ({arm}): " + ("both 1e-4 pilots DIVERGED -> " if res["lr"] != LRS[0] else "")
              + f"run the gamma 1.0 and the gamma 0.1 pilot at --lr {res['lr']:g}, then --decide-gamma again")
            return res
        L(f"gamma rule ({arm}): " + (f"gamma {res['gamma']:g}, lr {res['lr']:g}; the other gamma is not trained" if res["status"] == "chosen"
                                      else "both gammas DIVERGED at 1e-4 and at 5e-5 -> the arm is NOT TRAINED; tell the lead"))
        write_new(gfile, dict(res, arm=arm, pilots={f"g{g:g}_lr{lr:g}": dict(p, diverged=pilot_diverged(p)) for (g, lr), p in pilots.items()},
                       rule="r7_selection_rule.md 3"))
        return res

    # ------------------------------------------------------------------ training / pilot
    sets = [s for s in a.eval_sets.split(",") if s]
    if a.pilot:
        sets = list(PILOT_SETS)
        gamma, lr = a.gamma, a.lr or LRS[0]
        assert gamma is not None, "--pilot needs --gamma"
        out_json = pilot_path(ddir, arm, gamma, lr)
        assert not os.path.exists(out_json), f"refusing to overwrite {out_json}"
        if not a.smoke:
            assert a.pilot == PILOT_STEPS and a.steps == 4000 and a.seed == 0 and gamma in GAMMAS and lr in LRS, \
                "the pilot is the first 300 steps of the 4000-step seed-0 run at gamma 1.0 | 0.1 and lr 1e-4 | 5e-5"
            if lr != LRS[0]:
                first = load_pilots(ddir, arm)
                assert all((g, LRS[0]) in first and pilot_diverged(first[(g, LRS[0])]) for g in GAMMAS), \
                    "a 5e-5 pilot is run only after both 1e-4 pilots DIVERGED (rule 3 step 4)"
    elif a.smoke and a.gamma is not None:
        gamma, lr = a.gamma, a.lr or LRS[0]
    else:
        gfile = os.path.join(ddir, f"r7_gamma_{arm}.json")
        assert os.path.exists(gfile), f"{gfile} missing: run the pilots and --decide-gamma first"
        dec = json.load(open(gfile))
        assert dec["status"] == "chosen", f"{gfile}: the arm is not trained ({dec['status']})"
        gamma, lr = dec["gamma"], dec["lr"]
        assert a.gamma in (None, gamma) and a.lr in (None, lr), f"{gfile} fixes gamma {gamma:g} and lr {lr:g}"
    if not a.smoke:
        assert a.batch == BATCH and a.steps in (4000, 8000) and a.seed in SEEDS[arm] and not (a.limit_train or a.eval_limit or a.save_steps), \
            "fixed by r7_selection_rule.md 2: B 8, 4000 steps (8000: the extension rerun), seeds m4 0-2 / m5 0; the --limit options are for --smoke"
        efile = os.path.join(ddir, f"r7_extension_{arm}.json")
        if a.steps == 8000:
            assert os.path.exists(efile) and json.load(open(efile))["rerun"], f"--steps 8000 needs {efile} with rerun true (rule 4)"
        if a.seed and not a.pilot:
            assert os.path.exists(efile) and a.steps == (8000 if json.load(open(efile))["rerun"] else 4000), \
                f"a replicate seed follows the horizon of seed 0's selected run ({efile}; rule 4)"
            assert os.path.exists(os.path.join(ddir, "r7_primary.json")), \
                "seeds 1 and 2 are trained AFTER the primary heldout_fresh4 run (r7_primary.json missing; design 5.2)"
        assert a.pilot or a.eval_sets == "dev,heldout_clean,heldout_fresh", \
            "--eval-sets is for --smoke runs: a full run monitors dev, heldout_clean and heldout_fresh and never looks at a test set"
    assert not any(x in s.casefold() for s in sets for x in ("fresh2", "fresh3", "fresh4")), "training never looks at a test set"
    run_steps = a.pilot or a.steps
    saves = {}
    if not a.pilot:
        name = f"r7_{arm}{'x' if a.steps == 8000 else ''}{f'_seed{a.seed}' if a.seed else ''}"
        steps_ = [int(x) for x in a.save_steps.split(",") if x] if a.save_steps else default_save_steps(a.steps)
        saves = save_paths(os.path.join(a.out_dir or os.path.join(HERE, "ckpt"), name), steps_)
        check_free(saves.values(), False)

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    K.assert_installed()
    t0 = time.time()
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    layout = K.LAYOUT[arm]
    train, aug = C.load_rows("train_r3", tok), C.load_rows("r5_aug", tok)
    if a.limit_train:
        train = train[:a.limit_train]
        keep = {r["id"] for r in train}
        aug = [r for r in aug if r["meta"]["orig"] in keep]
    evals = {s: [r for r in C.load_rows(s, tok) if r["seg_ok"]] for s in sets}
    seen = [r for v in evals.values() for r in v]              # by content too: a set name is only a file name
    assert not K.holds_frozen([r["prompt_ids"] for r in seen], tok) and not any("fresh2" in r["id"] for r in seen), \
        "training never looks at a test set"
    assert all(len(evals[s]) == 300 for s in PILOT_SETS if s in evals)          # rule 3: LH / PX over all 300 rows
    if a.eval_limit:
        evals = {s: v[:a.eval_limit] for s, v in evals.items()}
    sm = C.Sampler(train, aug, a.seed) if arm == "m4" else K.PadSampler(train, aug, a.seed, tok)
    gen = torch.Generator().manual_seed(a.seed)

    model = load_model("zero_masked", dev, os.path.join(HERE, K.INIT[arm]))
    trunk = ladder_parameters(model, DEPTH)
    head = K.make_head(arm)
    head.set_prior([len(r["calls"]) for r in sm.train])
    n = K.param_counts(model, head, DEPTH)
    assert n["trunk"] == K.TRUNK_PARAMS and n["head"] == K.HEAD_PARAMS[arm] and n["total"] <= K.LIMIT, n
    groups = [{"params": trunk, "mult": 1.0}, {"params": list(head.parameters()), "mult": HEAD_LR_MULT}]
    all_params = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    prep = Prep(tok)
    m3 = m3_reference()
    L(f"arm={arm} init={K.INIT[arm]} layout={layout} order={K.ORDER[arm]} params trunk {n['trunk']:,} + head {n['head']:,} = "
      f"{n['total']:,} (+{n['rel']:.2%} vs AR) gamma={gamma:g} train={len(sm.train)} aug={len(aug)} eval={ {s: len(v) for s, v in evals.items()} } "
      f"steps={run_steps}{f' (pilot of the {a.steps}-step schedule)' if a.pilot else ''} B={a.batch} lr={lr:g} head_mult={HEAD_LR_MULT:g} "
      f"warmup={WARMUP} cosine->10% over {a.steps} clip 1.0 wd 0 device={a.device} threads={a.threads} seed={a.seed} saves={list(saves)}")

    def run_eval(step):
        te = time.time()
        rec = measure(model, head, arm, evals, prep, tok, dev, step)
        for s in evals:
            ref = m3.get(step, {}).get(s)
            L(f"eval step {step} {s}: {fmt(rec[s])}" + (f" | M3 at this step: struct {ref[0]:.4f} exact {ref[1]:.4f}" if ref else ""))
        if "fill" in rec:
            L(f"eval step {step} fill t=1 (hc+hf slot rows): " + fmt(rec["fill"]))
        rec["eval_s"] = time.time() - te
        return rec

    curve = [run_eval(0)]
    model.train()
    agg, n_agg, reach, finite, t_step = Counter(), 0, Counter(), True, 0.0
    for step in range(run_steps):
        ts = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, WARMUP, a.steps) * g["mult"]
        opt.zero_grad(set_to_none=True)
        b = K.skel_batch(sm.draw(a.batch), tok, gen, layout, dev, pad_T=PAD_T)
        preps = [prep(v) for v in b.rows]
        if arm == "m4":
            reach_counts(b.rows, prep, reach)
        h = K.trunk_hidden(model, b, DEPTH)
        fs = K.feats_from_h(h, b.plen, preps, gamma)
        l_head, terms = batch_loss([row_loss(head, f, v, p) for f, v, p in zip(fs, b.rows, preps)])
        l_tok, info = K.tok_loss(model, h, b)
        done = step + 1
        logstep = done % a.log_every == 0 or done == run_steps
        if logstep:
            gt, gh = backward_split(l_head, l_tok, trunk)
        else:
            (l_head.to(l_tok.device) + l_tok).backward()
        gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0))
        opt.step()
        lh, lt = float(l_head.detach()), float(l_tok.detach())
        if not all(map(math.isfinite, (lh, lt, gn))):
            finite = False
            L(f"NON-FINITE at step {done}: L_head {lh} L_tok {lt} gn {gn}")
            if not a.pilot:
                raise FloatingPointError(f"non-finite loss/grad at step {done}")
            break
        nrow = int(info["has"].sum())
        agg.update(terms)
        agg.update({"L_head": lh, "L_tok": lt, "loss": lh + lt, "gn": gn, "tok_rows": nrow, "tok_exact": int(info["exact"].sum())})
        n_agg += 1
        if dev.type == "mps" and done % 10 == 0:
            torch.mps.empty_cache()
        t_step += time.time() - ts
        if logstep:
            miss, tot = reach_share(reach)
            mem = torch.mps.driver_allocated_memory() / 2 ** 30 if dev.type == "mps" else 0
            rows_tok, ex = agg.pop("tok_rows"), agg.pop("tok_exact")
            L(f"step {done}/{run_steps} " + " ".join(f"{k} {v / n_agg:.4f}" for k, v in sorted(agg.items()))
              + f" tok_exact {ex}/{rows_tok} trunk grad norm: token {gt:.2f} head(x gamma) {gh:.2f} lr {lr_at(step, lr, WARMUP, a.steps):.2e}"
              + (f" unreachable slots {miss}/{tot}" if arm == "m4" else f" pad replacements {sm.replaced}")
              + f" {t_step / done:.2f}s/step ({(time.time() - t0) / done:.2f} incl load+eval) elapsed {(time.time() - t0) / 60:.1f}min mps_drv {mem:.1f}GB")
            curve.append({"step": done, **{k: v / n_agg for k, v in agg.items()}, "tok_exact": ex / max(1, rows_tok),
                          "gn_trunk_tok": gt, "gn_trunk_head": gh, "s_per_step": t_step / done})
            agg, n_agg = Counter(), 0
        ev = max(1, a.pilot // 3) if a.pilot else a.eval_every
        if (ev and done % ev == 0 and done < run_steps) or done in saves or (a.pilot and done == run_steps):
            curve.append(run_eval(done))
        if done in saves:
            K.save_r7(saves[done], model, head, arm, dict(vars(a), gamma=gamma, lr=lr), done, DEPTH, curve=curve, gamma=gamma,
                      lr=lr, seed=a.seed, init=K.INIT[arm], init_sha8=C.sha8(os.path.join(HERE, K.INIT[arm])))
            L(f"saved step {done} -> {saves[done]}")
    miss, tot = reach_share(reach)
    if tot >= 2000:                                                # as M3 (r6_design 3.4): skipped share must stay < 3%
        assert miss / tot < 0.03, (miss, tot)
    if a.pilot:
        ms = [c for c in curve if "pilot" in c]
        r6 = lambda x: round(x, 6) if _fin(x) else None  # noqa: E731
        res = {"arm": arm, "gamma": gamma, "lr": lr, "seed": a.seed, "steps": run_steps, "horizon": a.steps, "s": [c["step"] for c in ms],
               **{k: [r6(c["pilot"][k]) for c in ms] for k in ("LH", "LT", "FX", "PX")},
               "LT_reordered": [r6(c["fill"]["lt_reordered"]) for c in ms], "LT_same": [r6(c["fill"]["lt_same"]) for c in ms],
               "n_slot_rows": ms[0]["fill"]["n"], "n_reordered": ms[0]["fill"]["n_reordered"], "skipped_slot_rows": ms[0]["fill"]["skipped"],
               "finite": finite, "sets": list(PILOT_SETS), "s_per_step": t_step / max(1, step + 1), "rule": "r7_selection_rule.md 3",
               "train_curve": [{k: r6(v) for k, v in c.items()} for c in curve if "pilot" not in c and "eval_s" not in c]}
        res["finite"] = finite and all(_fin(x) for k in ("LH", "LT") for x in res[k])
        res["diverged"] = pilot_diverged(res)
        write_new(out_json, res)
        L(f"PILOT {arm} gamma {gamma:g} lr {lr:g}: s {res['s']} LH {res['LH']} LT {res['LT']} FX {res['FX']} PX {res['PX']} "
          f"(LT reordered {res['LT_reordered']} same order {res['LT_same']}) finite {res['finite']} -> "
          + ("DIVERGED" if res["diverged"] else "stable") + f"; {out_json}")
        return res
    if not (a.smoke or a.no_log):
        append_result({"kind": "train", "round": 7, "tag": f"r7_{arm}_{a.tag or 'train'}", "args": dict(vars(a), gamma=gamma, lr=lr),
                       "curve": curve, "minutes": (time.time() - t0) / 60, "ckpts": list(saves.values()), "reach": dict(reach),
                       "pad_replaced": getattr(sm, "replaced", 0), "s_per_step": t_step / run_steps})
    L(f"DONE {run_steps} steps in {(time.time() - t0) / 60:.1f} min ({t_step / run_steps:.2f} s/step without evals); ckpts {list(saves.values())}")
    return saves


if __name__ == "__main__":
    main()
