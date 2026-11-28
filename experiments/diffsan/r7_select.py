"""Round 7: apply the frozen rules of r7_selection_rule.md 2 and 4 to the dev eval files of r7_chain_a.sh.

No rule is implemented here: every decision is r7_train.main (--decide-extension, --select), which logs its line and
checks the provenance of every file.  This script only builds the file lists from the chain's naming convention
    <dir>/eval_r7_r7d_<run>_s<step>_<split>_<arm>.json      run = m4 | m5 | m5f, or m4x | m5x after an extension rerun
and writes what was selected as json, so the chains and r7_make_prereg.py do not parse log lines.  One check is its
own (`pick`): every candidate's eval files must carry the sha256 of the checkpoint that is on disk now, so a
checkpoint trained again after its dev evals is never selected on the old file's numbers.

  r7_select.py ext --arm m4|m5   -> r7_extension_<arm>.json (written by r7_train; the rerun itself is left to the lead)
  r7_select.py base              -> r7_selected_base.json: M4 (step x wsrc), M5 (step x score), M5F (step), M4P* (step)
  r7_select.py final             -> r7_selected.json: base + M4-K2 (k2) + the hc + hf exact of M4W, M4-PoE, M5-2F
An arm whose r7_gamma_<arm>.json says "not_trained" is written as null.  Files are never overwritten.
--smoke --dir D: the chain's dry run (8 rows per set, --steps 10,20,30, --hsteps 30); r7_train's own --smoke lifts the
provenance / candidate-set asserts and its 300-row assert is replaced by `parts` below.  Loads no model: a checkpoint
is opened only to copy its logged training curve.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import r7_train as T

HERE = T.HERE
SETS = T.PILOT_SETS


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parts(files):
    """r7_train.exact_parts without its 300-row assert (smoke only)."""
    by = {}
    for f in files:
        d = json.load(open(f))
        by[d["summary"]["split"]] = [bool(r["exact"]) for r in d["rows"]]
    assert sorted(by) == sorted(SETS), sorted(by)
    hc, hf = (by[s] for s in SETS)
    return {"all": (sum(hc) + sum(hf)) / (len(hc) + len(hf)), "hc": sum(hc) / len(hc), "hf": sum(hf) / len(hf)}


def evf(d, run, step, name):
    """The hc and hf eval files of arm `name` at checkpoint `step` of `run`."""
    fs = [os.path.join(d, f"eval_r7_r7d_{run}_s{step}_{s}_{name}.json") for s in SETS]
    missing = [f for f in fs if not os.path.exists(f)]
    assert not missing, f"dev eval files missing (r7_chain_a.sh step 5 / 7): {missing}"
    return fs


def run_of(d, arm, steps):
    """-> (run name, candidate steps, extension record): the extension rerun replaces the 4000-step run (rule 2)."""
    ext = json.load(open(os.path.join(d, f"r7_extension_{arm}.json")))
    if ext["rerun"]:
        return arm + "x", list(range(2000, 8001, 1000)), ext
    return arm, steps, ext


def train_facts(ckpt):
    """What the trainer logged into the checkpoint (r7_common.save_r7 curve): for the prereg's training facts."""
    import torch
    c = torch.load(ckpt, map_location="cpu")
    logs = [x for x in c["curve"] if "L_head" in x and x["step"] <= c["step"]]
    evs = [x for x in c["curve"] if "fill" in x and x["step"] == c["step"]]
    last = logs[-1] if logs else {}
    fill = evs[-1]["fill"] if evs else {}
    return {"step": c["step"], "gamma": c["gamma"], "lr": c["lr"], "seed": c["seed"], "init": c["init"],
            "L_head": last.get("L_head"), "L_tok": last.get("L_tok"), "gn_trunk_tok": last.get("gn_trunk_tok"),
            "gn_trunk_head": last.get("gn_trunk_head"), "s_per_step": last.get("s_per_step"), "LT_t1": fill.get("lt"),
            "FX_t1": fill.get("fx"), "LT_reordered": fill.get("lt_reordered"), "LT_same": fill.get("lt_same")}


def pick(arm, cands, extra, ckpts):
    """r7_train --select on {label: [hc, hf]} -> (label, {label: {all, hc, hf}}).  ckpts {label: checkpoint file}:
    every candidate's eval files must be evals of the file that is on disk NOW (summary ckpt_sha256, r7_eval.write7).
    The chains skip a step whose outputs exist, so a checkpoint retrained after its dev evals would otherwise be
    selected, and hashed into the prereg, on the old file's numbers."""
    field = T.EVAL[arm][1]
    for lab, fs in cands.items():
        h = sha256(ckpts[lab])
        for f in fs:
            got = (json.load(open(f))["summary"].get("ckpt_sha256") or {}).get(field)
            assert got == h, f"{f}: evaluated {field} with sha256 {got}, but {ckpts[lab]} is now {h}. Move the eval files of that checkpoint aside and rerun them"
    best = T.main(["--arm", arm, "--select"] + [f"{lab}={','.join(fs)}" for lab, fs in cands.items()] + extra)
    return best, {lab: T.exact_parts(fs) for lab, fs in cands.items()}


def write_new(path, rec):
    assert not os.path.exists(path), f"refusing to overwrite {path}"
    with open(path, "w") as f:
        json.dump(rec, f, indent=1, allow_nan=False)
    print(f"wrote {path}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("ext", "base", "final"))
    ap.add_argument("--arm", choices=("m4", "m5"), help="ext only")
    ap.add_argument("--dir", default=HERE, help="eval, pilot and decision files (smoke: the scratch directory)")
    ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "ckpt"))
    ap.add_argument("--steps", default="2000,3000,4000")
    ap.add_argument("--hsteps", default="1000,2000,3000", help="M5F head checkpoints")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    assert not a.smoke or os.path.abspath(a.dir) != HERE, "--smoke needs a scratch --dir"
    d, steps, hsteps = a.dir, [int(x) for x in a.steps.split(",")], [int(x) for x in a.hsteps.split(",")]
    assert a.smoke or (steps, hsteps) == ([2000, 3000, 4000], [1000, 2000, 3000]), "the candidate steps are fixed by rule 2"
    extra = ["--smoke", "--out-dir", d] if a.smoke else []
    if a.smoke:
        T.exact_parts = parts
    ck = lambda name: os.path.join(a.ckpt_dir, name)  # noqa: E731
    rel = lambda p: os.path.relpath(p, HERE) if not a.smoke else p  # noqa: E731
    gam = lambda arm: json.load(open(os.path.join(d, f"r7_gamma_{arm}.json")))  # noqa: E731

    if a.mode == "ext":
        s3, s4 = steps[-2], steps[-1]
        first = f"{a.arm}_{T.KNOBS[a.arm][0]}"
        return T.main(["--arm", a.arm, "--decide-extension", ",".join(evf(d, a.arm, s3, first)), ",".join(evf(d, a.arm, s4, first))] + extra)

    if a.mode == "base":
        sel = {"rule": "r7_selection_rule.md 2-4", "smoke": a.smoke}
        for arm, knob in (("m4", "wsrc"), ("m5", "score")):
            g = gam(arm)
            if g["status"] != "chosen":
                sel[arm] = None
                continue
            run, st, ext = run_of(d, arm, steps)
            best, E = pick(arm, {f"s{n}_{k}": evf(d, run, n, f"{arm}_{k}") for n in st for k in T.KNOBS[arm]}, extra,
                           {f"s{n}_{k}": ck(f"r7_{run}_s{n}.pt") for n in st for k in T.KNOBS[arm]})
            n, k = re.fullmatch(r"s(\d+)_(\w+)", best).groups()
            p = ck(f"r7_{run}_s{n}.pt")
            sel[arm] = {"ckpt": rel(p), "sha256": sha256(p), "step": int(n), knob: k, "label": best, "run": run,
                        "steps": st, "horizon": 8000 if ext["rerun"] else steps[-1], "gamma": g["gamma"], "lr": g["lr"], "extension": ext,
                        "candidates": E, "train": train_facts(p),
                        "pilots": {n_: {x: q.get(x) for x in ("s", "LH", "LT", "FX", "PX", "LT_reordered", "finite", "diverged")}
                                   for n_, q in g["pilots"].items()}}
        best, E = pick("m5f", {f"s{n}": evf(d, "m5f", n, "m5f") for n in hsteps}, extra, {f"s{n}": ck(f"r7_m5f_heads_s{n}.pt") for n in hsteps})
        p = ck(f"r7_m5f_heads_{best}.pt")
        sel["m5f"] = {"heads": rel(p), "sha256": sha256(p), "step": int(best[1:]), "score": "sum", "label": best, "candidates": E}
        if sel["m4"]:
            run = sel["m4"]["run"]
            best, E = pick("m4p", {f"s{n}": evf(d, run, n, "m4p") for n in sel["m4"]["steps"]}, extra,
                           {f"s{n}": ck(f"r7_{run}_s{n}.pt") for n in sel["m4"]["steps"]})
            p = ck(f"r7_{run}_{best}.pt")
            sel["m4p_star"] = {"ckpt": rel(p), "sha256": sha256(p), "step": int(best[1:]), "label": best, "candidates": E}
        write_new(os.path.join(d, "r7_selected_base.json"), sel)
        return sel

    sel = json.load(open(os.path.join(d, "r7_selected_base.json")))
    if sel["m4"]:
        run, n = sel["m4"]["run"], sel["m4"]["step"]
        best, E = pick("m4k2", {f"s{n}_{k}": evf(d, run, n, f"m4k2_{k}") for k in T.KNOBS["m4k2"]}, extra,
                       {f"s{n}_{k}": ck(f"r7_{run}_s{n}.pt") for k in T.KNOBS["m4k2"]})
        sel["m4k2"] = {"k2": best.split("_")[1], "label": best, "candidates": E}
        sel["dev"] = {x: T.exact_parts(evf(d, run, n, x)) for x in ("m4w", "m4poe")}
        sel["dev"]["m4p"] = sel["m4p_star"]["candidates"][f"s{n}"]
    if sel["m5"]:
        sel.setdefault("dev", {})["m5_2f"] = T.exact_parts(evf(d, sel["m5"]["run"], sel["m5"]["step"], "m5_2f"))
    write_new(os.path.join(d, "r7_selected.json"), sel)
    return sel


if __name__ == "__main__":
    main(sys.argv[1:])
