"""Round 7: write the documents that are frozen around the heldout_fresh4 run.  Loads no model and runs nothing.

  dev-facts   r7_dev_facts.md: hc + hf numbers of the zero-training arms (r7_chain_a.sh step 1, tag r7z_<split>).
              Refused once a round-7 pilot or checkpoint exists: the file states "before any training".
  prereg      r7_prereg.md from r7_prereg_template.md: the rule sections and the design sections pasted word for word
              (headings two levels down), the selected configurations and rule verdicts from r7_selected.json, the
              pilot and extension json files, the reach report, the dev numbers, the '## 6. sha256' block.
              It STOPS BEFORE chmod: read the file, edit section 7 if a run-time deviation happened, then
                  chmod 444 r7_prereg.md && r7_make_prereg.py verify
  addendum    r7_prereg_addendum.md: hashes and dev numbers of M4 seeds 1-2, before their fresh4 eval (chain C).
  verify      every "<sha256>  <path>" line of the file still matches the disk; for r7_prereg.md also that the
              fresh4 guard of r7_eval accepts it (frozen, right name, fresh4 hash in the sha256 block).
--dir D --smoke: the chains' dry run (inputs and outputs in the scratch directory D; verify then expects the guard
to REFUSE the unfrozen file).  Nothing is ever overwritten.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("heldout_clean", "heldout_fresh")
FRESH4 = "../../data_dl/diffsan/heldout_fresh4.jsonl"
ZERO = ["r2_ar8", "ar6", "m3", "m2", "m2_oco", "x_m3_pad", "x_m3_pad_oco", "os_r2_ar8", "os_ar6", "osw_r2_ar8", "osw_ar6",
        "os_m2", "os_m2_canon", "osw_m2", "osw_m2_canon", "os_m5f", "os_m5f_canon", "osws_m3", "osws_m2p", "osws_m2"]
CODE7 = ["r7_common.py", "r7_train.py", "r7_train_heads.py", "r7_decode.py", "r7_eval.py", "r7_guarded.py", "r7_report.py",
         "r7_bench.py", "r7_select.py", "r7_make_prereg.py", "test_r7.py", "r7_chain_lib.sh", "r7_chain_a.sh", "r7_chain_b.sh",
         "r7_chain_c.sh", "r7_chain_d.sh", "r7_RUNBOOK.md", "r7_selection_rule.md", "r7_fresh4_freeze.md", "r7_design.md",
         "r7_prereg_template.md", "r7_supplement.py", "r7_ar6e_rule.md", "r7_ar6e_chain.sh"]
OLDER = ["common.py", "constrained.py", "r4_decode.py", "r5_decode.py", "r3_common.py", "r4_constraints.py", "r5e_primary.py",
         "r4e_report.py", "kvcache.py", "diffusion.py", "r4_train.py", "r5_train.py", "r2_train.py", "test_r6.py"]
# Build-time deviations from r7_design.md, as reported by the agents that wrote the code (2026-11-26/27).
DEVIATIONS = [
    "`osws_m2` is round 7's own cell: gold widths on `copy` slots only, exactly the slots the AR automaton restricts "
    "(asserted per row). Round 6's cell also gave gold widths to e-mail slots; the two differ only on format-slot rows.",
    "H7c-5 row set (b) is computed on all rows that are M3-reachable without a format-string slot, refusal rows "
    "included. M4 and M4P are identical on refusal rows, so the sign is unaffected, but the 114 zero-difference rows "
    "shrink the difference and its interval, which loosens the 0.05 slack of the three-way rule (audit of 2026-12-02). "
    "`r7_supplement.py` prints the same quantity on call rows only; where the two labels differ the call-row label is "
    "the one reported.",
    "Gold-structure PAD arms run on OS rows that are also in the PAD language; `os_dropped` is in every summary.",
    "M4-K2: the first canvas is M4's own (selected `wsrc`), the second is the other width with the highest mass.",
    "`marg` normalises over feasible-width candidates only, ties to the smaller width.",
    "A gold integral float in a number slot (\"50.0\") is rendered as an integer by the pointer decode; no such row "
    "is in heldout_clean, heldout_fresh, heldout_fresh2 or heldout_fresh4.",
    "`r7_train.py` has its own `pilot_diverged` / `exact_parts` (comparisons on the written 6-decimal values); a pilot "
    "with fewer than four measurements counts as diverged.",
    "The M5F wrapper has a `--make-feats` mode; `w_eq` of the round-7 head uses the PyTorch default init.",
    "The report prints no training gradient norms; they are in the training log and in section 7 below.",
    "heldout_fresh2 (SEEN): the ARs, M2 and M3 are rerun through `r7_eval.py` next to the new arms, so the report "
    "reads one file format.",
    "Fill accuracy among same-width candidates is printed twice: over all pointer-width slots (the formula of 1.1) and "
    "over copy and enum slots only. On number and e-mail slots the fill does not choose among pointer candidates, so "
    "1 / candidates is not its chance level there (a number slot has one candidate: baseline 1.0).",
    "A speed leg that must be repeated keeps its tag: the first bench file is renamed and kept, and the speed report "
    "is written again (5.6 says 'under a new tag'; the chain's leg names are fixed).",
    "The H7a / H7b point verdicts and call-row co-verdicts are frozen in `r7_primary_verdicts.json` (written by "
    "`r7_report.py`) before any secondary arm runs; `r7_primary.json` keeps the statistics.",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def section(text, heading):
    """The section that starts with the line `heading` + ... up to the next heading of the same or a higher level."""
    lines = text.split("\n")
    i = [k for k, x in enumerate(lines) if x.startswith(heading)]
    assert len(i) == 1, (heading, len(i))
    lvl = len(heading) - len(heading.lstrip("#"))
    j = next((k for k in range(i[0] + 1, len(lines)) if re.match(rf"#{{1,{lvl}}} ", lines[k])), len(lines))
    return "\n".join(lines[i[0]:j]).rstrip().rstrip("-").rstrip()


def demote(text):
    """Headings two levels down, words unchanged (the prereg keeps its own ## 1 .. ## 7)."""
    return re.sub(r"(?m)^(#+ )", r"##\1", text)


def sub1(doc, old, new):
    assert doc.count(old) == 1, f"template changed: {old!r} occurs {doc.count(old)} times"
    return doc.replace(old, new)


def setline(doc, prefix, new):
    lines = doc.split("\n")
    i = [k for k, x in enumerate(lines) if x.startswith(prefix)]
    assert len(i) == 1, f"template changed: {len(i)} lines start with {prefix!r}"
    lines[i[0]] = new
    return "\n".join(lines)


def counts(path):
    """(right, n, right on call rows, call rows) of an r7_eval file; osws_unif: the expected number right."""
    d = json.load(open(path))
    if "expected_exact" in d["summary"]:
        return sum(r["p"] for r in d["rows"]), len(d["rows"]), None, None
    call = [r for r in d["rows"] if r["gold"]]
    return sum(bool(r["exact"]) for r in d["rows"]), len(d["rows"]), sum(bool(r["exact"]) for r in call), len(call)


def dev_counts(d, tag_of, name):
    """Pooled hc + hf counts of eval_r7_<tag_of(split)>_<name>.json; None when a file is missing."""
    fs = [os.path.join(d, f"eval_r7_{tag_of(s)}_{name}.json") for s in SETS]
    if not all(map(os.path.exists, fs)):
        return None
    c = [counts(f) for f in fs]
    return [None if c[0][k] is None else c[0][k] + c[1][k] for k in range(4)]


def fmt(c):
    if c is None:
        return "not run"
    s = f"{c[0] / max(1, c[1]):.4f} ({c[0]:g}/{c[1]})"
    return s if c[2] is None else s + f", call rows {c[2] / max(1, c[3]):.4f} ({c[2]}/{c[3]})"


def e3(e):
    return f"{e['all']:.4f} (hc {e['hc']:.4f}, hf {e['hf']:.4f})"


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def write_new(path, text):
    assert not os.path.exists(path), f"refusing to overwrite {path}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {path}", flush=True)


# ============================================================================ dev facts
def dev_facts(d, smoke):
    if not smoke:
        started = glob.glob(os.path.join(HERE, "ckpt", "r7_m[45]*")) + glob.glob(os.path.join(HERE, "r7_pilot_*.json"))
        assert not started, f"r7_dev_facts.md is written BEFORE any round-7 training; found {started}"
    rows = []
    for n in ZERO + ["osws_unif"]:
        c = dev_counts(d, lambda s: f"r7z_{s}", n)
        assert c is not None, f"zero-training dev file of {n} missing in {d} (r7_chain_a.sh step 1)"
        rows.append(f"| {n} | {c[1]} | {c[0]:.4g} | {c[0] / max(1, c[1]):.4f} | " + ("" if c[2] is None else f"{c[2]}/{c[3]} = {c[2] / max(1, c[3]):.4f}") + " |")
    text = "\n".join([
        "# Round 7 zero-training dev facts (r7_design.md 5.2 step 2)", "",
        f"Written {now()} by `r7_make_prereg.py dev-facts`, before any round-7 pilot or training (asserted: no "
        "`ckpt/r7_m4*`, `ckpt/r7_m5*` or `r7_pilot_*.json` existed). heldout_clean + heldout_fresh pooled"
        + (" (SMOKE: 8 rows per set, scratch)." if smoke else " (600 rows; OS arms on the OS subset)."),
        "Recorded facts, not choices: nothing in `r7_selection_rule.md` 2-6 depends on them. No test set is involved.",
        "Fixed checkpoints of `r7_selection_rule.md` 7. Gold-structure arms run in the order their trunk trained on; "
        "`_canon` = tool-list order (round 6 as run); `_oco` = head structure in gold call order (upper bound); "
        "`osws_unif` = uniform choice among gold-width candidates (expected number right).", "",
        "| arm | n | right | exact | call rows |", "|---|---|---|---|---|", *rows, "",
        "Source files: `eval_r7_r7z_<split>_<arm>.json`.", ""])
    write_new(os.path.join(d, "r7_dev_facts.md"), text)


# ============================================================================ prereg
def sha_lines(d, sel, smoke):
    """The '## 6. sha256' block: "<sha256>  <path>", paths relative to experiments/diffsan (smoke: scratch paths)."""
    rule = open(os.path.join(HERE, "r7_selection_rule.md"), encoding="utf-8").read()
    fixed = dict(re.findall(r"\| `((?:ckpt/)?[\w./+-]+)` \| `([0-9a-f]{64})` \|", section(rule, "## 7. ")))
    own = [sel[a][k] for a, k in (("m4", "ckpt"), ("m5", "ckpt"), ("m5f", "heads"), ("m4p_star", "ckpt")) if sel.get(a)]
    if not smoke:                                    # r7_ar6e_rule.md: the third AR comparator runs on fresh4 too
        own.append(json.load(open(os.path.join(HERE, "r7_ar6e_selected.json")))["ckpt"])
    dec = sorted(glob.glob(os.path.join(d, "r7_pilot_*.json")) + glob.glob(os.path.join(d, "r7_gamma_*.json"))
                 + glob.glob(os.path.join(d, "r7_extension_*.json")))
    dec += [os.path.join(d, x) for x in ("r7_selected_base.json", "r7_selected.json", "r7_dev_facts.md", "r7_reach_fresh4.json")]
    dec += [] if smoke else [os.path.join(HERE, "r7_ar6e_selected.json")]
    paths = [FRESH4, "heldout_fresh4_src.py"] + list(dict.fromkeys(own)) + list(fixed) \
        + [p if smoke else os.path.relpath(p, HERE) for p in dec] + CODE7 + OLDER
    out, differs = [], []
    for p in dict.fromkeys(paths):
        q = p if os.path.isabs(p) else os.path.join(HERE, p)
        assert os.path.exists(q), f"{q} missing: it must exist before the prereg is written"
        h = sha256(q)
        out.append(f"{h}  {p}")
        if p in fixed and fixed[p] != h:
            differs.append(f"`{p}` is {h[:12]}, `r7_selection_rule.md` 7 lists {fixed[p][:12]}")
    return out, differs


def arm_row(name, s, knob):
    if not s:
        return f"| {name} | both pilots DIVERGED at 1e-4 and at 5e-5 | none | none | none | NOT TRAINED (rule 3 step 5) | none | none |"
    pil = "; ".join(f"{k} {'DIVERGED' if p['diverged'] else 'ok'}: LH {p['LH']} LT {p['LT']} FX {p['FX']} PX {p['PX']}" for k, p in sorted(s["pilots"].items()))
    x = s["extension"]
    ext = f"{'RERUN, 8000 steps' if x['rerun'] else 'no rerun'}: s3000 {e3(x['s3000'])}; s4000 {e3(x['s4000'])}"
    return (f"| {name} | {pil} | {s['gamma']:g} | {s['lr']:g} | {ext} | `{s['ckpt']}` | `{knob}` = {s[knob]} | "
            + "; ".join(f"{lab} {e['all']:.4f}" for lab, e in s["candidates"].items()) + " |")


def facts(name, s):
    if not s:
        return f"{name}: not trained"
    t = s["train"]
    g = lambda k: "n/a" if t.get(k) is None else f"{t[k]:.4g}"  # noqa: E731
    return (f"{name}: selected step {t['step']} of a {s['horizon']}-step run, gamma {t['gamma']:g}, lr {t['lr']:g}, seed {t['seed']}, init `{t['init']}`; "
            f"at the last log before that step L_head {g('L_head')}, L_tok {g('L_tok')}, trunk gradient norm token {g('gn_trunk_tok')} / head x gamma "
            f"{g('gn_trunk_head')}, {g('s_per_step')} s/step; on hc + hf at that step LT(t=1) {g('LT_t1')} (reordered rows {g('LT_reordered')}, "
            f"same order {g('LT_same')}), FX {g('FX_t1')}")


def prereg(d, smoke):
    rd = lambda n: open(os.path.join(HERE, n), encoding="utf-8").read()  # noqa: E731
    tpl, rule, des = rd("r7_prereg_template.md"), rd("r7_selection_rule.md"), rd("r7_design.md")
    sel = json.load(open(os.path.join(d, "r7_selected.json")))
    reach = json.load(open(os.path.join(d, "r7_reach_fresh4.json")))
    m4, m5, m5f = sel.get("m4"), sel.get("m5"), sel["m5f"]
    P = {}                                                     # sentinel -> pasted text (it may contain '<')

    def paste(key, text):
        P[f"@@{key}@@"] = text
        return f"@@{key}@@"

    doc = "# Round 7 pre-registration\n\n" + tpl[tpl.index("Written <date and time>"):]
    doc = sub1(doc, "Written <date and time>", f"Written {now()} by `r7_make_prereg.py prereg`" + (" (SMOKE dry run, not a registration)" if smoke else ""))
    doc = sub1(doc, "<hash at freeze time>", sha256(os.path.join(HERE, "r7_design.md")))
    doc = sub1(doc, "(sha256 <hash>, chmod", f"(sha256 {sha256(os.path.join(HERE, 'r7_selection_rule.md'))}, chmod")
    com = re.findall(r"<!--.*?-->\n", doc, flags=re.S)
    assert len(com) == 6, f"template changed: {len(com)} comments"
    doc = doc.replace(com[0], paste("RULE", "\n\n".join(demote(section(rule, h)) for h in ("## 1. ", "## 5. ", "## 6. "))) + "\n")
    doc = doc.replace(com[1], "Every verdict below is a log line of `r7_train.py` (`--decide-gamma`, `--decide-extension`, `--select`), run by "
                              "`r7_chain_a.sh` through `r7_select.py`; the numbers are copied from `r7_selected.json` and the pilot files (hashes in section 6). "
                              "Nothing here comes from heldout_fresh4.\n")
    doc = doc.replace(com[2], paste("HYP", "\n\n".join(demote(section(des, h)) for h in
                                                       ("### 1.1 ", "### 1.2 ", "### 1.3 ", "### 1.4 ", "### 5.5 ", "### 5.6 "))) + "\n")
    doc = doc.replace(com[3], paste("CONV", demote(section(des, "### 1.6 "))) + "\n")
    doc = doc.replace(com[4], "The commands are those of `r7_chain_b.sh` (steps 1-6 and 8), `r7_chain_c.sh` (step 7) and `r7_chain_d.sh` (step 9), "
                              "with the checkpoints and knobs read from `r7_selected.json`; `r7_RUNBOOK.md` lists them. All four files are hashed in section 6.\n")
    doc = doc.replace(com[5], "")
    # ---- section 1
    doc = setline(doc, "- `r7_eval.py --reach", f"- `r7_eval.py --reach --split heldout_fresh4` (data only) on the frozen file: {reach['rows']} rows, "
                  f"{reach['call_rows']} call rows, {reach['refusal_rows']} refusal rows; OS rows {reach['os_subset']}/{reach['call_rows']} (the same in both "
                  f"call orders: {reach['os_same_in_both_orders']}; in the PAD language: {reach['os_pad']}); M3-reachable {reach['reach_words']}/{reach['call_rows']} "
                  f"(words=False: {reach['reach_nowords']}); OS and reachable {reach['os_and_reach']}; rows with a format-string slot {reach['fmt_slot_rows']}; "
                  f"reordered two-call rows {len(reach['reordered_rows'])}/{reach['two_call_rows']}; set (b) of H7c-5 has {reach['set_b']} rows.")
    doc = sub1(doc, "<db79c074…>", sha256(os.path.join(HERE, "common.py")))
    # ---- section 2
    doc = setline(doc, "| M4 seed 0 |", arm_row("M4 seed 0", m4, "wsrc"))
    doc = setline(doc, "| M5 |", arm_row("M5", m5, "score"))
    doc = setline(doc, "| M5F heads |", f"| M5F heads | none | none | none | none | `{m5f['heads']}` | `score` = sum | "
                  + "; ".join(f"{lab} {e['all']:.4f}" for lab, e in m5f["candidates"].items()) + " |")
    k2, star = sel.get("m4k2"), sel.get("m4p_star")
    doc = setline(doc, "- M4W, M4P, M4-PoE:", "- M4W, M4P, M4-PoE: M4's checkpoint. " + (
        f"M4-K2: `k2` = {k2['k2']} ({'; '.join(f'{lab} {e3(e)}' for lab, e in k2['candidates'].items())}). M4P\\*: `{star['ckpt']}` "
        f"({'; '.join(f'{lab} {e3(e)}' for lab, e in star['candidates'].items())}). " if m4 else "M4 was not trained. ") + "M5-2F: M5's checkpoint and `score`.")
    z = lambda n: fmt(dev_counts(d, lambda s: f"r7z_{s}", n))  # noqa: E731
    doc = setline(doc, "- For reference only, not a selection input:", "- For reference only, not a selection input: hc + hf exact of r2_ar8 "
                  f"{z('r2_ar8')}; AR6 {z('ar6')}; M3 {z('m3')}; M2 {z('m2')}.")
    # ---- section 4, 5
    gap = [x for x in des.split("\n") if x.startswith("Minimum detectable gap")]
    assert len(gap) == 1
    doc = sub1(doc, "<paste the minimum-detectable-gap sentence of §1.2>", paste("GAP", gap[0]))
    doc = sub1(doc, "AR6 on a tie: `<A*>`.", "AR6 on a tie. It is not known when this file is frozen; `r7_chain_b.sh` picks it by integer row counts and "
               "`r7_report.py` picks it again from the same two files.")
    doc = sub1(doc, "--m4-ckpt ckpt/<file> --wsrc <knob> --m5-ckpt ckpt/<file> --score <knob>",
               f"--m4-ckpt {m4['ckpt'] if m4 else 'NOT TRAINED'} --wsrc {m4['wsrc'] if m4 else 'none'} --m5-ckpt {m5['ckpt'] if m5 else 'NOT TRAINED'} "
               f"--score {m5['score'] if m5 else 'none'}")
    doc = sub1(doc, "--ar <A* json>", "--ar eval_r7_r7p_A*.json")
    doc = sub1(doc, "--ar-ckpt <A* checkpoint>", "--ar-ckpt of A*")
    # ---- section 6, 7
    lines, differs = sha_lines(d, sel, smoke)
    doc = sub1(doc, "<sha256 lines>", "\n".join(lines) + "\n\n" + ("Every round-6 and earlier file equals `r7_selection_rule.md` 7." if not differs else
                                                                    "**DIFFERENT from `r7_selection_rule.md` 7, explain before freezing:** " + "; ".join(differs)))
    dfacts = open(os.path.join(d, "r7_dev_facts.md"), encoding="utf-8").read()
    doc = sub1(doc, "<x_m3_pad and x_m3_pad_oco; os_m2 / osw_m2 / os_m5f against their `_canon` variants; osw_ar6, osw_r2_ar8, osws_m3, osws_m2p, osws_m2, osws_unif>.",
               "exact (right/n), then call rows.\n\n" + paste("ZERO", "\n".join(x for x in dfacts.split("\n") if x.startswith("|"))) + "\n")
    zc = dev_counts(d, lambda s: f"r7z_{s}", "ar6")
    dv = lambda tag, n: fmt(dev_counts(d, lambda s: f"{tag}_{s}", n))  # noqa: E731
    t4 = f"r7d_{m4['run']}_s{m4['step']}" if m4 else ""
    t5 = f"r7d_{m5['run']}_s{m5['step']}" if m5 else ""
    devs = ([f"M4 {dv(t4, 'm4_' + m4['wsrc'])}", f"M4W {dv(t4, 'm4w')}", f"M4P {dv(t4, 'm4p')}", f"M4-PoE {dv(t4, 'm4poe')}",
             f"M4-K2 {dv(t4, 'm4k2_' + k2['k2'])}"] if m4 else ["M4 not trained"]) \
        + ([f"M5 {dv(t5, 'm5_' + m5['score'])}", f"M5-2F {dv(t5, 'm5_2f')}"] if m5 else ["M5 not trained"]) \
        + [f"M5F {dv('r7d_m5f_s%d' % m5f['step'], 'm5f')}", f"r2_ar8 {z('r2_ar8')}", f"AR6 {z('ar6')}", f"always refuse {(zc[1] - zc[3]) / zc[1]:.4f}"]
    doc = sub1(doc, "<M4, M4W, M4P, M4-PoE, M4-K2, M5, M5-2F, M5F against r2_ar8 and AR6>", "; ".join(devs))
    doc = sub1(doc, "<paste r7_design.md §1.5, revised only with dev numbers and with the date of the revision>.",
               "as `r7_design.md` 1.5, not revised after the dev numbers.\n\n" + paste("PRIOR", demote(section(des, "### 1.5 "))) + "\n")
    doc = sub1(doc, "<steps, wall-clock, final L_head and L_tok, L_tok on reordered rows at the selected step, gradient norms; whether any run was repeated and why>.",
               f"{facts('M4', m4)}. {facts('M5', m5)}. Wall-clock and every 100-step log line are in `progress.log` (`[r7:m4:train]`, `[r7:m5:train]`) and "
               "`r7_chain_a.out`. Repeated runs: none unless the lead lists one here.")
    doc = sub1(doc, "<none, or a dated list; a deviation from the selection rule needs the lead's sign-off written here>.",
               "from `r7_selection_rule.md`: one, dated 2026-12-02, before any M4 / M5 checkpoint existed and before any model saw "
               "heldout_fresh4. Section 5 of the rule says no AR is retrained; `r7_ar6e_rule.md` adds a third AR comparator, AR6e (the AR6 "
               "recipe with an 88-token response block and checkpoints from step 250, selected on the dev sets: "
               "`r7_ar6e_selected.json`), and A*+ = the stronger of A* and AR6e on heldout_fresh4. The verdicts of record stay "
               "against A*; `r7_supplement.py` computes every H7a / H7b / call-row bar against A*+ as well, and where they differ "
               "the A*+ verdict is the headline. The AR6e checkpoint is hashed in section 6 so that the guard admits it. It was "
               "added by the assistant on the team's instruction to fix the baseline-selection weakness of `r6_ERRATA.md` 14 and 17; "
               "it can only raise the bar. `r7_supplement.py` also prints every arm with an empty output on a refusal row counted "
               "as a refusal (sensitivity only; the registered scorer counts it wrong). From `r7_design.md`, build-time deviations recorded 2026-11-27 (the lead adds any run-time deviation "
               "here before freezing):\n" + "\n".join(f"  - {x}" for x in DEVIATIONS))
    left = re.findall(r"<[^\n]{0,60}", doc)
    assert not left, f"unfilled template placeholders: {left}"
    for k, v in P.items():
        doc = sub1(doc, k, v)
    assert doc.count("## 6. sha256") == 1 and "@@" not in doc
    assert doc.split("## 6. sha256", 1)[1].count(sha256(os.path.join(HERE, FRESH4))) == 1
    out = os.path.join(d, "r7_prereg.md")
    write_new(out, doc)
    print(f"NOT frozen. Read {out}, edit section 7 if needed, then: chmod 444 r7_prereg.md && r7_make_prereg.py verify", flush=True)
    return out


# ============================================================================ addendum, verify
def addendum(d, ckdir, smoke):
    sel = json.load(open(os.path.join(d, "r7_selected.json")))
    m4 = sel["m4"]
    lines, rows = [], [f"| 0 (primary) | `{m4['ckpt']}` | {e3(m4['candidates'][m4['label']])} |"]
    for k in (1, 2):
        p = os.path.join(ckdir, f"r7_{m4['run']}_seed{k}_s{m4['step']}.pt")
        c = dev_counts(d, lambda s: f"r7d_{m4['run']}_seed{k}_s{m4['step']}_{s}", "m4")
        assert os.path.exists(p) and c is not None, f"seed {k}: checkpoint or dev evals missing ({p})"
        q = p if smoke else os.path.relpath(p, HERE)
        lines.append(f"{sha256(p)}  {q}")
        rows.append(f"| {k} | `{q}` | {fmt(c)} |")
    assert not glob.glob(os.path.join(d, "eval_r7_r7p_seed*")), "the addendum is written BEFORE the seeds' heldout_fresh4 eval"
    text = "\n".join([
        "# Round 7 pre-registration addendum: M4 replicate seeds 1 and 2", "",
        f"Written {now()} by `r7_make_prereg.py addendum`, after the primary heldout_fresh4 run (`r7_primary.json`, "
        "`r7_verdicts.json`) and before either seed produced an output on heldout_fresh4 (asserted: no `eval_r7_r7p_seed*` file).",
        f"Both seeds use seed 0's configuration unchanged: gamma {m4['gamma']:g}, lr {m4['lr']:g}, horizon {m4['horizon']}, step {m4['step']}, "
        f"`wsrc` = {m4['wsrc']}. No selection, no best-of-seeds; they cannot change a verdict (`r7_prereg.md` 2).", "",
        "| seed | checkpoint | hc + hf exact |", "|---|---|---|", *rows, "", "## sha256", "", *lines, ""])
    write_new(os.path.join(d, "r7_prereg_addendum.md"), text)


def verify(path, smoke):
    text = open(path, encoding="utf-8").read()
    block = text.split("## 6. sha256", 1)[1].split("\n## ", 1)[0] if "## 6. sha256" in text else text
    pairs = re.findall(r"(?m)^([0-9a-f]{64})  (\S+)$", block)
    assert pairs, f"{path}: no sha256 line"
    bad = [p for h, p in pairs if not os.path.exists(os.path.join(HERE, p)) or sha256(os.path.join(HERE, p)) != h]
    assert not bad, f"{path}: these files changed (or are missing) since their hash was written: {bad}"
    msg = f"{path}: {len(pairs)} hashes match the disk"
    if os.path.basename(path) == "r7_prereg.md":
        import r7_eval as E7
        try:
            E7.fresh4_guard("heldout_fresh4", "", os.path.abspath(path), False)
            assert not smoke, "the smoke prereg must NOT pass the fresh4 guard"
            msg += "; the fresh4 guard ACCEPTS it"
        except SystemExit as e:
            if not smoke:
                raise
            assert "writable" in str(e), e
            msg += "; the fresh4 guard refuses it (smoke: unfrozen), as it must"
    print(msg, flush=True)
    return len(pairs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dev-facts", "prereg", "addendum", "verify"))
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--out-dir", default="", help="ignored (accepted so the chains can pass their smoke options)")
    ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "ckpt"))
    ap.add_argument("--file", default="r7_prereg.md", help="verify: the file in --dir")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    assert a.smoke == (os.path.abspath(a.dir) != HERE), "--smoke goes with a scratch --dir, a real run with this directory"
    if a.mode == "dev-facts":
        return dev_facts(a.dir, a.smoke)
    if a.mode == "prereg":
        return prereg(a.dir, a.smoke)
    if a.mode == "addendum":
        return addendum(a.dir, a.ckpt_dir, a.smoke)
    return verify(os.path.join(a.dir, a.file), a.smoke)


if __name__ == "__main__":
    main(sys.argv[1:])
