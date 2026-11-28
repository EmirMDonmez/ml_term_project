"""Run an existing script (unchanged) behind the round-7 guards (r7_design.md 5.2 step 4): heldout_fresh4 needs the
frozen r7_prereg.md, heldout_fresh3 is refused always.  The logic of r6_guarded.py with r7_eval's guards: a test set
is recognised in any argument by name (any letter case), and in any argument that is an existing file (whatever its
suffix) by realpath, sha256 or content (a json row with a frozen prompt: r7_common.holds_frozen).

Round 7 needs one fresh4 run that r7_eval cannot do itself: r4_constrained_ar.py --cfg copy_range+vr (both ARs).

usage: r7_guarded.py r4_constrained_ar.py --split heldout_fresh4 --cfg copy_range+vr --threads 1 --ckpt ... --tag ...
"""
import os
import runpy
import sys

import data as D
import r6_eval as E
import r7_common as K
import r7_eval as E7


def main(argv, prereg="r7_prereg.md"):
    script, args = argv[0], argv[1:]
    vals = [x.split("=", 1)[-1] for x in args]
    files = sorted({q for v in vals for q in (os.path.abspath(v), os.path.join(E.HERE, v)) if os.path.isfile(q)})
    tok = D.Tokenizer()                                             # relative to the cwd or to experiments/diffsan
    hit = {n for q in files for n in K.holds_frozen(K.row_prompts(q, tok), tok)}
    if any("fresh3" in v.casefold() for v in vals) or any(E7.is_fresh3("", q) for q in files) or "heldout_fresh3" in hit:
        E7.refuse_fresh3("heldout_fresh3", "")
    if any("fresh4" in v.casefold() for v in vals) or any(E7.is_fresh4("", q) for q in files) or "heldout_fresh4" in hit:
        E7.fresh4_guard("heldout_fresh4", "", prereg, False)
        ck = {q: E.sha256(q) for q in files if q.endswith(".pt")}
        assert ck, "heldout_fresh4: name the checkpoint (--ckpt) explicitly; its hash is checked against r7_prereg.md"
        E7.prereg_binds(ck, prereg)
    os.chdir(E.HERE)
    sys.argv = [script] + args
    return runpy.run_path(os.path.join(E.HERE, script), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
