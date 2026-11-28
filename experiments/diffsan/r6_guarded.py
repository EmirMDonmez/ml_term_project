"""Run an existing script (unchanged) behind r6_eval's heldout_fresh3 guard (r6_design.md 5.2 step 4).

Round 6 needs one fresh3 run that r6_eval cannot do itself: r4_constrained_ar.py --cfg copy_range+vr.  That script
has no guard, so it is launched through this wrapper, which refuses unless r6_prereg.md is frozen whenever any
argument names fresh3 (a split, --x=fresh3 form, or a .jsonl path whose name or sha256 is fresh3).

usage: r6_guarded.py r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range+vr --threads 1 --ckpt ... --tag ...
"""
import os
import runpy
import sys

import r6_eval as E


def main(argv, prereg="r6_prereg.md"):
    script, args = argv[0], argv[1:]
    vals = [x.split("=", 1)[-1] for x in args]
    files = {q for v in vals if v.endswith(".jsonl") for q in (os.path.abspath(v), os.path.join(E.HERE, v))
             if os.path.isfile(q)}                                  # relative to the cwd or to experiments/diffsan
    if any("fresh3" in v for v in vals) or any(E.is_fresh3("", q) for q in files):
        E.fresh3_guard("heldout_fresh3", "", prereg, False)
    os.chdir(E.HERE)
    sys.argv = [script] + args
    return runpy.run_path(os.path.join(E.HERE, script), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
