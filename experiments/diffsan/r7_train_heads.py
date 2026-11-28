"""Round 7: M5F = the round-6 M2 head recipe on the FROZEN r4 PAD trunk (r7_design.md 3.3; r7_selection_rule.md 2).

A wrapper around the round-6 scripts, which are imported and not changed:
  --make-feats   r6_feats.main on ckpt/r4_diff8_pad_s2739.pt -> cache/r6_feats_<sha8 of the trunk>.pt (one no-grad
                 prompt forward per row of train_r3, r5_aug, dev, heldout_clean, heldout_fresh; about 3 GB; MPS).
                 Its log lines carry the tag r6:feats.  An existing cache file is never overwritten.
  (default)      r6_train_heads.main(--arm m2 --tag r7_m5f) with r6_train_heads.TRUNK set to the r4 trunk for the call:
                 SchemaHead(widths=True) 733,715 parameters, AdamW 1e-3, wd 0.01, B 256, 3000 steps, seed 0, CPU;
                 checkpoints ckpt/r7_m5f_heads_s{1000,2000,3000}.pt (heads only, "trunk" = the r4 file; read them with
                 r7_common.load_r7).  Its log lines carry the tag r6:heads:r7_m5f and its results.jsonl record the tag
                 r6_heads_r7_m5f.  The width part is trained and never used by the PAD decode.
The recipe has no option outside --smoke.  r7_train.freeze_guard applies to both modes; no test set is loaded.

usage: r7_train_heads.py [--make-feats [--device mps]] [--threads 4]
       r7_train_heads.py --smoke --out-dir DIR [--make-feats --limit 40] [--steps 30] [--eval-sets dev]
           smoke: feature cache and checkpoints in DIR (DIR/feats.pt, DIR/r7_m5f_heads_sN.pt), print only
"""
import argparse
import os
import sys

import r6_common as C
import r6_feats as RF
import r6_train_heads as H
import r7_common as K
from common import HERE, CACHE
from r7_train import freeze_guard

TRUNK = K.INIT["m5"]
assert H.HEAD_PARAMS["m2"] == K.HEAD_PARAMS["m5f"]


def feats_path(out_dir=""):
    """The cache r6_train_heads looks for by default once its TRUNK is the r4 file (smoke: out_dir/feats.pt)."""
    return os.path.join(out_dir, "feats.pt") if out_dir else os.path.join(CACHE, f"r6_feats_{C.sha8(os.path.join(HERE, TRUNK))}.pt")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-feats", action="store_true")
    ap.add_argument("--device", default="mps", help="--make-feats only; the head training is CPU")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke --make-feats: rows per split")
    ap.add_argument("--steps", type=int, default=0, help="smoke: steps (one checkpoint at the end)")
    ap.add_argument("--eval-sets", default="", help="smoke: eval sets (they must be in the smoke cache)")
    a = ap.parse_args(argv)
    assert bool(a.smoke) == bool(a.out_dir), "--smoke and --out-dir go together (scratch outputs only)"
    assert a.smoke or not (a.limit or a.steps or a.eval_sets), "--limit / --steps / --eval-sets are for --smoke runs"
    assert not any(x in a.eval_sets.casefold() for x in ("fresh2", "fresh3", "fresh4")), "training never looks at a test set"
    freeze_guard()
    fp = feats_path(a.out_dir)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)

    if a.make_feats:
        assert not os.path.exists(fp), f"refusing to overwrite {fp}"
        argv6 = ["r6_feats.py", "--ckpt", os.path.join(HERE, TRUNK), "--device", a.device, "--out", fp] \
            + (["--smoke", "--limit", str(a.limit or 40)] if a.smoke else [])
        keep, sys.argv = sys.argv, argv6                       # r6_feats.main reads sys.argv
        try:
            RF.main()
        finally:
            sys.argv = keep
        return fp

    args = ["--arm", "m2", "--tag", "r7_m5f", "--feats", fp, "--threads", str(a.threads),
            "--save", os.path.join(a.out_dir or os.path.join(HERE, "ckpt"), "r7_m5f_heads")]
    if a.smoke:
        n = a.steps or 30
        args += ["--smoke", "--steps", str(n), "--save-steps", str(n), "--eval-every", "0", "--log-every", str(max(1, n // 3)),
                 "--eval-sets", a.eval_sets or "dev"]
    keep, H.TRUNK = H.TRUNK, TRUNK                             # r6_train_heads reads its module constant
    try:
        return H.main(args)
    finally:
        H.TRUNK = keep


if __name__ == "__main__":
    main()
