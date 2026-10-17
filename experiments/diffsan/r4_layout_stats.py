"""Round 4 task A: block-length / candidate statistics of the r4 layouts (gold blocks, no model).
Block length = gold block incl. EOS in the layout (the length the length head must predict; cost driver)."""
import json, sys
from collections import Counter
import torch
import data as D
import r4_decode as R
from r3_common import load_split
from diffusion import log_progress
tok = D.Tokenizer()
out = {}
for sp in ("heldout_clean", "gold", "dev"):
    rows, _ = load_split(sp, tok)
    st = {}
    for nm, o in (("contig", R.Opts(layout="contig")), ("pad16", R.Opts(layout="pad")),
                  ("pad_query", R.Opts(layout="pad", str_cap="query")), ("pad16_appear", R.Opts(layout="pad", num_mode="appear"))):
        Ls, Lcall, ncand, nnum, caps = [], [], [], [], []
        for r in rows:
            q = R.query_of_prompt(r["prompt_ids"], tok)
            g = R.get_grammar4(r["tools"], q, tok, o)
            b = g.target_block(r["calls"])
            Ls.append(len(b))
            if r["calls"]:
                Lcall.append(len(b))
            caps.append(g.str_cap)
            ncand.append(len(g.copy_cands))
            for info in g.slots.values():
                if info["kind"] == "num_appear":
                    nnum.append(len(info["cands"]))
        st[nm] = {"block_mean": sum(Ls) / len(Ls), "block_mean_calls": sum(Lcall) / len(Lcall), "block_max": max(Ls),
                  "copy_cands_mean": sum(ncand) / len(ncand), "str_cap_mean": sum(caps) / len(caps),
                  "num_appear_cands_mean_per_slot": (sum(nnum) / len(nnum)) if nnum else None}
    out[sp] = st
    print(sp, json.dumps(st))
json.dump(out, open("r4_layout_stats.json", "w"), indent=1)
h = out["heldout_clean"]
print(log_progress("[r4_layout_stats] heldout_clean gold block mean (calls only): contig %.1f (%.1f), pad16 %.1f (%.1f), pad_query %.1f (%.1f); copy candidates/query %.0f" % (
    h["contig"]["block_mean"], h["contig"]["block_mean_calls"], h["pad16"]["block_mean"], h["pad16"]["block_mean_calls"],
    h["pad_query"]["block_mean"], h["pad_query"]["block_mean_calls"], h["pad16"]["copy_cands_mean"]), tag="r4:A"))
