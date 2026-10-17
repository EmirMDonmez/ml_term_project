"""Round 3 task A: token-level fit of an eval split: call-only target length (incl. <|im_end|>, the
block content; +EOS is the 57th position the 56-block must not need), longest string value in tokens
(grammar m_str=16), longest number in tokens (m_num=6), and prompt length.  usage: r3a_check_fit.py SPLIT"""
import json, sys, statistics
import data as D
from common import build_examples
split = sys.argv[1] if len(sys.argv) > 1 else "heldout_clean"
tok = D.Tokenizer()
rows = build_examples(split, tok)
tl = [len(r["target_ids"]) for r in rows]
sv, nv = [], []
for r in rows:
    for c in r["calls"]:
        for v in c["arguments"].values():
            (sv if isinstance(v, str) else nv).append((len(tok.encode(D.compact(v))) - (2 if isinstance(v, str) else 0), v))
pos = [len(r["target_ids"]) for r in rows if r["calls"]]
print(json.dumps({"split": split, "rows": len(rows), "target_tokens_incl_im_end": {"mean": statistics.mean(tl), "median": statistics.median(tl),
      "median_call_rows": statistics.median(pos), "max": max(tl), "rows_gt_55": sum(x > 55 for x in tl)},
      "max_string_value_tokens_approx": max(sv)[0], "longest_string": max(sv)[1],
      "max_number_tokens": max(nv)[0] if nv else 0,
      "prompt_tokens": {"median": statistics.median(len(r["prompt_ids"]) for r in rows), "max": max(len(r["prompt_ids"]) for r in rows)}}, indent=1, ensure_ascii=False))
