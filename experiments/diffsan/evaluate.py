"""Gold-set evaluation: exact-match tool-call accuracy for diffusion decoding at several S and
for greedy AR, plus position-aligned token accuracy per token category.

usage: evaluate.py --ckpt ckpt/x.pt --depth 8 --mode diffusion --steps 1,2,4,8,16,32 --L 56 --tag NAME
       evaluate.py --ckpt ckpt/ar.pt --depth 8 --mode ar --max-new 56 --tag NAME
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import torch

import data as D
from common import load_model, build_examples, log, HERE, append_result
from diffusion import generate_diffusion, EOS_ID, IM_END_ID
from common import generate_ar_batched

ORDER = {"marker": 0, "structure": 1, "name": 2, "key": 3, "value": 4}


def token_categories(calls, tok):
    """Per-token category of the call-only target (same rules as data.span_categories) + EOS."""
    text = D.compact(calls)
    out, cat = [], []

    def emit(s, c):
        for ch in s:
            out.append(ch); cat.append(c)
    emit("[", "structure")
    for i, call in enumerate(calls):
        if i:
            emit(",", "structure")
        emit('{"name":"', "structure"); emit(str(call["name"]), "name"); emit('","arguments":{', "structure")
        for j, (k, v) in enumerate((call.get("arguments") or {}).items()):
            if j:
                emit(",", "structure")
            emit('"', "structure"); emit(k, "key"); emit('":', "structure"); emit(D.compact(v), "value")
        emit("}}", "structure")
    emit("]", "structure")
    assert "".join(out) == text
    target = D.TOOL_CALL_START + text + D.TOOL_CALL_END + D.IM_END
    full = ["marker"] * len(D.TOOL_CALL_START) + cat + ["marker"] * (len(D.TOOL_CALL_END) + len(D.IM_END))
    ids = tok.encode(target)
    cats, prev = [], 0
    for k in range(len(ids)):                     # char span of piece k via prefix decoding
        dec = tok.decode(ids[:k + 1]).rstrip("\ufffd")     # byte-fallback pieces decode partially
        assert target.startswith(dec), (target, dec)
        b, e = prev, len(dec)
        prev = max(prev, e)
        cats.append(max(full[b:e], key=lambda x: ORDER[x]) if e > b else full[min(b, len(full) - 1)])
    assert prev == len(target), (prev, len(target))
    return ids, cats


def score(rows, outputs, tok, L):
    """outputs: per row the response ids (cut at stop) ; also the raw block for token accuracy."""
    n = len(rows)
    exact = names = parse_fail = 0
    by_cat = defaultdict(lambda: [0, 0])
    tokc = defaultdict(lambda: [0, 0])
    per_row = []
    for r, (resp_ids, block) in zip(rows, outputs):
        text = tok.decode(resp_ids)
        calls = D.parse_call(text + D.TOOL_CALL_END if D.TOOL_CALL_END not in text else text)
        ok = D.calls_match(calls, r["calls"])
        nm = D.names_match(calls, r["calls"])
        exact += ok; names += nm; parse_fail += calls is None
        cat = r["meta"].get("category", r["meta"].get("kind", "?"))
        by_cat[cat][0] += ok; by_cat[cat][1] += 1
        tids, tcats = token_categories(r["calls"], tok)
        assert tids == r["target_ids"], (tids, r["target_ids"])
        tids = tids + [EOS_ID]; tcats = tcats + ["marker"]
        for p, (tid, c) in enumerate(zip(tids, tcats)):
            got = block[p] if p < len(block) else None
            tokc[c][0] += int(got == tid); tokc[c][1] += 1
        per_row.append({"id": r["id"], "cat": cat, "exact": bool(ok), "names": bool(nm), "text": text,
                        "gold": r["calls"]})
    res = {"n": n, "exact": exact / n, "names": names / n, "parse_fail": parse_fail / n,
           "by_category": {k: [v[0] / v[1], v[1]] for k, v in sorted(by_cat.items())},
           "token_acc": {k: [v[0] / v[1], v[1]] for k, v in sorted(tokc.items())}}
    return res, per_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--engram-mode", default="hash_mask")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--mode", choices=["diffusion", "ar"], required=True)
    ap.add_argument("--steps", default="1,2,4,8,16,32")
    ap.add_argument("--remask", default=None)
    ap.add_argument("--L", type=int, default=56)
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--split", default="gold")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    rows = build_examples(a.split, tok)
    if a.limit:
        rows = rows[:a.limit]
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))       # length-bucketed batches
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    log(f"[{a.tag}] eval mode={a.mode} ckpt={a.ckpt} depth={a.depth} split={a.split} rows={len(rows)} "
        f"L={a.L} steps={a.steps} remask={a.remask}")
    configs = [int(s) for s in a.steps.split(",")] if a.mode == "diffusion" else [None]
    for S in configs:
        outputs, t0, passes = [], time.time(), 0
        for b in batches:
            p = [r["prompt_ids"] for r in b]
            if a.mode == "diffusion":
                g = generate_diffusion(model, p, a.L, S, remask=a.remask, exit_depth=depth, device=dev)
                plen = [len(x) + 1 for x in p]
                blocks = [g.ids[i, plen[i]:plen[i] + a.L].tolist() for i in range(len(b))]
                outputs += list(zip(g.response, blocks))
                passes += g.forward_passes
            else:
                resp, fp = generate_ar_batched(model, p, a.max_new, exit_depth=depth, device=dev)
                outputs += [(r_, r_ + [EOS_ID]) for r_ in resp]
                passes += fp
        if a.device == "mps":
            torch.mps.synchronize()
        wall = time.time() - t0
        res, per_row = score(b_rows := [r for b in batches for r in b], outputs, tok, a.L)
        rec = {"kind": "eval", "tag": a.tag, "mode": a.mode, "S": S, "L": a.L, "depth": a.depth,
               "ckpt": a.ckpt, "split": a.split, "remask": a.remask, "wall_s": wall,
               "forward_passes": passes, **res}
        append_result(rec)
        log(f"[{a.tag}] {a.mode} S={S}: exact {res['exact']:.3f} names {res['names']:.3f} "
            f"parse_fail {res['parse_fail']:.3f} wall {wall:.0f}s passes {passes} "
            f"tok_acc {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['token_acc'].items())}}} "
            f"cats {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['by_category'].items())}}}")
        with open(os.path.join(HERE, f"eval_{a.tag}_S{S}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
