"""Gold-set evaluation: exact-match tool-call accuracy for diffusion decoding at several S and
for greedy AR, plus position-aligned token accuracy per token category.

usage: evaluate.py --ckpt ckpt/x.pt --depth 8 --mode diffusion --steps 1,2,4,8,16,32 --L 56 --tag NAME
       evaluate.py --ckpt ckpt/ar.pt --depth 8 --mode ar --max-new 56 --tag NAME
       evaluate.py ... --mode diffusion --constrained skeleton|grammar [--slot-len plan|max] --steps 0,1,2,4
         (round 2: schema-constrained decoding, constrained.py; skeleton S = fill steps after the
          1 plan forward, S=0 = plan only; grammar S = total forwards.  Default --constrained none
          = the round-1 unconstrained decoder, unchanged.)
"""
import argparse
import json
import os
import time
from collections import Counter, defaultdict

import torch

import data as D
from common import load_model, build_examples, HERE, append_result
from diffusion import log_progress
from diffusion import generate_diffusion, EOS_ID, IM_END_ID
from common import generate_ar_batched
import constrained as CD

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
    ap.add_argument("--constrained", choices=list(CD.CONSTRAINED_MODES), default="none")
    ap.add_argument("--slot-len", choices=["plan", "max"], default="plan")
    ap.add_argument("--max-calls", type=int, default=2)
    ap.add_argument("--m-str", type=int, default=16)
    ap.add_argument("--m-num", type=int, default=6)
    ap.add_argument("--plan-rule", choices=["greedy", "joint", "local"], default="greedy")
    ap.add_argument("--commit-rule", choices=["greedy", "viterbi"], default="greedy")
    ap.add_argument("--ref-threshold", type=float, default=0.5)
    ap.add_argument("--no-defer-tail", action="store_true", help="grammar mode: allow confidence commits of EOS/PAD")
    ap.add_argument("--plan-cache", action="store_true",
                    help="reuse the (identical) plan/step-0 forward across S configs: saves wall time only, "
                         "forwards are still counted; wall_s then excludes those forwards")
    ap.add_argument("--every", type=int, default=1, help="use every k-th gold row (before --limit)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--log-tag", default="taskD", help="progress.log tag, e.g. r2:taskA")
    a = ap.parse_args()

    def log(msg):
        print(log_progress(msg, tag=a.log_tag), flush=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, dev, a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    rows = build_examples(a.split, tok)
    if a.every > 1:
        rows = rows[::a.every]
    if a.limit:
        rows = rows[:a.limit]
    rows = sorted(rows, key=lambda r: len(r["prompt_ids"]))       # length-bucketed batches
    batches = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]
    log(f"[{a.tag}] eval mode={a.mode} ckpt={a.ckpt} depth={a.depth} split={a.split} rows={len(rows)} "
        f"L={a.L} steps={a.steps} remask={a.remask} constrained={a.constrained}"
        + (f" slot_len={a.slot_len} plan_rule={a.plan_rule} commit_rule={a.commit_rule} defer_tail={not a.no_defer_tail} max_calls={a.max_calls} m_str={a.m_str} m_num={a.m_num} device={a.device}"
           f" threads={torch.get_num_threads()} engram={a.engram_mode} every={a.every}" if a.constrained != "none" else ""))
    plan_cache = {} if a.plan_cache else None
    configs = [int(s) for s in a.steps.split(",")] if a.mode == "diffusion" else [None]
    for S in configs:
        outputs, t0, passes = [], time.time(), 0
        fwd_rows, tok_fw, extra = [], 0, []
        for b in batches:
            p = [r["prompt_ids"] for r in b]
            if a.mode == "diffusion" and a.constrained != "none":
                g = CD.generate_constrained(model, p, [r["tools"] for r in b], a.L, S, a.constrained, a.slot_len,
                                            exit_depth=depth, device=dev, tok=tok, max_calls=a.max_calls,
                                            m_str=a.m_str, m_num=a.m_num, plan_cache=plan_cache,
                                            plan_rule=a.plan_rule, ref_threshold=a.ref_threshold,
                                            defer_tail=not a.no_defer_tail, commit_rule=a.commit_rule)
                # token accuracy is measured on the canonical re-encoding of the decoded text
                outputs += [(resp, tok.encode(t + D.IM_END) + [EOS_ID]) for resp, t in zip(g["response"], g["text"])]
                passes += g["forwards_batch"]
                fwd_rows += g["forwards_row"]
                tok_fw += g["tokens_forwarded"]
                extra += [{"forwards": f, "plan_text": i.get("plan_text"), "p_refusal": i.get("p_refusal")}
                          for f, i in zip(g["forwards_row"], g["info"])]
            elif a.mode == "diffusion":
                g = generate_diffusion(model, p, a.L, S, remask=a.remask, exit_depth=depth, device=dev)
                plen = [len(x) + 1 for x in p]
                blocks = [g.ids[i, plen[i]:plen[i] + a.L].tolist() for i in range(len(b))]
                outputs += list(zip(g.response, blocks))
                passes += g.forward_passes
                fwd_rows += [g.forward_passes] * len(b)
                extra += [{}] * len(b)
            else:
                resp, fp = generate_ar_batched(model, p, a.max_new, exit_depth=depth, device=dev)
                outputs += [(r_, r_ + [EOS_ID]) for r_ in resp]
                passes += fp
                fwd_rows += [len(r_) + 1 for r_ in resp]       # tokens emitted + the stop step
                extra += [{}] * len(b)
            if a.device == "mps":          # r2 task D: release cached MPS blocks per batch (memory only)
                torch.mps.empty_cache()
        if a.device == "mps":
            torch.mps.synchronize()
        wall = time.time() - t0
        res, per_row = score(b_rows := [r for b in batches for r in b], outputs, tok, a.L)
        for pr, ex in zip(per_row, extra):
            pr.update(ex)
        rec = {"kind": "eval", "tag": a.tag, "mode": a.mode, "S": S, "L": a.L, "depth": a.depth,
               "ckpt": a.ckpt, "split": a.split, "remask": a.remask, "wall_s": wall,
               "forward_passes": passes, "constrained": a.constrained,
               "forwards_row_mean": sum(fwd_rows) / max(1, len(fwd_rows)), "device": a.device,
               "every": a.every, "limit": a.limit, "engram_mode": a.engram_mode, **res}
        if a.constrained != "none":
            rec.update({"slot_len": a.slot_len, "plan_rule": a.plan_rule, "ref_threshold": a.ref_threshold,
                        "defer_tail": not a.no_defer_tail, "commit_rule": a.commit_rule,
                        "max_calls": a.max_calls, "m_str": a.m_str, "m_num": a.m_num,
                        "tokens_forwarded": tok_fw, "plan_cache": bool(a.plan_cache)})
        append_result(rec)
        log(f"[{a.tag}] {a.mode}{'' if a.constrained == 'none' else '/' + a.constrained} S={S}: "
            f"exact {res['exact']:.3f} names {res['names']:.3f} "
            f"parse_fail {res['parse_fail']:.3f} wall {wall:.0f}s passes {passes} "
            f"fwd/row {rec['forwards_row_mean']:.2f} "
            f"tok_acc {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['token_acc'].items())}}} "
            f"cats {{{', '.join(f'{k}:{v[0]:.2f}' for k, v in res['by_category'].items())}}}")
        with open(os.path.join(HERE, f"eval_{a.tag}_S{S}.json"), "w") as f:
            json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
