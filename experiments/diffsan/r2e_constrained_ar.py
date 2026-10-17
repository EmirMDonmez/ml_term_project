"""Round 2 task E: grammar-constrained AR with FORCED-TOKEN SKIPPING (the AR counterpart of the
skeleton/grammar diffusion decoders), KV cache, batch 1, CPU.

Same automaton as the diffusion grammar mode (constrained.Grammar built from the PROMPT's tool
schemas, merges=True, max_calls/m_str/m_num identical, distinct tools).  The decoder tracks the
NFA node set; at each position the allowed token set is the union of the outgoing edge classes:
  * |allowed| == 1  -> FORCED: the token is appended WITHOUT a forward (it is fed to the KV
                       cache later, together with the next decision position, as one chunk);
  * |allowed|  > 1  -> DECISION: one forward_chunk over all pending tokens (the prefill for the
                       first decision: BOS+prompt+leading forced tokens), argmax of the logits
                       restricted to `allowed`.
forwards/row = number of model invocations incl. the prefill (same convention as the cached AR
control: there the prefill also yields the first token).  mode=free runs the identical loop with
no grammar (every position a decision) = the unconstrained cached AR control, as a same-process
check (must reproduce eval_r2d_r2_ar8_gold exactly) and a same-process timing reference.
Timing: time.process_time() around every forward_chunk (CPU, --threads), grammar bookkeeping
timed separately; the first --warmup rows are run untimed first.  Optionally times one
prefix-cached 56-token diffusion block forward on every k-th row (--diff-every) for a
same-process per-forward cost reference (weights do not change the cost).

usage: r2e_constrained_ar.py --ckpt ckpt/r2_ar8.pt --split gold|heldout_clean --mode grammar|free --tag NAME [--log-tag r3:taskA]
"""
import argparse, json, os, time
import torch
import data as D
import constrained as CD
from common import load_model, build_examples, HERE, append_result
from diffusion import log_progress, EOS_ID, BOS_ID, IM_END_ID, PAD_ID, MASK_ID
from evaluate import score
from kvcache import KVCache, forward_chunk, prefill, diffusion_step_cached


class NFA:
    def __init__(self, g):
        self.g = g
        self.out = [[] for _ in range(g.n_nodes)]
        for e in range(g.E):
            self.out[g.src[e]].append(e)
        V = g.vocab.V
        self.cmask = []
        for key in g.class_key:
            if key[0] == "tok":
                m = torch.zeros(V, dtype=torch.bool); m[key[1]] = True
            elif key[0] == "str":
                m = g.vocab.str_ok
            elif key[0] == "mstr":
                m = g.vocab.merged_str_class(key[1])
            elif key[0] == "mnum":
                m = g.vocab.merged_num_class(*key[1:])
            else:
                m = g.vocab.num_class(*key[1:])
            self.cmask.append(m)
        self._mc = {}

    def allowed(self, nodes):
        k = frozenset(nodes)
        if k not in self._mc:
            m = torch.zeros(self.g.vocab.V, dtype=torch.bool)
            for u in nodes:
                for e in self.out[u]:
                    m |= self.cmask[self.g.cls[e]]
            self._mc[k] = m
        return self._mc[k]

    def step(self, nodes, t):
        return {self.g.dst[e] for u in nodes for e in self.out[u] if bool(self.cmask[self.g.cls[e]][t])}


@torch.no_grad()
def decode_row(model, prompt, nfa, max_new, depth, timer):
    """nfa None = free (unconstrained) greedy AR, stop at IM_END/EOS/PAD like generate_ar_cached."""
    seq = [BOS_ID] + list(prompt)
    cache = KVCache(model, 1, len(seq) + max_new + 2, depth, torch.device("cpu"))
    pending, out, fwd, n_forced, chunk, ft = list(seq), [], 0, 0, [], []
    nodes = {nfa.g.start} if nfa else None
    stops = {IM_END_ID, EOS_ID, PAD_ID}
    while len(out) < max_new:
        tg = time.process_time()
        if nfa is not None:
            allowed = nfa.allowed(nodes)
            n_allowed = int(allowed.sum())
            assert n_allowed > 0
        timer["grammar"] += time.process_time() - tg
        if nfa is not None and n_allowed == 1:
            t = int(allowed.nonzero()[0]); n_forced += 1
        else:
            tf = time.process_time()
            lg = forward_chunk(model, cache, torch.tensor([pending]), "causal", True, "last")[0]
            timer["forward"] += time.process_time() - tf
            ft.append(time.process_time() - tf)
            fwd += 1; chunk.append(len(pending)); pending = []
            tg = time.process_time()
            if nfa is not None:
                lg = lg.float().masked_fill(~allowed, float("-inf"))
            t = int(lg.argmax())
            timer["grammar"] += time.process_time() - tg
        if nfa is None and t in stops:
            break
        if nfa is not None:
            tg = time.process_time()
            nodes = nfa.step(nodes, t)
            timer["grammar"] += time.process_time() - tg
            if t == EOS_ID:
                break
        out.append(t); pending.append(t)
    resp = []
    for t in out:
        if t in (EOS_ID, IM_END_ID):
            break
        resp.append(t)
    timer["fwd_times"] = ft
    return resp, fwd, n_forced, len(out), chunk


@torch.no_grad()
def time_diff_block(model, prompt, depth, L=56, reps=3):
    seq = [BOS_ID] + list(prompt)
    cache, _ = prefill(model, torch.tensor([seq]), depth, len(seq) + L + 1)
    blk = torch.full((1, L), MASK_ID, dtype=torch.long)
    diffusion_step_cached(model, cache, blk)          # warm
    ts = []
    for _ in range(reps):
        t0 = time.process_time(); diffusion_step_cached(model, cache, blk); ts.append(time.process_time() - t0)
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--split", default="gold")
    ap.add_argument("--mode", choices=["grammar", "free"], default="grammar")
    ap.add_argument("--max-new", type=int, default=56)
    ap.add_argument("--max-calls", type=int, default=2)
    ap.add_argument("--m-str", type=int, default=16)
    ap.add_argument("--m-num", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--diff-every", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--log-tag", default="r2:taskE", help="progress.log tag (round 3: r3:<task>)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda m: print(log_progress(m, tag=a.log_tag), flush=True)  # noqa: E731
    tok = D.Tokenizer()
    model = load_model(a.engram_mode, torch.device("cpu"), a.ckpt)
    depth = None if a.depth >= 20 else a.depth
    rows = build_examples(a.split, tok)
    if a.limit:
        rows = rows[:a.limit]
    log(f"[{a.tag}] constrained-AR mode={a.mode} ckpt={a.ckpt} depth={a.depth} split={a.split} rows={len(rows)} "
        f"max_new={a.max_new} max_calls={a.max_calls} m_str={a.m_str} m_num={a.m_num} merges=True cpu threads={a.threads}")
    nfas = {}
    def nfa_of(r):
        if a.mode == "free":
            return None
        k = json.dumps(r["tools"], sort_keys=True)
        if k not in nfas:
            nfas[k] = NFA(CD.get_grammar(r["tools"], tok, max_calls=a.max_calls, m_str=a.m_str, m_num=a.m_num,
                                         distinct=True, slot_pad=False, merges=True))
        return nfas[k]
    for r in rows[:a.warmup]:                       # untimed warm-up (also builds those grammars)
        decode_row(model, r["prompt_ids"], nfa_of(r), a.max_new, depth, {"grammar": 0.0, "forward": 0.0})
    for r in rows:                                  # build all grammars outside the timers
        nfa_of(r)
    timer = {"grammar": 0.0, "forward": 0.0}
    outputs, per = [], []
    w0 = time.time()
    for i, r in enumerate(rows):
        t_g, t_f = timer["grammar"], timer["forward"]
        resp, fwd, nf, nemit, chunk = decode_row(model, r["prompt_ids"], nfa_of(r), a.max_new, depth, timer)
        outputs.append((resp, resp + [EOS_ID]))
        d = {"forwards": fwd, "forced": nf, "emitted": nemit, "prompt_len": len(r["prompt_ids"]) + 1,
             "chunks": chunk, "fwd_cpu_ms": [round(1e3 * x, 2) for x in timer.get("fwd_times", [])], "cpu_forward_s": timer["forward"] - t_f, "cpu_grammar_s": timer["grammar"] - t_g}
        if a.diff_every and i % a.diff_every == 0:
            d["cpu_diff_block56_s"] = time_diff_block(model, r["prompt_ids"], depth)
        per.append(d)
    wall = time.time() - w0
    res, per_row = score(rows, outputs, tok, a.max_new)
    for pr, d in zip(per_row, per):
        pr.update(d)
    n = len(rows)
    pre = [d["cpu_forward_s"] for d in per]
    # decode-only forward CPU: total minus the prefill chunk (estimated as the first forward's share
    # is not separable post hoc) -> report per-forward means split by chunk role below
    rec = {"kind": "eval", "tag": a.tag, "mode": "ar_cached_" + a.mode, "S": None, "L": a.max_new,
           "depth": a.depth, "ckpt": a.ckpt, "split": a.split, "constrained": a.mode, "wall_s": wall,
           "forwards_row_mean": sum(d["forwards"] for d in per) / n,
           "decode_forwards_row_mean": sum(d["forwards"] - 1 for d in per) / n,
           "forced_row_mean": sum(d["forced"] for d in per) / n,
           "emitted_row_mean": sum(d["emitted"] for d in per) / n,
           "cpu_forward_ms_row_mean": 1e3 * sum(pre) / n,
           "cpu_grammar_ms_row_mean": 1e3 * sum(d["cpu_grammar_s"] for d in per) / n,
           "threads": a.threads, "max_calls": a.max_calls, "m_str": a.m_str, "m_num": a.m_num,
           "engram_mode": a.engram_mode, **res}
    db = [d["cpu_diff_block56_s"] for d in per if "cpu_diff_block56_s" in d]
    if db:
        rec["cpu_diff_block56_ms_median"] = 1e3 * sorted(db)[len(db) // 2]
    append_result(rec)
    log(f"[{a.tag}] ar_cached/{a.mode}: exact {res['exact']:.3f} names {res['names']:.3f} parse_fail {res['parse_fail']:.3f} "
        f"fwd/row {rec['forwards_row_mean']:.2f} (decode {rec['decode_forwards_row_mean']:.2f}) forced/row {rec['forced_row_mean']:.2f} "
        f"emitted/row {rec['emitted_row_mean']:.2f} cpu fwd {rec['cpu_forward_ms_row_mean']:.0f} ms/row grammar {rec['cpu_grammar_ms_row_mean']:.0f} ms/row"
        + (f" diff56 block {rec['cpu_diff_block56_ms_median']:.1f} ms" if db else "")
        + f" cats {{{', '.join(f'{k}:{v[0]:.3f}' for k, v in res['by_category'].items())}}}")
    with open(os.path.join(HERE, f"eval_{a.tag}_SNone.json"), "w") as f:
        json.dump({"summary": rec, "rows": per_row}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
