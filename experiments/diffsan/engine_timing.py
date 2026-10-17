"""Round 3 task B: real cost ratio of the official Needle 3 engine (libneedle 3.3.1, needle3.cact, 20L 2-bit).

What the public C API allows (nm -gU libneedle.dylib: needle_load/init/complete/reset/embed/...):
  needle_init(system, tools)   -> encodes and caches the static prefix (system + tools)
  needle_reset()               -> back to the cached static prefix
  needle_complete(text, NULL, 0, max_new, buf, n) -> prefills the per-turn suffix
        ("\n"? + query + "<|im_end|>\n<|im_start|>assistant\n") after the cached prefix, then decodes up
        to max_new tokens; returns the number of generated tokens.  max_new=0 still prefills (measured).
There is no lower-level "prefill k tokens" call, so we vary the query length (token-exact, built from
SentencePiece prefixes of fixed paragraphs) with max_new=1 and vary max_new with a fixed query.

Threads: the engine sizes its pool from std::thread::hardware_concurrency() (16 here -> 4 compute threads).
There is no env knob, so a DYLD interposer (engine_threads_interpose.c) makes that call return N.
N=1 -> one compute thread (ps -M: only the main thread accumulates CPU); N=2 -> main + 1 worker.

Modes:
  prep   (.venv-jax, needs sentencepiece): build token-exact queries -> cache/engine_timing_queries.json
  bench  (.venv-needle, run with DYLD_INSERT_LIBRARIES + NEEDLE_FAKE_NCPU): interleaved randomized rounds,
         per-call wall (perf_counter) and process CPU time (all threads) -> cache/engine_timing_raw_<tag>.json
  report (any python3): fit decode cost, k-suffix cost, combine with round-2 per-row chunk stats
         -> engine_timing.json, engine_timing.md
"""
import argparse
import json
import os
import random
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache")
QFILE = os.path.join(CACHE, "engine_timing_queries.json")
TEACHER = os.path.join(ROOT, "data_dl/diffsan/teacher_gold_env_suite.jsonl")
PROGRESS = os.path.join(HERE, "progress.log")
TAG = "r3:taskB"

PARAS = [
    "add a contact named Maya Chen with phone 555-0134 and email maya@chen.dev, she is my new colleague "
    "from the design team and we met at the conference last week in Berlin where she gave a long talk about "
    "typography, color, and accessible interfaces for small screens, watches, and other wearable devices, "
    "so please also note that she prefers to be contacted by email in the morning before ten",
    "log an expense of 42 dollars at Blue Bottle Coffee for the team breakfast this morning, which included "
    "pastries, two large lattes, an oat milk cappuccino, and a fruit bowl that we all shared before the "
    "quarterly planning meeting started in the big conference room on the third floor next to the kitchen, "
    "and mark it as a work meal that should be reimbursed at the end of the month",
    "record my weight as 72.5 kilograms from this morning after my run, I weighed myself right after I got "
    "home and before breakfast, and I think the scale in the bathroom is about half a kilo heavier than "
    "the one at the gym, but please just store the number exactly as I said it without any correction "
    "because I want to compare it with last week and the week before that",
]
TEMPLATE_TAIL = 5          # tokens of "<|im_end|>\n<|im_start|>assistant\n" (ids 5,38,4,421,38)
J_NEEDED = [0, 1, 3, 7, 15, 17, 23, 31, 55]     # marginal extra tokens for k in {1,2,4,8,16,18,24,32,56}
K_EVAL = [1, 2, 4, 8, 16, 18, 24, 32, 56]
M_SWEEP = [1, 2, 3, 4, 6, 8, 10, 12, 16]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{TAG}] {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


def pick_row():
    rows = [json.loads(l) for l in open(TEACHER, encoding="utf-8") if l.strip()]
    return [r for r in rows if r["meta"]["env"] == "data_capture"][0]


# ----------------------------------------------------------------------------- prep
def prep():
    sys.path.insert(0, HERE)
    import data as D
    tok = D.Tokenizer()
    r = pick_row()
    full0 = D.render_prompt(r["tools"], r["query"], r["system_text"])
    assert tok.encode(full0) == r["prompt_ids"], "render mismatch vs teacher prompt_ids"
    cut = full0.index("</tools>") + len("</tools>\n")
    prefix_ids = tok.encode(full0[:cut])
    n_prefix = 1 + len(prefix_ids)               # + BOS

    def k_suffix(q):
        ids = tok.encode(D.render_prompt(r["tools"], q, r["system_text"]))
        assert ids[:len(prefix_ids)] == prefix_ids
        return len(ids) - len(prefix_ids)

    # target suffix sizes: k_s0 + j for every needed j, plus raw k_s = k (k >= k_s0), plus a dense grid
    ks0 = 1 + TEMPLATE_TAIL
    targets = sorted(set([ks0 + j for j in J_NEEDED] + [k for k in K_EVAL if k >= ks0]
                         + list(range(ks0, ks0 + 40, 3)) + [ks0 + 47, ks0 + 63, ks0 + 71]))
    queries = []
    for pi, para in enumerate(PARAS):
        pids = tok.encode(para)
        got = {}
        for n in range(1, len(pids) + 1):
            q = tok.decode(pids[:n]).strip()
            if not q:
                continue
            ks = k_suffix(q)
            if ks in targets and ks not in got:
                got[ks] = q
        missing = [t for t in targets if t not in got]
        if missing:
            print(f"para {pi}: missing k_s {missing} (paragraph has {len(pids)} tokens)")
        for ks, q in sorted(got.items()):
            queries.append({"para": pi, "k_suffix": ks, "n_query_tokens": ks - TEMPLATE_TAIL, "query": q})
    # fixed query for the max_new sweep (~10 suffix tokens)
    mq = [q for q in queries if q["para"] == 0 and q["k_suffix"] == ks0 + 7][0]
    out = {"system_text": r["system_text"], "tools": r["tools"], "env": r["meta"]["env"],
           "n_static_prefix_tokens_incl_bos": n_prefix, "template_tail_tokens": TEMPLATE_TAIL,
           "k_suffix_min": ks0, "targets": targets, "queries": queries, "m_query": mq, "m_sweep": M_SWEEP,
           "note": "k_suffix counts tokens after '</tools>\\n' (query + 5 template tokens); if the engine's "
                   "static prefix stops before the '\\n' the true suffix is k_suffix+1 (constant offset)."}
    os.makedirs(CACHE, exist_ok=True)
    json.dump(out, open(QFILE, "w"), indent=1)
    print(f"static prefix {n_prefix} tokens incl BOS; {len(queries)} queries; k_s targets {targets}")


# ----------------------------------------------------------------------------- bench
def bench(args):
    import ctypes
    os.environ.setdefault("NEEDLE_TELEMETRY", "0")
    import needle
    Q = json.load(open(QFILE))
    G = 3
    lib = needle._lib(G)
    needle._load_base(lib, G)
    tools = json.dumps(Q["tools"], separators=(",", ":"), ensure_ascii=False).encode()
    assert lib.needle_init(Q["system_text"].encode(), tools, None) >= 0
    buf = ctypes.create_string_buffer(1 << 16)

    def call(q, m):
        lib.needle_reset()
        c0 = time.process_time(); t0 = time.perf_counter()
        rc = lib.needle_complete(q, None, 0, m, buf, len(buf))
        t1 = time.perf_counter(); c1 = time.process_time()
        return rc, (t1 - t0) * 1e3, (c1 - c0) * 1e3

    conds = [("k", q["para"], q["k_suffix"], 1, q["query"].encode()) for q in Q["queries"]]
    conds += [("m", 0, Q["m_query"]["k_suffix"], m, Q["m_query"]["query"].encode()) for m in Q["m_sweep"]]
    if args.m_long:
        conds += [("mlong", 0, Q["m_query"]["k_suffix"], m, Q["m_query"]["query"].encode())
                  for m in (16, 24, 32, 48, 64)]
    nthreads = os.environ.get("NEEDLE_FAKE_NCPU", "native")
    meta = {"tag": args.tag, "threads_env": nthreads, "dyld": os.environ.get("DYLD_INSERT_LIBRARIES"),
            "loadavg_start": list(os.getloadavg()), "rounds": args.rounds, "warmup_rounds": args.warmup,
            "needle_version": needle.__version__, "n_conds": len(conds), "start": time.strftime("%F %T")}
    rng = random.Random(args.seed)
    recs = []
    for rnd in range(args.warmup + args.rounds):
        order = list(range(len(conds)))
        rng.shuffle(order)
        la = os.getloadavg()[0]
        for ci in order:
            kind, para, ks, m, q = conds[ci]
            rc, w, c = call(q, m)
            if rnd >= args.warmup:
                recs.append([rnd - args.warmup, kind, para, ks, m, rc, round(w, 4), round(c, 4), round(la, 1)])
        if rnd % 10 == 0:
            print(f"round {rnd} load {la:.0f}", flush=True)
    meta["loadavg_end"] = list(os.getloadavg())
    meta["end"] = time.strftime("%F %T")
    meta["fields"] = ["round", "kind", "para", "k_suffix", "max_new", "rc_tokens", "wall_ms", "cpu_ms", "load1"]
    out = os.path.join(CACHE, f"engine_timing_raw_{args.tag}.json")
    json.dump({"meta": meta, "records": recs}, open(out, "w"))
    log(f"bench {args.tag}: threads={nthreads} rounds={args.rounds} conds={len(conds)} "
        f"load {meta['loadavg_start'][0]:.0f}->{meta['loadavg_end'][0]:.0f} -> {os.path.relpath(out, HERE)}")


# ----------------------------------------------------------------------------- report helpers
def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * p
    lo = int(i); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summ(xs):
    return {"median": q(xs, 0.5), "q25": q(xs, 0.25), "q75": q(xs, 0.75), "p10": q(xs, 0.10), "n": len(xs)}


def ols(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def analyse(raw, clock):
    """Return decode cost d, marginal suffix costs, C(k) for one raw file and one clock ('cpu'/'wall')."""
    ci = 7 if clock == "cpu" else 6
    R = raw["records"]
    rounds = sorted(set(r[0] for r in R))
    # --- decode: per-round OLS slope of time on generated tokens (m sweep, rc == m checked)
    by_round = {}
    for r in R:
        if r[1] == "m":
            by_round.setdefault(r[0], []).append((r[5], r[ci]))
    slopes = [ols([a for a, _ in v], [b for _, b in v])[1] for v in by_round.values() if len(v) >= 3]
    allm = [(r[5], r[ci]) for r in R if r[1] == "m"]
    # robust pooled estimate: per-m medians then OLS
    ms = sorted(set(a for a, _ in allm))
    med_m = {m: st.median([b for a, b in allm if a == m]) for m in ms}
    a_m, d_pooled = ols(ms, [med_m[m] for m in ms])
    rc_ok = all(r[5] == r[4] for r in R if r[1] == "m")
    mlong = [(r[5], r[ci]) for r in R if r[1] == "mlong"]
    d_long = None
    if mlong:
        ml = sorted(set(a for a, _ in mlong))
        med_l = {m: st.median([b for a, b in mlong if a == m]) for m in ml}
        d_long = {"tokens": ml, "median_ms": [med_l[m] for m in ml], "slope_ms_per_token": ols(ml, [med_l[m] for m in ml])[1]}
    # --- suffix: T(k_s) per paragraph, per round
    T = {}
    for r in R:
        if r[1] == "k":
            T.setdefault((r[2], r[3]), {})[r[0]] = r[ci]
    paras = sorted(set(p for p, _ in T))
    kss = sorted(set(k for _, k in T))
    Tmed = {ks: summ([v for p in paras if (p, ks) in T for v in T[(p, ks)].values()]) for ks in kss}
    ks0 = min(kss)
    # per-(para, round) differences T(ks0 + j) - T(ks0): paired within the same round and paragraph
    marg = {}
    for j in range(0, max(kss) - ks0 + 1):
        diffs = []
        for p in paras:
            if (p, ks0 + j) in T and (p, ks0) in T:
                a, b = T[(p, ks0 + j)], T[(p, ks0)]
                diffs += [a[rd] - b[rd] for rd in rounds if rd in a and rd in b]
        if diffs:
            marg[j] = summ(diffs)
    # linear fit of median T on k_s (k_s >= ks0): intercept = per-call + per-forward fixed cost
    a_k, b_k = ols(kss, [Tmed[k]["median"] for k in kss])
    resid = {k: Tmed[k]["median"] - (a_k + b_k * k) for k in kss}
    d = st.median(slopes)
    C = {}
    for k in K_EVAL:
        j = k - 1
        mj = marg[j]["median"] if j in marg else b_k * j
        C[k] = {"marginal_method_ms": d + mj, "linear_fit_ms": d + b_k * j,
                "raw_call_ms": Tmed[k]["median"] if k in Tmed else None,
                "ratio_to_decode": (d + mj) / d,
                "marginal_extra_tokens_iqr": [marg[j]["q25"], marg[j]["q75"]] if j in marg else None}
    return {"clock": clock, "decode_ms_per_token": {"median_of_round_slopes": d, "q25": q(slopes, .25),
            "q75": q(slopes, .75), "n_rounds": len(slopes), "pooled_slope_of_medians": d_pooled,
            "pooled_intercept_ms": a_m, "rc_equals_max_new": rc_ok, "per_m_median_ms": med_m, "long_sweep": d_long},
            "suffix_call_ms": {str(k): Tmed[k] for k in kss}, "suffix_linear_fit": {"intercept_ms": a_k,
            "ms_per_suffix_token": b_k, "max_abs_resid_ms": max(abs(v) for v in resid.values())},
            "marginal_ms": {str(j): marg[j] for j in sorted(marg)}, "C_k": {str(k): C[k] for k in K_EVAL},
            "ks0": ks0}


def analyse_p10(raw, clock):
    """Low-contention view: 10th percentile per condition (not paired), same derived quantities."""
    ci = 7 if clock.startswith("cpu") else 6
    R = raw["records"]
    ms = sorted(set(r[4] for r in R if r[1] == "m"))
    pm = {m: q([r[ci] for r in R if r[1] == "m" and r[4] == m], .1) for m in ms}
    a_m, d = ols(ms, [pm[m] for m in ms])
    kss = sorted(set(r[3] for r in R if r[1] == "k"))
    T = {k: q([r[ci] for r in R if r[1] == "k" and r[3] == k], .1) for k in kss}
    ks0 = min(kss)
    marg = {k - ks0: {"median": T[k] - T[ks0]} for k in kss}
    a_k, b_k = ols(kss, [T[k] for k in kss])
    C = {}
    for k in K_EVAL:
        j = k - 1
        mj = marg[j]["median"] if j in marg else b_k * j
        C[k] = {"marginal_method_ms": d + mj, "linear_fit_ms": d + b_k * j, "raw_call_ms": T.get(k),
                "ratio_to_decode": (d + mj) / d, "marginal_extra_tokens_iqr": None}
    return {"clock": clock, "decode_ms_per_token": {"median_of_round_slopes": d, "q25": None, "q75": None,
            "pooled_slope_of_medians": d, "pooled_intercept_ms": a_m, "long_sweep": None, "statistic": "p10 per condition"},
            "suffix_call_ms": {str(k): {"p10": T[k]} for k in kss},
            "suffix_linear_fit": {"intercept_ms": a_k, "ms_per_suffix_token": b_k},
            "marginal_ms": {str(j): v for j, v in sorted(marg.items())}, "C_k": {str(k): C[k] for k in K_EVAL}, "ks0": ks0}


def r2e_rows():
    car = json.load(open(os.path.join(HERE, "eval_r2e_car_r2_ar8_gold_SNone.json")))
    far = json.load(open(os.path.join(HERE, "eval_r2e_far_r2_ar8_gold_SNone.json")))
    dec = json.load(open(os.path.join(HERE, "r2e_decisions_gold.json")))
    return car, far, dec


def cost_tables(A):
    """Engine-calibrated per-row costs and speedups from analysis A of one (threads, clock)."""
    d = A["decode_ms_per_token"]["median_of_round_slopes"]
    marg = {int(j): v["median"] for j, v in A["marginal_ms"].items()}
    b = A["suffix_linear_fit"]["ms_per_suffix_token"]

    def C(k):        # cost of one forward over k new tokens after the cache
        j = k - 1
        return d + (marg[j] if j in marg else b * j)

    car, far, dec = r2e_rows()
    rows = car["rows"]
    n = len(rows)
    jf_fused, jf_sep, n_dec_fwd, n_chunk_tok, n_forced_runs, run_lens = [], [], [], [], [], []
    for r in rows:
        ch = r["chunks"][1:]                    # decode forwards (chunk 0 = prompt prefill, shared by all)
        jf_fused.append(sum(C(c) for c in ch))  # forced run fed together with the next decided token
        runs = [c - 1 for c in ch if c > 1]
        jf_sep.append(len(ch) * d + sum(C(x) for x in runs))  # task formula: decisions x d + runs at C(run)
        n_dec_fwd.append(len(ch)); n_chunk_tok.append(sum(ch)); n_forced_runs.append(len(runs)); run_lens += runs
    free = [len(r["chunks"]) - 1 for r in far["rows"]]       # free AR decode forwards (1 token each)
    lens = [x["len"] for x in dec["rows"] if x["ok"]]
    stats = {"rows": n, "decode_forwards_mean": st.mean(n_dec_fwd), "fed_tokens_mean": st.mean(n_chunk_tok),
             "forced_runs_mean": st.mean(n_forced_runs), "forced_run_len_mean": st.mean(run_lens),
             "forced_run_len_median": st.median(run_lens), "free_ar_decode_forwards_mean": st.mean(free),
             "target_len_mean": st.mean(lens), "target_len_median": st.median(lens),
             "frac_rows_fit": {str(L): sum(x <= L for x in lens) / len(lens) for L in (18, 24, 32, 56)}}
    ar = {"free_ar_ms": st.mean(free) * d, "constrained_ar_jf_fused_ms": st.mean(jf_fused),
          "constrained_ar_jf_separate_ms": st.mean(jf_sep),
          "constrained_ar_no_jf_ms": st.mean(n_dec_fwd) * d}
    # per-row bucketed block: smallest of {18,24,32,56} that holds the row's gold target length
    def bucket(L):
        for Lb in (18, 24, 32, 56):
            if L <= Lb:
                return Lb
        return 56
    bucket_cost = st.mean(C(bucket(L)) for L in lens)
    lm_frac = 768 * 8192 / 91.3e6       # tied LM head MACs / body MACs per token (20L; see md)
    diff = {}
    for Lb in (18, 24, 32, 56):
        for S in (1, 2, 4):
            cost = S * C(Lb)
            cost_lm = S * (C(Lb) + (Lb - 1) * lm_frac * b)
            fused = (marg[Lb] if Lb in marg else b * Lb) + (S - 1) * C(Lb)
            diff[f"Lb{Lb}_S{S}"] = {"ms": cost, "ms_with_all_position_logits": cost_lm,
                                    "ms_first_forward_fused_with_prompt": fused,
                                    "speedup_vs_constrained_ar_fused_firstfused": ar["constrained_ar_jf_fused_ms"] / fused,
                                    "speedup_vs_constrained_ar_fused": ar["constrained_ar_jf_fused_ms"] / cost,
                                    "speedup_vs_constrained_ar_separate": ar["constrained_ar_jf_separate_ms"] / cost,
                                    "speedup_vs_free_ar": ar["free_ar_ms"] / cost,
                                    "speedup_vs_constrained_ar_fused_lmhead": ar["constrained_ar_jf_fused_ms"] / cost_lm}
    for S in (1, 2, 4):
        diff[f"Lbbucket_S{S}"] = {"ms": S * bucket_cost,
                                  "speedup_vs_constrained_ar_fused": ar["constrained_ar_jf_fused_ms"] / (S * bucket_cost),
                                  "speedup_vs_constrained_ar_separate": ar["constrained_ar_jf_separate_ms"] / (S * bucket_cost),
                                  "speedup_vs_free_ar": ar["free_ar_ms"] / (S * bucket_cost)}
    # break-even: largest S*C(Lb) <= constrained AR
    return {"decode_ms": d, "C_ms": {str(k): C(k) for k in K_EVAL}, "row_stats": stats, "ar": ar, "diffusion": diff,
            "lm_head_frac_per_token": lm_frac}


def report(args):
    tags = args.tags.split(",")
    out = {"method": __doc__, "runs": {}}
    for tg in tags:
        raw = json.load(open(os.path.join(CACHE, f"engine_timing_raw_{tg}.json")))
        out["runs"][tg] = {"meta": raw["meta"]}
        for clock in ("cpu", "wall"):
            A = analyse(raw, clock)
            out["runs"][tg][clock] = {"analysis": A, "costs": cost_tables(A)}
        A = analyse_p10(raw, "wall_p10")
        out["runs"][tg]["wall_p10"] = {"analysis": A, "costs": cost_tables(A)}
    Q = json.load(open(QFILE))
    out["setup"] = {k: Q[k] for k in ("env", "n_static_prefix_tokens_incl_bos", "template_tail_tokens",
                                       "k_suffix_min", "targets", "note")}
    out["setup"]["m_query"] = Q["m_query"]
    json.dump(out, open(os.path.join(HERE, "engine_timing.json"), "w"), indent=1)
    open(os.path.join(HERE, "engine_timing.md"), "w").write(markdown(out, tags))
    print("wrote engine_timing.json engine_timing.md")


SUMMARY = """## Summary

Primary numbers (1 compute thread, process CPU time; t1 and the independent repeat t1b agree within ~6%):
decode d = 1.87 / 1.98 ms per token at a 583-token cached prefix; prefill of extra suffix tokens 1.2–1.3 ms/token;
a k-token forward costs C(18) = 20–22 ms = 10.3–11.5 decode steps, C(56) = 66–71 ms = 34–38 decode steps.
Prefill is only ~1.5x more efficient per token than decode on one core (2-bit weights: decode is unpack/compute
bound, not bandwidth bound), so a block forward costs nearly as much as decoding its tokens one by one.

Engine-calibrated speedup of diffusion (S x C(L_b)) over constrained AR with fused jump-forward
(sum of C(chunk) over the 5.43 decode forwards/row that r2e actually ran, 19.8–19.9 ms/row at 1 thread):
L_b=18 S=1 0.93–1.00x, S=2 0.46–0.50x; L_b=24 S=1 0.69–0.74x; L_b=32 S=1 0.49–0.52x; L_b=56 S=1 0.28–0.30x.
With more threads prefill parallelises better than decode and the ratio improves for diffusion:
2 threads (wall p10 / median) L_b=18 S=1 1.05x, S=2 0.52x; native 4 threads 1.45–1.54x at S=1, 0.72–0.77x at S=2
(multi-thread runs were taken at load average 39–213 on 16 cores; treat them as indicative).
No configuration reaches 1x at S=2, and at S=1 only the L_b=18 block (which holds 50% of gold targets) reaches ~1x
(1–2 threads) to ~1.5x (4 threads). The round-2 roofline (1.55x at L_b=18 S=1) is therefore only reached at the
engine's default 4 threads; at 1–2 threads it is ~1.0x. Against the task formula (decisions x d + forced runs at
C(run)) diffusion looks 10–17% better; against free AR 1.4–3.3x better at L_b=18 S=1.

## Method (exact)

- API: only `needle_load/init/reset/complete/embed` are exported (no lower-level prefill call; the macos-arm64
  platform folder with needle.h was not downloaded, nothing under ~/.cache beyond the dylib + .cact).
  `needle_init(system, tools)` caches the static prefix; each call = `needle_reset()` + `needle_complete(query,
  max_new)`. `max_new=0` costs the same as 1 (prefill happens, the first token comes from the prefill logits);
  the return value is the number of generated tokens (checked == max_new for every decode-sweep call).
- Threads: the engine sizes its pool from `std::thread::hardware_concurrency()`. `engine_threads_interpose.c`
  (DYLD `__interpose`, built to `cache/libneedle_threads.dylib`, env `NEEDLE_FAKE_NCPU`) returns N. Verified with
  `ps -M`: N=1 -> only the main thread accumulates CPU; N=2 -> main + 1 worker; native (16) -> main + 3 workers.
  At N>=2 process CPU time includes worker spin/sync, so it measures work, not latency.
- Decode: fixed 8-token query (suffix 13), max_new in {1,2,3,4,6,8,10,12,16}; per round OLS slope of time vs
  tokens; median and IQR over rounds. A natural-stop sweep (max_new 16..64, the engine stops at 42 tokens) is a check.
- k-suffix: 3 paragraphs cut at SentencePiece token prefixes so the suffix (query + 5 template tokens) is exactly
  k_s in {6,...,77} tokens (27 sizes, verified by re-tokenising the full prompt), max_new=1. C(k) = d + median over
  (paragraph, round) of the paired difference T(6+k-1) - T(6). Every round runs all 95 conditions in a fresh random
  order (seeded), 3 warm-up rounds discarded, 60 rounds (30 for native).
- The machine was shared (other users' jobs, load average 39-213 on 16 cores). 1-thread CPU time is the primary clock;
  `wall_p10` (10th percentile per condition, unpaired) is a low-contention wall-clock view.
- Model: the official 20-layer engine. Our student is 8 layers; per-layer costs scale together, so the ratios
  C(k)/d carry over, except that the fixed per-forward parts (embedding, engram, LM head) weigh more at 8L.

"""


def f1(x):
    return "–" if x is None else f"{x:.1f}"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def markdown(out, tags):
    L = []
    S0 = out["setup"]
    views = [(tg, ck) for tg in tags for ck in ("cpu", "wall", "wall_p10")]
    views_med = [(tg, ck) for tg in tags for ck in ("cpu", "wall")]
    label = {"cpu": "process CPU time", "wall": "wall clock"}
    L.append("# Official engine cost ratio (round 3, task B)\n")
    L.append(f"Engine: cactus-needle {out['runs'][tags[0]]['meta']['needle_version']} python package, libneedle 3.3.1 "
             f"(`data_dl/needle3_engine/libneedle.dylib`), base `needle3.cact` (20 layers, d=768, 2-bit weights, "
             f"8-bit KV/activations). Env `{S0['env']}`: static prefix (system+tools, cached by `needle_init`) = "
             f"{S0['n_static_prefix_tokens_incl_bos']} tokens incl. BOS. Per-turn suffix = query + "
             f"{S0['template_tail_tokens']} template tokens, minimum k_s = {S0['k_suffix_min']}.\n")
    L.append(SUMMARY)
    L.append("## Runs\n")
    L.append("| run | compute threads | rounds (after warm-up) | conditions/round | load avg start -> end | start | end |")
    L.append("|---|---|---|---|---|---|---|")
    for tg in tags:
        m = out["runs"][tg]["meta"]
        th = m["threads_env"] if m["threads_env"] != "native" else "native (hw_concurrency 16 -> 4)"
        L.append(f"| {tg} | {th} | {m['rounds']} | {m['n_conds']} | {m['loadavg_start'][0]:.0f} -> "
                 f"{m['loadavg_end'][0]:.0f} | {m['start']} | {m['end']} |")
    L.append("")
    L.append("## (1) Decode cost per generated token (cached prefix 583 + suffix 13 tokens, budget-bound "
             "max_new 1..16, generated tokens = max_new in every call)\n")
    L.append("| run | clock | d = median per-round OLS slope (ms/token) | IQR | slope of per-m medians | "
             "long sweep (max_new 16..64, natural stop) slope |")
    L.append("|---|---|---|---|---|---|")
    for tg, ck in views:
        A = out["runs"][tg][ck]["analysis"]["decode_ms_per_token"]
        ls = A["long_sweep"]["slope_ms_per_token"] if A["long_sweep"] else None
        iq = f"{A['q25']:.2f}–{A['q75']:.2f}" if A["q25"] is not None else "(p10 of each max_new, then OLS)"
        L.append(f"| {tg} | {ck} | **{A['median_of_round_slopes']:.2f}** | {iq} | "
                 f"{A['pooled_slope_of_medians']:.2f} | {f2(ls)} |")
    L.append("")
    L.append("## (2) Cost of k new tokens after the cached prefix\n")
    L.append("C(k) = d + [T(k_s0 + k − 1) − T(k_s0)]: decode cost plus the measured marginal cost of k−1 extra "
             "suffix tokens (paired within round and paragraph, median over 3 paragraphs × rounds). "
             "This is the cost of one block-diffusion forward over L_b = k positions and of a jump-forward "
             "chunk of k tokens. 'raw call' = median wall/CPU of a whole `needle_complete` whose suffix is "
             "exactly k tokens (max_new 1): includes per-call overhead and is an upper bound.\n")
    hdr = "| run | clock | " + " | ".join(f"k={k}" for k in K_EVAL) + " |"
    L.append("**C(k) in ms**\n")
    L.append(hdr); L.append("|---|---|" + "---|" * len(K_EVAL))
    for tg, ck in views:
        C = out["runs"][tg][ck]["analysis"]["C_k"]
        L.append(f"| {tg} | {ck} | " + " | ".join(f1(C[str(k)]["marginal_method_ms"]) for k in K_EVAL) + " |")
    L.append("\n**C(k) / d (cost of a k-token forward in decode-step units)**\n")
    L.append(hdr); L.append("|---|---|" + "---|" * len(K_EVAL))
    for tg, ck in views:
        C = out["runs"][tg][ck]["analysis"]["C_k"]
        L.append(f"| {tg} | {ck} | " + " | ".join(f2(C[str(k)]["ratio_to_decode"]) for k in K_EVAL) + " |")
    L.append("\n**IQR of the marginal term T(k_s0+k−1) − T(k_s0) (ms)**\n")
    L.append(hdr); L.append("|---|---|" + "---|" * len(K_EVAL))
    for tg, ck in views_med:
        C = out["runs"][tg][ck]["analysis"]["C_k"]
        cells = []
        for k in K_EVAL:
            iq = C[str(k)]["marginal_extra_tokens_iqr"]
            cells.append("0" if k == 1 else (f"{iq[0]:.1f}–{iq[1]:.1f}" if iq else "–"))
        L.append(f"| {tg} | {ck} | " + " | ".join(cells) + " |")
    L.append("\n**Raw `needle_complete` time with a k_s-token suffix, max_new 1: median [IQR] (p10), ms**\n")
    kraw = [k for k in (6, 8, 16, 18, 24, 32, 56, 77)]
    L.append("| run | clock | " + " | ".join(f"k_s={k}" for k in kraw) + " | fit ms/token | fit intercept |")
    L.append("|---|---|" + "---|" * (len(kraw) + 2))
    for tg, ck in views_med:
        A = out["runs"][tg][ck]["analysis"]
        cells = []
        for k in kraw:
            s = A["suffix_call_ms"].get(str(k))
            cells.append(f"{s['median']:.1f} [{s['q25']:.1f}–{s['q75']:.1f}] ({s['p10']:.1f})" if s else "–")
        fit = A["suffix_linear_fit"]
        L.append(f"| {tg} | {ck} | " + " | ".join(cells) + f" | {fit['ms_per_suffix_token']:.3f} | {fit['intercept_ms']:.1f} |")
    L.append("")
    c0 = out["runs"][tags[0]]["cpu"]["costs"]
    rs = c0["row_stats"]
    L.append("## (3) Engine-calibrated decode cost per gold_env_suite row and speedup\n")
    L.append(f"Round-2 per-row statistics (`eval_r2e_car_r2_ar8_gold_SNone.json`, r2_ar8 + grammar, 192 rows; "
             f"`r2e_decisions_gold.json`): constrained AR makes {rs['decode_forwards_mean']:.2f} decode forwards/row "
             f"feeding {rs['fed_tokens_mean']:.2f} tokens; {rs['forced_runs_mean']:.2f} forced runs/row "
             f"(mean length {rs['forced_run_len_mean']:.2f}, median {rs['forced_run_len_median']:.0f}); free AR "
             f"{rs['free_ar_decode_forwards_mean']:.2f} decode forwards/row. Gold target length mean "
             f"{rs['target_len_mean']:.1f}, median {rs['target_len_median']:.0f} tokens; rows that fit a block: "
             + ", ".join(f"L_b={k}: {v:.0%}" for k, v in rs["frac_rows_fit"].items()) + ".\n")
    L.append("- free AR = (decode forwards) × d\n"
             "- constrained AR, jump-forward fused (what r2e ran) = Σ_rows-chunks C(chunk): each forward feeds the "
             "pending forced run plus the decided token\n"
             "- constrained AR, task formula = (#decode forwards) × d + Σ_forced-runs C(run length) (forced run "
             "appended as its own chunk; an upper bound on jump-forward)\n"
             "- diffusion = S × C(L_b) (first forward not fused with the prompt; prompt prefill shared and excluded "
             "on both sides; grammar mask cost assumed native ≈ 0 on both sides)\n")
    L.append("| run | clock | d (ms) | free AR (ms/row) | constrained AR fused JF (ms/row) | constrained AR task formula (ms/row) |")
    L.append("|---|---|---|---|---|---|")
    for tg, ck in views:
        c = out["runs"][tg][ck]["costs"]
        L.append(f"| {tg} | {ck} | {c['decode_ms']:.2f} | {c['ar']['free_ar_ms']:.1f} | "
                 f"{c['ar']['constrained_ar_jf_fused_ms']:.1f} | {c['ar']['constrained_ar_jf_separate_ms']:.1f} |")
    L.append("")
    for ref, title in (("fused", "constrained AR (fused jump-forward, primary)"),
                       ("separate", "constrained AR (task formula)")):
        L.append(f"**Speedup of diffusion vs {title}: AR ms / (S × C(L_b)); > 1 means diffusion is faster**\n")
        L.append("| run | clock | " + " | ".join(f"L_b={Lb} S={S}" for Lb in (18, 24, 32, 56) for S in (1, 2, 4))
                 + " | bucket S=1 | bucket S=2 |")
        L.append("|---|---|" + "---|" * 14)
        for tg, ck in views:
            D = out["runs"][tg][ck]["costs"]["diffusion"]
            cells = [f2(D[f"Lb{Lb}_S{S}"][f"speedup_vs_constrained_ar_{ref}"]) for Lb in (18, 24, 32, 56) for S in (1, 2, 4)]
            cells += [f2(D[f"Lbbucket_S{S}"][f"speedup_vs_constrained_ar_{ref}"]) for S in (1, 2)]
            L.append(f"| {tg} | {ck} | " + " | ".join(cells) + " |")
        L.append("")
    L.append("**Speedup vs free (unconstrained) AR, for reference**\n")
    L.append("| run | clock | " + " | ".join(f"L_b={Lb} S={S}" for Lb in (18, 24, 32, 56) for S in (1, 2, 4)) + " |")
    L.append("|---|---|" + "---|" * 12)
    for tg, ck in views:
        D = out["runs"][tg][ck]["costs"]["diffusion"]
        L.append(f"| {tg} | {ck} | " + " | ".join(f2(D[f"Lb{Lb}_S{S}"]["speedup_vs_free_ar"]) for Lb in (18, 24, 32, 56) for S in (1, 2, 4)) + " |")
    L.append("")
    lm = c0["lm_head_frac_per_token"]
    L.append(f"LM-head sensitivity: the engine's prefill presumably computes logits only at the last position "
             f"(max_new 0 and 1 cost the same), while a diffusion forward needs logits at every block position "
             f"(or at least at the non-forced ones). Adding (L_b−1) × {lm:.3f} × (prefill ms/token) "
             f"(tied 768×8192 head ≈ {lm:.1%} of the 20L body MACs per token) gives, for "
             f"{tags[0]}/cpu, S=1 speedup vs fused constrained AR: "
             + ", ".join(f"L_b={Lb}: {c0['diffusion'][f'Lb{Lb}_S1']['speedup_vs_constrained_ar_fused_lmhead']:.2f}"
                         for Lb in (18, 24, 32, 56)) + ". For the 8-layer student the head is ≈ 2.5× larger "
             "relative to the body, so this correction is larger there.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "bench", "report"])
    ap.add_argument("--tag", default="t1")
    ap.add_argument("--tags", default="t1,t2")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m_long", action="store_true")
    a = ap.parse_args()
    {"prep": lambda: prep(), "bench": lambda: bench(a), "report": lambda: report(a)}[a.mode]()
