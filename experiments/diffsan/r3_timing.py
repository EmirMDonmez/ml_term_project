"""Round 3 port speed, SAME PROCESS: diffusion skel (head q, S=1,2; r3 ckpt) vs constrained AR (grammar,
forced-token skipping) and free AR (r2_ar8), CPU, --threads 1, batch 1, prompt-prefix KV cache, process CPU time.

Rows: n rows evenly spaced over heldout_clean in id order (idx = floor(i*300/n)).  Per row all arms are run
back to back (interleaved, so load drift hits every arm alike), after --warmup untimed rows per arm.
Prefill exclusion: diffusion forwards are block-only (prefill outside the timer, as r3_eval --timing).  For AR the
first forward_chunk is BOS+prompt+leading forced tokens; we time a separate prompt-only prefill (BOS+prompt, fresh
cache, same model, median of 3) per row and report AR decode = AR forward total - prompt prefill, and also the forwards after
the first chunk only ('excl. first chunk').  Grammar bookkeeping (Python) is timed separately for every arm.
Engine-calibrated: per row diffusion = forwards x C(L_b); constrained AR = C(lead forced) + sum C(chunk[1:])
(r3_cost.py convention); free AR = (forwards-1) x C(1); from engine_timing.json runs t1b/cpu, t2/wall_p10,
t4native/wall.  Full-logits caveat: the engine's C(k) is a suffix prefill with logits at the LAST position only; a
diffusion forward needs logits at every block position: corrected C'(L) = C(L) + (L-1) x 0.069 x p, p = prefill
ms/token = (C(56)-C(18))/38 (20L head share 6.9%; larger for the 8L student, so this is still optimistic).
Writes r3_timing.json, results.jsonl (kind r3_timing), progress.log [r3:timing].
"""
import argparse, json, os, time
import torch
import data as D
import constrained as CD
from common import load_model, append_result, HERE
from diffusion import log_progress, EOS_ID, BOS_ID
from evaluate import score
from kvcache import prefill
from r3_common import load_split, add_seg, load_r3
from r3_decode import decode_row_cached
from r2e_constrained_ar import NFA, decode_row
from r3_cost import c_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff-ckpt", default="ckpt/r3_diff8_s12000.pt")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--q", type=float, default=0.9)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="r3_timing.json")
    ap.add_argument("--smoke", action="store_true", help="no results.jsonl / progress.log records")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = (lambda m: print(m, flush=True)) if a.smoke else (lambda m: print(log_progress(m, tag="r3:timing"), flush=True))  # noqa: E731
    tok = D.Tokenizer()
    cpu = torch.device("cpu")
    dm, lh, _ = load_r3(a.diff_ckpt, cpu)
    am = load_model("zero_masked", cpu, a.ar_ckpt)
    rows, _ = load_split("heldout_clean", tok)
    rows = sorted(rows, key=lambda r: r["id"])
    N = len(rows)
    rows = [rows[i * N // a.n] for i in range(a.n)]
    add_seg(rows, tok, 2)
    nfas = {}

    def nfa_of(r):
        k = json.dumps(r["tools"], sort_keys=True)
        if k not in nfas:
            nfas[k] = NFA(CD.get_grammar(r["tools"], tok, max_calls=2, m_str=16, m_num=6, distinct=True,
                                         slot_pad=False, merges=True))
        return nfas[k]
    for r in rows:
        nfa_of(r)
    load0 = os.getloadavg()
    log(f"[r3_timing] same-process CPU timing threads={torch.get_num_threads()} rows={len(rows)} diff={a.diff_ckpt} "
        f"ar={a.ar_ckpt} q={a.q} loadavg {load0}")
    kw = dict(exit_depth=8, len_mode="head", len_q=a.q, max_calls=2)

    def run_diff(r, S, timer):
        return decode_row_cached(dm, lh, r, "skel", S, tok, timer=timer, **kw)

    def run_ar(r, free, timer):
        return decode_row(am, r["prompt_ids"], None if free else nfa_of(r), 56, 8, timer)

    @torch.no_grad()
    def time_prefill(r):
        seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
        ts = []
        for _ in range(3):                              # median of 3; same cache capacity as decode_row
            t0 = time.process_time()
            prefill(am, seq, 8, seq.shape[1] + 56 + 2, logits="last")
            ts.append(time.process_time() - t0)
        return sorted(ts)[1]
    with torch.no_grad():
        for r in rows[:a.warmup]:                       # untimed warm-up of every arm
            for S in (1, 2):
                run_diff(r, S, None)
            run_ar(r, False, {"grammar": 0.0, "forward": 0.0})
            run_ar(r, True, {"grammar": 0.0, "forward": 0.0})
            time_prefill(r)
        per = []
        for r in rows:
            d = {"id": r["id"], "cat": r.get("cat"), "true_len": r["seg_len"]}
            d["prefill_s"] = time_prefill(r)
            for S in (1, 2):
                tm = {"forward": 0.0, "grammar": 0.0, "fwd_list": []}
                o = run_diff(r, S, tm)
                d[f"diff_S{S}"] = {"text": o["text"], "response": o["response"], "forwards": o["forwards"],
                                   "L_b": o["L_b"], "fwd_s": tm["forward"], "gram_s": tm["grammar"],
                                   "fwd_list_s": [t for _, t in tm["fwd_list"]]}
            for name, free in (("car", False), ("far", True)):
                tm = {"forward": 0.0, "grammar": 0.0}
                resp, fwd, nf, nemit, chunk = run_ar(r, free, tm)
                ft = tm.get("fwd_times", [])
                d[name] = {"response": resp, "forwards": fwd, "forced": nf, "chunks": chunk, "fwd_s": tm["forward"],
                           "first_chunk_s": ft[0] if ft else 0.0, "gram_s": tm["grammar"],
                           "prompt_len": len(r["prompt_ids"]) + 1}
            per.append(d)
    load1 = os.getloadavg()
    n = len(rows)
    # accuracy on these rows (same scorer)
    acc = {}
    for arm in ("diff_S1", "diff_S2", "car", "far"):
        outs = []
        for d in per:
            resp = d[arm]["response"]
            outs.append((resp, resp + [EOS_ID]))
        res, pr = score(rows, outs, tok, 56)
        acc[arm] = res["exact"]
        for d, p in zip(per, pr):
            d[arm]["exact"] = bool(p["exact"])
    m = lambda xs: sum(xs) / len(xs)  # noqa: E731
    pre = m([d["prefill_s"] for d in per]) * 1e3
    summ = {"rows": n, "threads": a.threads, "loadavg_start": load0, "loadavg_end": load1, "prefill_ms_row": pre}
    for S in (1, 2):
        k = f"diff_S{S}"
        fl = [t for d in per for t in d[k]["fwd_list_s"]]
        summ[k] = {"exact": acc[k], "fwd_row": m([d[k]["forwards"] for d in per]),
                   "L_b_mean": m([d[k]["L_b"] for d in per]),
                   "fwd_ms_row": 1e3 * m([d[k]["fwd_s"] for d in per]),
                   "ms_per_forward": 1e3 * sum(fl) / max(1, len(fl)),
                   "grammar_ms_row": 1e3 * m([d[k]["gram_s"] for d in per])}
        summ[k]["total_ms_row"] = summ[k]["fwd_ms_row"] + summ[k]["grammar_ms_row"]
    for k in ("car", "far"):
        tot = 1e3 * m([d[k]["fwd_s"] for d in per])
        first = 1e3 * m([d[k]["first_chunk_s"] for d in per])
        summ[k] = {"exact": acc[k], "fwd_row_incl_prefill": m([d[k]["forwards"] for d in per]),
                   "fwd_ms_row_incl_prefill": tot,
                   "decode_ms_row_minus_prompt_prefill": tot - pre,
                   "decode_ms_row_excl_first_chunk": tot - first,
                   "decode_fwd_row_excl_first_chunk": m([d[k]["forwards"] - 1 for d in per]),
                   "grammar_ms_row": 1e3 * m([d[k]["gram_s"] for d in per])}
        summ[k]["total_ms_row"] = summ[k]["decode_ms_row_minus_prompt_prefill"] + summ[k]["grammar_ms_row"]
    for S in (1, 2):
        k = f"diff_S{S}"
        for b in ("car", "far"):
            summ[k][f"speedup_fwd_vs_{b}"] = summ[b]["decode_ms_row_minus_prompt_prefill"] / summ[k]["fwd_ms_row"]
            summ[k][f"speedup_fwd_vs_{b}_excl_first_chunk"] = summ[b]["decode_ms_row_excl_first_chunk"] / summ[k]["fwd_ms_row"]
            summ[k][f"speedup_total_incl_grammar_vs_{b}"] = summ[b]["total_ms_row"] / summ[k]["total_ms_row"]
    # engine-calibrated
    ET = json.load(open(os.path.join(HERE, "engine_timing.json")))["runs"]
    eng = {}
    for run, clock in (("t1b", "cpu"), ("t2", "wall_p10"), ("t4native", "wall")):
        Cms = ET[run][clock]["costs"]["C_ms"]
        C = c_of(Cms)
        p = (C(56) - C(18)) / 38.0
        Cf = lambda L: C(L) + (L - 1) * 0.069 * p  # noqa: E731
        e = {}
        car = m([(C(d["car"]["chunks"][0] - d["car"]["prompt_len"]) if d["car"]["chunks"][0] > d["car"]["prompt_len"] else 0.0)
                 + sum(C(k) for k in d["car"]["chunks"][1:]) for d in per])
        far = m([(d["far"]["forwards"] - 1) * C(1) for d in per])
        e["car_ms_row"], e["far_ms_row"] = car, far
        for S in (1, 2):
            k = f"diff_S{S}"
            dm_ = m([d[k]["forwards"] * C(d[k]["L_b"]) for d in per])
            dmf = m([d[k]["forwards"] * Cf(d[k]["L_b"]) for d in per])
            e[k] = {"ms_row": dm_, "ms_row_fulllogits": dmf, "speedup_vs_car": car / dm_, "speedup_vs_far": far / dm_,
                    "speedup_vs_car_fulllogits": car / dmf, "speedup_vs_far_fulllogits": far / dmf}
        eng[f"{run}/{clock}"] = e
    summ["engine"] = eng
    rec = {"kind": "r3_timing", **summ}
    if not a.smoke:
        append_result(rec)
    json.dump({"summary": summ, "rows": per}, open(os.path.join(HERE, a.out), "w"), indent=1)
    for S in (1, 2):
        k = f"diff_S{S}"
        log(f"[r3_timing] diff skel S={S}: exact {summ[k]['exact']:.3f} fwd/row {summ[k]['fwd_row']:.2f} L_b {summ[k]['L_b_mean']:.1f} "
            f"fwd {summ[k]['fwd_ms_row']:.1f} ms/row ({summ[k]['ms_per_forward']:.1f} ms/fwd) grammar {summ[k]['grammar_ms_row']:.1f} ms/row; "
            f"speedup fwd vs car {summ[k]['speedup_fwd_vs_car']:.2f} far {summ[k]['speedup_fwd_vs_far']:.2f}; incl grammar vs car "
            f"{summ[k]['speedup_total_incl_grammar_vs_car']:.2f}; engine t1b/cpu vs car {eng['t1b/cpu'][k]['speedup_vs_car']:.2f} "
            f"(full-logits {eng['t1b/cpu'][k]['speedup_vs_car_fulllogits']:.2f}) vs far {eng['t1b/cpu'][k]['speedup_vs_far']:.2f}")
    for k in ("car", "far"):
        log(f"[r3_timing] {k}: exact {summ[k]['exact']:.3f} fwd/row {summ[k]['fwd_row_incl_prefill']:.2f} fwd {summ[k]['fwd_ms_row_incl_prefill']:.1f} ms/row "
            f"incl prefill; minus prompt prefill ({pre:.1f}) {summ[k]['decode_ms_row_minus_prompt_prefill']:.1f}; excl first chunk "
            f"{summ[k]['decode_ms_row_excl_first_chunk']:.1f}; grammar {summ[k]['grammar_ms_row']:.1f} ms/row")
    log(f"[r3_timing] loadavg start {load0} end {load1}")


if __name__ == "__main__":
    main()
