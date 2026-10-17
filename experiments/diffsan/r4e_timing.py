"""Round 4 task E port speed, SAME PROCESS (r4_prereg.md secondary 7b; r3_timing.py conventions).

CPU, --threads 1, batch 1, prompt-prefix KV cache, process CPU time.  Rows: n rows evenly spaced over the rows
file in id order (idx = i*N//n).  Per row the arms run back to back (interleaved), after --warmup untimed rows:
  diff_S1 / diff_S2  task A decoder, primary flags (pad, copy, range, slot, sum, head q=0.9) on the r4 ckpt
                     (r4_decode.decode_row_cached4; block forwards only, prefill outside the timer)
  car_copy_range     constrained AR r2_ar8 with the same copy + range constraints (r4_constrained_ar.decode_row)
  car_base           constrained AR without the new constraints (rounds 2-3)
AR prefill exclusion: (a) minus a separately timed prompt-only prefill (median of 3); (b) minus the first
forward_chunk (timed by wrapping r4_constrained_ar.forward_chunk).  Grammar: Python bookkeeping during decoding,
plus the per-query automaton/constraint construction ('build'), timed separately for every arm.
Writes r4_timing.json, results.jsonl (kind r4_timing), progress.log [r4:E-timing].
"""
import argparse, json, os, time
import torch
import data as D
import constrained as CD
import r4_decode as R
import r4_constrained_ar as RA
import r4_constraints as RC
from common import load_model, append_result, HERE
from diffusion import log_progress, EOS_ID, BOS_ID
from evaluate import score
from kvcache import prefill
from r3_common import add_seg, load_r3
from r2e_constrained_ar import NFA


def load_rows_file(path, tok):
    out = []
    for l in open(path):
        r = json.loads(l)
        prompt = D.render_prompt(r["tools"], r["query"], r.get("system"))
        target = D.render_target(r["gold_calls"])
        out.append({"id": r["id"], "meta": r.get("meta", {}), "calls": r["gold_calls"], "tools": r["tools"],
                    "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target), "target": target})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff-ckpt", default="ckpt/r4_diff8_pad_s2739.pt")
    ap.add_argument("--ar-ckpt", default="ckpt/r2_ar8.pt")
    ap.add_argument("--rows-file", default="../../data_dl/diffsan/heldout_fresh.jsonl")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--q", type=float, default=0.9)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", default="r4_timing.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = (lambda m: print(m, flush=True)) if a.smoke else (lambda m: print(log_progress(m, tag="r4:E-timing"), flush=True))  # noqa: E731
    tok = D.Tokenizer()
    vocab = CD.get_vocab(tok)
    cpu = torch.device("cpu")
    dm, lh, _ = load_r3(a.diff_ckpt, cpu)
    am = load_model("zero_masked", cpu, a.ar_ckpt)
    rows = sorted(load_rows_file(a.rows_file, tok), key=lambda r: r["id"])
    N = len(rows)
    rows = [rows[i * N // a.n] for i in range(a.n)]
    add_seg(rows, tok, 2)
    RA.REFUSAL_IDS = tok.encode(D.TOOL_CALL_START + "[]" + D.TOOL_CALL_END + D.IM_END)
    gis = {}

    def gi_of(r):
        k = json.dumps(r["tools"], sort_keys=True)
        if k not in gis:
            gis[k] = RA.GInfo(NFA(CD.get_grammar(r["tools"], tok, max_calls=2, m_str=16, m_num=6, distinct=True,
                                                 slot_pad=False, merges=True)))
        return gis[k]
    for r in rows:                                        # tool-list automata are per environment: built once
        gi_of(r)
    opts = R.Opts()                                       # task A defaults = primary flags
    kw = dict(exit_depth=8, len_mode="head", len_q=a.q, max_calls=2)

    fwd_times = []
    orig_fc = RA.forward_chunk

    def timed_fc(*x, **k):
        t0 = time.process_time()
        out = orig_fc(*x, **k)
        fwd_times.append(time.process_time() - t0)
        return out
    RA.forward_chunk = timed_fc

    def run_diff(r, S, timer):
        R._G4.clear()                                     # per-query automaton build is charged to the row
        return R.decode_row_cached4(dm, lh, r, S, tok, opts, "pad", "slot", "sum", timer=timer, **kw)

    def run_ar(r, cfg, timer):
        t0 = time.process_time()
        o, _ = RA.parse_cfg(cfg)
        rc = None if cfg == "base" else RC.RowConstraints(r["tools"], RC.query_of_prompt(r["prompt_ids"], tok), tok,
                                                          vocab, o, m_str=16, m_num=6)
        cn = RA.CNFA(gi_of(r), rc)
        build = time.process_time() - t0
        fwd_times.clear()
        resp, fwd, nf, nemit, chunk, refused = RA.decode_row(am, r["prompt_ids"], cn, 56, 8, timer, None)
        return resp, fwd, chunk, build, list(fwd_times)

    @torch.no_grad()
    def time_prefill(r):
        seq = torch.tensor([[BOS_ID] + list(r["prompt_ids"])])
        ts = []
        for _ in range(3):
            t0 = time.process_time()
            prefill(am, seq, 8, seq.shape[1] + 56 + 2, logits="last")
            ts.append(time.process_time() - t0)
        return sorted(ts)[1]

    ARMS_AR = ("car_copy_range", "car_base")
    load0 = os.getloadavg()
    log(f"[r4_timing] same-process CPU timing threads={torch.get_num_threads()} rows={len(rows)} of {a.rows_file} "
        f"diff={a.diff_ckpt} ar={a.ar_ckpt} q={a.q} loadavg {load0}")
    with torch.no_grad():
        for r in rows[:a.warmup]:
            for S in (1, 2):
                run_diff(r, S, None)
            for arm in ARMS_AR:
                run_ar(r, arm[4:], {"grammar": 0.0, "forward": 0.0})
            time_prefill(r)
        per = []
        for r in rows:
            d = {"id": r["id"], "prompt_len": len(r["prompt_ids"]) + 1}
            d["prefill_s"] = time_prefill(r)
            for S in (1, 2):
                tm = {"forward": 0.0, "grammar": 0.0, "build": 0.0, "fwd_list": []}
                o = run_diff(r, S, tm)
                d[f"diff_S{S}"] = {"text": o["text"], "response": o["response"], "forwards": o["forwards"],
                                   "L_b": o["L_b"], "L_fill": o["L_fill"], "fwd_s": tm["forward"],
                                   "gram_s": tm["grammar"], "build_s": tm["build"],
                                   "fwd_list": [[L, t] for L, t in tm["fwd_list"]]}
            for arm in ARMS_AR:
                tm = {"grammar": 0.0, "forward": 0.0}
                resp, fwd, chunk, build, ft = run_ar(r, arm[4:], tm)
                d[arm] = {"response": resp, "forwards": fwd, "chunks": chunk, "fwd_s": tm["forward"],
                          "first_chunk_s": ft[0] if ft else 0.0, "gram_s": tm["grammar"], "build_s": build,
                          "prompt_len": len(r["prompt_ids"]) + 1}
            per.append(d)
    RA.forward_chunk = orig_fc
    load1 = os.getloadavg()
    n = len(rows)
    acc = {}
    arms = ("diff_S1", "diff_S2") + ARMS_AR
    for arm in arms:
        res, pr = score(rows, [(d[arm]["response"], d[arm]["response"] + [EOS_ID]) for d in per], tok, 56)
        acc[arm] = res["exact"]
        for d, p in zip(per, pr):
            d[arm]["exact"] = bool(p["exact"])
    m = lambda xs: sum(xs) / len(xs)  # noqa: E731
    pre = 1e3 * m([d["prefill_s"] for d in per])
    summ = {"rows": n, "rows_file": a.rows_file, "threads": a.threads, "loadavg_start": load0, "loadavg_end": load1,
            "prefill_ms_row": pre, "diff_ckpt": a.diff_ckpt, "ar_ckpt": a.ar_ckpt}
    for S in (1, 2):
        k = f"diff_S{S}"
        fl = [t for d in per for _, t in d[k]["fwd_list"]]
        Ls = [L for d in per for L, _ in d[k]["fwd_list"]]
        summ[k] = {"exact": acc[k], "fwd_row": m([d[k]["forwards"] for d in per]),
                   "L_b_mean": m([d[k]["L_b"] for d in per]), "L_per_forward_mean": m(Ls) if Ls else 0.0,
                   "fwd_ms_row": 1e3 * m([d[k]["fwd_s"] for d in per]),
                   "ms_per_forward": 1e3 * sum(fl) / max(1, len(fl)),
                   "grammar_ms_row": 1e3 * m([d[k]["gram_s"] for d in per]),
                   "build_ms_row": 1e3 * m([d[k]["build_s"] for d in per])}
        summ[k]["total_ms_row"] = summ[k]["fwd_ms_row"] + summ[k]["grammar_ms_row"]
        summ[k]["total_incl_build_ms_row"] = summ[k]["total_ms_row"] + summ[k]["build_ms_row"]
    for k in ARMS_AR:
        tot = 1e3 * m([d[k]["fwd_s"] for d in per])
        first = 1e3 * m([d[k]["first_chunk_s"] for d in per])
        dec_fwds = [d[k]["forwards"] - 1 for d in per]
        summ[k] = {"exact": acc[k], "fwd_row_incl_prefill": m([d[k]["forwards"] for d in per]),
                   "decode_fwd_row": m(dec_fwds), "fwd_ms_row_incl_prefill": tot,
                   "decode_ms_row_minus_prompt_prefill": tot - pre,
                   "decode_ms_row_excl_first_chunk": tot - first,
                   "ms_per_decode_chunk": (tot - first) / max(1e-9, m(dec_fwds)),
                   "grammar_ms_row": 1e3 * m([d[k]["gram_s"] for d in per]),
                   "build_ms_row": 1e3 * m([d[k]["build_s"] for d in per])}
        summ[k]["total_ms_row"] = summ[k]["decode_ms_row_minus_prompt_prefill"] + summ[k]["grammar_ms_row"]
        summ[k]["total_incl_build_ms_row"] = summ[k]["total_ms_row"] + summ[k]["build_ms_row"]
    for S in (1, 2):
        k = f"diff_S{S}"
        for b in ARMS_AR:
            summ[k][f"speedup_fwd_vs_{b}"] = summ[b]["decode_ms_row_minus_prompt_prefill"] / summ[k]["fwd_ms_row"]
            summ[k][f"speedup_fwd_vs_{b}_excl_first_chunk"] = summ[b]["decode_ms_row_excl_first_chunk"] / summ[k]["fwd_ms_row"]
            summ[k][f"speedup_incl_grammar_vs_{b}"] = summ[b]["total_ms_row"] / summ[k]["total_ms_row"]
            summ[k][f"speedup_incl_grammar_build_vs_{b}"] = summ[b]["total_incl_build_ms_row"] / summ[k]["total_incl_build_ms_row"]
    rec = {"kind": "r4_timing", **summ}
    if not a.smoke:
        append_result(rec)
    json.dump({"summary": summ, "rows": per}, open(os.path.join(HERE, a.out), "w"), indent=1, ensure_ascii=False)
    for S in (1, 2):
        k = f"diff_S{S}"
        s = summ[k]
        log(f"[r4_timing] diff S={S}: exact {s['exact']:.3f} fwd/row {s['fwd_row']:.2f} L_b {s['L_b_mean']:.1f} fwd "
            f"{s['fwd_ms_row']:.1f} ms/row ({s['ms_per_forward']:.1f} ms/fwd, L {s['L_per_forward_mean']:.1f}) grammar "
            f"{s['grammar_ms_row']:.1f} build {s['build_ms_row']:.1f} ms/row; speedup fwd vs car_copy_range "
            f"{s['speedup_fwd_vs_car_copy_range']:.2f} (excl first chunk {s['speedup_fwd_vs_car_copy_range_excl_first_chunk']:.2f}), "
            f"incl grammar {s['speedup_incl_grammar_vs_car_copy_range']:.2f}, incl grammar+build "
            f"{s['speedup_incl_grammar_build_vs_car_copy_range']:.2f}; vs car_base fwd {s['speedup_fwd_vs_car_base']:.2f}")
    for k in ARMS_AR:
        s = summ[k]
        log(f"[r4_timing] {k}: exact {s['exact']:.3f} fwd/row {s['fwd_row_incl_prefill']:.2f} incl prefill; decode "
            f"{s['decode_ms_row_minus_prompt_prefill']:.1f} ms/row minus prompt prefill ({pre:.1f}), "
            f"{s['decode_ms_row_excl_first_chunk']:.1f} excl first chunk ({s['ms_per_decode_chunk']:.1f} ms/chunk); grammar "
            f"{s['grammar_ms_row']:.1f} build {s['build_ms_row']:.1f} ms/row")
    log(f"[r4_timing] loadavg start {load0} end {load1}")


if __name__ == "__main__":
    main()
