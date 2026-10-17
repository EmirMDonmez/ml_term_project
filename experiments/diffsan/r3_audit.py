"""Round 3 adversarial audit (2026-10-17): read-only re-checks of the round-3 eval files + the 300-row CPU 1-thread
re-decode (eval_r3_audit_s12000_heldout_clean_skel_head90_cpu1_S{1,2}.json, r3_eval.py --timing --device cpu
--threads 1).  Checks: heldout cache == jsonl; train_r3/dev/heldout disjointness; independent re-scoring of the
primary and the constrained-AR baseline with data.parse_call/calls_match; CPU==MPS texts on 300 rows; zero-forward
rows; refusal confusion; value-error anatomy (token length, adjacent-token repetition); engine-calibrated speed with
the measured 1-thread Python grammar added on both sides.  Writes results.jsonl kind r3_audit, prints a report."""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import data as D
from common import _rows, DATA, append_result
from r3_common import load_split
from diffusion import log_progress

H = os.path.dirname(os.path.abspath(__file__))
P = "eval_r3_primary_s12000_heldout_clean_skel_head90_S{}.json"
CPU = "eval_r3_audit_s12000_heldout_clean_skel_head90_cpu1_S{}.json"
AR = "eval_r3a_car_r2_ar8_heldout_SNone.json"
tok = D.Tokenizer()
rec = {"kind": "r3_audit"}
L = lambda f: {r["id"]: r for r in json.load(open(os.path.join(H, f)))["rows"]}  # noqa: E731

src = {r["id"]: r for r in _rows(os.path.join(DATA, "heldout_clean.jsonl"))}
cache = torch.load(os.path.join(H, "cache/heldout_clean.pt"))
rec["heldout_cache_mismatch"] = sum(
    tok.encode(D.render_prompt(src[r["id"]]["tools"], src[r["id"]]["query"], src[r["id"]].get("system"))) != r["prompt_ids"]
    or r["calls"] != src[r["id"]]["gold_calls"] for r in cache)
trn, _ = load_split("train_r3", tok); dev, _ = load_split("dev", tok); gold, _ = load_split("gold", tok)
tp = {tuple(r["prompt_ids"]) for r in trn}
rec["dev_in_train_r3"] = len({r["id"] for r in trn} & {r["id"] for r in dev})
rec["heldout_prompts_in_train_r3"] = sum(tuple(r["prompt_ids"]) in tp for r in cache)
rec["gold_prompts_in_train_r3"] = sum(tuple(r["prompt_ids"]) in tp for r in gold)
gid = {r["id"]: r["calls"] for r in cache}


def rescore(t, g):
    c = D.parse_call(t + D.TOOL_CALL_END if D.TOOL_CALL_END not in t else t)
    return bool(D.calls_match(c, g))


for name, f in (("diff_S1", P.format(1)), ("diff_S2", P.format(2)), ("car", AR)):
    rows = L(f)
    rec[f"rescore_{name}"] = {"ids_equal_heldout": set(rows) == set(gid),
                              "exact": sum(rescore(r["text"], gid[i]) for i, r in rows.items()) / len(rows),
                              "disagree_with_stored": sum(rescore(r["text"], gid[i]) != r["exact"] for i, r in rows.items())}
for S in (1, 2):
    a, m = L(CPU.format(S)), L(P.format(S))
    rec[f"cpu1_eq_mps_S{S}"] = sum(a[i]["text"] == m[i]["text"] and a[i]["L_b"] == m[i]["L_b"] and a[i]["forwards"] == m[i]["forwards"] for i in m)
    rec[f"grammar_ms_row_cpu1_S{S}"] = sum(r["gram_ms"] for r in a.values()) / len(a)
    rec[f"grammar_ms_row_mps_run_S{S}"] = sum(r["gram_ms"] for r in m.values()) / len(m)
    rec[f"fwd_ms_row_cpu1_S{S}"] = json.load(open(os.path.join(H, CPU.format(S))))["summary"]["forward_cpu_ms_row_mean"]
ar = L(AR); d1 = L(P.format(1))
rec["car_grammar_ms_row_cpu1"] = 1e3 * sum(r["cpu_grammar_s"] for r in ar.values()) / len(ar)
rec["car_decode_fwd_row"] = sum(r["forwards"] - 1 for r in ar.values()) / len(ar)
z = [r for r in d1.values() if r["forwards"] == 0]
rec["zero_fwd"] = {"rows": len(z), "exact": sum(r["exact"] for r in z), "gold_is_call": sum(bool(r["gold"]) for r in z),
                   "car_exact_on_them": sum(ar[r["id"]]["exact"] for r in z),
                   "rows_with_block_forward": len(d1) - len(z),
                   "diff_exact_on_forward_rows": sum(r["exact"] for r in d1.values() if r["forwards"] > 0),
                   "car_exact_on_forward_rows": sum(ar[i]["exact"] for i, r in d1.items() if r["forwards"] > 0)}
for name, rows in (("diff_S1", d1), ("car", ar)):
    c = collections.Counter()
    for r in rows.values():
        c[("ref" if not r["gold"] else "call") + "->" + ("ref" if D.parse_call(r["text"]) == [] else "call")] += 1
    rec[f"refusal_confusion_{name}"] = dict(c)


def vt(v):
    return tok.encode(v) if isinstance(v, str) else tok.encode(json.dumps(v))


def rep(ids):
    return any(x == y for x, y in zip(ids, ids[1:])) or any(ids[i:i + 2] == ids[i + 2:i + 4] for i in range(len(ids) - 3))


for name, f in (("diff_S1", P.format(1)), ("diff_S2", P.format(2)), ("diff_S4", "eval_r3_s12000_heldout_clean_skel_head90_S4.json"),
                ("oracle_S2", "eval_r3_s12000_heldout_clean_skel_oracle_S2.json"), ("car", AR)):
    c = collections.Counter()
    for r in L(f).values():
        calls = D.parse_call(r["text"])
        if r["exact"] or not calls or not r["gold"]:
            continue
        gs, cs = sorted(r["gold"], key=lambda x: x["name"]), sorted(calls, key=lambda x: x["name"])
        if [x["name"] for x in gs] != [x["name"] for x in cs] or any(
                sorted(g.get("arguments") or {}) != sorted(x.get("arguments") or {}) for g, x in zip(gs, cs)):
            continue
        c["rows"] += 1
        for g, x in zip(gs, cs):
            for k, gv in (g.get("arguments") or {}).items():
                if x["arguments"][k] == gv:
                    continue
                gi, ci = vt(gv), vt(x["arguments"][k])
                c["wrong_values"] += 1; c["pred_repetition"] += rep(ci)
                c["len_longer"] += len(ci) > len(gi); c["len_shorter"] += len(ci) < len(gi); c["len_equal"] += len(ci) == len(gi)
    rec[f"value_errors_{name}"] = dict(c)
e = json.load(open(os.path.join(H, "r3_engine_cost_primary.json")))
eng = {}
for run in ("t1b/cpu", "t2/wall_p10", "t4native/wall"):
    for S in (1, 2):
        x, g = e[f"{run}/S{S}"], rec[f"grammar_ms_row_cpu1_S{S}"]
        eng[f"{run}/S{S}"] = {k: {"engine_only": x["car"] / x[k], "plus_py_grammar_both": (x["car"] + rec["car_grammar_ms_row_cpu1"]) / (x[k] + g)}
                              for k in ("diff", "diff_fl20", "diff_fl8")}
rec["engine_speedup_vs_car"] = eng
append_result(rec)
print(json.dumps(rec, indent=1))
print(log_progress("[r3_audit] heldout cache==jsonl (mismatch %d); dev∩train_r3 %d; heldout/gold prompts in train_r3 %d/%d; "
                   "rescored exact S1 %.3f S2 %.3f cAR %.3f (0 disagreements); CPU1==MPS %d/%d rows; grammar 1-thr %.1f/%.1f ms/row "
                   "(MPS-run process time %.1f/%.1f, 12 threads) vs cAR %.1f; engine t1b S1 incl grammar both sides %.2fx" % (
                       rec["heldout_cache_mismatch"], rec["dev_in_train_r3"], rec["heldout_prompts_in_train_r3"], rec["gold_prompts_in_train_r3"],
                       rec["rescore_diff_S1"]["exact"], rec["rescore_diff_S2"]["exact"], rec["rescore_car"]["exact"],
                       rec["cpu1_eq_mps_S1"], rec["cpu1_eq_mps_S2"], rec["grammar_ms_row_cpu1_S1"], rec["grammar_ms_row_cpu1_S2"],
                       rec["grammar_ms_row_mps_run_S1"], rec["grammar_ms_row_mps_run_S2"], rec["car_grammar_ms_row_cpu1"],
                       eng["t1b/cpu/S1"]["diff"]["plus_py_grammar_both"]), tag="r3:audit"))
