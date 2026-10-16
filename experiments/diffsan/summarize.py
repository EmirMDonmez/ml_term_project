"""Collect Task-A results into one table (reads the JSON files written by load_needle.py / run_official_engine.py)."""
import json, os, glob
H = os.path.dirname(os.path.abspath(__file__))
def J(n):
    p = os.path.join(H, n); return json.load(open(p)) if os.path.exists(p) else None
print("== call-token NLL (nats, mean over target+EOS tokens; render_example template, no reasoning) ==")
for n in sorted(glob.glob(os.path.join(H, "sanity_loss_*L.json"))):
    s = json.load(open(n))["summary"]
    print(f"  {s['depth']:2d}L  pos+parallel {s['mean_call_nll_positive_parallel']:.3f}  refusal(5 tok) {s['mean_call_nll_refusals']:.3f}  argmax-acc(all) {s['mean_argmax_acc_all']:.3f}")
print("== greedy decode vs env truth / official engine ==")
for n in sorted(glob.glob(os.path.join(H, "decode_*L.json"))):
    d = json.load(open(n)); s = d["summary"]; R = d["results"]
    pos = [r for r in R if r["query"] in POS] if (POS := {c["query"] for c in J("smart_home_env.json")["test_cases"] if c["calls"]}) else []
    think = sum("<think>" in r["decoded"] for r in R)
    print(f"  {s['depth']:2d}L  truth {s['match_env_truth']}/{s['n']}  official {s['match_official']}/{s['n']}  "
          f"(positives: truth {sum(r['match_env_truth'] for r in pos)}/{len(pos)}, official {sum(bool(r.get('match_official')) for r in pos)}/{len(pos)})  "
          f"emitted <think> in {think}/{s['n']}  mean step {sum(r['wall_s'] for r in R)/sum(r['n_new'] for r in R)*1e3:.0f} ms (full re-forward, T~650)")
o = J("official_engine.json")
if o:
    s = o["summary"]; print(f"  official cactus-needle {s['needle_version']}: exact {s['n_exact']}/{s['n_cases']}, mean prefill_tps {s['mean_prefill_tps']:.0f}, decode_tps {s['mean_decode_tps']:.0f}, peak_ram_mb {o['records'][0]['response'].get('peak_ram_mb')}")
print("== forward timing, batch 1 (median ms; tok/s per forward) ==")
for n in ("timing_mps.json", "timing_cpu_t2.json"):
    t = J(n)
    if not t: continue
    for depth in (20, 8):
        rows = {r["T"]: r for r in t["rows"] if r["depth"] == depth}
        if not rows: continue
        t1 = rows[1]["median_ms"]
        print(f"  {n[7:-5]:7s} {depth:2d}L  " + "  ".join(f"T={T:3d}: {rows[T]['median_ms']:7.1f}ms ({rows[T]['tok_per_s']:6.0f} tok/s, x{rows[T]['median_ms']/t1:5.2f})" for T in sorted(rows)))
