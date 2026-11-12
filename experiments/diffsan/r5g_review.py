"""Round 5 task G (adversarial review): cross-device / best-device-per-arm latency table and an MPS grammar-
contention sensitivity estimate, from the EXISTING r5_bench_*.json files (no new model runs).
Pairs rows by id across runs (same 64 heldout_fresh2 rows in every run). Bootstrap: rows resampled, seed 0, B=10000,
ratio of means (as r5_bench.boot_ratio)."""
import json, random, os
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {"mps": "r5_bench_r5e_bench_fresh2_mps.json", "cpu1": "r5_bench_r5e_bench_fresh2_cpu1.json",
        "cpu4": "r5_bench_r5e_bench_fresh2_cpu4.json", "cpu1_rep": "r5_bench_r5e_bench_fresh2_rep_cpu1.json",
        "cpu4_rep": "r5_bench_r5e_bench_fresh2_rep_cpu4.json"}
ARMS = ("car_copy_range", "diff_S1", "diff_S2")
D = {k: json.load(open(os.path.join(HERE, f))) for k, f in RUNS.items()}
ids = [r["id"] for r in D["mps"]["rows"]]
assert all([r["id"] for r in d["rows"]] == ids for d in D.values())
row = {k: {r["id"]: r for r in d["rows"]} for k, d in D.items()}

def boot(num, den, B=10000, seed=0):
    rng = random.Random(seed); n = len(num); rs = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        rs.append(sum(num[i] for i in idx) / sum(den[i] for i in idx))
    rs.sort(); return rs[int(0.025 * B)], rs[int(0.975 * B) - 1]

def v(run, arm, key="decode_ms"):
    return [row[run][i][arm][key] for i in ids]

out = {"rows": len(ids), "mean_decode_ms": {}, "ms_per_forward": {}, "pairs": {}}
for run, d in D.items():
    s = d["summary"]
    out["mean_decode_ms"][run] = {a: round(s[a]["decode_ms_row"], 1) for a in ARMS}
    out["ms_per_forward"][run] = {a: round(s[a]["ms_per_forward"], 1) for a in ARMS}
    out.setdefault("load_start", {})[run] = round(s["loadavg_start"][0], 1)
    out.setdefault("grammar_ms", {})[run] = {a: round(s[a]["grammar_ms_row"], 1) for a in ARMS}

def pair(name, ra, aa, rb, ab):
    num, den = v(ra, aa), v(rb, ab)
    r = sum(num) / sum(den); lo, hi = boot(num, den)
    out["pairs"][name] = {"ratio": round(r, 2), "ci95": [round(lo, 2), round(hi, 2)]}

# same arm, device switch (how much slower is the MPS port than CPU 1 thread)
for a in ARMS:
    pair(f"{a}: CPU1(rep) time / MPS time", "cpu1_rep", a, "mps", a)
# best device per arm on this machine = CPU (1 thread repeat, quietest run that met the load rule)
pair("AR best (CPU1 rep) / diff S1 best (CPU1 rep)", "cpu1_rep", "car_copy_range", "cpu1_rep", "diff_S1")
pair("AR best (CPU1 rep) / diff S2 best (CPU1 rep)", "cpu1_rep", "car_copy_range", "cpu1_rep", "diff_S2")
pair("AR CPU1(rep) / diff S1 MPS", "cpu1_rep", "car_copy_range", "mps", "diff_S1")
pair("AR CPU1(rep) / diff S2 MPS", "cpu1_rep", "car_copy_range", "mps", "diff_S2")

# sensitivity: MPS diffusion with its grammar time replaced by the quiet CPU1-rep grammar time (pure host Python)
for a in ("diff_S1", "diff_S2"):
    den = [row["mps"][i][a]["decode_ms"] - row["mps"][i][a]["grammar_ms"] + row["cpu1_rep"][i][a]["grammar_ms"]
           for i in ids]
    num = v("mps", "car_copy_range")
    r = sum(num) / sum(den); lo, hi = boot(num, den)
    out["pairs"][f"MPS AR / MPS {a} with quiet-CPU1 grammar time (estimate)"] = {"ratio": round(r, 2),
                                                                               "ci95": [round(lo, 2), round(hi, 2)]}
json.dump(out, open(os.path.join(HERE, "r5g_review.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
