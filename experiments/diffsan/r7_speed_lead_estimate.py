#!/usr/bin/env python3
"""Round-7 speed, post hoc (2026-12-06): per-request ratio (S2) without the AR's separately run lead forward.

In the round-7 benchmark the AR's forced lead token is still run as its own forward and its time is booked to the
AR's prompt pass (AUDIT_20261202.md, "Round 7 as coded", open item 1), so S2 = (prefill + decode) as run charges
the AR about 10 ms that the accuracy run does not spend.  Estimate without it: give the AR the arm's prompt-pass
time on the same row (same prompt, same network).  Reads stored benchmark rows only; no model is run.
Run:  ../../.venv-torch/bin/python r7_speed_lead_estimate.py     (writes r7_speed_lead_estimate.json)
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
LEGS = ["m4_cpu1", "m5_cpu1", "m4_cpu1_other", "m5_cpu1_other", "m4_cpu4", "m5_cpu4", "m4_mps", "m5_mps"]


def boot_ratio(num, den, B=10000, seed=0):  # same as r5_bench.boot_ratio (not imported: r5_bench loads torch)
    rng = random.Random(seed)
    n = len(num)
    rs = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        rs.append(sum(num[i] for i in idx) / sum(den[i] for i in idx))
    rs.sort()
    return [rs[int(0.025 * B)], rs[int(0.975 * B) - 1]]


out = {}
for leg in LEGS:
    with open(os.path.join(HERE, f"r5_bench_r7b_{leg}.json")) as fh:
        j = json.load(fh)
    s, rows = j["summary"], j["rows"]
    kinds = {n: d.get("kind", "diff") for n, d in s["arms"].items()}
    ar = next(n for n, k in kinds.items() if k == "ar")
    arm = next(n for n, k in kinds.items() if k != "ar")
    m = [r[arm]["prefill_ms"] + r[arm]["decode_ms"] for r in rows]
    a_run = [r[ar]["prefill_ms"] + r[ar]["decode_ms"] for r in rows]
    a_est = [r[arm]["prefill_ms"] + r[ar]["decode_ms"] for r in rows]
    stored = s[arm]["speedup_vs_" + ar]["prefill_decode_ms"]
    as_run = {"ratio": sum(a_run) / sum(m), "ci95": boot_ratio(a_run, m)}
    # self-check: the as-run value recomputed here is the stored S2 of the registered report
    assert abs(as_run["ratio"] - stored["ratio"]) < 1e-9 and as_run["ci95"] == stored["ci95"], (leg, as_run, stored)
    n = len(rows)
    out[leg] = {"arm": arm, "ar_ckpt": os.path.basename(s["ar_ckpt"]), "rows": n,
                "ar_prefill_minus_arm_prefill_ms": sum(r[ar]["prefill_ms"] - r[arm]["prefill_ms"] for r in rows) / n,
                "S2_as_run": {**as_run, "ar_ms": sum(a_run) / n, "arm_ms": sum(m) / n},
                "S2_lead_removed_est": {"ratio": sum(a_est) / sum(m), "ci95": boot_ratio(a_est, m), "ar_ms": sum(a_est) / n}}
    e = out[leg]
    print(f"{leg:14s} lead {e['ar_prefill_minus_arm_prefill_ms']:5.1f} ms   as run {as_run['ratio']:.3f} "
          f"[{as_run['ci95'][0]:.3f}, {as_run['ci95'][1]:.3f}]   lead removed {e['S2_lead_removed_est']['ratio']:.3f} "
          f"[{e['S2_lead_removed_est']['ci95'][0]:.3f}, {e['S2_lead_removed_est']['ci95'][1]:.3f}]  AR {e['S2_lead_removed_est']['ar_ms']:.1f} ms")
with open(os.path.join(HERE, "r7_speed_lead_estimate.json"), "w") as fh:
    json.dump({"what": __doc__.strip().split("\n")[0], "bootstrap": {"B": 10000, "seed": 0}, "legs": out}, fh, indent=1)
