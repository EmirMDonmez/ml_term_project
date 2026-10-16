"""Run the official cactus-needle engine (pip wheel, generation 3) on the smart-home environment.

    NEEDLE_TELEMETRY=0 .venv-needle/bin/python experiments/diffsan/run_official_engine.py

Writes experiments/diffsan/official_engine.json: one record per TEST_CASE with the raw engine
envelope (function_calls, confidence, prefill_tps, decode_tps, ...) plus wall time, and a
summary. The engine's own prompt rendering is internal (C++); we only pass system+tools+query
exactly as needle.environments.smart_home does (Needle(tools=TOOLS, system=SYSTEM)).
auto_date=False so the system text matches our torch-side rendering (no 'date: ...' prefix).
"""
import json, os, sys, time, platform
import needle
from needle.environments import smart_home as sh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "official_engine.json")
agent = needle.Needle(tools=sh.TOOLS, system=sh.SYSTEM, auto_date=False, stateless=True)
records = []
# warm-up (first call pays library/weight load + any JIT)
t0 = time.perf_counter(); warm = agent.complete("turn on the kitchen lights"); warm_s = time.perf_counter() - t0
for case in sh.TEST_CASES:
    t0 = time.perf_counter()
    resp = agent.complete(case["query"])
    dt = time.perf_counter() - t0
    got = resp.get("function_calls") or []
    want = case["calls"]
    ok = sorted(json.dumps(sh._harness._fold(c), sort_keys=True) for c in got) == \
         sorted(json.dumps(sh._harness._fold(c), sort_keys=True) for c in want)
    records.append({"query": case["query"], "category": case["category"], "want": want,
                    "response": resp, "wall_s": dt, "exact_match": ok})
    print(f"{'OK ' if ok else 'BAD'} [{case['category']:10s}] {case['query']!r} -> {json.dumps(got)} "
          f"prefill_tps={resp.get('prefill_tps')} decode_tps={resp.get('decode_tps')} wall={dt*1000:.0f}ms")
n_ok = sum(r["exact_match"] for r in records)
summ = {"needle_version": needle.__version__, "platform": platform.platform(), "machine": platform.machine(),
        "warmup_response": warm, "warmup_wall_s": warm_s, "n_cases": len(records), "n_exact": n_ok,
        "mean_prefill_tps": sum(r["response"].get("prefill_tps") or 0 for r in records) / len(records),
        "mean_decode_tps": sum(r["response"].get("decode_tps") or 0 for r in records) / len(records)}
json.dump({"summary": summ, "records": records}, open(OUT, "w"), indent=1)
print(json.dumps(summ, indent=1))
