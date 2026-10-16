#!/bin/sh
cd "/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan" || exit 1
./run_pilots.sh
MODE=$(../../.venv-torch/bin/python - <<'PY'
import json
best, bl = None, 1e9
for l in open("results.jsonl"):
    r = json.loads(l)
    if r.get("kind") == "train" and r["tag"] in ("pilot_hash", "pilot_zero") and r["curve"]:
        last = r["curve"][-2:]
        v = sum(c["loss"] for c in last) / len(last)
        if v < bl:
            bl, best = v, r["args"]["engram_mode"]
print(best or "hash_mask")
PY
)
echo "$(date '+%F %T') [taskD] pilots done -> engram mode for main runs: $MODE" >> progress.log
./run_main.sh $MODE 500
