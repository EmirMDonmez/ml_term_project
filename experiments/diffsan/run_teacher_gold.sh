#!/bin/sh
# Label the three gold sets with the official Needle 3 AR engine, sequentially.
export NEEDLE_TELEMETRY=0
P="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject"
PY="$P/.venv-jax/bin/python"
S="$P/experiments/diffsan/label_teacher.py"
D="$P/data_dl/diffsan"
cd /tmp || exit 1
"$PY" "$S" --inp "$D/gold_env_suite.jsonl" --out "$D/teacher_gold_env_suite.jsonl" --tag gold_env_suite || exit 1
"$PY" "$S" --inp "$D/gold_droidcall.jsonl" --out "$D/teacher_gold_droidcall.jsonl" --tag gold_droidcall || exit 1
"$PY" "$S" --inp "$D/gold_mobile_actions.jsonl" --out "$D/teacher_gold_mobile_actions.jsonl" --tag gold_mobile_actions || exit 1
