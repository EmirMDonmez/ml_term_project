#!/bin/sh
# Teacher-label the synthetic env prompts, then subsets of the public train pools.
export NEEDLE_TELEMETRY=0
P="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject"
PY="$P/.venv-jax/bin/python"
S="$P/experiments/diffsan/label_teacher.py"
D="$P/data_dl/diffsan"
cd /tmp || exit 1
"$PY" "$S" --inp "$D/synth_env_prompts.jsonl" --out "$D/teacher_synth_env.jsonl" --tag synth_env || exit 1
"$PY" "$S" --inp "$D/pool_mobile_actions_train.jsonl" --out "$D/teacher_pool_mobile_actions_train.jsonl" --tag pool_mobile_actions_train --limit 3000 || exit 1
"$PY" "$S" --inp "$D/pool_droidcall_train.jsonl" --out "$D/teacher_pool_droidcall_train.jsonl" --tag pool_droidcall_train --limit 3000 || exit 1
