#!/bin/sh
# Round 3 task B: engine cost-ratio benchmark (CPU only), sequential runs.
D="/Users/baydogan/Desktop/les/University/Machine Learning/TermProject/experiments/diffsan"
PY="$D/../../.venv-needle/bin/python"
cd "$D" || exit 1
export NEEDLE_TELEMETRY=0
for spec in "t1 1 0" "t2 2 1" "t1b 1 2"; do
  set -- $spec
  NEEDLE_FAKE_NCPU=$2 DYLD_INSERT_LIBRARIES="$D/cache/libneedle_threads.dylib" "$PY" engine_timing.py bench --tag $1 --rounds 60 --warmup 3 --seed $3 --m_long || exit 1
done
"$PY" engine_timing.py bench --tag t4native --rounds 30 --warmup 3 --seed 3 --m_long || exit 1
echo ALLDONE
