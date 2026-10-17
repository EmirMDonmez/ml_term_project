#!/bin/zsh
# Round 5 Eval phase: hardware-dependent per-row decode latency, constrained AR (r2_ar8, copy+range, jump-forward)
# vs the round-5 diffusion decoder, on the fixed 64-row list of heldout_fresh2 (evenly spaced by id).
# Runs strictly ONE AT A TIME (MPS first, then CPU 1 thread, then CPU 4 threads); nothing else should run meanwhile.
#
# Required env:  R5_CKPT     diffusion checkpoint (e.g. ckpt/r5_....pt)
# Optional env:  R5_DECODER  'r4' (built-in r4_decode adapter) or MODULE:FUNC (default r5_decode:make_bench_decoder)
#                R5_CFG      JSON config for the decoder factory (default {})
#                R5_STEPS    S values (default 1,2)
#                ROWS        rows file (default data_dl/diffsan/heldout_fresh2.jsonl)
#                AR_REF      accuracy-eval json of constrained AR copy_range on ROWS (verification; optional)
#                DIFF_REF_S1 / DIFF_REF_S2   accuracy-eval jsons of the diffusion primary at S=1 / S=2 (optional)
#                DEVICES     subset of 'mps cpu1 cpu4' (default all three)
#                COMPILE=1   additionally run CPU 1 thread with torch.compile on both arms (long warm-up)
#                TAG         tag prefix (default r5e_bench_fresh2)
cd "$(dirname "$0")/../.."
PY=.venv-torch/bin/python
: ${R5_CKPT:?set R5_CKPT}
: ${R5_DECODER:=r5_decode:make_bench_decoder} ${R5_CFG:='{}'} ${R5_STEPS:=1,2}
: ${ROWS:=data_dl/diffsan/heldout_fresh2.jsonl} ${DEVICES:=mps cpu1 cpu4} ${TAG:=r5e_bench_fresh2}
REFS=()
[[ -n "$AR_REF" ]] && REFS+=(--ref car_copy_range=$AR_REF)
[[ -n "$DIFF_REF_S1" ]] && REFS+=(--ref diff_S1=$DIFF_REF_S1)
[[ -n "$DIFF_REF_S2" ]] && REFS+=(--ref diff_S2=$DIFF_REF_S2)
COMMON=(--rows-file $ROWS --n 64 --reps 5 --ar-ckpt ckpt/r2_ar8.pt --ar-cfg copy_range --diff-ckpt $R5_CKPT
        --diff-decoder $R5_DECODER --diff-cfg $R5_CFG --steps $R5_STEPS --log-tag r5:E-bench $REFS)
OUT=()
for D in ${=DEVICES}; do
  case $D in
    mps)  $PY experiments/diffsan/r5_bench.py --device mps --threads 4 --tag ${TAG}_mps $COMMON || exit 1 ;;
    cpu1) $PY experiments/diffsan/r5_bench.py --device cpu --threads 1 --tag ${TAG}_cpu1 $COMMON || exit 1 ;;
    cpu4) $PY experiments/diffsan/r5_bench.py --device cpu --threads 4 --tag ${TAG}_cpu4 $COMMON || exit 1 ;;
  esac
  OUT+=(r5_bench_${TAG}_$D.json)
done
if [[ "$COMPILE" == 1 ]]; then
  $PY experiments/diffsan/r5_bench.py --device cpu --threads 1 --compile --tag ${TAG}_cpu1_compile $COMMON || exit 1
  OUT+=(r5_bench_${TAG}_cpu1_compile.json)
fi
# CPU-1 run first = reference for the cross-device text identity check
REF=(${(M)OUT:#*cpu1.json}); REST=(${OUT:#*cpu1.json})
$PY experiments/diffsan/r5_bench.py --report $REF $REST | tee experiments/diffsan/${TAG}_report.md
