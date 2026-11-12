#!/bin/zsh
# Round 5 task F: prereg load rule -- the CPU bench runs started with 1-min load average > 16 (other users'
# processes), so CPU 1 thread and CPU 4 threads are repeated ONCE, waiting up to 40 min for 1-min load < 16.
cd "$(dirname "$0")"
for i in $(seq 1 240); do
  l=$(sysctl -n vm.loadavg | awk '{print $2}')
  (( l < 16 )) && break
  sleep 10
done
echo "$(date '+%Y-%m-%d %H:%M:%S') [r5:E-bench] repeat of CPU runs (prereg load rule) starting, loadavg $(sysctl -n vm.loadavg) after ${i} x 10 s wait" >> progress.log
R5_CKPT=ckpt/r5_diff8_s4000.pt R5_DECODER=r5e_plugin:make_bench_decoder \
R5_CFG='{"rerank":4,"rr_sig":"align","rr_score":"mix","rr_lam":2.0,"rr_fwd_all":true}' R5_STEPS=1,2 \
AR_REF=eval_r5p_car_fresh2_copy_range_SNone.json DIFF_REF_S1=eval_r5_r5p_primary_fresh2_S1.json \
DIFF_REF_S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json DEVICES="cpu1 cpu4" TAG=r5e_bench_fresh2_rep ./r5_bench_eval.sh
