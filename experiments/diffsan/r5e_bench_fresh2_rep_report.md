| run | device / threads | compile | arm | exact | fwd/row | pos/row | decode ms/row (p50 / p90) | forward | grammar | expand | build | prefill | measured speedup vs AR [95% CI] | engine t1b/cpu | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r5e_bench_fresh2_rep_cpu1 | cpu / 1 | False | car_copy_range | 0.688 | 5.52 | 14.8 | 133.3 (100.8 / 324.9) | 130.9 | 1.7 | 0.0 | 5.3 | 342.3 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| r5e_bench_fresh2_rep_cpu1 | cpu / 1 | False | diff_S1 | 0.344 | 0.75 | 24.7 | 41.3 (44.6 / 72.6) | 30.4 | 9.4 | 0.0 | 7.5 | 343.1 | 3.23x [2.62, 3.85] | 28.9 ms (0.67x) | 16.3 ms (0.70x) | 39.1 ms (0.97x) |
| r5e_bench_fresh2_rep_cpu1 | cpu / 1 | False | diff_S2 | 0.469 | 1.50 | 123.1 | 164.9 (158.7 / 315.2) | 108.8 | 50.3 | 1.6 | 7.3 | 336.9 | 0.81x [0.67, 0.95] | 144.8 ms (0.13x) | 80.5 ms (0.14x) | 182.4 ms (0.21x) |
| r5e_bench_fresh2_rep_cpu4 | cpu / 4 | False | car_copy_range | 0.688 | 5.52 | 14.8 | 118.0 (91.9 / 282.5) | 116.2 | 1.5 | 0.0 | 4.5 | 246.3 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| r5e_bench_fresh2_rep_cpu4 | cpu / 4 | False | diff_S1 | 0.344 | 0.75 | 24.7 | 39.2 (37.5 / 80.9) | 27.4 | 11.6 | 0.0 | 6.5 | 245.2 | 3.01x [2.53, 3.52] | 28.9 ms (0.67x) | 16.3 ms (0.70x) | 39.1 ms (0.97x) |
| r5e_bench_fresh2_rep_cpu4 | cpu / 4 | False | diff_S2 | 0.469 | 1.50 | 123.1 | 156.1 (142.1 / 328.6) | 99.9 | 54.2 | 1.3 | 6.6 | 245.2 | 0.76x [0.64, 0.88] | 144.8 ms (0.13x) | 80.5 ms (0.14x) | 182.4 ms (0.21x) |
texts car_copy_range: r5e_bench_fresh2_rep_cpu4 vs r5e_bench_fresh2_rep_cpu1: 64/64 identical
texts diff_S1: r5e_bench_fresh2_rep_cpu4 vs r5e_bench_fresh2_rep_cpu1: 64/64 identical
texts diff_S2: r5e_bench_fresh2_rep_cpu4 vs r5e_bench_fresh2_rep_cpu1: 64/64 identical
verify r5e_bench_fresh2_rep_cpu1 car_copy_range vs eval_r5p_car_fresh2_copy_range_SNone.json: text 64/64 forwards 64/64 chunks 64/64
verify r5e_bench_fresh2_rep_cpu1 diff_S1 vs eval_r5_r5p_primary_fresh2_S1.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_rep_cpu1 diff_S2 vs eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_rep_cpu4 car_copy_range vs eval_r5p_car_fresh2_copy_range_SNone.json: text 64/64 forwards 64/64 chunks 64/64
verify r5e_bench_fresh2_rep_cpu4 diff_S1 vs eval_r5_r5p_primary_fresh2_S1.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_rep_cpu4 diff_S2 vs eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json: text 64/64 forwards 64/64
