| run | device / threads | compile | arm | exact | fwd/row | pos/row | decode ms/row (p50 / p90) | forward | grammar | expand | build | prefill | measured speedup vs AR [95% CI] | engine t1b/cpu | t2/wall_p10 | t4native/wall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r5e_bench_fresh2_cpu1 | cpu / 1 | False | car_copy_range | 0.688 | 5.52 | 14.8 | 139.9 (110.8 / 347.6) | 137.6 | 1.8 | 0.0 | 5.2 | 360.5 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| r5e_bench_fresh2_cpu1 | cpu / 1 | False | diff_S1 | 0.344 | 0.75 | 24.7 | 44.3 (40.2 / 86.4) | 32.2 | 11.3 | 0.0 | 7.4 | 365.0 | 3.16x [2.62, 3.68] | 28.9 ms (0.67x) | 16.3 ms (0.70x) | 39.1 ms (0.97x) |
| r5e_bench_fresh2_cpu1 | cpu / 1 | False | diff_S2 | 0.469 | 1.50 | 123.1 | 179.2 (150.8 / 334.7) | 120.2 | 54.7 | 1.6 | 8.0 | 355.4 | 0.78x [0.63, 0.93] | 144.8 ms (0.13x) | 80.5 ms (0.14x) | 182.4 ms (0.21x) |
| r5e_bench_fresh2_mps | mps / 4 | False | car_copy_range | 0.688 | 5.52 | 14.8 | 528.7 (429.1 / 1095.8) | 525.9 | 1.9 | 0.0 | 5.1 | 114.6 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| r5e_bench_fresh2_mps | mps / 4 | False | diff_S1 | 0.344 | 0.75 | 24.7 | 107.0 (95.2 / 155.5) | 69.0 | 36.2 | 0.0 | 7.2 | 120.3 | 4.94x [3.90, 6.11] | 28.9 ms (0.67x) | 16.3 ms (0.70x) | 39.1 ms (0.97x) |
| r5e_bench_fresh2_mps | mps / 4 | False | diff_S2 | 0.469 | 1.50 | 123.1 | 275.7 (233.6 / 436.5) | 143.8 | 125.7 | 1.9 | 7.2 | 117.8 | 1.92x [1.49, 2.43] | 144.8 ms (0.13x) | 80.5 ms (0.14x) | 182.4 ms (0.21x) |
| r5e_bench_fresh2_cpu4 | cpu / 4 | False | car_copy_range | 0.688 | 5.52 | 14.8 | 216.7 (139.3 / 518.6) | 214.4 | 1.8 | 0.0 | 4.8 | 618.8 | – | 19.5 ms | 11.4 ms | 37.8 ms |
| r5e_bench_fresh2_cpu4 | cpu / 4 | False | diff_S1 | 0.344 | 0.75 | 24.7 | 99.9 (70.5 / 259.9) | 61.5 | 34.3 | 0.0 | 11.9 | 623.4 | 2.17x [1.70, 2.67] | 28.9 ms (0.67x) | 16.3 ms (0.70x) | 39.1 ms (0.97x) |
| r5e_bench_fresh2_cpu4 | cpu / 4 | False | diff_S2 | 0.469 | 1.50 | 123.1 | 406.5 (302.2 / 1026.9) | 237.8 | 157.1 | 2.8 | 9.6 | 614.8 | 0.53x [0.43, 0.64] | 144.8 ms (0.13x) | 80.5 ms (0.14x) | 182.4 ms (0.21x) |
texts car_copy_range: r5e_bench_fresh2_mps vs r5e_bench_fresh2_cpu1: 64/64 identical
texts diff_S1: r5e_bench_fresh2_mps vs r5e_bench_fresh2_cpu1: 64/64 identical
texts diff_S2: r5e_bench_fresh2_mps vs r5e_bench_fresh2_cpu1: 64/64 identical
texts car_copy_range: r5e_bench_fresh2_cpu4 vs r5e_bench_fresh2_cpu1: 64/64 identical
texts diff_S1: r5e_bench_fresh2_cpu4 vs r5e_bench_fresh2_cpu1: 64/64 identical
texts diff_S2: r5e_bench_fresh2_cpu4 vs r5e_bench_fresh2_cpu1: 64/64 identical
verify r5e_bench_fresh2_cpu1 car_copy_range vs eval_r5p_car_fresh2_copy_range_SNone.json: text 64/64 forwards 64/64 chunks 64/64
verify r5e_bench_fresh2_cpu1 diff_S1 vs eval_r5_r5p_primary_fresh2_S1.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_cpu1 diff_S2 vs eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_mps car_copy_range vs eval_r5p_car_fresh2_copy_range_SNone.json: text 64/64 forwards 64/64 chunks 64/64
verify r5e_bench_fresh2_mps diff_S1 vs eval_r5_r5p_primary_fresh2_S1.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_mps diff_S2 vs eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_cpu4 car_copy_range vs eval_r5p_car_fresh2_copy_range_SNone.json: text 64/64 forwards 64/64 chunks 64/64
verify r5e_bench_fresh2_cpu4 diff_S1 vs eval_r5_r5p_primary_fresh2_S1.json: text 64/64 forwards 64/64
verify r5e_bench_fresh2_cpu4 diff_S2 vs eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json: text 64/64 forwards 64/64
