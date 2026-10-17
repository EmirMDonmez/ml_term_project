## Accuracy

### gold_env_suite (192 rows)

| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | positive (108) | parallel (12) | refusal-type (72) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | teacher 20L engine (2-bit, think+call, gated) | needle3 official | – | – | 0.839 (pre-gate 0.651) | 0.844 | – | 0.981 | 0.833 | 0.625 |
| 2 | AR cached | ar8 (r1, 500 st) | – | 20.82 | 0.615 | 0.708 | 0.000 | 0.843 | 0.750 | 0.250 |
| 2 | AR cached | r2_ar8 (2000 st) | – | 18.42 | 0.766 | 0.849 | 0.000 | 0.852 | 0.750 | 0.639 |
| 2 | AR cached | r2_ar8_s1000 (1000 st) | – | 19.35 | 0.724 | 0.802 | 0.000 | 0.861 | 0.750 | 0.514 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 2 | 1.08 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 4 | 1.77 | 0.047 | 0.276 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 8 | 3.22 | 0.052 | 0.266 | 0.000 | 0.093 | 0.000 | 0.000 |
| 2 | diffusion grammar | diff8_zero_masked (r1, 500 st) | 16 | 4.12 | 0.083 | 0.281 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 2 | 1.05 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 4 | 1.56 | 0.229 | 0.615 | 0.000 | 0.361 | 0.167 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 8 | 2.81 | 0.245 | 0.609 | 0.000 | 0.380 | 0.250 | 0.042 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 16 | 4.42 | 0.260 | 0.599 | 0.000 | 0.407 | 0.250 | 0.042 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 2 | 1.03 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 4 | 1.54 | 0.167 | 0.495 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 8 | 2.91 | 0.177 | 0.484 | 0.000 | 0.306 | 0.083 | 0.000 |
| 2 | diffusion grammar | r2_diff8_s1000 (1000 st) | 16 | 4.99 | 0.177 | 0.474 | 0.000 | 0.287 | 0.250 | 0.000 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 2 | 1.04 | 0.255 | 0.635 | 0.000 | 0.352 | 0.167 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 4 | 2.14 | 0.271 | 0.635 | 0.000 | 0.361 | 0.333 | 0.125 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 8 | 4.27 | 0.333 | 0.651 | 0.000 | 0.417 | 0.333 | 0.208 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 16 | 7.51 | 0.396 | 0.641 | 0.000 | 0.500 | 0.250 | 0.264 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 32 | 11.85 | 0.427 | 0.641 | 0.000 | 0.500 | 0.417 | 0.319 |
| 2 | diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 56 | 14.24 | 0.417 | 0.635 | 0.000 | 0.491 | 0.333 | 0.319 |
| 2 | diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.052 | 0.057 | 0.938 | 0.000 | 0.000 | 0.139 |
| 2 | diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.130 | 0.135 | 0.750 | 0.000 | 0.000 | 0.347 |
| 2 | diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.146 | 0.156 | 0.724 | 0.046 | 0.000 | 0.319 |
| 2 | diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.219 | 0.255 | 0.609 | 0.102 | 0.000 | 0.431 |
| 2 | diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.214 | 0.266 | 0.531 | 0.130 | 0.000 | 0.375 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.057 | 0.062 | 0.938 | 0.000 | 0.000 | 0.153 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.078 | 0.078 | 0.891 | 0.009 | 0.000 | 0.194 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.099 | 0.104 | 0.818 | 0.019 | 0.000 | 0.236 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.130 | 0.161 | 0.740 | 0.074 | 0.000 | 0.236 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.141 | 0.203 | 0.651 | 0.111 | 0.000 | 0.208 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | 0.271 | 0.000 | 0.083 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 2 | 1.95 | 0.078 | 0.271 | 0.000 | 0.139 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 4 | 3.10 | 0.078 | 0.271 | 0.000 | 0.139 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 8 | 4.48 | 0.083 | 0.271 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion skeleton | diff8_zero_masked (r1, 500 st) | 16 | 6.76 | 0.083 | 0.271 | 0.000 | 0.148 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.234 | 0.615 | 0.000 | 0.370 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.82 | 0.255 | 0.615 | 0.000 | 0.407 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 4 | 2.82 | 0.266 | 0.615 | 0.000 | 0.426 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 8 | 4.16 | 0.271 | 0.615 | 0.000 | 0.435 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 16 | 5.78 | 0.276 | 0.615 | 0.000 | 0.444 | 0.167 | 0.042 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.161 | 0.484 | 0.000 | 0.287 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 2 | 1.86 | 0.167 | 0.484 | 0.000 | 0.296 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 4 | 2.86 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 8 | 4.15 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8_s1000 (1000 st) | 16 | 5.46 | 0.177 | 0.484 | 0.000 | 0.315 | 0.000 | 0.000 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 1 | 1.00 | 0.250 | 0.599 | 0.000 | 0.389 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 2 | 1.78 | 0.250 | 0.599 | 0.000 | 0.389 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 4 | 2.79 | 0.260 | 0.599 | 0.000 | 0.407 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 8 | 3.97 | 0.260 | 0.599 | 0.000 | 0.407 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 16 | 5.09 | 0.266 | 0.599 | 0.000 | 0.417 | 0.000 | 0.083 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | 0.615 | 0.000 | 0.361 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 2 | 1.79 | 0.255 | 0.615 | 0.000 | 0.361 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 4 | 2.71 | 0.266 | 0.615 | 0.000 | 0.380 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 8 | 3.65 | 0.266 | 0.615 | 0.000 | 0.380 | 0.083 | 0.125 |
| 2 | diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 16 | 4.54 | 0.271 | 0.615 | 0.000 | 0.389 | 0.083 | 0.125 |
| 1 | AR (uncached batched) | ar8 (r1, 500 st) | – | – | 0.615 | 0.708 | 0.000 | 0.843 | 0.750 | 0.250 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 1 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 2 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 4 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 8 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 16 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none | diff8_zero_masked (r1, 500 st) | 32 | – | 0.120 | 0.172 | 0.750 | 0.213 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 2 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 4 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 1 | diffusion none+remask | diff8_zero_masked (r1, 500 st) | 8 | – | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |

### gold_droidcall (200 rows)

| round | arm | ckpt | budget S | fwd/row | exact | names | parse_fail | 1 call (154) | 2-4 calls (46) | target fits L=56 (149) |
|---|---|---|---|---|---|---|---|---|---|---|
| ref | teacher 20L engine (2-bit, think+call, gated) | needle3 official | – | – | 0.465 (pre-gate 0.500) | 0.635 | – | 0.565 | 0.130 | 0.597 |
| 2 | AR cached | ar8 (r1, 500 st) | – | 39.37 | 0.290 | 0.585 | 0.280 | 0.370 | 0.022 | 0.389 |
| 2 | AR cached | r2_ar8 (2000 st) | – | 35.81 | 0.190 | 0.465 | 0.280 | 0.240 | 0.022 | 0.255 |
| 2 | AR cached | r2_ar8_s1000 (1000 st) | – | 37.69 | 0.235 | 0.550 | 0.260 | 0.299 | 0.022 | 0.309 |
| 2 | AR cached (max_new 192) | r2_ar8 (2000 st) | – | 45.19 | 0.190 | 0.565 | 0.085 | 0.240 | 0.022 | 0.255 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 2 | 1.14 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 4 | 2.65 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 8 | 5.16 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion grammar | r2_diff8 (2000 st) | 16 | 8.34 | 0.115 | 0.745 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 2 | 2.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 4 | 4.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 8 | 8.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | diff8_zero_masked (r1, 500 st) | 16 | 16.00 | 0.000 | 0.000 | 0.995 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.000 | 0.000 | 0.950 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.000 | 0.000 | 0.930 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.000 | 0.000 | 0.865 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.000 | 0.015 | 0.755 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.000 | 0.000 | 0.995 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.000 | 0.000 | 0.980 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.000 | 0.010 | 0.930 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.000 | 0.025 | 0.870 | 0.000 | 0.000 | 0.000 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.80 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 4 | 3.33 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 8 | 6.04 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |
| 2 | diffusion skeleton | r2_diff8 (2000 st) | 16 | 10.34 | 0.115 | 0.740 | 0.000 | 0.130 | 0.065 | 0.154 |

## Speed (bench_speed.py, batch 1)

#### r2d_cpu_t1_8L: CPU, 1 thread(s), depth 8, P=584 prompt tokens, load avg at start [153, 124, 98]

prefill: CPU-time 355 ms, wall 1765 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 235 | 13.8 | 32 | 64 | 123 | 257 | 530 | 32.1 | 7.32 | 3.65 | 1.91 | 0.91 | 0.44 |
| 18 | wall | 1253 | 73.7 | 145 | 282 | 525 | 1125 | 2254 | 139.7 | 8.66 | 4.45 | 2.39 | 1.11 | 0.56 |
| 37 | cpu | 543 | 15.1 | 40 | 83 | 164 | 342 | 668 | 41.3 | 13.61 | 6.58 | 3.32 | 1.59 | 0.81 |
| 37 | wall | 1983 | 55.1 | 95 | 316 | 616 | 1245 | 2429 | 142.8 | 20.91 | 6.28 | 3.22 | 1.59 | 0.82 |
| 56 | cpu | 870 | 15.8 | 49 | 97 | 192 | 389 | 758 | 48.2 | 17.87 | 8.96 | 4.53 | 2.24 | 1.15 |
| 56 | wall | 2903 | 52.8 | 213 | 455 | 974 | 1744 | 3064 | 218.7 | 13.62 | 6.37 | 2.98 | 1.66 | 0.95 |

r2d_cpu_t1_8L as deployed (cpu): AR 18 tokens 235 ms vs diffusion block L_b=56: S=1 4.83x, S=2 2.42x, S=4 1.23x, S=8 0.60x, S=16 0.31x

r2d_cpu_t1_8L as deployed (wall): AR 18 tokens 1253 ms vs diffusion block L_b=56: S=1 5.88x, S=2 2.75x, S=4 1.29x, S=8 0.72x, S=16 0.41x

#### r2d_cpu_t2_8L: CPU, 2 thread(s), depth 8, P=584 prompt tokens, load avg at start [199, 213, 173]

prefill: CPU-time 598 ms, wall 1882 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 369 | 21.7 | 56 | 110 | 212 | 422 | 803 | 53.5 | 6.55 | 3.34 | 1.74 | 0.87 | 0.46 |
| 18 | wall | 1236 | 72.7 | 191 | 344 | 421 | 749 | 1593 | 132.3 | 6.46 | 3.60 | 2.93 | 1.65 | 0.78 |
| 37 | cpu | 826 | 22.9 | 73 | 144 | 306 | 622 | 1143 | 74.2 | 11.27 | 5.72 | 2.70 | 1.33 | 0.72 |
| 37 | wall | 1718 | 47.7 | 135 | 416 | 1400 | 2978 | 2894 | 249.2 | 12.71 | 4.13 | 1.23 | 0.58 | 0.59 |
| 56 | cpu | 1486 | 27.0 | 104 | 213 | 267 | 563 | 1000 | 82.1 | 14.27 | 6.96 | 5.57 | 2.64 | 1.49 |
| 56 | wall | 3426 | 62.3 | 347 | 526 | 241 | 606 | 872 | 160.0 | 9.88 | 6.52 | 14.24 | 5.65 | 3.93 |

r2d_cpu_t2_8L as deployed (cpu): AR 18 tokens 369 ms vs diffusion block L_b=56: S=1 3.54x, S=2 1.73x, S=4 1.38x, S=8 0.65x, S=16 0.37x

r2d_cpu_t2_8L as deployed (wall): AR 18 tokens 1236 ms vs diffusion block L_b=56: S=1 3.57x, S=2 2.35x, S=4 5.14x, S=8 2.04x, S=16 1.42x

#### r2d_cpu_t1_20L: CPU, 1 thread(s), depth 20, P=584 prompt tokens, load avg at start [83, 127, 145]

prefill: CPU-time 829 ms, wall 1781 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 589 | 34.7 | 77 | 162 | 340 | 658 | 1263 | 81.0 | 7.61 | 3.63 | 1.73 | 0.90 | 0.47 |
| 18 | wall | 948 | 55.8 | 242 | 408 | 916 | 1065 | 1829 | 184.4 | 3.92 | 2.32 | 1.03 | 0.89 | 0.52 |
| 37 | cpu | 1469 | 40.8 | 110 | 181 | 389 | 797 | 1643 | 100.0 | 13.37 | 8.13 | 3.78 | 1.84 | 0.89 |
| 37 | wall | 4019 | 111.6 | 273 | 375 | 1231 | 2229 | 3597 | 254.4 | 14.69 | 10.71 | 3.27 | 1.80 | 1.12 |
| 56 | cpu | 2288 | 41.6 | 108 | 218 | 490 | 1202 | 2449 | 128.5 | 21.19 | 10.50 | 4.67 | 1.90 | 0.93 |
| 56 | wall | 2386 | 43.4 | 107 | 221 | 494 | 2730 | 5510 | 205.4 | 22.20 | 10.80 | 4.83 | 0.87 | 0.43 |

r2d_cpu_t1_20L as deployed (cpu): AR 18 tokens 589 ms vs diffusion block L_b=56: S=1 5.46x, S=2 2.70x, S=4 1.20x, S=8 0.49x, S=16 0.24x

r2d_cpu_t1_20L as deployed (wall): AR 18 tokens 948 ms vs diffusion block L_b=56: S=1 8.82x, S=2 4.29x, S=4 1.92x, S=8 0.35x, S=16 0.17x

#### r2d_cpu_t2_20L: CPU, 2 thread(s), depth 20, P=584 prompt tokens, load avg at start [114, 87, 101]

prefill: CPU-time 1760 ms, wall 4665 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 914 | 53.7 | 127 | 253 | 503 | 1033 | 1874 | 125.2 | 7.17 | 3.61 | 1.82 | 0.88 | 0.49 |
| 18 | wall | 2408 | 141.7 | 273 | 673 | 1590 | 2845 | 3035 | 310.4 | 8.84 | 3.58 | 1.51 | 0.85 | 0.79 |
| 37 | cpu | 1900 | 52.8 | 139 | 300 | 663 | 1312 | 2500 | 155.0 | 13.65 | 6.34 | 2.87 | 1.45 | 0.76 |
| 37 | wall | 3075 | 85.4 | 235 | 455 | 1835 | 3477 | 6221 | 348.9 | 13.10 | 6.76 | 1.68 | 0.88 | 0.49 |
| 56 | cpu | 2298 | 41.8 | 132 | 288 | 809 | 1127 | 2499 | 155.1 | 17.41 | 7.98 | 2.84 | 2.04 | 0.92 |
| 56 | wall | 4287 | 77.9 | 415 | 753 | 1850 | 2101 | 8474 | 409.2 | 10.34 | 5.69 | 2.32 | 2.04 | 0.51 |

r2d_cpu_t2_20L as deployed (cpu): AR 18 tokens 914 ms vs diffusion block L_b=56: S=1 6.92x, S=2 3.17x, S=4 1.13x, S=8 0.81x, S=16 0.37x

r2d_cpu_t2_20L as deployed (wall): AR 18 tokens 2408 ms vs diffusion block L_b=56: S=1 5.81x, S=2 3.20x, S=4 1.30x, S=8 1.15x, S=16 0.28x

#### r2d_cpu_t1_8L_rep: CPU, 1 thread(s), depth 8, P=584 prompt tokens, load avg at start [77, 64, 70]

prefill: CPU-time 406 ms, wall 1382 ms

| block L | clock | AR decode L tok (ms) | AR ms/fwd | diff S=1 (ms) | diff S=2 (ms) | diff S=4 (ms) | diff S=8 (ms) | diff S=16 (ms) | diff ms/step | speedup S=1 | speedup S=2 | speedup S=4 | speedup S=8 | speedup S=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18 | cpu | 300 | 17.7 | 38 | 72 | 160 | 324 | 701 | 39.7 | 7.90 | 4.16 | 1.88 | 0.93 | 0.43 |
| 18 | wall | 1131 | 66.6 | 116 | 179 | 455 | 811 | 1028 | 97.0 | 9.71 | 6.33 | 2.49 | 1.40 | 1.10 |
| 37 | cpu | 619 | 17.2 | 54 | 97 | 183 | 399 | 903 | 50.9 | 11.50 | 6.36 | 3.38 | 1.55 | 0.68 |
| 37 | wall | 1659 | 46.1 | 118 | 214 | 479 | 966 | 2053 | 118.8 | 14.06 | 7.74 | 3.47 | 1.72 | 0.81 |
| 56 | cpu | 806 | 14.7 | 42 | 81 | 180 | 344 | 731 | 43.3 | 19.05 | 9.93 | 4.48 | 2.35 | 1.10 |
| 56 | wall | 985 | 17.9 | 48 | 84 | 197 | 372 | 860 | 47.9 | 20.69 | 11.71 | 5.00 | 2.65 | 1.15 |

r2d_cpu_t1_8L_rep as deployed (cpu): AR 18 tokens 300 ms vs diffusion block L_b=56: S=1 7.10x, S=2 3.70x, S=4 1.67x, S=8 0.87x, S=16 0.41x

r2d_cpu_t1_8L_rep as deployed (wall): AR 18 tokens 1131 ms vs diffusion block L_b=56: S=1 23.76x, S=2 13.45x, S=4 5.74x, S=8 3.04x, S=16 1.32x

## Roofline (engine tps)

| tps source | R_p | R_d | R_p/R_d | L | L_b | S=1 | S=2 | S=4 | S=8 | S=16 | vs AR+jump-forward S=1 | S=2 | S=4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| env_suite_median | 740 | 273 | 2.72 | 18 | 18 | 2.72 | 1.36 | 0.68 | 0.34 | 0.17 | 1.62 | 0.81 | 0.41 |
| env_suite_median | 740 | 273 | 2.72 | 37 | 37 | 2.72 | 1.36 | 0.68 | 0.34 | 0.17 | 1.62 | 0.81 | 0.41 |
| env_suite_median | 740 | 273 | 2.72 | 18 | 56 | 0.87 | 0.44 | 0.22 | 0.11 | 0.05 | 0.52 | 0.26 | 0.13 |
| env_suite_median | 740 | 273 | 2.72 | 37 | 56 | 1.79 | 0.90 | 0.45 | 0.22 | 0.11 | 1.07 | 0.54 | 0.27 |
| droidcall_median | 1148 | 336 | 3.42 | 18 | 18 | 3.42 | 1.71 | 0.85 | 0.43 | 0.21 | 1.88 | 0.94 | 0.47 |
| droidcall_median | 1148 | 336 | 3.42 | 37 | 37 | 3.42 | 1.71 | 0.85 | 0.43 | 0.21 | 1.88 | 0.94 | 0.47 |
| droidcall_median | 1148 | 336 | 3.42 | 18 | 56 | 1.10 | 0.55 | 0.27 | 0.14 | 0.07 | 0.60 | 0.30 | 0.15 |
| droidcall_median | 1148 | 336 | 3.42 | 37 | 56 | 2.26 | 1.13 | 0.56 | 0.28 | 0.14 | 1.24 | 0.62 | 0.31 |
| smart_home32_mean | 1444 | 482 | 2.99 | 18 | 18 | 2.99 | 1.50 | 0.75 | 0.37 | 0.19 | 1.72 | 0.86 | 0.43 |
| smart_home32_mean | 1444 | 482 | 2.99 | 37 | 37 | 2.99 | 1.50 | 0.75 | 0.37 | 0.19 | 1.72 | 0.86 | 0.43 |
| smart_home32_mean | 1444 | 482 | 2.99 | 18 | 56 | 0.96 | 0.48 | 0.24 | 0.12 | 0.06 | 0.55 | 0.28 | 0.14 |
| smart_home32_mean | 1444 | 482 | 2.99 | 37 | 56 | 1.98 | 0.99 | 0.49 | 0.25 | 0.12 | 1.14 | 0.57 | 0.28 |

## Operating points on gold_env_suite (AR control r2_ar8 cached: exact 0.766; 90% threshold 0.689)

| arm | ckpt | budget S | fwd/row | exact | >= 90% AR? | decode ms (port, 1 thr CPU-time model) | speedup vs AR control (port) | decode ms (roofline) | speedup vs AR control (roofline) |
|---|---|---|---|---|---|---|---|---|---|
| AR cached | ar8 (r1, 500 st) | – | 20.82 | 0.615 | no | 274 | 0.88 | 72.7 | 0.88 |
| AR cached | r2_ar8 (2000 st) | – | 18.42 | 0.766 | yes | 241 | 1.00 | 63.9 | 1.00 |
| AR cached | r2_ar8_s1000 (1000 st) | – | 19.35 | 0.724 | yes | 254 | 0.95 | 67.3 | 0.95 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 2 | 1.08 | 0.047 | no | 52 | 4.63 | 81.5 | 0.78 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 4 | 1.77 | 0.047 | no | 85 | 2.83 | 133.5 | 0.48 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 8 | 3.22 | 0.052 | no | 155 | 1.55 | 243.4 | 0.26 |
| diffusion grammar | diff8_zero_masked (r1, 500 st) | 16 | 4.12 | 0.083 | no | 199 | 1.21 | 311.6 | 0.21 |
| diffusion grammar | r2_diff8 (2000 st) | 1 | 1.00 | 0.229 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | r2_diff8 (2000 st) | 2 | 1.05 | 0.229 | no | 50 | 4.77 | 79.2 | 0.81 |
| diffusion grammar | r2_diff8 (2000 st) | 4 | 1.56 | 0.229 | no | 75 | 3.21 | 117.8 | 0.54 |
| diffusion grammar | r2_diff8 (2000 st) | 8 | 2.81 | 0.245 | no | 135 | 1.78 | 212.3 | 0.30 |
| diffusion grammar | r2_diff8 (2000 st) | 16 | 4.42 | 0.260 | no | 213 | 1.13 | 334.0 | 0.19 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.167 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 2 | 1.03 | 0.167 | no | 49 | 4.87 | 77.6 | 0.82 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 4 | 1.54 | 0.167 | no | 74 | 3.25 | 116.2 | 0.55 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 8 | 2.91 | 0.177 | no | 140 | 1.72 | 220.2 | 0.29 |
| diffusion grammar | r2_diff8_s1000 (1000 st) | 16 | 4.99 | 0.177 | no | 241 | 1.00 | 377.3 | 0.17 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 2 | 1.04 | 0.255 | no | 50 | 4.82 | 78.4 | 0.81 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 4 | 2.14 | 0.271 | no | 103 | 2.34 | 161.5 | 0.40 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 8 | 4.27 | 0.333 | no | 206 | 1.17 | 323.0 | 0.20 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 16 | 7.51 | 0.396 | no | 362 | 0.66 | 568.0 | 0.11 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 32 | 11.85 | 0.427 | no | 571 | 0.42 | 896.1 | 0.07 |
| diffusion grammar (no EOS/PAD deferral) | r2_diff8 (2000 st) | 56 | 14.24 | 0.417 | no | 687 | 0.35 | 1077.3 | 0.06 |
| diffusion none | r2_diff8 (2000 st) | 1 | 1.00 | 0.052 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion none | r2_diff8 (2000 st) | 2 | 2.00 | 0.130 | no | 96 | 2.50 | 151.2 | 0.42 |
| diffusion none | r2_diff8 (2000 st) | 4 | 4.00 | 0.146 | no | 193 | 1.25 | 302.5 | 0.21 |
| diffusion none | r2_diff8 (2000 st) | 8 | 8.00 | 0.219 | no | 386 | 0.62 | 605.0 | 0.11 |
| diffusion none | r2_diff8 (2000 st) | 16 | 16.00 | 0.214 | no | 771 | 0.31 | 1210.0 | 0.05 |
| diffusion none | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.057 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion none | r2_diff8_s1000 (1000 st) | 2 | 2.00 | 0.078 | no | 96 | 2.50 | 151.2 | 0.42 |
| diffusion none | r2_diff8_s1000 (1000 st) | 4 | 4.00 | 0.099 | no | 193 | 1.25 | 302.5 | 0.21 |
| diffusion none | r2_diff8_s1000 (1000 st) | 8 | 8.00 | 0.130 | no | 386 | 0.62 | 605.0 | 0.11 |
| diffusion none | r2_diff8_s1000 (1000 st) | 16 | 16.00 | 0.141 | no | 771 | 0.31 | 1210.0 | 0.05 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 1 | 1.00 | 0.047 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 2 | 1.95 | 0.078 | no | 94 | 2.56 | 147.3 | 0.43 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 4 | 3.10 | 0.078 | no | 149 | 1.61 | 234.4 | 0.27 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 8 | 4.48 | 0.083 | no | 216 | 1.11 | 339.1 | 0.19 |
| diffusion skeleton | diff8_zero_masked (r1, 500 st) | 16 | 6.76 | 0.083 | no | 326 | 0.74 | 511.3 | 0.12 |
| diffusion skeleton | r2_diff8 (2000 st) | 1 | 1.00 | 0.234 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | r2_diff8 (2000 st) | 2 | 1.82 | 0.255 | no | 88 | 2.74 | 137.9 | 0.46 |
| diffusion skeleton | r2_diff8 (2000 st) | 4 | 2.82 | 0.266 | no | 136 | 1.77 | 213.5 | 0.30 |
| diffusion skeleton | r2_diff8 (2000 st) | 8 | 4.16 | 0.271 | no | 201 | 1.20 | 314.7 | 0.20 |
| diffusion skeleton | r2_diff8 (2000 st) | 16 | 5.78 | 0.276 | no | 279 | 0.86 | 437.2 | 0.15 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 1 | 1.00 | 0.161 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 2 | 1.86 | 0.167 | no | 90 | 2.68 | 141.0 | 0.45 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 4 | 2.86 | 0.177 | no | 138 | 1.75 | 216.2 | 0.30 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 8 | 4.15 | 0.177 | no | 200 | 1.20 | 313.9 | 0.20 |
| diffusion skeleton | r2_diff8_s1000 (1000 st) | 16 | 5.46 | 0.177 | no | 263 | 0.91 | 413.2 | 0.15 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 1 | 1.00 | 0.250 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 2 | 1.78 | 0.250 | no | 86 | 2.80 | 134.7 | 0.47 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 4 | 2.79 | 0.260 | no | 134 | 1.79 | 210.7 | 0.30 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 8 | 3.97 | 0.260 | no | 192 | 1.26 | 300.5 | 0.21 |
| diffusion skeleton (plan=joint) | r2_diff8 (2000 st) | 16 | 5.09 | 0.266 | no | 245 | 0.98 | 384.8 | 0.17 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 1 | 1.00 | 0.255 | no | 48 | 4.99 | 75.6 | 0.84 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 2 | 1.79 | 0.255 | no | 86 | 2.80 | 135.1 | 0.47 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 4 | 2.71 | 0.266 | no | 131 | 1.84 | 205.2 | 0.31 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 8 | 3.65 | 0.266 | no | 176 | 1.37 | 276.1 | 0.23 |
| diffusion skeleton (plan=local) | r2_diff8 (2000 st) | 16 | 4.54 | 0.271 | no | 219 | 1.10 | 343.5 | 0.19 |

verdict: {"kind": "r2d_verdict", "ar_control_exact": 0.765625, "threshold": 0.6890625, "smallest_S_meeting_threshold": null, "best_diffusion": {"arm": "diffusion grammar (no EOS/PAD deferral)", "ckpt": "r2_diff8 (2000 st)", "budget": 32, "forwards_row_mean": 11.848958333333334, "exact": 0.4270833333333333, "decode_ms_measured_model": 571.3100415038987, "decode_ms_roofline": 896.0724735539051}, "best_diffusion_fraction_of_ar": 0.5578231292517006, "c_ar_ms_per_fwd_port": 13.824411764705815, "c_diff_ms_per_step_port": {"18": 32.07114375000022, "37": 41.30068124999884, "56": 48.21605624999936}}

## Constrained-decoder bookkeeping (Python, CPU 1 thread)

```
{
 "skeleton_S0": {
  "rows": 24,
  "total_cpu_s": 12.267123999999999,
  "forward_cpu_s": 10.198263000000004,
  "forwards": 24,
  "bookkeeping_cpu_s": 2.0688609999999947,
  "bookkeeping_ms_per_row": 86.20254166666645,
  "forward_ms_per_forward_uncached": 424.9276250000002
 },
 "skeleton_S3": {
  "rows": 24,
  "total_cpu_s": 32.390576,
  "forward_cpu_s": 29.348578000000007,
  "forwards": 68,
  "bookkeeping_cpu_s": 3.041997999999996,
  "bookkeeping_ms_per_row": 126.7499166666665,
  "forward_ms_per_forward_uncached": 431.59673529411776
 },
 "grammar_S1": {
  "rows": 24,
  "total_cpu_s": 11.968898000000003,
  "forward_cpu_s": 10.091564999999974,
  "forwards": 24,
  "bookkeeping_cpu_s": 1.8773330000000286,
  "bookkeeping_ms_per_row": 78.22220833333452,
  "forward_ms_per_forward_uncached": 420.481874999999
 },
 "grammar_S4": {
  "rows": 24,
  "total_cpu_s": 17.381766999999996,
  "forward_cpu_s": 15.36349400000001,
  "forwards": 34,
  "bookkeeping_cpu_s": 2.0182729999999864,
  "bookkeeping_ms_per_row": 84.09470833333278,
  "forward_ms_per_forward_uncached": 451.86747058823556
 }
}
```
