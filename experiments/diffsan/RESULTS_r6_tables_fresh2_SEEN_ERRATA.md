# Round 6 tables (tag r6s2)

Files: m2=eval_r6_r6s2_m2.json, m3=eval_r6_r6s2_m3.json, m2p=eval_r6_r6s2_m2p.json, m2ptr=eval_r6_r6s2_m2ptr.json, m2lang=eval_r6_r6s2_m2lang.json, m3pruned=eval_r6_r6s2_m3pruned.json, cross=eval_r6_r6s2_cross.json, os_ar6=eval_r6_r6s2_os_ar6.json, os_r2_ar8=eval_r6_r6s2_os_r2_ar8.json, os_m1=eval_r6_r6fix2_os_m1.json, osw_m1=eval_r6_r6fix2_osw_m1.json, os_m2=eval_r6_r6fix2_os_m2.json, osw_m2=eval_r6_r6fix2_osw_m2.json, os_m2p=eval_r6_r6s2_os_m2p.json, os_m3=eval_r6_r6s2_os_m3.json, fact_m1_fill=eval_r6_r6fix2_fact_m1_fill.json, fact_m1_m2ptr=eval_r6_r6s2_fact_m1_m2ptr.json, fact_m1_m3=eval_r6_r6s2_fact_m1_m3.json, fact_m2_fill=eval_r6_r6s2_fact_m2_fill.json, fact_m2_m2ptr=eval_r6_r6s2_fact_m2_m2ptr.json, fact_m2_m3=eval_r6_r6s2_fact_m2_m3.json, fact_m2ptr_fill=eval_r6_r6s2_fact_m2ptr_fill.json, fact_m2ptr_m2ptr=eval_r6_r6s2_fact_m2ptr_m2ptr.json, fact_m2ptr_m3=eval_r6_r6s2_fact_m2ptr_m3.json, fact_m3_fill=eval_r6_r6s2_fact_m3_fill.json, fact_m3_m2ptr=eval_r6_r6s2_fact_m3_m2ptr.json, fact_m3_m3=eval_r6_r6s2_fact_m3_m3.json, fact_gold_fill=eval_r6_r6fix2_fact_gold_fill.json, fact_gold_m2ptr=eval_r6_r6s2_fact_gold_m2ptr.json, fact_gold_m3=eval_r6_r6s2_fact_gold_m3.json, ar6=eval_r6s2_ar6_fresh2_copy_range_SNone.json, r2_ar8=eval_r5p_car_fresh2_copy_range_SNone.json, m1_S1=eval_r5_r5p_primary_fresh2_S1.json, m1_S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json, ar6_copy_appear=eval_r6s2_ar6_fresh2_copy_appear_SNone.json, ar6_copy_range_vr=eval_r6s2_ar6_fresh2_copy_range+vr_SNone.json, osw_ar6=eval_r6_r6fix2_osw_ar6.json, osws_m2=eval_r6_r6fix2_osws_m2.json, osw_m2p=eval_r6_r6fix2_osw_m2p.json

## Primary (all rows)
| arm | n | exact [95% CI] | / AR6 [CI] | / r2_ar8 | struct_acc | fwd/row |
|---|---|---|---|---|---|---|
| ar6 | 300 | 0.603 [0.547, 0.660] | 1.000 [1.000, 1.000] | 0.984 | 0.707 | 6.073 |
| r2_ar8 | 300 | 0.613 [0.557, 0.670] | 1.017 [0.973, 1.063] | 1.000 | 0.723 | 5.723 |
| m1_S1 | 300 | 0.330 [0.277, 0.383] | 0.547 [0.469, 0.626] | 0.538 | 0.557 | 0.773 |
| m1_S2 | 300 | 0.380 [0.327, 0.433] | 0.630 [0.548, 0.714] | 0.620 | 0.580 | 1.547 |
| m2 | 300 | 0.397 [0.343, 0.450] | 0.657 [0.575, 0.741] | 0.647 | 0.640 | 0.607 |
| m3 | 300 | 0.560 [0.503, 0.617] | 0.928 [0.846, 1.017] | 0.913 | 0.743 | 0.000 |
| m2p | 300 | 0.443 [0.387, 0.500] | 0.735 [0.650, 0.822] | 0.723 | 0.640 | 0.000 |
| m2ptr | 300 | 0.460 [0.403, 0.513] | 0.762 [0.675, 0.855] | 0.750 | 0.657 | 0.000 |
| m2lang | 300 | 0.403 [0.350, 0.460] | 0.669 [0.587, 0.753] | 0.658 | 0.640 | 0.523 |
| m3pruned | 300 | 0.577 [0.520, 0.633] | 0.956 [0.870, 1.048] | 0.940 | 0.763 | 0.000 |
| cross | 300 | 0.483 [0.427, 0.540] | 0.801 [0.719, 0.887] | 0.788 | 0.743 | 0.513 |

## H6a / H6b (point verdicts, D1 comparator)
Comparator (D1, stronger AR on this split): **r2_ar8**

| H | model | exact | AR | bar 0.9 x AR | ratio [CI] | paired diff [CI] | noninf p | Holm | McNemar p | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| H6a | m2 | 0.397 | 0.613 | 0.552 | 0.647 [0.565, 0.730] | -0.217 [-0.277, -0.160] | 1.0000 | 1.0000 | 3.41e-12 | **FAIL** |
| H6b | m3 | 0.560 | 0.613 | 0.552 | 0.913 [0.836, 0.995] | -0.053 [-0.103, -0.003] | 0.3742 | 0.7484 | 2.79e-02 | **PASS** |

## H6c (three-way rule)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H6c-1 struct AR6 - M1-S2 >= 0.10 | 300 | 0.707 | 0.580 | +0.127 | [0.073, 0.183] | +0.10 (diff) | **holds** |
| H6c-2 struct M2 - AR6 >= -0.05 | 300 | 0.640 | 0.707 | -0.067 | [-0.123, -0.010] | -0.05 (diff) | **inconclusive** |
| H6c-2 struct M3 - AR6 >= -0.05 | 300 | 0.743 | 0.707 | +0.037 | [-0.007, 0.080] | -0.05 (diff) | **holds** |
| H6c-3 M2|OSW >= 0.9 x AR6|OS | 178 | 0.753 | 0.764 | +0.985 | [0.899, 1.078] | +0.90 (ratio) | **holds** |
| H6c-3w M2|OS >= 0.9 x AR6|OS | 178 | 0.449 | 0.764 | +0.588 | [0.500, 0.679] | +0.90 (ratio) | **fails** |
| H6c-4 M3|OS >= 0.9 x AR6|OS on OS & M3-reachable | 170 | 0.618 | 0.788 | +0.784 | [0.695, 0.871] | +0.90 (ratio) | **fails** |
| H6c-5 M2P - M2 >= 0.05 (width head + fill vs pointer) | 300 | 0.443 | 0.397 | +0.047 | [0.010, 0.083] | +0.05 (diff) | **inconclusive** |

## Referenced secondaries (explicit bars)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| m2p >= 0.9 x AR6 | 300 | 0.443 | 0.603 | +0.735 | [0.650, 0.822] | +0.90 (ratio) | **fails** |
| cross >= 0.9 x AR6 | 300 | 0.483 | 0.603 | +0.801 | [0.719, 0.887] | +0.90 (ratio) | **fails** |
| m2ptr >= 0.9 x AR6 | 300 | 0.460 | 0.603 | +0.762 | [0.675, 0.855] | +0.90 (ratio) | **fails** |
| M3|OS >= 0.9 x AR6|OS (full OS subset) | 178 | 0.590 | 0.764 | +0.772 | [0.683, 0.862] | +0.90 (ratio) | **fails** |

## Decision table
- **M2**: inconclusive -- inconclusive (first undecided row ('holds', 'holds', 'fails') rests on an inconclusive/missing cell ('inconclusive', 'holds', 'fails')) 
- **M3**: fill -- Structure was fixable; the value fill is the remaining cause. (row ('holds', 'fails', 'any')) M3 has no width decision: the H6c-3w column is not applicable (rows 1 and 2 coincide).

## Post hoc, not pre-registered (errata 2026-11-26)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H6c-3 at equal information: M2|OSW >= 0.9 x AR6|OSW (AR copy spans at gold width) | 178 | 0.753 | 0.848 | +0.887 | [0.815, 0.959] | +0.90 (ratio) | **inconclusive** |
| M2 fill, gold widths for string slots only >= 0.9 x AR6|OS | 178 | 0.685 | 0.764 | +0.897 | [0.806, 0.992] | +0.90 (ratio) | **inconclusive** |
| M2P|OS - M2|OS >= 0.05 (pointer vs width head + fill, gold structure) | 178 | 0.539 | 0.449 | +0.090 | [0.017, 0.163] | +0.05 (diff) | **holds** |
| M2P|OSW - M2|OSW >= 0.05 (pointer vs fill, both at gold widths) | 178 | 0.781 | 0.753 | +0.028 | [-0.051, 0.107] | +0.05 (diff) | **inconclusive** |
| M2P|OSW >= 0.9 x AR6|OSW | 178 | 0.781 | 0.848 | +0.921 | [0.847, 1.000] | +0.90 (ratio) | **inconclusive** |

## Decomposition
(refusal ok / false ref / false call: a failed render, the 'parse fail' column of a head arm, is a CALL decision here; AR / M1 truncations stay 'no call'.)
| arm | n | exact | parse fail | refusal-vs-call | tool names | #calls/keys | value wrong | refusal ok / false ref / false call | struct_acc | value acc given struct | str anatomy | excess call-row errors vs AR6 (struct, value) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar6 | 300 | 181 | 0 | 66 | 18 | 4 | 31 | 234 / 23 / 43 | 0.707 | 0.780 | {'str_other': 12, 'str_trunc': 8, 'str_longer': 12, 'num_or_other': 1} | +0, +0 |
| r2_ar8 | 300 | 184 | 0 | 65 | 16 | 2 | 33 | 235 / 23 / 42 | 0.723 | 0.772 | {'str_other': 15, 'str_trunc': 13, 'str_longer': 6, 'num_or_other': 2} | -4, +2 |
| m1_S1 | 300 | 99 | 0 | 70 | 41 | 22 | 68 | 230 / 26 / 44 | 0.557 | 0.299 | {'str_other': 40, 'str_longer': 15, 'num_or_other': 16, 'str_trunc': 19} | +44, +37 |
| m1_S2 | 300 | 114 | 0 | 68 | 34 | 24 | 60 | 232 / 24 / 44 | 0.580 | 0.423 | {'str_other': 31, 'str_longer': 14, 'num_or_other': 12, 'str_trunc': 22} | +37, +29 |
| m2 | 300 | 119 | 0 | 67 | 32 | 9 | 73 | 233 / 20 / 47 | 0.640 | 0.416 | {'str_other': 59, 'str_longer': 21, 'str_trunc': 22, 'num_or_other': 10} | +16, +42 |
| m3 | 300 | 168 | 10 | 58 | 7 | 2 | 55 | 235 / 30 / 35 | 0.743 | 0.618 | {'str_other': 30, 'str_trunc': 22, 'str_longer': 14, 'num_or_other': 1} | -3, +24 |
| m2p | 300 | 133 | 12 | 60 | 27 | 9 | 59 | 233 / 20 / 47 | 0.640 | 0.528 | {'str_other': 36, 'str_trunc': 21, 'str_longer': 17, 'num_or_other': 1} | +16, +28 |
| m2ptr | 300 | 138 | 13 | 59 | 18 | 13 | 59 | 232 / 23 / 45 | 0.657 | 0.539 | {'str_other': 32, 'str_trunc': 20, 'str_longer': 17, 'num_or_other': 2} | +13, +28 |
| m2lang | 300 | 121 | 12 | 60 | 27 | 9 | 71 | 233 / 20 / 47 | 0.640 | 0.432 | {'str_other': 59, 'str_longer': 21, 'str_trunc': 22, 'num_or_other': 1} | +16, +40 |
| m3pruned | 300 | 173 | 0 | 61 | 8 | 2 | 56 | 239 / 31 / 30 | 0.763 | 0.614 | {'str_other': 31, 'str_trunc': 22, 'str_longer': 14, 'num_or_other': 1} | -4, +25 |
| cross | 300 | 145 | 0 | 65 | 9 | 3 | 78 | 235 / 30 / 35 | 0.743 | 0.458 | {'str_other': 67, 'num_or_other': 13, 'str_longer': 18, 'str_trunc': 22} | -3, +47 |
| os_ar6 | 178 | 136 | 0 | 0 | 0 | 0 | 42 | 178 / 0 / 0 | 1.000 | 0.764 | {'str_other': 16, 'num_or_other': 4, 'str_trunc': 9, 'str_longer': 17} | - |
| os_r2_ar8 | 178 | 136 | 0 | 0 | 0 | 0 | 42 | 178 / 0 / 0 | 1.000 | 0.764 | {'str_other': 19, 'num_or_other': 4, 'str_trunc': 15, 'str_longer': 7} | - |
| os_m1 | 178 | 48 | 28 | 0 | 0 | 0 | 102 | 178 / 0 / 0 | 1.000 | 0.270 | {'str_other': 67, 'num_or_other': 33, 'str_longer': 22, 'str_trunc': 14} | - |
| osw_m1 | 178 | 104 | 0 | 0 | 0 | 0 | 74 | 178 / 0 / 0 | 1.000 | 0.584 | {'str_other': 61, 'num_or_other': 24, 'str_longer': 4} | - |
| os_m2 | 178 | 80 | 0 | 0 | 0 | 0 | 98 | 178 / 0 / 0 | 1.000 | 0.449 | {'str_other': 67, 'num_or_other': 20, 'str_longer': 25, 'str_trunc': 26} | - |
| osw_m2 | 178 | 134 | 0 | 0 | 0 | 0 | 44 | 178 / 0 / 0 | 1.000 | 0.753 | {'str_other': 28, 'num_or_other': 13, 'str_longer': 6} | - |
| os_m2p | 178 | 96 | 1 | 0 | 0 | 0 | 81 | 178 / 0 / 0 | 1.000 | 0.539 | {'str_other': 53, 'str_trunc': 30, 'str_longer': 19, 'num_or_other': 3} | - |
| os_m3 | 178 | 105 | 1 | 0 | 0 | 0 | 72 | 178 / 0 / 0 | 1.000 | 0.590 | {'str_other': 39, 'str_longer': 19, 'str_trunc': 26, 'num_or_other': 2} | - |
| osw_ar6 | 178 | 151 | 0 | 0 | 0 | 0 | 27 | 178 / 0 / 0 | 1.000 | 0.848 | {'str_other': 20, 'num_or_other': 4, 'str_longer': 2, 'str_trunc': 2} | - |
| osws_m2 | 178 | 122 | 0 | 0 | 0 | 0 | 56 | 178 / 0 / 0 | 1.000 | 0.685 | {'str_other': 36, 'num_or_other': 20, 'str_longer': 6} | - |
| osw_m2p | 178 | 139 | 1 | 0 | 0 | 0 | 38 | 178 / 0 / 0 | 1.000 | 0.781 | {'str_other': 37, 'str_longer': 3, 'num_or_other': 2} | - |

## Oracle structure (OS subset)
| arm | n | exact | / AR6\|OS [CI] | n (OS & M3-reachable) | exact there |
|---|---|---|---|---|---|
| os_ar6 | 178 | 0.764 | 1.000 [1.000, 1.000] | 170 | 0.788 |
| os_r2_ar8 | 178 | 0.764 | 1.000 [0.951, 1.052] | 170 | 0.788 |
| os_m1 | 178 | 0.270 | 0.353 [0.274, 0.438] | 170 | 0.282 |
| osw_m1 | 178 | 0.584 | 0.765 [0.669, 0.863] | 170 | 0.606 |
| os_m2 | 178 | 0.449 | 0.588 [0.500, 0.679] | 170 | 0.471 |
| osw_m2 | 178 | 0.753 | 0.985 [0.899, 1.078] | 170 | 0.788 |
| os_m2p | 178 | 0.539 | 0.706 [0.615, 0.797] | 170 | 0.565 |
| os_m3 | 178 | 0.590 | 0.772 [0.683, 0.862] | 170 | 0.618 |
| osw_ar6 | 178 | 0.848 | 1.110 [1.056, 1.173] | 170 | 0.876 |
| osws_m2 | 178 | 0.685 | 0.897 [0.806, 0.992] | 170 | 0.718 |
| osw_m2p | 178 | 0.781 | 1.022 [0.930, 1.123] | 170 | 0.818 |

## Factorial (gold structure row: OS subset)
| structure \ filler | fill | m2ptr | m3 |
|---|---|---|---|
| m1 | 0.387 (n 300) | 0.420 (n 300) | 0.433 (n 300) |
| m2 | 0.397 (n 300) | 0.443 (n 300) | 0.457 (n 300) |
| m2ptr | 0.413 (n 300) | 0.460 (n 300) | 0.487 (n 300) |
| m3 | 0.483 (n 300) | 0.520 (n 300) | 0.560 (n 300) |
| gold | 0.449 (n 178) | 0.539 (n 178) | 0.590 (n 178) |

## Secondaries
| arm | call-row exact | / AR6 | refusal-row exact | / AR6 | 2-call rows | value_not_in_query rows | no 'invalid' / stronger AR |
|---|---|---|---|---|---|---|---|
| ar6 | 0.591 | 1.000 | 0.623 | 1.000 | 0.833 (n 18) | 0.150 (n 20) | 0.635 vs 0.645 (PASS, n 282) |
| r2_ar8 | 0.602 | 1.018 | 0.632 | 1.014 | 0.778 (n 18) | 0.150 (n 20) | 0.645 vs 0.645 (PASS, n 282) |
| m1_S1 | 0.156 | 0.264 | 0.614 | 0.986 | 0.167 (n 18) | 0.050 (n 20) | 0.337 vs 0.645 (FAIL, n 282) |
| m1_S2 | 0.237 | 0.400 | 0.614 | 0.986 | 0.167 (n 18) | 0.050 (n 20) | 0.387 vs 0.645 (FAIL, n 282) |
| m2 | 0.280 | 0.473 | 0.588 | 0.944 | 0.167 (n 18) | 0.050 (n 20) | 0.404 vs 0.645 (FAIL, n 282) |
| m3 | 0.478 | 0.809 | 0.693 | 1.113 | 0.500 (n 18) | 0.100 (n 20) | 0.578 vs 0.645 (FAIL, n 282) |
| m2p | 0.355 | 0.600 | 0.588 | 0.944 | 0.167 (n 18) | 0.050 (n 20) | 0.454 vs 0.645 (FAIL, n 282) |
| m2ptr | 0.371 | 0.627 | 0.605 | 0.972 | 0.111 (n 18) | 0.050 (n 20) | 0.468 vs 0.645 (FAIL, n 282) |
| m2lang | 0.290 | 0.491 | 0.588 | 0.944 | 0.222 (n 18) | 0.050 (n 20) | 0.411 vs 0.645 (FAIL, n 282) |
| m3pruned | 0.478 | 0.809 | 0.737 | 1.183 | 0.500 (n 18) | 0.100 (n 20) | 0.578 vs 0.645 (FAIL, n 282) |
| cross | 0.355 | 0.600 | 0.693 | 1.113 | 0.333 (n 18) | 0.100 (n 20) | 0.496 vs 0.645 (FAIL, n 282) |
| m3 vs ar6_copy_appear | ratio 0.933 [0.850, 1.024] | | | | | | |
| m3pruned vs ar6_copy_appear | ratio 0.961 [0.874, 1.057] | | | | | | |
| m3pruned vs ar6_copy_range_vr | ratio 0.925 [0.845, 1.011] | | | | | | |

## Call rows / refusal rows vs the D1 comparator (errata)
| arm | call rows (n 186) | / r2_ar8 [CI] | noninf p | refusal rows (n 114) | / r2_ar8 [CI] | outputs `[]` |
|---|---|---|---|---|---|---|
| always refuse | 0.000 | 0.000 | - | 1.000 | 1.583 | 300 (all rows: 0.380, / r2_ar8 0.620) |
| ar6 | 0.591 | 0.982 [0.915, 1.055] | 0.010 | 0.623 | 0.986 [0.955, 1.000] | 94 |
| r2_ar8 | 0.602 | 1.000 [1.000, 1.000] | 0.000 | 0.632 | 1.000 [1.000, 1.000] | 95 |
| m1_S1 | 0.156 | 0.259 [0.174, 0.345] | 1.000 | 0.614 | 0.972 [0.868, 1.082] | 96 |
| m1_S2 | 0.237 | 0.393 [0.297, 0.491] | 1.000 | 0.614 | 0.972 [0.868, 1.085] | 94 |
| m2 | 0.280 | 0.464 [0.365, 0.567] | 1.000 | 0.588 | 0.931 [0.808, 1.062] | 87 |
| m3 | 0.478 | 0.795 [0.689, 0.907] | 0.967 | 0.693 | 1.097 [1.000, 1.210] | 109 |
| m2p | 0.355 | 0.589 [0.487, 0.696] | 1.000 | 0.588 | 0.931 [0.808, 1.062] | 87 |
| m2ptr | 0.371 | 0.616 [0.511, 0.725] | 1.000 | 0.605 | 0.958 [0.831, 1.101] | 92 |
| m2lang | 0.290 | 0.482 [0.380, 0.587] | 1.000 | 0.588 | 0.931 [0.808, 1.062] | 87 |
| m3pruned | 0.478 | 0.795 [0.689, 0.907] | 0.967 | 0.737 | 1.167 [1.053, 1.304] | 115 |
| cross | 0.355 | 0.589 [0.486, 0.697] | 1.000 | 0.693 | 1.097 [1.000, 1.210] | 109 |

## Value accuracy per slot kind, gold structure (errata)
| arm | enum | number | string | format |
|---|---|---|---|---|
| os_ar6 | 107/115 = 0.93 | 46/50 = 0.92 | 74/104 = 0.71 | 2/6 = 0.33 |
| os_r2_ar8 | 107/115 = 0.93 | 46/50 = 0.92 | 75/104 = 0.72 | 2/6 = 0.33 |
| os_m1 | 68/115 = 0.59 | 12/50 = 0.24 | 20/104 = 0.19 | 0/6 = 0.00 |
| osw_m1 | 91/115 = 0.79 | 26/50 = 0.52 | 69/104 = 0.66 | 0/6 = 0.00 |
| os_m2 | 99/115 = 0.86 | 30/50 = 0.60 | 8/104 = 0.08 | 0/6 = 0.00 |
| osw_m2 | 107/115 = 0.93 | 37/50 = 0.74 | 84/104 = 0.81 | 0/6 = 0.00 |
| os_m2p | 74/115 = 0.64 | 46/50 = 0.92 | 48/104 = 0.46 | 1/6 = 0.17 |
| os_m3 | 89/115 = 0.77 | 47/50 = 0.94 | 51/104 = 0.49 | 1/6 = 0.17 |
| osw_ar6 | 107/115 = 0.93 | 46/50 = 0.92 | 92/104 = 0.88 | 2/6 = 0.33 |
| osws_m2 | 99/115 = 0.86 | 30/50 = 0.60 | 84/104 = 0.81 | 0/6 = 0.00 |
| osw_m2p | 91/115 = 0.79 | 47/50 = 0.94 | 93/104 = 0.89 | 1/6 = 0.17 |

## Terciles by r3a best_ratio
| arm | T1 (best_ratio 0.41-0.53, n 100) | T2 (best_ratio 0.53-0.60, n 100) | T3 (best_ratio 0.60-0.75, n 100) |
|---|---|---|---|
| ar6 | 0.500 (/AR6 1.000) | 0.590 (/AR6 1.000) | 0.720 (/AR6 1.000) |
| r2_ar8 | 0.540 (/AR6 1.080) | 0.570 (/AR6 0.966) | 0.730 (/AR6 1.014) |
| m1_S1 | 0.250 (/AR6 0.500) | 0.290 (/AR6 0.492) | 0.450 (/AR6 0.625) |
| m1_S2 | 0.300 (/AR6 0.600) | 0.350 (/AR6 0.593) | 0.490 (/AR6 0.681) |
| m2 | 0.310 (/AR6 0.620) | 0.350 (/AR6 0.593) | 0.530 (/AR6 0.736) |
| m3 | 0.430 (/AR6 0.860) | 0.570 (/AR6 0.966) | 0.680 (/AR6 0.944) |
| m2p | 0.360 (/AR6 0.720) | 0.440 (/AR6 0.746) | 0.530 (/AR6 0.736) |
| m2ptr | 0.360 (/AR6 0.720) | 0.450 (/AR6 0.763) | 0.570 (/AR6 0.792) |
| m2lang | 0.310 (/AR6 0.620) | 0.360 (/AR6 0.610) | 0.540 (/AR6 0.750) |
| m3pruned | 0.440 (/AR6 0.880) | 0.590 (/AR6 1.000) | 0.700 (/AR6 0.972) |
| cross | 0.350 (/AR6 0.700) | 0.480 (/AR6 0.814) | 0.620 (/AR6 0.861) |
