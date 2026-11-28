# Round 6 tables (tag r6p)

Files: ar6=eval_r6_r6p_ar6.json, r2_ar8=eval_r6_r6p_r2_ar8.json, m1_S1=eval_r6_r6p_m1_S1.json, m1_S2=eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json, m2=eval_r6_r6p_m2.json, m3=eval_r6_r6p_m3.json, m2p=eval_r6_r6p_m2p.json, m2ptr=eval_r6_r6p_m2ptr.json, m2lang=eval_r6_r6p_m2lang.json, m3pruned=eval_r6_r6p_m3pruned.json, cross=eval_r6_r6p_cross.json, os_ar6=eval_r6_r6p_os_ar6.json, os_r2_ar8=eval_r6_r6p_os_r2_ar8.json, os_m1=eval_r6_r6fix_os_m1.json, osw_m1=eval_r6_r6fix_osw_m1.json, os_m2=eval_r6_r6fix_os_m2.json, osw_m2=eval_r6_r6fix_osw_m2.json, os_m2p=eval_r6_r6p_os_m2p.json, os_m3=eval_r6_r6p_os_m3.json, fact_m1_fill=eval_r6_r6fix_fact_m1_fill.json, fact_m1_m2ptr=eval_r6_r6p_fact_m1_m2ptr.json, fact_m1_m3=eval_r6_r6p_fact_m1_m3.json, fact_m2_fill=eval_r6_r6p_fact_m2_fill.json, fact_m2_m2ptr=eval_r6_r6p_fact_m2_m2ptr.json, fact_m2_m3=eval_r6_r6p_fact_m2_m3.json, fact_m2ptr_fill=eval_r6_r6p_fact_m2ptr_fill.json, fact_m2ptr_m2ptr=eval_r6_r6p_fact_m2ptr_m2ptr.json, fact_m2ptr_m3=eval_r6_r6p_fact_m2ptr_m3.json, fact_m3_fill=eval_r6_r6p_fact_m3_fill.json, fact_m3_m2ptr=eval_r6_r6p_fact_m3_m2ptr.json, fact_m3_m3=eval_r6_r6p_fact_m3_m3.json, fact_gold_fill=eval_r6_r6fix_fact_gold_fill.json, fact_gold_m2ptr=eval_r6_r6p_fact_gold_m2ptr.json, fact_gold_m3=eval_r6_r6p_fact_gold_m3.json, ar6_copy_appear=eval_r6_r6p_ar6_copy_appear.json, ar6_copy_range_vr=eval_r6p_ar6_fresh3_copy_range+vr_SNone.json, osw_ar6=eval_r6_r6fix_osw_ar6.json, osws_m2=eval_r6_r6fix_osws_m2.json, osw_m2p=eval_r6_r6fix_osw_m2p.json

## Primary (all rows)
| arm | n | exact [95% CI] | / AR6 [CI] | / r2_ar8 | struct_acc | fwd/row |
|---|---|---|---|---|---|---|
| ar6 | 300 | 0.517 [0.460, 0.573] | 1.000 [1.000, 1.000] | 0.969 | 0.637 | 5.457 |
| r2_ar8 | 300 | 0.533 [0.477, 0.590] | 1.032 [0.965, 1.105] | 1.000 | 0.633 | 5.240 |
| m1_S1 | 300 | 0.327 [0.277, 0.380] | 0.632 [0.538, 0.733] | 0.613 | 0.547 | 0.753 |
| m1_S2 | 300 | 0.363 [0.310, 0.420] | 0.703 [0.608, 0.804] | 0.681 | 0.550 | 1.507 |
| m2 | 300 | 0.353 [0.300, 0.410] | 0.684 [0.589, 0.785] | 0.662 | 0.577 | 0.613 |
| m3 | 300 | 0.487 [0.430, 0.543] | 0.942 [0.841, 1.052] | 0.913 | 0.683 | 0.000 |
| m2p | 300 | 0.417 [0.363, 0.473] | 0.806 [0.709, 0.912] | 0.781 | 0.577 | 0.000 |
| m2ptr | 300 | 0.417 [0.360, 0.473] | 0.806 [0.710, 0.910] | 0.781 | 0.583 | 0.000 |
| m2lang | 300 | 0.360 [0.307, 0.417] | 0.697 [0.601, 0.799] | 0.675 | 0.577 | 0.503 |
| m3pruned | 300 | 0.517 [0.460, 0.573] | 1.000 [0.891, 1.120] | 0.969 | 0.713 | 0.000 |
| cross | 300 | 0.420 [0.363, 0.477] | 0.813 [0.712, 0.921] | 0.787 | 0.683 | 0.577 |

## H6a / H6b (point verdicts, D1 comparator)
Comparator (D1, stronger AR on this split): **r2_ar8**

| H | model | exact | AR | bar 0.9 x AR | ratio [CI] | paired diff [CI] | noninf p | Holm | McNemar p | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| H6a | m2 | 0.353 | 0.533 | 0.480 | 0.662 [0.573, 0.757] | -0.180 [-0.237, -0.123] | 1.0000 | 1.0000 | 9.69e-10 | **FAIL** |
| H6b | m3 | 0.487 | 0.533 | 0.480 | 0.913 [0.812, 1.021] | -0.047 [-0.103, 0.010] | 0.4085 | 0.8170 | 7.03e-02 | **PASS** |

## H6c (three-way rule)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H6c-1 struct AR6 - M1-S2 >= 0.10 | 300 | 0.637 | 0.550 | +0.087 | [0.033, 0.140] | +0.10 (diff) | **inconclusive** |
| H6c-2 struct M2 - AR6 >= -0.05 | 300 | 0.577 | 0.637 | -0.060 | [-0.110, -0.010] | -0.05 (diff) | **inconclusive** |
| H6c-2 struct M3 - AR6 >= -0.05 | 300 | 0.683 | 0.637 | +0.047 | [0.003, 0.090] | -0.05 (diff) | **holds** |
| H6c-3 M2|OSW >= 0.9 x AR6|OS | 178 | 0.725 | 0.747 | +0.970 | [0.884, 1.063] | +0.90 (ratio) | **holds** |
| H6c-3w M2|OS >= 0.9 x AR6|OS | 178 | 0.449 | 0.747 | +0.602 | [0.512, 0.695] | +0.90 (ratio) | **fails** |
| H6c-4 M3|OS >= 0.9 x AR6|OS on OS & M3-reachable | 170 | 0.594 | 0.776 | +0.765 | [0.672, 0.861] | +0.90 (ratio) | **fails** |
| H6c-5 M2P - M2 >= 0.05 (width head + fill vs pointer) | 300 | 0.417 | 0.353 | +0.063 | [0.020, 0.107] | +0.05 (diff) | **holds** |

## Referenced secondaries (explicit bars)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| m2p >= 0.9 x AR6 | 300 | 0.417 | 0.517 | +0.806 | [0.709, 0.912] | +0.90 (ratio) | **inconclusive** |
| cross >= 0.9 x AR6 | 300 | 0.420 | 0.517 | +0.813 | [0.712, 0.921] | +0.90 (ratio) | **inconclusive** |
| m2ptr >= 0.9 x AR6 | 300 | 0.417 | 0.517 | +0.806 | [0.710, 0.910] | +0.90 (ratio) | **inconclusive** |
| M3|OS >= 0.9 x AR6|OS (full OS subset) | 178 | 0.567 | 0.747 | +0.759 | [0.669, 0.853] | +0.90 (ratio) | **fails** |

## Decision table
- **M2**: inconclusive -- inconclusive (first undecided row ('holds', 'holds', 'fails') rests on an inconclusive/missing cell ('inconclusive', 'holds', 'fails')) 
- **M3**: fill -- Structure was fixable; the value fill is the remaining cause. (row ('holds', 'fails', 'any')) M3 has no width decision: the H6c-3w column is not applicable (rows 1 and 2 coincide).

## Post hoc, not pre-registered (errata 2026-11-26)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H6c-3 at equal information: M2|OSW >= 0.9 x AR6|OSW (AR copy spans at gold width) | 178 | 0.725 | 0.831 | +0.872 | [0.803, 0.941] | +0.90 (ratio) | **inconclusive** |
| M2 fill, gold widths for string slots only >= 0.9 x AR6|OS | 178 | 0.646 | 0.747 | +0.865 | [0.776, 0.961] | +0.90 (ratio) | **inconclusive** |
| M2P|OS - M2|OS >= 0.05 (pointer vs width head + fill, gold structure) | 178 | 0.573 | 0.449 | +0.124 | [0.039, 0.208] | +0.05 (diff) | **holds** |
| M2P|OSW - M2|OSW >= 0.05 (pointer vs fill, both at gold widths) | 178 | 0.781 | 0.725 | +0.056 | [-0.017, 0.129] | +0.05 (diff) | **inconclusive** |
| M2P|OSW >= 0.9 x AR6|OSW | 178 | 0.781 | 0.831 | +0.939 | [0.866, 1.020] | +0.90 (ratio) | **holds** |

## Decomposition
(refusal ok / false ref / false call: a failed render, the 'parse fail' column of a head arm, is a CALL decision here; AR / M1 truncations stay 'no call'.)
| arm | n | exact | parse fail | refusal-vs-call | tool names | #calls/keys | value wrong | refusal ok / false ref / false call | struct_acc | value acc given struct | str anatomy | excess call-row errors vs AR6 (struct, value) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar6 | 300 | 155 | 1 | 69 | 33 | 6 | 36 | 230 / 17 / 53 | 0.637 | 0.723 | {'num_or_other': 2, 'str_other': 20, 'str_longer': 12, 'str_trunc': 8} | +0, +0 |
| r2_ar8 | 300 | 160 | 2 | 68 | 34 | 6 | 30 | 230 / 20 / 50 | 0.633 | 0.762 | {'num_or_other': 1, 'str_other': 15, 'str_longer': 8, 'str_trunc': 12} | +4, -6 |
| m1_S1 | 300 | 98 | 0 | 68 | 46 | 22 | 66 | 232 / 23 / 45 | 0.547 | 0.305 | {'num_or_other': 16, 'str_other': 39, 'str_longer': 15, 'str_trunc': 10} | +35, +30 |
| m1_S2 | 300 | 109 | 0 | 70 | 43 | 22 | 56 | 230 / 23 / 47 | 0.550 | 0.429 | {'str_other': 31, 'num_or_other': 12, 'str_longer': 15, 'str_trunc': 12} | +32, +20 |
| m2 | 300 | 106 | 0 | 69 | 48 | 10 | 67 | 231 / 23 / 46 | 0.577 | 0.362 | {'str_other': 51, 'num_or_other': 6, 'str_longer': 18, 'str_trunc': 14} | +25, +31 |
| m3 | 300 | 146 | 15 | 55 | 20 | 5 | 59 | 233 / 25 / 42 | 0.683 | 0.556 | {'str_other': 28, 'str_longer': 16, 'str_trunc': 24, 'num_or_other': 1} | -3, +23 |
| m2p | 300 | 125 | 22 | 56 | 39 | 10 | 48 | 231 / 23 / 46 | 0.577 | 0.543 | {'str_other': 33, 'str_longer': 15, 'str_trunc': 17} | +25, +12 |
| m2ptr | 300 | 125 | 21 | 56 | 37 | 11 | 50 | 230 / 24 / 46 | 0.583 | 0.533 | {'str_other': 34, 'str_longer': 16, 'str_trunc': 15} | +23, +14 |
| m2lang | 300 | 108 | 22 | 56 | 39 | 10 | 65 | 231 / 23 / 46 | 0.577 | 0.381 | {'str_other': 50, 'str_longer': 18, 'str_trunc': 15} | +25, +29 |
| m3pruned | 300 | 155 | 0 | 61 | 20 | 5 | 59 | 239 / 28 / 33 | 0.713 | 0.556 | {'str_other': 28, 'str_longer': 16, 'str_trunc': 24, 'num_or_other': 1} | -3, +23 |
| cross | 300 | 126 | 0 | 67 | 23 | 5 | 79 | 233 / 25 / 42 | 0.683 | 0.406 | {'str_other': 65, 'num_or_other': 9, 'str_longer': 16, 'str_trunc': 16} | -3, +43 |
| os_ar6 | 178 | 133 | 0 | 0 | 0 | 0 | 45 | 178 / 0 / 0 | 1.000 | 0.747 | {'str_other': 25, 'num_or_other': 6, 'str_longer': 17, 'str_trunc': 6} | - |
| os_r2_ar8 | 178 | 134 | 0 | 0 | 0 | 0 | 44 | 178 / 0 / 0 | 1.000 | 0.753 | {'str_other': 24, 'num_or_other': 7, 'str_longer': 11, 'str_trunc': 10} | - |
| os_m1 | 178 | 45 | 30 | 0 | 0 | 0 | 103 | 178 / 0 / 0 | 1.000 | 0.253 | {'str_other': 62, 'num_or_other': 35, 'str_longer': 23, 'str_trunc': 10} | - |
| osw_m1 | 178 | 100 | 0 | 0 | 0 | 0 | 78 | 178 / 0 / 0 | 1.000 | 0.562 | {'str_other': 64, 'num_or_other': 30, 'str_longer': 3} | - |
| os_m2 | 178 | 80 | 0 | 0 | 0 | 0 | 98 | 178 / 0 / 0 | 1.000 | 0.449 | {'str_other': 74, 'num_or_other': 17, 'str_longer': 19, 'str_trunc': 22} | - |
| osw_m2 | 178 | 129 | 0 | 0 | 0 | 0 | 49 | 178 / 0 / 0 | 1.000 | 0.725 | {'str_other': 38, 'num_or_other': 11, 'str_longer': 2, 'str_trunc': 1} | - |
| os_m2p | 178 | 102 | 3 | 0 | 0 | 0 | 73 | 178 / 0 / 0 | 1.000 | 0.573 | {'str_other': 56, 'str_longer': 21, 'str_trunc': 21} | - |
| os_m3 | 178 | 101 | 3 | 0 | 0 | 0 | 74 | 178 / 0 / 0 | 1.000 | 0.567 | {'str_other': 36, 'str_longer': 22, 'str_trunc': 28, 'num_or_other': 1} | - |
| osw_ar6 | 178 | 148 | 0 | 0 | 0 | 0 | 30 | 178 / 0 / 0 | 1.000 | 0.831 | {'str_other': 27, 'num_or_other': 6} | - |
| osws_m2 | 178 | 115 | 0 | 0 | 0 | 0 | 63 | 178 / 0 / 0 | 1.000 | 0.646 | {'str_other': 50, 'num_or_other': 16, 'str_longer': 2, 'str_trunc': 1} | - |
| osw_m2p | 178 | 139 | 3 | 0 | 0 | 0 | 36 | 178 / 0 / 0 | 1.000 | 0.781 | {'str_other': 37, 'str_longer': 2, 'str_trunc': 1} | - |

## Oracle structure (OS subset)
| arm | n | exact | / AR6\|OS [CI] | n (OS & M3-reachable) | exact there |
|---|---|---|---|---|---|
| os_ar6 | 178 | 0.747 | 1.000 [1.000, 1.000] | 170 | 0.776 |
| os_r2_ar8 | 178 | 0.753 | 1.008 [0.941, 1.081] | 170 | 0.782 |
| os_m1 | 178 | 0.253 | 0.338 [0.257, 0.429] | 170 | 0.265 |
| osw_m1 | 178 | 0.562 | 0.752 [0.652, 0.859] | 170 | 0.588 |
| os_m2 | 178 | 0.449 | 0.602 [0.512, 0.695] | 170 | 0.471 |
| osw_m2 | 178 | 0.725 | 0.970 [0.884, 1.063] | 170 | 0.753 |
| os_m2p | 178 | 0.573 | 0.767 [0.677, 0.859] | 170 | 0.600 |
| os_m3 | 178 | 0.567 | 0.759 [0.669, 0.853] | 170 | 0.594 |
| osw_ar6 | 178 | 0.831 | 1.113 [1.058, 1.181] | 170 | 0.865 |
| osws_m2 | 178 | 0.646 | 0.865 [0.776, 0.961] | 170 | 0.676 |
| osw_m2p | 178 | 0.781 | 1.045 [0.953, 1.152] | 170 | 0.818 |

## Factorial (gold structure row: OS subset)
| structure \ filler | fill | m2ptr | m3 |
|---|---|---|---|
| m1 | 0.357 (n 300) | 0.403 (n 300) | 0.393 (n 300) |
| m2 | 0.353 (n 300) | 0.417 (n 300) | 0.413 (n 300) |
| m2ptr | 0.353 (n 300) | 0.417 (n 300) | 0.413 (n 300) |
| m3 | 0.420 (n 300) | 0.473 (n 300) | 0.487 (n 300) |
| gold | 0.449 (n 178) | 0.573 (n 178) | 0.567 (n 178) |

## Secondaries
| arm | call-row exact | / AR6 | refusal-row exact | / AR6 | 2-call rows | value_not_in_query rows | no 'invalid' / stronger AR |
|---|---|---|---|---|---|---|---|
| ar6 | 0.505 | 1.000 | 0.535 | 1.000 | 0.500 (n 18) | 0.100 (n 20) | 0.535 vs 0.557 (PASS, n 282) |
| r2_ar8 | 0.516 | 1.021 | 0.561 | 1.049 | 0.611 (n 18) | 0.050 (n 20) | 0.557 vs 0.557 (PASS, n 282) |
| m1_S1 | 0.156 | 0.309 | 0.605 | 1.131 | 0.167 (n 18) | 0.000 (n 20) | 0.333 vs 0.557 (FAIL, n 282) |
| m1_S2 | 0.226 | 0.447 | 0.588 | 1.098 | 0.167 (n 18) | 0.000 (n 20) | 0.376 vs 0.557 (FAIL, n 282) |
| m2 | 0.204 | 0.404 | 0.596 | 1.115 | 0.111 (n 18) | 0.050 (n 20) | 0.365 vs 0.557 (FAIL, n 282) |
| m3 | 0.398 | 0.787 | 0.632 | 1.180 | 0.333 (n 18) | 0.100 (n 20) | 0.500 vs 0.557 (FAIL, n 282) |
| m2p | 0.306 | 0.606 | 0.596 | 1.115 | 0.222 (n 18) | 0.050 (n 20) | 0.433 vs 0.557 (FAIL, n 282) |
| m2ptr | 0.306 | 0.606 | 0.596 | 1.115 | 0.167 (n 18) | 0.050 (n 20) | 0.433 vs 0.557 (FAIL, n 282) |
| m2lang | 0.215 | 0.426 | 0.596 | 1.115 | 0.111 (n 18) | 0.100 (n 20) | 0.372 vs 0.557 (FAIL, n 282) |
| m3pruned | 0.398 | 0.787 | 0.711 | 1.328 | 0.333 (n 18) | 0.100 (n 20) | 0.511 vs 0.557 (PASS, n 282) |
| cross | 0.290 | 0.574 | 0.632 | 1.180 | 0.278 (n 18) | 0.050 (n 20) | 0.429 vs 0.557 (FAIL, n 282) |
| m3 vs ar6_copy_appear | ratio 0.948 [0.846, 1.058] | | | | | | |
| m3pruned vs ar6_copy_appear | ratio 1.006 [0.897, 1.126] | | | | | | |
| m3pruned vs ar6_copy_range_vr | ratio 0.969 [0.868, 1.078] | | | | | | |

## Call rows / refusal rows vs the D1 comparator (errata)
| arm | call rows (n 186) | / r2_ar8 [CI] | noninf p | refusal rows (n 114) | / r2_ar8 [CI] | outputs `[]` |
|---|---|---|---|---|---|---|
| always refuse | 0.000 | 0.000 | - | 1.000 | 1.781 | 300 (all rows: 0.380, / r2_ar8 0.713) |
| ar6 | 0.505 | 0.979 [0.883, 1.084] | 0.054 | 0.535 | 0.953 [0.882, 1.016] | 77 |
| r2_ar8 | 0.516 | 1.000 [1.000, 1.000] | 0.000 | 0.561 | 1.000 [1.000, 1.000] | 82 |
| m1_S1 | 0.156 | 0.302 [0.210, 0.406] | 1.000 | 0.605 | 1.078 [0.941, 1.246] | 92 |
| m1_S2 | 0.226 | 0.438 [0.333, 0.553] | 1.000 | 0.588 | 1.047 [0.913, 1.206] | 90 |
| m2 | 0.204 | 0.396 [0.295, 0.510] | 1.000 | 0.596 | 1.062 [0.944, 1.204] | 91 |
| m3 | 0.398 | 0.771 [0.637, 0.922] | 0.956 | 0.632 | 1.125 [1.000, 1.273] | 97 |
| m2p | 0.306 | 0.594 [0.471, 0.732] | 1.000 | 0.596 | 1.062 [0.944, 1.204] | 91 |
| m2ptr | 0.306 | 0.594 [0.471, 0.732] | 1.000 | 0.596 | 1.062 [0.944, 1.204] | 92 |
| m2lang | 0.215 | 0.417 [0.312, 0.533] | 1.000 | 0.596 | 1.062 [0.944, 1.204] | 91 |
| m3pruned | 0.398 | 0.771 [0.637, 0.922] | 0.956 | 0.711 | 1.266 [1.113, 1.463] | 109 |
| cross | 0.290 | 0.562 [0.446, 0.690] | 1.000 | 0.632 | 1.125 [1.000, 1.273] | 97 |

## Value accuracy per slot kind, gold structure (errata)
| arm | enum | number | string | format |
|---|---|---|---|---|
| os_ar6 | 109/115 = 0.95 | 43/49 = 0.88 | 67/104 = 0.64 | 1/6 = 0.17 |
| os_r2_ar8 | 108/115 = 0.94 | 42/49 = 0.86 | 71/104 = 0.68 | 1/6 = 0.17 |
| os_m1 | 67/115 = 0.58 | 9/49 = 0.18 | 25/104 = 0.24 | 0/6 = 0.00 |
| osw_m1 | 98/115 = 0.85 | 19/49 = 0.39 | 60/104 = 0.58 | 0/6 = 0.00 |
| os_m2 | 95/115 = 0.83 | 32/49 = 0.65 | 15/104 = 0.14 | 0/6 = 0.00 |
| osw_m2 | 107/115 = 0.93 | 38/49 = 0.78 | 77/104 = 0.74 | 0/6 = 0.00 |
| os_m2p | 77/115 = 0.67 | 46/49 = 0.94 | 48/104 = 0.46 | 1/6 = 0.17 |
| os_m3 | 91/115 = 0.79 | 45/49 = 0.92 | 47/104 = 0.45 | 0/6 = 0.00 |
| osw_ar6 | 109/115 = 0.95 | 43/49 = 0.88 | 88/104 = 0.85 | 1/6 = 0.17 |
| osws_m2 | 95/115 = 0.83 | 33/49 = 0.67 | 77/104 = 0.74 | 0/6 = 0.00 |
| osw_m2p | 94/115 = 0.82 | 46/49 = 0.94 | 89/104 = 0.86 | 1/6 = 0.17 |

## Terciles by r3a best_ratio
| arm | T1 (best_ratio 0.40-0.51, n 100) | T2 (best_ratio 0.51-0.57, n 100) | T3 (best_ratio 0.57-0.74, n 100) |
|---|---|---|---|
| ar6 | 0.430 (/AR6 1.000) | 0.540 (/AR6 1.000) | 0.580 (/AR6 1.000) |
| r2_ar8 | 0.460 (/AR6 1.070) | 0.520 (/AR6 0.963) | 0.620 (/AR6 1.069) |
| m1_S1 | 0.250 (/AR6 0.581) | 0.330 (/AR6 0.611) | 0.400 (/AR6 0.690) |
| m1_S2 | 0.280 (/AR6 0.651) | 0.360 (/AR6 0.667) | 0.450 (/AR6 0.776) |
| m2 | 0.260 (/AR6 0.605) | 0.380 (/AR6 0.704) | 0.420 (/AR6 0.724) |
| m3 | 0.400 (/AR6 0.930) | 0.480 (/AR6 0.889) | 0.580 (/AR6 1.000) |
| m2p | 0.350 (/AR6 0.814) | 0.390 (/AR6 0.722) | 0.510 (/AR6 0.879) |
| m2ptr | 0.350 (/AR6 0.814) | 0.400 (/AR6 0.741) | 0.500 (/AR6 0.862) |
| m2lang | 0.260 (/AR6 0.605) | 0.380 (/AR6 0.704) | 0.440 (/AR6 0.759) |
| m3pruned | 0.420 (/AR6 0.977) | 0.500 (/AR6 0.926) | 0.630 (/AR6 1.086) |
| cross | 0.310 (/AR6 0.721) | 0.420 (/AR6 0.778) | 0.530 (/AR6 0.914) |
