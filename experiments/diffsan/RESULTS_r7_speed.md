# Round 7 tables (tag r7p)

Files: ar6=eval_r7_r7p_ar6.json, r2_ar8=eval_r7_r7p_r2_ar8.json, m1_S1=eval_r7_r7p_m1_S1.json, m1_S2=eval_r7_r7p_m1_S2_rr4-align-l2-smix-fa.json, m2=eval_r7_r7p_m2.json, m2_oco=eval_r7_r7p_m2_oco.json, m3=eval_r7_r7p_m3.json, m3pruned=eval_r7_r7p_m3pruned.json, m2p=eval_r7_r7p_m2p.json, m2ptr=eval_r7_r7p_m2ptr.json, m4=eval_r7_r7p_m4.json, m4w=eval_r7_r7p_m4w.json, m4p=eval_r7_r7p_m4p.json, m4p_pruned=eval_r7_r7p_m4p_pruned.json, m4poe=eval_r7_r7p_m4poe.json, m4k2=eval_r7_r7p_m4k2.json, m5=eval_r7_r7p_m5.json, m5_2f=eval_r7_r7p_m5_2f.json, m5f=eval_r7_r7p_m5f.json, m5f_oco=eval_r7_r7p_m5f_oco.json, x_m3_pad=eval_r7_r7p_x_m3_pad.json, x_m3_pad_oco=eval_r7_r7p_x_m3_pad_oco.json, os_ar6=eval_r7_r7p_os_ar6.json, os_r2_ar8=eval_r7_r7p_os_r2_ar8.json, osw_ar6=eval_r7_r7p_osw_ar6.json, osw_r2_ar8=eval_r7_r7p_osw_r2_ar8.json, os_m4=eval_r7_r7p_os_m4.json, osh_m4=eval_r7_r7p_osh_m4.json, osw_m4=eval_r7_r7p_osw_m4.json, osws_m4=eval_r7_r7p_osws_m4.json, os_m4p=eval_r7_r7p_os_m4p.json, osws_m4p=eval_r7_r7p_osws_m4p.json, os_m5=eval_r7_r7p_os_m5.json, os_m5_2f=eval_r7_r7p_os_m5_2f.json, os_m5f=eval_r7_r7p_os_m5f.json, os_m5f_canon=eval_r7_r7p_os_m5f_canon.json, os_m2=eval_r7_r7p_os_m2.json, os_m2_canon=eval_r7_r7p_os_m2_canon.json, osw_m2=eval_r7_r7p_osw_m2.json, osw_m2_canon=eval_r7_r7p_osw_m2_canon.json, osws_m2=eval_r7_r7p_osws_m2.json, os_m2p=eval_r7_r7p_os_m2p.json, osw_m2p=eval_r7_r7p_osw_m2p.json, osws_m2p=eval_r7_r7p_osws_m2p.json, os_m3=eval_r7_r7p_os_m3.json, osws_m3=eval_r7_r7p_osws_m3.json, os_m1=eval_r7_r7p_os_m1.json, osw_m1=eval_r7_r7p_osw_m1.json, osws_unif=eval_r7_r7p_osws_unif.json, m4p_star=eval_r7_r7p_star_m4p.json, ar6_vr=eval_r7p_ar6_fresh4_copy_range+vr_SNone.json, r2_ar8_vr=eval_r7p_r2_ar8_fresh4_copy_range+vr_SNone.json

Checkpoint and knob of these files equal r7_selected.json: m4, m4w, m4p, m4p_pruned, m4poe, m4k2, m5, m5_2f, m5f, m5f_oco, os_m4, osh_m4, osw_m4, osws_m4, os_m4p, osws_m4p, os_m5, os_m5_2f, m4p_star

## Comparator
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
A* = **r2_ar8** (the stronger of r2_ar8 = step 0 and AR6 s2000 on all rows, AR6 on a tie; chosen once, used for every bar).
Taking the maximum of two ARs that are within noise raises the bar by about 0.01 exact. Whether an AR checkpoint between step 0 and step 2000 would beat r2_ar8 is untested.

## Primary (all rows)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | exact [95% CI] | / AR6 [CI] | / r2_ar8 | struct_acc | fwd/row |
|---|---|---|---|---|---|---|
| always refuse | 300 | 0.380 | | | | 0 |
| ar6 | 300 | 0.613 [0.560, 0.667] | 1.000 [1.000, 1.000] | 0.968 | 0.733 | 5.173 |
| r2_ar8 | 300 | 0.633 [0.580, 0.687] | 1.033 [0.984, 1.085] | 1.000 | 0.740 | 4.930 |
| ar6_vr | 300 | 0.637 [0.583, 0.690] | 1.038 [1.011, 1.070] | 1.005 | 0.753 | 6.133 |
| r2_ar8_vr | 300 | 0.653 [0.600, 0.707] | 1.065 [1.010, 1.126] | 1.032 | 0.760 | 5.917 |
| m1_S1 | 300 | 0.323 [0.273, 0.377] | 0.527 [0.446, 0.611] | 0.511 | 0.517 | 0.763 |
| m1_S2 | 300 | 0.383 [0.327, 0.437] | 0.625 [0.543, 0.710] | 0.605 | 0.563 | 1.527 |
| m2 | 300 | 0.373 [0.320, 0.427] | 0.609 [0.530, 0.691] | 0.589 | 0.613 | 0.630 |
| m2_oco | 300 | 0.373 [0.320, 0.427] | 0.609 [0.530, 0.691] | 0.589 | 0.613 | 0.630 |
| m3 | 300 | 0.550 [0.493, 0.607] | 0.897 [0.817, 0.978] | 0.868 | 0.763 | 0.000 |
| m3pruned | 300 | 0.563 [0.507, 0.620] | 0.918 [0.836, 1.005] | 0.889 | 0.783 | 0.000 |
| m2p | 300 | 0.437 [0.380, 0.493] | 0.712 [0.628, 0.796] | 0.689 | 0.613 | 0.000 |
| m2ptr | 300 | 0.443 [0.387, 0.500] | 0.723 [0.640, 0.806] | 0.700 | 0.613 | 0.000 |
| m4 | 300 | 0.450 [0.393, 0.507] | 0.734 [0.653, 0.817] | 0.711 | 0.620 | 0.567 |
| m4w | 300 | 0.393 [0.340, 0.450] | 0.641 [0.560, 0.725] | 0.621 | 0.620 | 0.557 |
| m4p | 300 | 0.467 [0.410, 0.523] | 0.761 [0.679, 0.848] | 0.737 | 0.620 | 0.000 |
| m4p_star | 300 | 0.467 [0.410, 0.523] | 0.761 [0.679, 0.848] | 0.737 | 0.620 | 0.000 |
| m4p_pruned | 300 | 0.480 [0.423, 0.537] | 0.783 [0.697, 0.872] | 0.758 | 0.643 | 0.000 |
| m4poe | 300 | 0.460 [0.403, 0.517] | 0.750 [0.667, 0.836] | 0.726 | 0.620 | 0.567 |
| m4k2 | 300 | 0.463 [0.407, 0.520] | 0.755 [0.675, 0.838] | 0.732 | 0.620 | 1.097 |
| m5 | 300 | 0.487 [0.430, 0.543] | 0.793 [0.714, 0.875] | 0.768 | 0.720 | 0.633 |
| m5_2f | 300 | 0.487 [0.430, 0.543] | 0.793 [0.714, 0.875] | 0.768 | 0.720 | 1.217 |
| m5f | 300 | 0.423 [0.367, 0.480] | 0.690 [0.608, 0.773] | 0.668 | 0.673 | 0.650 |
| m5f_oco | 300 | 0.433 [0.377, 0.490] | 0.707 [0.625, 0.789] | 0.684 | 0.673 | 0.650 |
| x_m3_pad | 300 | 0.480 [0.423, 0.537] | 0.783 [0.699, 0.867] | 0.758 | 0.763 | 0.630 |
| x_m3_pad_oco | 300 | 0.493 [0.437, 0.550] | 0.804 [0.722, 0.888] | 0.779 | 0.763 | 0.630 |

## H7a / H7b with the call-row co-verdicts (A* chosen on all rows; Holm over {m4, m5} per row set)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | Holm | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| H7a | m4 | all | 135 / 300 | 190 | 0.711 [0.633, 0.790] | **FAIL** | fails | 1.0000 | 1.0000 |  |
| H7a-call | m4 | call | 60 / 186 | 119 | 0.504 [0.409, 0.600] | **FAIL** | fails | 1.0000 | 1.0000 |  |
| H7b | m5 | all | 146 / 300 | 190 | 0.768 [0.697, 0.842] | **FAIL** | fails | 0.9997 | 1.0000 |  |
| H7b-call | m5 | call | 74 / 186 | 119 | 0.622 [0.525, 0.715] | **FAIL** | fails | 1.0000 | 1.0000 |  |
- m4 is below 0.9 x the AR on all 300 rows (0.711, CI upper bound 0.790).
- m4 is below 0.9 x the AR on the 186 call rows (0.504, CI upper bound 0.600).
- m5 is below 0.9 x the AR on all 300 rows (0.768, CI upper bound 0.842).
- m5 is below 0.9 x the AR on the 186 call rows (0.622, CI upper bound 0.715).
- without the 'invalid' category: m4 131/282 vs 187 (FAIL)
- without the 'invalid' category: m5 143/282 vs 187 (FAIL)

Against the other comparators (a differing label is flagged comparator-sensitive):
| arm | comparator | all rows: ratio, label | call rows: ratio, label |
|---|---|---|---|
| m4 | ar6 | 0.734 fails | 0.508 fails |
| m4 | ar6_vr | 0.707 fails | 0.508 fails |
| m4 | r2_ar8_vr | 0.689 fails | 0.504 fails |
| m5 | ar6 | 0.793 fails | 0.627 fails |
| m5 | ar6_vr | 0.764 fails | 0.627 fails |
| m5 | r2_ar8_vr | 0.745 fails | 0.622 fails |

## What may be claimed (design 1.3)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- value-path condition V: **not met** ({'H7c-3': 'fails', 'm4_minus_m4p_call_ci_lower': -0.05913978494623656}); slot disagreement rate 0.246 over 354 pointer-width slots
- **M4** (fail): M4 does not reach 0.9 x the AR (fails; ratio 0.711); on call rows it is at 0.504 ([0.409, 0.600]) (fails).
- **M5** (fail): M5 does not reach 0.9 x the AR (fails; ratio 0.768); on call rows it is at 0.622 ([0.525, 0.715]) (fails).
- H7a and H7b both fail and M3 fails H7c-6 on this set: the pooled estimate is the number to report and round 6's pass is read as a marginal single-set result.

## H7c (three-way rule; A* on both sides of every ratio)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H7c-1 struct M4 - r2_ar8 >= -0.05 | 300 | 0.620 | 0.740 | -0.120 | [-0.177, -0.067] | -0.05 (diff) | **fails** |
| H7c-1 struct M5 - r2_ar8 >= -0.05 | 300 | 0.720 | 0.740 | -0.020 | [-0.063, 0.023] | -0.05 (diff) | **holds** |
| H7c-2' M4\|OSWs >= 0.9 x r2_ar8\|OSW (gold string widths on both sides) | 178 | 0.742 | 0.865 | +0.857 | [0.787, 0.922] | +0.90 (ratio) | **inconclusive** |
| H7c-3 M4\|OS (pointer widths) >= 0.9 x r2_ar8\|OS | 178 | 0.601 | 0.787 | +0.764 | [0.686, 0.840] | +0.90 (ratio) | **fails** |
| H7c-3w M4W\|OS (width head) >= 0.9 x r2_ar8\|OS | 178 | 0.466 | 0.787 | +0.593 | [0.510, 0.676] | +0.90 (ratio) | **fails** |
| H7c-4 M5\|OS >= 0.9 x r2_ar8\|OS | 178 | 0.545 | 0.787 | +0.693 | [0.611, 0.775] | +0.90 (ratio) | **fails** |
| H7c-5 (a) M4 - M4P >= 0, all rows | 300 | 0.450 | 0.467 | -0.017 | [-0.037, 0.003] | +0.00 (diff) | **inconclusive** |
| H7c-5 (b) M4 - M4P >= 0, M3-reachable rows without a format slot | 285 | 0.474 | 0.491 | -0.018 | [-0.039, 0.004] | +0.00 (diff) | **inconclusive** |

Continuity numbers without a verdict (the fill gets enum and number widths the AR automaton does not):
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| M4\|OSW / r2_ar8\|OS (round 6's H6c-3; unequal oracle) | 178 | 0.803 | 0.787 | +1.021 | [0.951, 1.098] | +0.90 (ratio) | **no verdict (unequal oracle)** |
| M4\|OSW / r2_ar8\|OSW (errata post hoc; unequal oracle) | 178 | 0.803 | 0.865 | +0.929 | [0.869, 0.987] | +0.90 (ratio) | **no verdict (unequal oracle)** |

The same quantities against the other AR:
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H7c-1 struct M4 - ar6 >= -0.05 | 300 | 0.620 | 0.733 | -0.113 | [-0.167, -0.060] | -0.05 (diff) | **fails** |
| H7c-1 struct M5 - ar6 >= -0.05 | 300 | 0.720 | 0.733 | -0.013 | [-0.057, 0.030] | -0.05 (diff) | **holds** |
| H7c-2' M4\|OSWs >= 0.9 x ar6\|OSW (gold string widths on both sides) | 178 | 0.742 | 0.865 | +0.857 | [0.786, 0.926] | +0.90 (ratio) | **inconclusive** |
| H7c-3 M4\|OS (pointer widths) >= 0.9 x ar6\|OS | 178 | 0.601 | 0.764 | +0.787 | [0.705, 0.866] | +0.90 (ratio) | **fails** |
| H7c-3w M4W\|OS (width head) >= 0.9 x ar6\|OS | 178 | 0.466 | 0.764 | +0.610 | [0.527, 0.694] | +0.90 (ratio) | **fails** |
| H7c-4 M5\|OS >= 0.9 x ar6\|OS | 178 | 0.545 | 0.764 | +0.713 | [0.627, 0.800] | +0.90 (ratio) | **fails** |

H7c-6 (M3 against A*; reference replication outside the Holm family):
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|
| H7c-6 | m3 | all | 165 / 300 | 190 | 0.868 [0.791, 0.948] | **FAIL** | fail-inconclusive | 0.7815 |  |
| H7c-6-call | m3 | call | 90 / 186 | 119 | 0.756 [0.652, 0.866] | **FAIL** | fails | 0.9943 |  |

## Decision tables (design 1.4; first matching row)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- **M4**: structure -- End-to-end training from the diffusion checkpoint did not bring structure to the AR's level. Init, damping and loss competition are not separated by this design. (row ('fails', 'any', 'any'); cells ['fails', 'inconclusive', 'fails'])
- **M5**: boundary -- The in-slot PAD boundary is the remaining cause. Read L7 (a second forward), L4 and L5. (row ('holds', 'fails', 'any'); cells ['holds', 'fails', 'any'])

## H7e paired lifts (lift rule; L3 three-way with bar -0.05)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| lift | n | d | a | d - a | 95% CI | verdict | reordered 2-call (d, a of n) | same-order 2-call |
|---|---|---|---|---|---|---|---|---|
| L1 osh_m4 - os_m2 (end-to-end width head with a count readout vs the frozen round-6 one) | 178 | 0.466 | 0.410 | +0.056 | [0.000, 0.112] | **unresolved** | 3, 3 of 7 | 3, 4 of 11 |
| L2 os_m4 - osh_m4 (pointer vs width head as the width source; two-sided) | 178 | 0.601 | 0.466 | +0.135 | [0.067, 0.202] | **up** | 4, 3 of 7 | 7, 3 of 11 |
| L3 osw_m4 - osw_m2 >= -0.05 (did joint training erode the fill?) | 178 | 0.803 | 0.758 | +0.045 | [0.000, 0.090] | **holds** | 6, 6 of 7 | 11, 11 of 11 |
| L4 os_m5 - os_m5f (does joint training improve the PAD fill?) | 178 | 0.545 | 0.478 | +0.067 | [0.017, 0.118] | **up** | 4, 5 of 7 | 5, 4 of 11 |
| L5 truncated-string rows, os_m5 - os_m5f (expected sign: negative) | 178 | 0.247 | 0.247 | +0.000 | [-0.034, 0.034] | **unresolved** | 2, 2 of 7 | 2, 3 of 11 |
| L6 m4k2 - m4 (the fill chooses between two widths) | 300 | 0.463 | 0.450 | +0.013 | [0.000, 0.030] | **unresolved** | 3, 3 of 7 | 4, 4 of 11 |
| L7 m5_2f - m5 (a second forward with the PAD boundary visible) | 300 | 0.487 | 0.487 | +0.000 | [0.000, 0.000] | **unresolved** | 4, 4 of 7 | 4, 4 of 11 |
| L8 m4 - m4w (pointer widths vs width head; two-sided) | 300 | 0.450 | 0.393 | +0.057 | [0.027, 0.087] | **up** | 3, 2 of 7 | 4, 3 of 11 |
| L8 m4 - m3 (vs the best zero-forward model; includes the head change) | 300 | 0.450 | 0.550 | -0.100 | [-0.153, -0.047] | **down** | 3, 1 of 7 | 4, 6 of 11 |
| L9 osws_m4 - osws_m4p (fill vs pointer at the same gold string widths; two-sided) | 178 | 0.742 | 0.781 | -0.039 | [-0.107, 0.028] | **unresolved** | 4, 4 of 7 | 10, 6 of 11 |

## Secondary arms (bar 0.9 x A*, with the call-row co-verdict)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|
| m4w | m4w | all | 118 / 300 | 190 | 0.621 [0.543, 0.700] | **FAIL** | fails | 1.0000 |  |
| m4w-call | m4w | call | 43 / 186 | 119 | 0.361 [0.274, 0.451] | **FAIL** | fails | 1.0000 |  |
| m4p | m4p | all | 140 / 300 | 190 | 0.737 [0.659, 0.818] | **FAIL** | fails | 1.0000 |  |
| m4p-call | m4p | call | 65 / 186 | 119 | 0.546 [0.446, 0.647] | **FAIL** | fails | 1.0000 |  |
| m4poe | m4poe | all | 138 / 300 | 190 | 0.726 [0.646, 0.807] | **FAIL** | fails | 1.0000 |  |
| m4poe-call | m4poe | call | 63 / 186 | 119 | 0.529 [0.430, 0.630] | **FAIL** | fails | 1.0000 |  |
| m4k2 | m4k2 | all | 139 / 300 | 190 | 0.732 [0.654, 0.809] | **FAIL** | fails | 1.0000 |  |
| m4k2-call | m4k2 | call | 64 / 186 | 119 | 0.538 [0.443, 0.632] | **FAIL** | fails | 1.0000 |  |
| m5f | m5f | all | 127 / 300 | 190 | 0.668 [0.592, 0.746] | **FAIL** | fails | 1.0000 |  |
| m5f-call | m5f | call | 57 / 186 | 119 | 0.479 [0.383, 0.577] | **FAIL** | fails | 1.0000 |  |
| m5_2f | m5_2f | all | 146 / 300 | 190 | 0.768 [0.697, 0.842] | **FAIL** | fails | 0.9997 |  |
| m5_2f-call | m5_2f | call | 74 / 186 | 119 | 0.622 [0.525, 0.715] | **FAIL** | fails | 1.0000 |  |
| x_m3_pad | x_m3_pad | all | 144 / 300 | 190 | 0.758 [0.681, 0.836] | **FAIL** | fails | 0.9997 |  |
| x_m3_pad-call | x_m3_pad | call | 69 / 186 | 119 | 0.580 [0.483, 0.679] | **FAIL** | fails | 1.0000 |  |

Sensitivity rows (no bar of record; cannot change a verdict):
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|
| m4p_star | m4p_star | all | 140 / 300 | 190 | 0.737 [0.659, 0.818] | **FAIL** | fails | 1.0000 |  |
| m4p_star-call | m4p_star | call | 65 / 186 | 119 | 0.546 [0.446, 0.647] | **FAIL** | fails | 1.0000 |  |
| m4p_pruned | m4p_pruned | all | 144 / 300 | 190 | 0.758 [0.676, 0.843] | **FAIL** | fails | 0.9994 |  |
| m4p_pruned-call | m4p_pruned | call | 67 / 186 | 119 | 0.563 [0.460, 0.667] | **FAIL** | fails | 1.0000 |  |
| m3pruned | m3pruned | all | 169 / 300 | 190 | 0.889 [0.809, 0.973] | **FAIL** | fail-inconclusive | 0.5981 | comparator-sensitive |
| m3pruned-call | m3pruned | call | 90 / 186 | 119 | 0.756 [0.652, 0.866] | **FAIL** | fails | 0.9943 | comparator-sensitive |
| m2_oco | m2_oco | all | 112 / 300 | 190 | 0.589 [0.515, 0.665] | **FAIL** | fails | 1.0000 | below always-refuse |
| m2_oco-call | m2_oco | call | 42 / 186 | 119 | 0.353 [0.267, 0.443] | **FAIL** | fails | 1.0000 | below always-refuse |
| m5f_oco | m5f_oco | all | 130 / 300 | 190 | 0.684 [0.609, 0.760] | **FAIL** | fails | 1.0000 |  |
| m5f_oco-call | m5f_oco | call | 60 / 186 | 119 | 0.504 [0.408, 0.603] | **FAIL** | fails | 1.0000 |  |
| x_m3_pad_oco | x_m3_pad_oco | all | 148 / 300 | 190 | 0.779 [0.702, 0.857] | **FAIL** | fails | 0.9991 |  |
| x_m3_pad_oco-call | x_m3_pad_oco | call | 73 / 186 | 119 | 0.613 [0.516, 0.713] | **FAIL** | fails | 1.0000 |  |
| m2p | m2p | all | 131 / 300 | 190 | 0.689 [0.611, 0.768] | **FAIL** | fails | 1.0000 |  |
| m2p-call | m2p | call | 61 / 186 | 119 | 0.513 [0.414, 0.615] | **FAIL** | fails | 1.0000 |  |
| m2ptr | m2ptr | all | 133 / 300 | 190 | 0.700 [0.623, 0.777] | **FAIL** | fails | 1.0000 |  |
| m2ptr-call | m2ptr | call | 65 / 186 | 119 | 0.546 [0.448, 0.644] | **FAIL** | fails | 1.0000 |  |

Other comparators and oracle-call-order upper bounds:
| arm | comparator | all rows: ratio, label | call rows: ratio, label |
|---|---|---|---|
| m4w | ar6 | 0.641 fails | 0.364 fails |
| m4w | ar6_vr | 0.618 fails | 0.364 fails |
| m4w | r2_ar8_vr | 0.602 fails | 0.361 fails |
| m4p | ar6 | 0.761 fails | 0.551 fails |
| m4p | ar6_vr | 0.733 fails | 0.551 fails |
| m4p | r2_ar8_vr | 0.714 fails | 0.546 fails |
| m4poe | ar6 | 0.750 fails | 0.534 fails |
| m4poe | ar6_vr | 0.723 fails | 0.534 fails |
| m4poe | r2_ar8_vr | 0.704 fails | 0.529 fails |
| m4k2 | ar6 | 0.755 fails | 0.542 fails |
| m4k2 | ar6_vr | 0.728 fails | 0.542 fails |
| m4k2 | r2_ar8_vr | 0.709 fails | 0.538 fails |
| m5f | ar6 | 0.690 fails | 0.483 fails |
| m5f | ar6_vr | 0.665 fails | 0.483 fails |
| m5f | r2_ar8_vr | 0.648 fails | 0.479 fails |
| m5f_oco | oracle call order vs A* | 0.684 fails | 0.504 fails |
| m5_2f | ar6 | 0.793 fails | 0.627 fails |
| m5_2f | ar6_vr | 0.764 fails | 0.627 fails |
| m5_2f | r2_ar8_vr | 0.745 fails | 0.622 fails |
| x_m3_pad | ar6 | 0.783 fails | 0.585 fails |
| x_m3_pad | ar6_vr | 0.754 fails | 0.585 fails |
| x_m3_pad | r2_ar8_vr | 0.735 fails | 0.580 fails |
| x_m3_pad_oco | oracle call order vs A* | 0.779 fails | 0.613 fails |
| m3 | ar6 | 0.897 fail-inconclusive | 0.763 fails |
| m3 | ar6_vr | 0.864 fail-inconclusive | 0.763 fails |
| m3 | r2_ar8_vr | 0.842 fail-inconclusive | 0.756 fails |

## Call rows / refusal rows vs r2_ar8
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | call rows (n 186) | / r2_ar8 [CI] | noninf p | refusal rows (n 114) | / r2_ar8 [CI] | outputs `[]` |
|---|---|---|---|---|---|---|
| always refuse | 0.000 | 0.000 | - | 1.000 | 1.606 | 300 (all rows: 0.380, / r2_ar8 0.600) |
| ar6 | 0.634 | 0.992 [0.923, 1.062] | 0.003 | 0.579 | 0.930 [0.864, 0.986] | 82 |
| r2_ar8 | 0.640 | 1.000 [1.000, 1.000] | 0.000 | 0.623 | 1.000 [1.000, 1.000] | 86 |
| ar6_vr | 0.634 | 0.992 [0.923, 1.062] | 0.003 | 0.640 | 1.028 [0.944, 1.125] | 90 |
| r2_ar8_vr | 0.640 | 1.000 [1.000, 1.000] | 0.000 | 0.675 | 1.085 [1.026, 1.164] | 92 |
| m1_S1 | 0.134 | 0.210 [0.138, 0.289] | 1.000 | 0.632 | 1.014 [0.917, 1.121] | 97 |
| m1_S2 | 0.237 | 0.370 [0.280, 0.466] | 1.000 | 0.623 | 1.000 [0.906, 1.100] | 95 |
| m2 | 0.226 | 0.353 [0.267, 0.443] | 1.000 | 0.614 | 0.986 [0.897, 1.082] | 88 |
| m2_oco | 0.226 | 0.353 [0.267, 0.443] | 1.000 | 0.614 | 0.986 [0.897, 1.082] | 88 |
| m3 | 0.484 | 0.756 [0.652, 0.866] | 0.994 | 0.658 | 1.056 [0.964, 1.164] | 91 |
| m3pruned | 0.484 | 0.756 [0.652, 0.866] | 0.994 | 0.693 | 1.113 [1.012, 1.242] | 96 |
| m2p | 0.328 | 0.513 [0.414, 0.615] | 1.000 | 0.614 | 0.986 [0.897, 1.082] | 88 |
| m2ptr | 0.349 | 0.546 [0.448, 0.644] | 1.000 | 0.596 | 0.958 [0.861, 1.061] | 90 |
| m4 | 0.323 | 0.504 [0.409, 0.600] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m4w | 0.231 | 0.361 [0.274, 0.451] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m4p | 0.349 | 0.546 [0.446, 0.647] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m4p_star | 0.349 | 0.546 [0.446, 0.647] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m4p_pruned | 0.360 | 0.563 [0.460, 0.667] | 1.000 | 0.675 | 1.085 [0.975, 1.214] | 104 |
| m4poe | 0.339 | 0.529 [0.430, 0.630] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m4k2 | 0.344 | 0.538 [0.443, 0.632] | 1.000 | 0.658 | 1.056 [0.959, 1.172] | 102 |
| m5 | 0.398 | 0.622 [0.525, 0.715] | 1.000 | 0.632 | 1.014 [0.924, 1.113] | 93 |
| m5_2f | 0.398 | 0.622 [0.525, 0.715] | 1.000 | 0.632 | 1.014 [0.924, 1.113] | 93 |
| m5f | 0.306 | 0.479 [0.383, 0.577] | 1.000 | 0.614 | 0.986 [0.904, 1.074] | 90 |
| m5f_oco | 0.323 | 0.504 [0.408, 0.603] | 1.000 | 0.614 | 0.986 [0.904, 1.074] | 90 |
| x_m3_pad | 0.371 | 0.580 [0.483, 0.679] | 1.000 | 0.658 | 1.056 [0.964, 1.164] | 91 |
| x_m3_pad_oco | 0.392 | 0.613 [0.516, 0.713] | 1.000 | 0.658 | 1.056 [0.964, 1.164] | 91 |

## Oracle structure (OS subset) and equal-information controls
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | right | exact | / r2_ar8\|OS [CI] | / r2_ar8\|OSW [CI] | reordered 2-call | same-order 2-call |
|---|---|---|---|---|---|---|---|
| always refuse | - | 0 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| os_ar6 | 178 | 136 | 0.764 | 0.971 [0.923, 1.020] | 0.883 [0.824, 0.936] | 5/7 | 8/11 |
| os_r2_ar8 | 178 | 140 | 0.787 | 1.000 [1.000, 1.000] | 0.909 [0.861, 0.952] | 6/7 | 8/11 |
| osw_ar6 | 178 | 154 | 0.865 | 1.100 [1.035, 1.174] | 1.000 [0.963, 1.038] | 5/7 | 9/11 |
| osw_r2_ar8 | 178 | 154 | 0.865 | 1.100 [1.051, 1.162] | 1.000 [1.000, 1.000] | 6/7 | 9/11 |
| os_m4 | 178 | 107 | 0.601 | 0.764 [0.686, 0.840] | 0.695 [0.617, 0.769] | 4/7 | 7/11 |
| osh_m4 | 178 | 83 | 0.466 | 0.593 [0.510, 0.676] | 0.539 [0.460, 0.617] | 3/7 | 3/11 |
| osw_m4 | 178 | 143 | 0.803 | 1.021 [0.951, 1.098] | 0.929 [0.869, 0.987] | 6/7 | 11/11 |
| osws_m4 | 178 | 132 | 0.742 | 0.943 [0.863, 1.023] | 0.857 [0.787, 0.922] | 4/7 | 10/11 |
| os_m4p | 178 | 110 | 0.618 | 0.786 [0.703, 0.869] | 0.714 [0.635, 0.791] | 4/7 | 5/11 |
| osws_m4p | 178 | 139 | 0.781 | 0.993 [0.907, 1.089] | 0.903 [0.829, 0.979] | 4/7 | 6/11 |
| os_m5 | 178 | 97 | 0.545 | 0.693 [0.611, 0.775] | 0.630 [0.549, 0.709] | 4/7 | 5/11 |
| os_m5_2f | 178 | 97 | 0.545 | 0.693 [0.611, 0.775] | 0.630 [0.549, 0.709] | 4/7 | 5/11 |
| os_m5f | 178 | 85 | 0.478 | 0.607 [0.523, 0.689] | 0.552 [0.471, 0.629] | 5/7 | 4/11 |
| os_m5f_canon | 178 | 81 | 0.455 | 0.579 [0.493, 0.662] | 0.526 [0.444, 0.604] | 1/7 | 4/11 |
| os_m2 | 178 | 73 | 0.410 | 0.521 [0.434, 0.610] | 0.474 [0.392, 0.555] | 3/7 | 4/11 |
| os_m2_canon | 178 | 71 | 0.399 | 0.507 [0.421, 0.594] | 0.461 [0.382, 0.541] | 1/7 | 4/11 |
| osw_m2 | 178 | 135 | 0.758 | 0.964 [0.888, 1.047] | 0.877 [0.813, 0.938] | 6/7 | 11/11 |
| osw_m2_canon | 178 | 131 | 0.736 | 0.936 [0.856, 1.022] | 0.851 [0.784, 0.915] | 2/7 | 11/11 |
| osws_m2 | 178 | 120 | 0.674 | 0.857 [0.770, 0.953] | 0.779 [0.705, 0.853] | 4/7 | 9/11 |
| os_m2p | 178 | 95 | 0.534 | 0.679 [0.592, 0.763] | 0.617 [0.532, 0.700] | 3/7 | 4/11 |
| osw_m2p | 178 | 135 | 0.758 | 0.964 [0.872, 1.068] | 0.877 [0.797, 0.960] | 3/7 | 8/11 |
| osws_m2p | 178 | 118 | 0.663 | 0.843 [0.746, 0.943] | 0.766 [0.681, 0.852] | 3/7 | 5/11 |
| os_m3 | 178 | 105 | 0.590 | 0.750 [0.662, 0.840] | 0.682 [0.599, 0.765] | 2/7 | 7/11 |
| osws_m3 | 178 | 130 | 0.730 | 0.929 [0.836, 1.029] | 0.844 [0.764, 0.926] | 3/7 | 7/11 |
| os_m1 | 178 | 48 | 0.270 | 0.343 [0.262, 0.429] | 0.312 [0.238, 0.389] | 4/7 | 2/11 |
| osw_m1 | 178 | 94 | 0.528 | 0.671 [0.583, 0.761] | 0.610 [0.529, 0.689] | 5/7 | 2/11 |
| osws_unif (expected, no model) | 178 | 109.4 | 0.615 | - | - | - | - |

## Two-call rows, reordered vs same order
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | reordered 2-call rows | same-order 2-call rows |
|---|---|---|
| always refuse | 0 | 0 |
| ar6 | 5/7 | 7/11 |
| r2_ar8 | 6/7 | 8/11 |
| ar6_vr | 0/0 | 12/18 |
| r2_ar8_vr | 0/0 | 14/18 |
| m1_S1 | 3/7 | 2/11 |
| m1_S2 | 3/7 | 4/11 |
| m2 | 0/7 | 3/11 |
| m2_oco | 0/7 | 3/11 |
| m3 | 1/7 | 6/11 |
| m3pruned | 1/7 | 6/11 |
| m2p | 0/7 | 3/11 |
| m2ptr | 2/7 | 3/11 |
| m4 | 3/7 | 4/11 |
| m4w | 2/7 | 3/11 |
| m4p | 3/7 | 4/11 |
| m4p_star | 3/7 | 4/11 |
| m4p_pruned | 3/7 | 4/11 |
| m4poe | 3/7 | 4/11 |
| m4k2 | 3/7 | 4/11 |
| m5 | 4/7 | 4/11 |
| m5_2f | 4/7 | 4/11 |
| m5f | 0/7 | 3/11 |
| m5f_oco | 3/7 | 3/11 |
| x_m3_pad | 0/7 | 3/11 |
| x_m3_pad_oco | 4/7 | 3/11 |

## Named quantities (no bar)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- pointer / fill disagreement (M4): 0.246 of 354 pointer-width slots
- fill accuracy among same-width candidates (m4): 0.925 vs uniform 0.531 over 133 slots (all slot kinds, design 1.1); copy and enum slots only: 0.938 vs uniform 0.443 over 112 slots (number and e-mail slots left out: there the fill chooses in the grammar's free language, not among the pointer's candidates, and 1 / candidates is not its chance level)
- fill accuracy among same-width candidates (os_m4): 0.922 vs uniform 0.564 over 205 slots (all slot kinds, design 1.1); copy and enum slots only: 0.944 vs uniform 0.449 over 162 slots (number and e-mail slots left out: there the fill chooses in the grammar's free language, not among the pointer's candidates, and 1 / candidates is not its chance level)
- fallback rows (m4; a slot whose width came from the width head): 14; right there 0 (m4p: 0); ids ['heldout_fresh4_0003', 'heldout_fresh4_0017', 'heldout_fresh4_0019', 'heldout_fresh4_0047', 'heldout_fresh4_0048', 'heldout_fresh4_0097', 'heldout_fresh4_0155', 'heldout_fresh4_0158', 'heldout_fresh4_0160', 'heldout_fresh4_0199', 'heldout_fresh4_0254', 'heldout_fresh4_0272', 'heldout_fresh4_0285', 'heldout_fresh4_0298']
- fallback rows (os_m4; a slot whose width came from the width head): 2; right there 0 (os_m4p: 0); ids ['heldout_fresh4_0155', 'heldout_fresh4_0275']

## Decomposition (a failed render is a CALL decision)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | exact | parse fail | refusal-vs-call | tool names | #calls/keys | value wrong | refusal ok / false ref / false call | struct_acc | value acc given struct | str anatomy | excess call-row errors vs AR6 (struct, value) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar6 | 300 | 184 | 0 | 64 | 9 | 7 | 36 | 236 / 16 / 48 | 0.733 | 0.766 | {'num_or_other': 4, 'str_other': 19, 'str_longer': 8, 'str_trunc': 10} | +0, +0 |
| r2_ar8 | 300 | 190 | 0 | 58 | 12 | 8 | 32 | 242 / 15 / 43 | 0.740 | 0.788 | {'num_or_other': 4, 'str_other': 17, 'str_longer': 1, 'str_trunc': 13} | +3, -4 |
| ar6_vr | 300 | 191 | 0 | 58 | 9 | 7 | 35 | 242 / 17 / 41 | 0.753 | 0.771 | {'str_other': 19, 'str_longer': 8, 'str_trunc': 10, 'num_or_other': 3} | +1, -1 |
| r2_ar8_vr | 300 | 196 | 0 | 52 | 12 | 8 | 32 | 248 / 15 / 37 | 0.760 | 0.788 | {'num_or_other': 4, 'str_other': 17, 'str_longer': 1, 'str_trunc': 13} | +3, -4 |
| m1_S1 | 300 | 97 | 0 | 67 | 52 | 26 | 58 | 233 / 25 / 42 | 0.517 | 0.301 | {'str_other': 39, 'num_or_other': 16, 'str_longer': 14, 'str_trunc': 9} | +71, +22 |
| m1_S2 | 300 | 115 | 0 | 67 | 45 | 19 | 54 | 233 / 24 / 43 | 0.563 | 0.449 | {'num_or_other': 14, 'str_other': 29, 'str_longer': 15, 'str_trunc': 14} | +56, +18 |
| m2 | 300 | 112 | 0 | 62 | 44 | 10 | 72 | 238 / 18 / 44 | 0.613 | 0.368 | {'str_other': 55, 'str_longer': 20, 'num_or_other': 9, 'str_trunc': 13} | +40, +36 |
| m2_oco | 300 | 112 | 0 | 62 | 44 | 10 | 72 | 238 / 18 / 44 | 0.613 | 0.368 | {'str_other': 55, 'str_longer': 20, 'num_or_other': 9, 'str_trunc': 13} | +40, +36 |
| m3 | 300 | 165 | 12 | 48 | 8 | 3 | 64 | 245 / 16 / 39 | 0.763 | 0.584 | {'str_other': 48, 'str_trunc': 23, 'str_longer': 7} | +0, +28 |
| m3pruned | 300 | 169 | 0 | 52 | 10 | 3 | 66 | 248 / 17 / 35 | 0.783 | 0.577 | {'str_other': 50, 'str_trunc': 24, 'str_longer': 7} | -2, +30 |
| m2p | 300 | 131 | 17 | 54 | 37 | 8 | 53 | 238 / 18 / 44 | 0.613 | 0.535 | {'str_other': 35, 'str_trunc': 20, 'str_longer': 10, 'num_or_other': 1} | +40, +17 |
| m2ptr | 300 | 133 | 18 | 58 | 30 | 10 | 51 | 232 / 22 / 46 | 0.613 | 0.560 | {'str_other': 33, 'str_trunc': 18, 'str_longer': 10, 'num_or_other': 2} | +38, +15 |
| m4 | 300 | 135 | 0 | 66 | 38 | 10 | 51 | 234 / 27 / 39 | 0.620 | 0.541 | {'str_other': 24, 'str_trunc': 17, 'str_longer': 15, 'num_or_other': 5} | +43, +15 |
| m4w | 300 | 118 | 0 | 66 | 38 | 10 | 68 | 234 / 27 / 39 | 0.620 | 0.387 | {'str_other': 57, 'str_longer': 14, 'num_or_other': 9, 'str_trunc': 11} | +43, +32 |
| m4p | 300 | 140 | 14 | 60 | 31 | 9 | 46 | 234 / 27 / 39 | 0.620 | 0.586 | {'str_other': 15, 'str_trunc': 21, 'str_longer': 16, 'num_or_other': 2} | +43, +10 |
| m4p_star | 300 | 140 | 14 | 60 | 31 | 9 | 46 | 234 / 27 / 39 | 0.620 | 0.586 | {'str_other': 15, 'str_trunc': 21, 'str_longer': 16, 'num_or_other': 2} | +43, +10 |
| m4p_pruned | 300 | 144 | 0 | 64 | 34 | 9 | 49 | 236 / 27 / 37 | 0.643 | 0.578 | {'str_other': 17, 'str_trunc': 21, 'str_longer': 17, 'num_or_other': 2} | +38, +13 |
| m4poe | 300 | 138 | 0 | 66 | 38 | 10 | 48 | 234 / 27 / 39 | 0.620 | 0.568 | {'str_other': 18, 'str_trunc': 18, 'str_longer': 15, 'num_or_other': 5} | +43, +12 |
| m4k2 | 300 | 139 | 0 | 66 | 38 | 10 | 47 | 234 / 27 / 39 | 0.620 | 0.577 | {'str_other': 24, 'str_trunc': 17, 'str_longer': 11, 'num_or_other': 5} | +43, +11 |
| m5 | 300 | 146 | 0 | 63 | 16 | 5 | 70 | 237 / 21 / 42 | 0.720 | 0.514 | {'str_other': 31, 'str_trunc': 55, 'num_or_other': 7} | +10, +34 |
| m5_2f | 300 | 146 | 0 | 63 | 16 | 5 | 70 | 237 / 21 / 42 | 0.720 | 0.514 | {'str_other': 32, 'str_trunc': 55, 'num_or_other': 7} | +10, +34 |
| m5f | 300 | 127 | 0 | 64 | 26 | 8 | 75 | 236 / 20 / 44 | 0.673 | 0.432 | {'str_other': 45, 'num_or_other': 10, 'str_trunc': 49} | +22, +39 |
| m5f_oco | 300 | 130 | 0 | 64 | 26 | 8 | 72 | 236 / 20 / 44 | 0.673 | 0.455 | {'str_other': 38, 'num_or_other': 9, 'str_trunc': 50} | +22, +36 |
| x_m3_pad | 300 | 144 | 0 | 55 | 12 | 4 | 85 | 245 / 16 / 39 | 0.763 | 0.448 | {'str_other': 51, 'num_or_other': 13, 'str_trunc': 52} | +0, +49 |
| x_m3_pad_oco | 300 | 148 | 0 | 55 | 12 | 4 | 81 | 245 / 16 / 39 | 0.763 | 0.474 | {'str_other': 41, 'num_or_other': 12, 'str_trunc': 53} | +0, +45 |
| os_ar6 | 178 | 136 | 0 | 0 | 0 | 0 | 42 | 178 / 0 / 0 | 1.000 | 0.764 | {'num_or_other': 6, 'str_other': 22, 'str_longer': 12, 'str_trunc': 8} | - |
| os_r2_ar8 | 178 | 140 | 0 | 0 | 0 | 0 | 38 | 178 / 0 / 0 | 1.000 | 0.787 | {'num_or_other': 7, 'str_other': 20, 'str_longer': 2, 'str_trunc': 12} | - |
| osw_ar6 | 178 | 154 | 0 | 0 | 0 | 0 | 24 | 178 / 0 / 0 | 1.000 | 0.865 | {'num_or_other': 6, 'str_other': 20, 'str_trunc': 1} | - |
| osw_r2_ar8 | 178 | 154 | 0 | 0 | 0 | 0 | 24 | 178 / 0 / 0 | 1.000 | 0.865 | {'num_or_other': 7, 'str_other': 17} | - |
| os_m4 | 178 | 107 | 0 | 0 | 0 | 0 | 71 | 178 / 0 / 0 | 1.000 | 0.601 | {'str_other': 36, 'num_or_other': 11, 'str_trunc': 19, 'str_longer': 18} | - |
| osh_m4 | 178 | 83 | 0 | 0 | 0 | 0 | 95 | 178 / 0 / 0 | 1.000 | 0.466 | {'str_other': 81, 'num_or_other': 16, 'str_longer': 14, 'str_trunc': 13} | - |
| osw_m4 | 178 | 143 | 0 | 0 | 0 | 0 | 35 | 178 / 0 / 0 | 1.000 | 0.803 | {'num_or_other': 10, 'str_other': 24, 'str_longer': 1, 'str_trunc': 1} | - |
| osws_m4 | 178 | 132 | 0 | 0 | 0 | 0 | 46 | 178 / 0 / 0 | 1.000 | 0.742 | {'str_other': 35, 'num_or_other': 11, 'str_longer': 1, 'str_trunc': 2} | - |
| os_m4p | 178 | 110 | 2 | 0 | 0 | 0 | 66 | 178 / 0 / 0 | 1.000 | 0.618 | {'str_other': 30, 'str_trunc': 24, 'str_longer': 19, 'num_or_other': 2} | - |
| osws_m4p | 178 | 139 | 2 | 0 | 0 | 0 | 37 | 178 / 0 / 0 | 1.000 | 0.781 | {'str_other': 34, 'str_trunc': 3, 'num_or_other': 2, 'str_longer': 1} | - |
| os_m5 | 178 | 97 | 0 | 0 | 0 | 0 | 81 | 178 / 0 / 0 | 1.000 | 0.545 | {'num_or_other': 15, 'str_other': 35, 'str_trunc': 55} | - |
| os_m5_2f | 178 | 97 | 0 | 0 | 0 | 0 | 81 | 178 / 0 / 0 | 1.000 | 0.545 | {'num_or_other': 14, 'str_other': 37, 'str_trunc': 54} | - |
| os_m5f | 178 | 85 | 0 | 0 | 0 | 0 | 93 | 178 / 0 / 0 | 1.000 | 0.478 | {'str_other': 48, 'num_or_other': 19, 'str_trunc': 54} | - |
| os_m5f_canon | 178 | 81 | 0 | 0 | 0 | 0 | 97 | 178 / 0 / 0 | 1.000 | 0.455 | {'str_other': 58, 'num_or_other': 21, 'str_trunc': 53} | - |
| os_m2 | 178 | 73 | 0 | 0 | 0 | 0 | 105 | 178 / 0 / 0 | 1.000 | 0.410 | {'str_other': 81, 'num_or_other': 21, 'str_longer': 22, 'str_trunc': 17} | - |
| os_m2_canon | 178 | 71 | 0 | 0 | 0 | 0 | 107 | 178 / 0 / 0 | 1.000 | 0.399 | {'str_other': 86, 'num_or_other': 23, 'str_longer': 22, 'str_trunc': 17} | - |
| osw_m2 | 178 | 135 | 0 | 0 | 0 | 0 | 43 | 178 / 0 / 0 | 1.000 | 0.758 | {'str_other': 31, 'num_or_other': 13, 'str_longer': 1, 'str_trunc': 1} | - |
| osw_m2_canon | 178 | 131 | 0 | 0 | 0 | 0 | 47 | 178 / 0 / 0 | 1.000 | 0.736 | {'str_other': 38, 'num_or_other': 15, 'str_longer': 1, 'str_trunc': 1} | - |
| osws_m2 | 178 | 120 | 0 | 0 | 0 | 0 | 58 | 178 / 0 / 0 | 1.000 | 0.674 | {'str_other': 42, 'num_or_other': 20, 'str_longer': 1, 'str_trunc': 1} | - |
| os_m2p | 178 | 95 | 2 | 0 | 0 | 0 | 81 | 178 / 0 / 0 | 1.000 | 0.534 | {'str_other': 59, 'str_trunc': 26, 'str_longer': 13, 'num_or_other': 2} | - |
| osw_m2p | 178 | 135 | 2 | 0 | 0 | 0 | 41 | 178 / 0 / 0 | 1.000 | 0.758 | {'str_other': 42, 'str_longer': 1, 'str_trunc': 1, 'num_or_other': 1} | - |
| osws_m2p | 178 | 118 | 2 | 0 | 0 | 0 | 58 | 178 / 0 / 0 | 1.000 | 0.663 | {'str_other': 63, 'str_longer': 1, 'str_trunc': 3, 'num_or_other': 2} | - |
| os_m3 | 178 | 105 | 2 | 0 | 0 | 0 | 71 | 178 / 0 / 0 | 1.000 | 0.590 | {'str_other': 49, 'str_trunc': 25, 'str_longer': 10, 'num_or_other': 1} | - |
| osws_m3 | 178 | 130 | 2 | 0 | 0 | 0 | 46 | 178 / 0 / 0 | 1.000 | 0.730 | {'str_other': 51, 'str_longer': 1, 'str_trunc': 1, 'num_or_other': 1} | - |
| os_m1 | 178 | 48 | 17 | 0 | 0 | 0 | 113 | 178 / 0 / 0 | 1.000 | 0.270 | {'str_other': 85, 'num_or_other': 33, 'str_longer': 21, 'str_trunc': 9} | - |
| osw_m1 | 178 | 94 | 0 | 0 | 0 | 0 | 84 | 178 / 0 / 0 | 1.000 | 0.528 | {'str_other': 65, 'num_or_other': 33, 'str_longer': 2} | - |

## Value accuracy per slot kind, gold structure
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | enum | number | string | format |
|---|---|---|---|---|
| os_ar6 | 110/115 = 0.96 | 41/47 = 0.87 | 73/105 = 0.70 | 1/6 = 0.17 |
| os_r2_ar8 | 112/115 = 0.97 | 40/47 = 0.85 | 78/105 = 0.74 | 2/6 = 0.33 |
| osw_ar6 | 110/115 = 0.96 | 41/47 = 0.87 | 94/105 = 0.90 | 1/6 = 0.17 |
| osw_r2_ar8 | 112/115 = 0.97 | 40/47 = 0.85 | 95/105 = 0.90 | 2/6 = 0.33 |
| os_m4 | 103/115 = 0.90 | 36/47 = 0.77 | 50/105 = 0.48 | 0/6 = 0.00 |
| osh_m4 | 100/115 = 0.87 | 31/47 = 0.66 | 18/105 = 0.17 | 0/6 = 0.00 |
| osw_m4 | 115/115 = 1.00 | 37/47 = 0.79 | 85/105 = 0.81 | 0/6 = 0.00 |
| osws_m4 | 103/115 = 0.90 | 36/47 = 0.77 | 85/105 = 0.81 | 0/6 = 0.00 |
| os_m4p | 95/115 = 0.83 | 43/47 = 0.91 | 58/105 = 0.55 | 0/6 = 0.00 |
| osws_m4p | 95/115 = 0.83 | 43/47 = 0.91 | 93/105 = 0.89 | 0/6 = 0.00 |
| os_m5 | 106/115 = 0.92 | 32/47 = 0.68 | 30/105 = 0.29 | 0/6 = 0.00 |
| os_m5_2f | 106/115 = 0.92 | 33/47 = 0.70 | 29/105 = 0.28 | 0/6 = 0.00 |
| os_m5f | 101/115 = 0.88 | 28/47 = 0.60 | 23/105 = 0.22 | 0/6 = 0.00 |
| os_m5f_canon | 92/115 = 0.80 | 26/47 = 0.55 | 23/105 = 0.22 | 0/6 = 0.00 |
| os_m2 | 96/115 = 0.83 | 26/47 = 0.55 | 10/105 = 0.10 | 0/6 = 0.00 |
| os_m2_canon | 91/115 = 0.79 | 24/47 = 0.51 | 10/105 = 0.10 | 0/6 = 0.00 |
| osw_m2 | 107/115 = 0.93 | 34/47 = 0.72 | 86/105 = 0.82 | 0/6 = 0.00 |
| osw_m2_canon | 101/115 = 0.88 | 32/47 = 0.68 | 85/105 = 0.81 | 0/6 = 0.00 |
| osws_m2 | 96/115 = 0.83 | 27/47 = 0.57 | 86/105 = 0.82 | 0/6 = 0.00 |
| os_m2p | 69/115 = 0.60 | 43/47 = 0.91 | 59/105 = 0.56 | 0/6 = 0.00 |
| osw_m2p | 91/115 = 0.79 | 44/47 = 0.94 | 90/105 = 0.86 | 1/6 = 0.17 |
| osws_m2p | 69/115 = 0.60 | 43/47 = 0.91 | 90/105 = 0.86 | 0/6 = 0.00 |
| os_m3 | 81/115 = 0.70 | 44/47 = 0.94 | 60/105 = 0.57 | 1/6 = 0.17 |
| osws_m3 | 81/115 = 0.70 | 44/47 = 0.94 | 91/105 = 0.87 | 1/6 = 0.17 |
| os_m1 | 68/115 = 0.59 | 8/47 = 0.17 | 26/105 = 0.25 | 0/6 = 0.00 |
| osw_m1 | 96/115 = 0.83 | 14/47 = 0.30 | 63/105 = 0.60 | 0/6 = 0.00 |

## Width accuracy by source (struct_ok call rows)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm (width source) | string | enum | number | format |
|---|---|---|---|---|
| m4 (pointer, selected wsrc) | 47/86 = 0.55 | 65/70 = 0.93 | 21/23 = 0.91 | 0/5 = 0.00 |
| m4w (M4 width head) | 19/86 = 0.22 | 64/70 = 0.91 | 15/23 = 0.65 | 0/5 = 0.00 |
| m2 (M2 frozen width head) | 12/85 = 0.14 | 54/59 = 0.92 | 20/26 = 0.77 | 1/5 = 0.20 |
| os_m4 (pointer, gold structure) | 59/105 = 0.56 | 103/115 = 0.90 | 44/47 = 0.94 | 0/6 = 0.00 |
| osh_m4 (M4 width head, gold structure) | 21/105 = 0.20 | 100/115 = 0.87 | 30/47 = 0.64 | 0/6 = 0.00 |
| os_m2 (M2 frozen width head, gold structure) | 12/105 = 0.11 | 104/115 = 0.90 | 36/47 = 0.77 | 2/6 = 0.33 |

## Terciles by r3a best_ratio
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | T1 (best_ratio 0.38-0.51, n 100) | T2 (best_ratio 0.51-0.58, n 100) | T3 (best_ratio 0.58-0.76, n 100) |
|---|---|---|---|
| ar6 | 0.530 (/AR6 1.000) | 0.620 (/AR6 1.000) | 0.690 (/AR6 1.000) |
| r2_ar8 | 0.560 (/AR6 1.057) | 0.630 (/AR6 1.016) | 0.710 (/AR6 1.029) |
| ar6_vr | 0.550 (/AR6 1.038) | 0.640 (/AR6 1.032) | 0.720 (/AR6 1.043) |
| r2_ar8_vr | 0.570 (/AR6 1.075) | 0.650 (/AR6 1.048) | 0.740 (/AR6 1.072) |
| m1_S1 | 0.250 (/AR6 0.472) | 0.340 (/AR6 0.548) | 0.380 (/AR6 0.551) |
| m1_S2 | 0.310 (/AR6 0.585) | 0.420 (/AR6 0.677) | 0.420 (/AR6 0.609) |
| m2 | 0.300 (/AR6 0.566) | 0.410 (/AR6 0.661) | 0.410 (/AR6 0.594) |
| m2_oco | 0.300 (/AR6 0.566) | 0.410 (/AR6 0.661) | 0.410 (/AR6 0.594) |
| m3 | 0.540 (/AR6 1.019) | 0.550 (/AR6 0.887) | 0.560 (/AR6 0.812) |
| m3pruned | 0.540 (/AR6 1.019) | 0.570 (/AR6 0.919) | 0.580 (/AR6 0.841) |
| m2p | 0.390 (/AR6 0.736) | 0.440 (/AR6 0.710) | 0.480 (/AR6 0.696) |
| m2ptr | 0.380 (/AR6 0.717) | 0.470 (/AR6 0.758) | 0.480 (/AR6 0.696) |
| m4 | 0.340 (/AR6 0.642) | 0.480 (/AR6 0.774) | 0.530 (/AR6 0.768) |
| m4w | 0.240 (/AR6 0.453) | 0.440 (/AR6 0.710) | 0.500 (/AR6 0.725) |
| m4p | 0.400 (/AR6 0.755) | 0.480 (/AR6 0.774) | 0.520 (/AR6 0.754) |
| m4p_star | 0.400 (/AR6 0.755) | 0.480 (/AR6 0.774) | 0.520 (/AR6 0.754) |
| m4p_pruned | 0.400 (/AR6 0.755) | 0.500 (/AR6 0.806) | 0.540 (/AR6 0.783) |
| m4poe | 0.370 (/AR6 0.698) | 0.480 (/AR6 0.774) | 0.530 (/AR6 0.768) |
| m4k2 | 0.360 (/AR6 0.679) | 0.470 (/AR6 0.758) | 0.560 (/AR6 0.812) |
| m5 | 0.370 (/AR6 0.698) | 0.520 (/AR6 0.839) | 0.570 (/AR6 0.826) |
| m5_2f | 0.370 (/AR6 0.698) | 0.520 (/AR6 0.839) | 0.570 (/AR6 0.826) |
| m5f | 0.360 (/AR6 0.679) | 0.430 (/AR6 0.694) | 0.480 (/AR6 0.696) |
| m5f_oco | 0.360 (/AR6 0.679) | 0.450 (/AR6 0.726) | 0.490 (/AR6 0.710) |
| x_m3_pad | 0.390 (/AR6 0.736) | 0.500 (/AR6 0.806) | 0.550 (/AR6 0.797) |
| x_m3_pad_oco | 0.390 (/AR6 0.736) | 0.520 (/AR6 0.839) | 0.570 (/AR6 0.826) |

## Pooled fresh3 + fresh4, reference arms only (fresh4 alone is the one-shot verdict; this is the estimate)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
**as scored** (comparator on the pooled rows: r2_ar8; always refuse 0.380; )
| quantity | n | right | AR right | ratio [stratified CI] | label |
|---|---|---|---|---|---|
| m3 / r2_ar8, all rows | 600 | 311 | 350 | 0.889 [0.827, 0.952] | fail-inconclusive |
| m3 / r2_ar8, call rows | 372 | 164 | 215 | 0.763 [0.681, 0.851] | fails |
| m2 / r2_ar8, all rows | 600 | 218 | 350 | 0.623 [0.565, 0.681] | fails |
| m2 / r2_ar8, call rows | 372 | 80 | 215 | 0.372 [0.306, 0.442] | fails |
| m1_S2 / r2_ar8, all rows | 600 | 224 | 350 | 0.640 [0.581, 0.702] | fails |
| m1_S2 / r2_ar8, call rows | 372 | 86 | 215 | 0.400 [0.332, 0.474] | fails |
| ar6 / r2_ar8, all rows | 600 | 339 | 350 | 0.969 [0.929, 1.009] | pass-holds |
| os_m2 / os_r2_ar8, OS rows | 356 | 153 | 274 | 0.558 [0.496, 0.620] | fails |
| osw_m2 / os_r2_ar8, OS rows | 356 | 264 | 274 | 0.964 [0.906, 1.023] | no verdict (unequal oracle) |
| os_m3 / os_r2_ar8, OS rows | 356 | 206 | 274 | 0.752 [0.688, 0.817] | fails |

**without fresh3's four leading at / on rows** (comparator on the pooled rows: r2_ar8; always refuse 0.383; )
| quantity | n | right | AR right | ratio [stratified CI] | label |
|---|---|---|---|---|---|
| m3 / r2_ar8, all rows | 596 | 311 | 350 | 0.889 [0.825, 0.952] | fail-inconclusive |
| m3 / r2_ar8, call rows | 368 | 164 | 215 | 0.763 [0.681, 0.852] | fails |
| m2 / r2_ar8, all rows | 596 | 218 | 350 | 0.623 [0.566, 0.683] | fails |
| m2 / r2_ar8, call rows | 368 | 80 | 215 | 0.372 [0.306, 0.441] | fails |
| m1_S2 / r2_ar8, all rows | 596 | 224 | 350 | 0.640 [0.579, 0.701] | fails |
| m1_S2 / r2_ar8, call rows | 368 | 86 | 215 | 0.400 [0.332, 0.472] | fails |
| ar6 / r2_ar8, all rows | 596 | 339 | 350 | 0.969 [0.929, 1.009] | pass-holds |
| os_m2 / os_r2_ar8, OS rows | 352 | 153 | 274 | 0.558 [0.498, 0.620] | fails |
| osw_m2 / os_r2_ar8, OS rows | 352 | 263 | 274 | 0.960 [0.903, 1.019] | no verdict (unequal oracle) |
| os_m3 / os_r2_ar8, OS rows | 352 | 206 | 274 | 0.752 [0.687, 0.815] | fails |


## Speed, three accountings side by side (H7d; S1 is never quoted alone)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| file | device | arm vs AR | fwd/row | S1 decode-only [CI] | S2 prefill + decode [CI] | S3 engine + head: ms / fl20 / fl8 [CI of the least favourable] | claims S1 S2 S3 (cpu1) | load avg start -> end | verify text, forwards | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| r5_bench_r7b_m4_cpu1.json | cpu1 | m4_S1 vs car_copy_range | 0.61 | 2.67x [2.318, 3.083] | 1.24x [1.200, 1.279] | 0.67 / 0.64 / 0.61 [0.529, 0.704] | yes yes no | 1.9 -> 5.5 | 64/64, 64/64 |  |
| r5_bench_r7b_m4w_cpu1.json | cpu1 | m4w_S1 vs car_copy_range | 0.58 | 3.02x [2.612, 3.509] | 1.26x [1.218, 1.301] | 0.73 / 0.70 / 0.66 [0.572, 0.766] | yes yes no | 2.0 -> 3.1 | 64/64, 64/64 |  |
| r5_bench_r7b_m4p_cpu1.json | cpu1 | m4p_S1 vs car_copy_range | 0.00 | 15.22x [12.810, 17.583] | 1.38x [1.320, 1.431] | 4.81 / 4.81 / 4.81 [4.101, 5.513] | yes yes yes | 1.9 -> 2.8 | 64/64, 64/64 |  |
| r5_bench_r7b_m4k2_cpu1.json | cpu1 | m4k2_S1 vs car_copy_range | 1.17 | 1.61x [1.401, 1.862] | 1.15x [1.115, 1.186] | 0.39 / 0.37 / 0.35 [0.300, 0.403] | yes yes no | 1.9 -> 2.7 | 64/64, 64/64 | 1% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_cpu1.json | cpu1 | m5_S1 vs car_copy_range | 0.72 | 2.41x [2.149, 2.672] | 1.22x [1.187, 1.259] | 0.52 / 0.49 / 0.46 [0.416, 0.511] | yes yes no | 2.0 -> 2.6 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_2f_cpu1.json | cpu1 | m5_2f_S1 vs car_copy_range | 1.39 | 1.44x [1.292, 1.597] | 1.13x [1.100, 1.158] | 0.29 / 0.28 / 0.26 [0.230, 0.288] | yes yes no | 1.8 -> 2.4 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m4_cpu1_other.json | cpu1 | m4_S1 vs car_copy_range | 0.61 | 3.00x [2.622, 3.450] | 1.27x [1.224, 1.311] | 0.71 / 0.68 / 0.64 [0.560, 0.735] | yes yes no | 2.1 -> 2.6 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0 |
| r5_bench_r7b_m5_cpu1_other.json | cpu1 | m5_S1 vs car_copy_range | 0.72 | 2.56x [2.282, 2.875] | 1.24x [1.203, 1.285] | 0.54 / 0.51 / 0.48 [0.434, 0.536] | yes yes no | 2.0 -> 2.8 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m4_cpu4.json | cpu4 | m4_S1 vs car_copy_range | 0.61 | 3.06x [2.676, 3.528] | 1.34x [1.288, 1.395] | 0.67 / 0.64 / 0.60 [0.527, 0.697] | - | 2.0 -> 11.7 | 64/64, 64/64 |  |
| r5_bench_r7b_m4w_cpu4.json | cpu4 | m4w_S1 vs car_copy_range | 0.58 | 3.39x [2.943, 3.935] | 1.37x [1.312, 1.421] | 0.73 / 0.70 / 0.65 [0.568, 0.766] | - | 2.0 -> 3.5 | 64/64, 64/64 |  |
| r5_bench_r7b_m4p_cpu4.json | cpu4 | m4p_S1 vs car_copy_range | 0.00 | 16.87x [14.266, 19.430] | 1.52x [1.446, 1.602] | 4.62 / 4.62 / 4.62 [3.954, 5.276] | - | 2.2 -> 3.4 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0 |
| r5_bench_r7b_m4k2_cpu4.json | cpu4 | m4k2_S1 vs car_copy_range | 1.17 | 1.79x [1.547, 2.081] | 1.22x [1.177, 1.270] | 0.38 / 0.36 / 0.34 [0.294, 0.399] | - | 2.1 -> 3.7 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0; 1% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_cpu4.json | cpu4 | m5_S1 vs car_copy_range | 0.72 | 2.64x [2.366, 2.928] | 1.31x [1.266, 1.358] | 0.52 / 0.49 / 0.46 [0.414, 0.510] | - | 1.9 -> 3.8 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_2f_cpu4.json | cpu4 | m5_2f_S1 vs car_copy_range | 1.39 | 1.55x [1.385, 1.718] | 1.18x [1.146, 1.218] | 0.29 / 0.27 / 0.25 [0.227, 0.284] | - | 3.2 -> 3.4 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0; 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m4_mps.json | mps1 | m4_S1 vs car_copy_range | 0.61 | 6.31x [5.470, 7.301] | 3.59x [3.255, 3.939] | 0.65 / 0.62 / 0.59 [0.515, 0.675] | - | 2.3 -> 3.8 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0 |
| r5_bench_r7b_m4w_mps.json | mps1 | m4w_S1 vs car_copy_range | 0.58 | 6.80x [5.817, 7.981] | 3.70x [3.344, 4.069] | 0.70 / 0.67 / 0.63 [0.549, 0.733] | - | 1.9 -> 2.7 | 64/64, 64/64 |  |
| r5_bench_r7b_m4p_mps.json | mps1 | m4p_S1 vs car_copy_range | 0.00 | 55.17x [45.891, 64.575] | 5.61x [4.923, 6.319] | 3.99 / 3.99 / 3.99 [3.399, 4.565] | - | 2.1 -> 6.5 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0; AR on MPS against heads on CPU: not a speed-up |
| r5_bench_r7b_m4k2_mps.json | mps1 | m4k2_S1 vs car_copy_range | 1.17 | 3.53x [3.061, 4.112] | 2.73x [2.484, 2.998] | 0.38 / 0.36 / 0.34 [0.293, 0.392] | - | 2.0 -> 2.9 | 64/64, 64/64 | REPEAT: 1-minute load average at start above 2.0; 1% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_mps.json | mps1 | m5_S1 vs car_copy_range | 0.72 | 5.66x [4.931, 6.413] | 3.43x [3.110, 3.764] | 0.51 / 0.48 / 0.45 [0.407, 0.501] | - | 1.8 -> 3.0 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |
| r5_bench_r7b_m5_2f_mps.json | mps1 | m5_2f_S1 vs car_copy_range | 1.39 | 3.31x [2.887, 3.751] | 2.63x [2.393, 2.868] | 0.29 / 0.27 / 0.25 [0.227, 0.282] | - | 1.9 -> 2.7 | 64/64, 64/64 | 7% of forwards have more than 56 positions: engine cost extrapolated |

## M4 seeds (seed 0 is the primary; replicates trained after the primary run)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- m4: all rows 135/300 ratio 0.711 FAIL; call rows ratio 0.504 FAIL
- seed1: all rows 147/300 ratio 0.774 FAIL; call rows ratio 0.689 FAIL
- seed2: all rows 141/300 ratio 0.742 FAIL; call rows ratio 0.588 FAIL
- spread (min / mean / max): {'all': {'exact': [0.45, 0.47, 0.49], 'ratio': [0.7105, 0.7421, 0.7737]}, 'call': {'exact': [0.3226, 0.3799, 0.4409], 'ratio': [0.5042, 0.5938, 0.6891]}}
- seed-robust: True

