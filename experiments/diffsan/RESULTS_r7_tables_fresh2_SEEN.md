# Round 7 tables (tag r7s2)

Files: ar6=eval_r7_r7s2_ar6.json, r2_ar8=eval_r7_r7s2_r2_ar8.json, m2=eval_r7_r7s2_m2.json, m3=eval_r7_r7s2_m3.json, m4=eval_r7_r7s2_m4.json, m4w=eval_r7_r7s2_m4w.json, m4p=eval_r7_r7s2_m4p.json, m4poe=eval_r7_r7s2_m4poe.json, m4k2=eval_r7_r7s2_m4k2.json, m5=eval_r7_r7s2_m5.json, m5_2f=eval_r7_r7s2_m5_2f.json, m5f=eval_r7_r7s2_m5f.json, x_m3_pad=eval_r7_r7s2_x_m3_pad.json, os_ar6=eval_r7_r7s2_os_ar6.json, os_r2_ar8=eval_r7_r7s2_os_r2_ar8.json, osw_ar6=eval_r7_r7s2_osw_ar6.json, osw_r2_ar8=eval_r7_r7s2_osw_r2_ar8.json, os_m4=eval_r7_r7s2_os_m4.json, osh_m4=eval_r7_r7s2_osh_m4.json, osw_m4=eval_r7_r7s2_osw_m4.json, osws_m4=eval_r7_r7s2_osws_m4.json, os_m4p=eval_r7_r7s2_os_m4p.json, osws_m4p=eval_r7_r7s2_osws_m4p.json, os_m5=eval_r7_r7s2_os_m5.json, os_m5_2f=eval_r7_r7s2_os_m5_2f.json, os_m5f=eval_r7_r7s2_os_m5f.json, os_m2=eval_r7_r7s2_os_m2.json, osw_m2=eval_r7_r7s2_osw_m2.json, osws_m2=eval_r7_r7s2_osws_m2.json, os_m3=eval_r7_r7s2_os_m3.json, osws_m3=eval_r7_r7s2_osws_m3.json

Checkpoint and knob of these files equal r7_selected.json: not checked (no r7_selected.json in --dir, or no heldout_fresh4 file)

## Comparator
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
A* = **r2_ar8** (the stronger of r2_ar8 = step 0 and AR6 s2000 on all rows, AR6 on a tie; chosen once, used for every bar).
Taking the maximum of two ARs that are within noise raises the bar by about 0.01 exact. Whether an AR checkpoint between step 0 and step 2000 would beat r2_ar8 is untested.

## Primary (all rows)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | exact [95% CI] | / AR6 [CI] | / r2_ar8 | struct_acc | fwd/row |
|---|---|---|---|---|---|---|
| always refuse | 300 | 0.380 | | | | 0 |
| ar6 | 300 | 0.603 [0.547, 0.660] | 1.000 [1.000, 1.000] | 0.984 | 0.707 | 5.073 |
| r2_ar8 | 300 | 0.613 [0.557, 0.670] | 1.017 [0.973, 1.063] | 1.000 | 0.723 | 4.723 |
| m2 | 300 | 0.397 [0.343, 0.450] | 0.657 [0.575, 0.741] | 0.647 | 0.640 | 0.607 |
| m3 | 300 | 0.560 [0.503, 0.617] | 0.928 [0.846, 1.017] | 0.913 | 0.743 | 0.000 |
| m4 | 300 | 0.477 [0.420, 0.533] | 0.790 [0.705, 0.880] | 0.777 | 0.650 | 0.550 |
| m4w | 300 | 0.413 [0.360, 0.470] | 0.685 [0.600, 0.774] | 0.674 | 0.650 | 0.553 |
| m4p | 300 | 0.480 [0.423, 0.537] | 0.796 [0.710, 0.885] | 0.783 | 0.650 | 0.000 |
| m4poe | 300 | 0.480 [0.423, 0.537] | 0.796 [0.711, 0.886] | 0.783 | 0.650 | 0.550 |
| m4k2 | 300 | 0.487 [0.430, 0.543] | 0.807 [0.723, 0.895] | 0.793 | 0.650 | 1.053 |
| m5 | 300 | 0.497 [0.440, 0.553] | 0.823 [0.741, 0.912] | 0.810 | 0.713 | 0.603 |
| m5_2f | 300 | 0.497 [0.440, 0.553] | 0.823 [0.741, 0.912] | 0.810 | 0.713 | 1.157 |
| m5f | 300 | 0.440 [0.383, 0.497] | 0.729 [0.646, 0.816] | 0.717 | 0.677 | 0.650 |
| x_m3_pad | 300 | 0.497 [0.440, 0.553] | 0.823 [0.741, 0.911] | 0.810 | 0.743 | 0.593 |

## H7a / H7b with the call-row co-verdicts (A* chosen on all rows; Holm over {m4, m5} per row set)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | Holm | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| H7a | m4 | all | 143 / 300 | 184 | 0.777 [0.694, 0.866] | **FAIL** | fails | 0.9969 | 1.0000 |  |
| H7a-call | m4 | call | 66 / 186 | 112 | 0.589 [0.486, 0.701] | **FAIL** | fails | 1.0000 | 1.0000 |  |
| H7b | m5 | all | 149 / 300 | 184 | 0.810 [0.730, 0.895] | **FAIL** | fails | 0.9815 | 1.0000 | comparator-sensitive |
| H7b-call | m5 | call | 74 / 186 | 112 | 0.661 [0.555, 0.769] | **FAIL** | fails | 1.0000 | 1.0000 | comparator-sensitive |
- m4 is below 0.9 x the AR on all 300 rows (0.777, CI upper bound 0.866).
- m4 is below 0.9 x the AR on the 186 call rows (0.589, CI upper bound 0.701).
- m5 is below 0.9 x the AR on all 300 rows (0.810, CI upper bound 0.895).
- m5 is below 0.9 x the AR on the 186 call rows (0.661, CI upper bound 0.769).
- without the 'invalid' category: m4 139/282 vs 182 (FAIL)
- without the 'invalid' category: m5 145/282 vs 182 (FAIL)

Against the other comparators (a differing label is flagged comparator-sensitive):
| arm | comparator | all rows: ratio, label | call rows: ratio, label |
|---|---|---|---|
| m4 | ar6 | 0.790 fails | 0.600 fails |
| m5 | ar6 | 0.823 fail-inconclusive | 0.673 fails |

## What may be claimed (design 1.3)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- value-path condition V: **not met** ({'H7c-3': 'fails', 'm4_minus_m4p_call_ci_lower': -0.03225806451612906}); slot disagreement rate 0.194 over 350 pointer-width slots
- **M4** (fail): M4 does not reach 0.9 x the AR (fails; ratio 0.777); on call rows it is at 0.589 ([0.486, 0.701]) (fails).
- **M5** (fail): M5 does not reach 0.9 x the AR (fails; ratio 0.810); on call rows it is at 0.661 ([0.555, 0.769]) (fails).
- H7a and H7b both fail and M3 passes H7c-6 on all rows: the round-6 conclusion stands with the errata's qualification (the working model is the pointer, it clears the bar through refusal rows, a diffusion pass adds nothing on this task).

## H7c (three-way rule; A* on both sides of every ratio)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H7c-1 struct M4 - r2_ar8 >= -0.05 | 300 | 0.650 | 0.723 | -0.073 | [-0.127, -0.020] | -0.05 (diff) | **inconclusive** |
| H7c-1 struct M5 - r2_ar8 >= -0.05 | 300 | 0.713 | 0.723 | -0.010 | [-0.057, 0.037] | -0.05 (diff) | **holds** |
| H7c-2' M4\|OSWs >= 0.9 x r2_ar8\|OSW (gold string widths on both sides) | 178 | 0.781 | 0.837 | +0.933 | [0.864, 1.000] | +0.90 (ratio) | **holds** |
| H7c-3 M4\|OS (pointer widths) >= 0.9 x r2_ar8\|OS | 178 | 0.618 | 0.764 | +0.809 | [0.723, 0.893] | +0.90 (ratio) | **fails** |
| H7c-3w M4W\|OS (width head) >= 0.9 x r2_ar8\|OS | 178 | 0.489 | 0.764 | +0.640 | [0.549, 0.732] | +0.90 (ratio) | **fails** |
| H7c-4 M5\|OS >= 0.9 x r2_ar8\|OS | 178 | 0.567 | 0.764 | +0.743 | [0.660, 0.824] | +0.90 (ratio) | **fails** |
| H7c-5 (a) M4 - M4P >= 0, all rows | 300 | 0.477 | 0.480 | -0.003 | [-0.020, 0.013] | +0.00 (diff) | **inconclusive** |
| H7c-5 (b) M4 - M4P >= 0, M3-reachable rows without a format slot | 285 | 0.502 | 0.502 | +0.000 | [-0.018, 0.018] | +0.00 (diff) | **holds** |

Continuity numbers without a verdict (the fill gets enum and number widths the AR automaton does not):
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| M4\|OSW / r2_ar8\|OS (round 6's H6c-3; unequal oracle) | 178 | 0.815 | 0.764 | +1.066 | [0.986, 1.153] | +0.90 (ratio) | **no verdict (unequal oracle)** |
| M4\|OSW / r2_ar8\|OSW (errata post hoc; unequal oracle) | 178 | 0.815 | 0.837 | +0.973 | [0.905, 1.042] | +0.90 (ratio) | **no verdict (unequal oracle)** |

The same quantities against the other AR:
| quantity | n | d | a | point | 95% CI | bar | verdict |
|---|---|---|---|---|---|---|---|
| H7c-1 struct M4 - ar6 >= -0.05 | 300 | 0.650 | 0.707 | -0.057 | [-0.110, -0.003] | -0.05 (diff) | **inconclusive** |
| H7c-1 struct M5 - ar6 >= -0.05 | 300 | 0.713 | 0.707 | +0.007 | [-0.040, 0.053] | -0.05 (diff) | **holds** |
| H7c-2' M4\|OSWs >= 0.9 x ar6\|OSW (gold string widths on both sides) | 178 | 0.781 | 0.848 | +0.921 | [0.853, 0.987] | +0.90 (ratio) | **holds** |
| H7c-3 M4\|OS (pointer widths) >= 0.9 x ar6\|OS | 178 | 0.618 | 0.764 | +0.809 | [0.727, 0.891] | +0.90 (ratio) | **fails** |
| H7c-3w M4W\|OS (width head) >= 0.9 x ar6\|OS | 178 | 0.489 | 0.764 | +0.640 | [0.549, 0.731] | +0.90 (ratio) | **fails** |
| H7c-4 M5\|OS >= 0.9 x ar6\|OS | 178 | 0.567 | 0.764 | +0.743 | [0.659, 0.824] | +0.90 (ratio) | **fails** |

H7c-6 (M3 against A*; reference replication outside the Holm family):
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|
| H7c-6 | m3 | all | 168 / 300 | 184 | 0.913 [0.836, 0.995] | **PASS** | pass-inconclusive | 0.3742 |  |
| H7c-6-call | m3 | call | 89 / 186 | 112 | 0.795 [0.689, 0.907] | **FAIL** | fail-inconclusive | 0.9667 |  |

## Decision tables (design 1.4; first matching row)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- **M4**: inconclusive -- inconclusive (first undecided row ('holds', 'holds', 'fails') rests on an inconclusive/missing cell ('inconclusive', 'holds', 'fails'); cells ['inconclusive', 'holds', 'fails'])
- **M5**: boundary -- The in-slot PAD boundary is the remaining cause. Read L7 (a second forward), L4 and L5. (row ('holds', 'fails', 'any'); cells ['holds', 'fails', 'any'])

## H7e paired lifts (lift rule; L3 three-way with bar -0.05)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| lift | n | d | a | d - a | 95% CI | verdict | reordered 2-call (d, a of n) | same-order 2-call |
|---|---|---|---|---|---|---|---|---|
| L1 osh_m4 - os_m2 (end-to-end width head with a count readout vs the frozen round-6 one) | 178 | 0.489 | 0.449 | +0.039 | [-0.022, 0.101] | **unresolved** | 3, 2 of 6 | 6, 5 of 12 |
| L2 os_m4 - osh_m4 (pointer vs width head as the width source; two-sided) | 178 | 0.618 | 0.489 | +0.129 | [0.067, 0.191] | **up** | 4, 3 of 6 | 6, 6 of 12 |
| L3 osw_m4 - osw_m2 >= -0.05 (did joint training erode the fill?) | 178 | 0.815 | 0.753 | +0.062 | [0.017, 0.112] | **holds** | 6, 6 of 6 | 9, 9 of 12 |
| L4 os_m5 - os_m5f (does joint training improve the PAD fill?) | 178 | 0.567 | 0.522 | +0.045 | [0.011, 0.084] | **up** | 3, 4 of 6 | 8, 7 of 12 |
| L5 truncated-string rows, os_m5 - os_m5f (expected sign: negative) | 178 | 0.242 | 0.253 | -0.011 | [-0.045, 0.022] | **unresolved** | 1, 1 of 6 | 3, 2 of 12 |
| L6 m4k2 - m4 (the fill chooses between two widths) | 300 | 0.487 | 0.477 | +0.010 | [0.000, 0.023] | **unresolved** | 4, 4 of 6 | 3, 2 of 12 |
| L7 m5_2f - m5 (a second forward with the PAD boundary visible) | 300 | 0.497 | 0.497 | +0.000 | [0.000, 0.000] | **unresolved** | 3, 3 of 6 | 7, 7 of 12 |
| L8 m4 - m4w (pointer widths vs width head; two-sided) | 300 | 0.477 | 0.413 | +0.063 | [0.033, 0.097] | **up** | 4, 3 of 6 | 2, 2 of 12 |
| L8 m4 - m3 (vs the best zero-forward model; includes the head change) | 300 | 0.477 | 0.560 | -0.083 | [-0.133, -0.033] | **down** | 4, 2 of 6 | 2, 7 of 12 |
| L9 osws_m4 - osws_m4p (fill vs pointer at the same gold string widths; two-sided) | 178 | 0.781 | 0.792 | -0.011 | [-0.062, 0.039] | **unresolved** | 5, 4 of 6 | 8, 9 of 12 |

## Secondary arms (bar 0.9 x A*, with the call-row co-verdict)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|
| m4w | m4w | all | 124 / 300 | 184 | 0.674 [0.592, 0.762] | **FAIL** | fails | 1.0000 |  |
| m4w-call | m4w | call | 47 / 186 | 112 | 0.420 [0.323, 0.521] | **FAIL** | fails | 1.0000 |  |
| m4p | m4p | all | 144 / 300 | 184 | 0.783 [0.699, 0.872] | **FAIL** | fails | 0.9962 |  |
| m4p-call | m4p | call | 67 / 186 | 112 | 0.598 [0.491, 0.712] | **FAIL** | fails | 1.0000 |  |
| m4poe | m4poe | all | 144 / 300 | 184 | 0.783 [0.699, 0.873] | **FAIL** | fails | 0.9954 |  |
| m4poe-call | m4poe | call | 67 / 186 | 112 | 0.598 [0.492, 0.712] | **FAIL** | fails | 1.0000 |  |
| m4k2 | m4k2 | all | 146 / 300 | 184 | 0.793 [0.712, 0.882] | **FAIL** | fails | 0.9915 |  |
| m4k2-call | m4k2 | call | 69 / 186 | 112 | 0.616 [0.512, 0.727] | **FAIL** | fails | 1.0000 |  |
| m5f | m5f | all | 132 / 300 | 184 | 0.717 [0.637, 0.802] | **FAIL** | fails | 1.0000 |  |
| m5f-call | m5f | call | 63 / 186 | 112 | 0.562 [0.460, 0.667] | **FAIL** | fails | 1.0000 |  |
| m5_2f | m5_2f | all | 149 / 300 | 184 | 0.810 [0.730, 0.895] | **FAIL** | fails | 0.9815 | comparator-sensitive |
| m5_2f-call | m5_2f | call | 74 / 186 | 112 | 0.661 [0.555, 0.769] | **FAIL** | fails | 1.0000 | comparator-sensitive |
| x_m3_pad | x_m3_pad | all | 149 / 300 | 184 | 0.810 [0.733, 0.891] | **FAIL** | fails | 0.9852 | comparator-sensitive |
| x_m3_pad-call | x_m3_pad | call | 70 / 186 | 112 | 0.625 [0.523, 0.730] | **FAIL** | fails | 1.0000 | comparator-sensitive |

Sensitivity rows (no bar of record; cannot change a verdict):
| H | arm | rows | right / n | A* right | ratio [CI] | verdict | label | noninf p | flags |
|---|---|---|---|---|---|---|---|---|---|

Other comparators and oracle-call-order upper bounds:
| arm | comparator | all rows: ratio, label | call rows: ratio, label |
|---|---|---|---|
| m4w | ar6 | 0.685 fails | 0.427 fails |
| m4p | ar6 | 0.796 fails | 0.609 fails |
| m4poe | ar6 | 0.796 fails | 0.609 fails |
| m4k2 | ar6 | 0.807 fails | 0.627 fails |
| m5f | ar6 | 0.729 fails | 0.573 fails |
| m5_2f | ar6 | 0.823 fail-inconclusive | 0.673 fails |
| x_m3_pad | ar6 | 0.823 fail-inconclusive | 0.636 fails |
| m3 | ar6 | 0.928 pass-inconclusive | 0.809 fail-inconclusive |

## Call rows / refusal rows vs r2_ar8
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | call rows (n 186) | / r2_ar8 [CI] | noninf p | refusal rows (n 114) | / r2_ar8 [CI] | outputs `[]` |
|---|---|---|---|---|---|---|
| always refuse | 0.000 | 0.000 | - | 1.000 | 1.583 | 300 (all rows: 0.380, / r2_ar8 0.620) |
| ar6 | 0.591 | 0.982 [0.915, 1.055] | 0.010 | 0.623 | 0.986 [0.955, 1.000] | 94 |
| r2_ar8 | 0.602 | 1.000 [1.000, 1.000] | 0.000 | 0.632 | 1.000 [1.000, 1.000] | 95 |
| m2 | 0.280 | 0.464 [0.365, 0.567] | 1.000 | 0.588 | 0.931 [0.808, 1.062] | 87 |
| m3 | 0.478 | 0.795 [0.689, 0.907] | 0.967 | 0.693 | 1.097 [1.000, 1.210] | 109 |
| m4 | 0.355 | 0.589 [0.486, 0.701] | 1.000 | 0.675 | 1.069 [0.959, 1.194] | 111 |
| m4w | 0.253 | 0.420 [0.323, 0.521] | 1.000 | 0.675 | 1.069 [0.959, 1.194] | 111 |
| m4p | 0.360 | 0.598 [0.491, 0.712] | 1.000 | 0.675 | 1.069 [0.959, 1.194] | 111 |
| m4poe | 0.360 | 0.598 [0.492, 0.712] | 1.000 | 0.675 | 1.069 [0.959, 1.194] | 111 |
| m4k2 | 0.371 | 0.616 [0.512, 0.727] | 1.000 | 0.675 | 1.069 [0.959, 1.194] | 111 |
| m5 | 0.398 | 0.661 [0.555, 0.769] | 1.000 | 0.658 | 1.042 [0.930, 1.171] | 106 |
| m5_2f | 0.398 | 0.661 [0.555, 0.769] | 1.000 | 0.658 | 1.042 [0.930, 1.171] | 106 |
| m5f | 0.339 | 0.562 [0.460, 0.667] | 1.000 | 0.605 | 0.958 [0.840, 1.088] | 91 |
| x_m3_pad | 0.376 | 0.625 [0.523, 0.730] | 1.000 | 0.693 | 1.097 [1.000, 1.210] | 109 |

## Oracle structure (OS subset) and equal-information controls
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | right | exact | / r2_ar8\|OS [CI] | / r2_ar8\|OSW [CI] | reordered 2-call | same-order 2-call |
|---|---|---|---|---|---|---|---|
| always refuse | - | 0 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| os_ar6 | 178 | 136 | 0.764 | 1.000 [0.951, 1.051] | 0.913 [0.861, 0.965] | 5/6 | 10/12 |
| os_r2_ar8 | 178 | 136 | 0.764 | 1.000 [1.000, 1.000] | 0.913 [0.865, 0.955] | 5/6 | 9/12 |
| osw_ar6 | 178 | 151 | 0.848 | 1.110 [1.052, 1.178] | 1.013 [0.981, 1.048] | 5/6 | 10/12 |
| osw_r2_ar8 | 178 | 149 | 0.837 | 1.096 [1.048, 1.156] | 1.000 [1.000, 1.000] | 5/6 | 9/12 |
| os_m4 | 178 | 110 | 0.618 | 0.809 [0.723, 0.893] | 0.738 [0.660, 0.816] | 4/6 | 6/12 |
| osh_m4 | 178 | 87 | 0.489 | 0.640 [0.549, 0.732] | 0.584 [0.497, 0.673] | 3/6 | 6/12 |
| osw_m4 | 178 | 145 | 0.815 | 1.066 [0.986, 1.153] | 0.973 [0.905, 1.042] | 6/6 | 9/12 |
| osws_m4 | 178 | 139 | 0.781 | 1.022 [0.942, 1.107] | 0.933 [0.864, 1.000] | 5/6 | 8/12 |
| os_m4p | 178 | 112 | 0.629 | 0.824 [0.735, 0.912] | 0.752 [0.672, 0.832] | 4/6 | 6/12 |
| osws_m4p | 178 | 141 | 0.792 | 1.037 [0.949, 1.131] | 0.946 [0.876, 1.021] | 4/6 | 9/12 |
| os_m5 | 178 | 101 | 0.567 | 0.743 [0.660, 0.824] | 0.678 [0.596, 0.758] | 3/6 | 8/12 |
| os_m5_2f | 178 | 101 | 0.567 | 0.743 [0.660, 0.824] | 0.678 [0.596, 0.758] | 3/6 | 8/12 |
| os_m5f | 178 | 93 | 0.522 | 0.684 [0.599, 0.766] | 0.624 [0.542, 0.705] | 4/6 | 7/12 |
| os_m2 | 178 | 80 | 0.449 | 0.588 [0.500, 0.679] | 0.537 [0.454, 0.623] | 2/6 | 5/12 |
| osw_m2 | 178 | 134 | 0.753 | 0.985 [0.897, 1.079] | 0.899 [0.826, 0.973] | 6/6 | 9/12 |
| osws_m2 | 178 | 122 | 0.685 | 0.897 [0.805, 0.992] | 0.819 [0.741, 0.895] | 4/6 | 7/12 |
| os_m3 | 178 | 105 | 0.590 | 0.772 [0.685, 0.858] | 0.705 [0.624, 0.782] | 2/6 | 7/12 |
| osws_m3 | 178 | 139 | 0.781 | 1.022 [0.935, 1.120] | 0.933 [0.862, 1.007] | 2/6 | 9/12 |

## Two-call rows, reordered vs same order
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | reordered 2-call rows | same-order 2-call rows |
|---|---|---|
| always refuse | 0 | 0 |
| ar6 | 5/6 | 10/12 |
| r2_ar8 | 5/6 | 9/12 |
| m2 | 1/6 | 2/12 |
| m3 | 2/6 | 7/12 |
| m4 | 4/6 | 2/12 |
| m4w | 3/6 | 2/12 |
| m4p | 4/6 | 2/12 |
| m4poe | 4/6 | 2/12 |
| m4k2 | 4/6 | 3/12 |
| m5 | 3/6 | 7/12 |
| m5_2f | 3/6 | 7/12 |
| m5f | 1/6 | 4/12 |
| x_m3_pad | 1/6 | 7/12 |

## Named quantities (no bar)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
- pointer / fill disagreement (M4): 0.194 of 350 pointer-width slots
- fill accuracy among same-width candidates (m4): 0.954 vs uniform 0.562 over 151 slots (all slot kinds, design 1.1); copy and enum slots only: 0.959 vs uniform 0.472 over 123 slots (number and e-mail slots left out: there the fill chooses in the grammar's free language, not among the pointer's candidates, and 1 / candidates is not its chance level)
- fill accuracy among same-width candidates (os_m4): 0.942 vs uniform 0.603 over 206 slots (all slot kinds, design 1.1); copy and enum slots only: 0.962 vs uniform 0.494 over 158 slots (number and e-mail slots left out: there the fill chooses in the grammar's free language, not among the pointer's candidates, and 1 / candidates is not its chance level)
- fallback rows (m4; a slot whose width came from the width head): 13; right there 0 (m4p: 0); ids ['heldout_fresh2_0004', 'heldout_fresh2_0007', 'heldout_fresh2_0015', 'heldout_fresh2_0020', 'heldout_fresh2_0047', 'heldout_fresh2_0049', 'heldout_fresh2_0099', 'heldout_fresh2_0158', 'heldout_fresh2_0182', 'heldout_fresh2_0197', 'heldout_fresh2_0198', 'heldout_fresh2_0287', 'heldout_fresh2_0297']
- fallback rows (os_m4; a slot whose width came from the width head): 1; right there 0 (os_m4p: 0); ids ['heldout_fresh2_0275']

## Decomposition (a failed render is a CALL decision)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | n | exact | parse fail | refusal-vs-call | tool names | #calls/keys | value wrong | refusal ok / false ref / false call | struct_acc | value acc given struct | str anatomy | excess call-row errors vs AR6 (struct, value) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar6 | 300 | 181 | 0 | 66 | 18 | 4 | 31 | 234 / 23 / 43 | 0.707 | 0.780 | {'str_other': 12, 'str_trunc': 8, 'str_longer': 12, 'num_or_other': 1} | +0, +0 |
| r2_ar8 | 300 | 184 | 0 | 65 | 16 | 2 | 33 | 235 / 23 / 42 | 0.723 | 0.772 | {'str_other': 15, 'str_trunc': 13, 'str_longer': 6, 'num_or_other': 2} | -4, +2 |
| m2 | 300 | 119 | 0 | 67 | 32 | 9 | 73 | 233 / 20 / 47 | 0.640 | 0.416 | {'str_other': 59, 'str_longer': 21, 'str_trunc': 22, 'num_or_other': 10} | +16, +42 |
| m3 | 300 | 168 | 10 | 58 | 7 | 2 | 55 | 235 / 30 / 35 | 0.743 | 0.618 | {'str_other': 30, 'str_trunc': 22, 'str_longer': 14, 'num_or_other': 1} | -3, +24 |
| m4 | 300 | 143 | 0 | 71 | 23 | 11 | 52 | 229 / 34 / 37 | 0.650 | 0.559 | {'str_other': 17, 'str_longer': 22, 'str_trunc': 22, 'num_or_other': 3} | +23, +21 |
| m4w | 300 | 124 | 0 | 71 | 23 | 11 | 71 | 229 / 34 / 37 | 0.650 | 0.398 | {'str_other': 59, 'str_longer': 14, 'str_trunc': 20, 'num_or_other': 10} | +23, +40 |
| m4p | 300 | 144 | 13 | 63 | 20 | 9 | 51 | 229 / 34 / 37 | 0.650 | 0.568 | {'str_other': 17, 'str_longer': 22, 'str_trunc': 23, 'num_or_other': 2} | +23, +20 |
| m4poe | 300 | 144 | 0 | 71 | 23 | 11 | 51 | 229 / 34 / 37 | 0.650 | 0.568 | {'str_other': 15, 'str_longer': 22, 'str_trunc': 22, 'num_or_other': 3} | +23, +20 |
| m4k2 | 300 | 146 | 0 | 71 | 23 | 11 | 49 | 229 / 34 / 37 | 0.650 | 0.585 | {'str_other': 17, 'str_longer': 19, 'str_trunc': 21, 'num_or_other': 3} | +23, +18 |
| m5 | 300 | 149 | 0 | 70 | 12 | 4 | 65 | 230 / 31 / 39 | 0.713 | 0.532 | {'str_other': 29, 'str_trunc': 49, 'str_longer': 2, 'num_or_other': 6} | +2, +34 |
| m5_2f | 300 | 149 | 0 | 70 | 12 | 4 | 65 | 230 / 31 / 39 | 0.713 | 0.532 | {'str_other': 30, 'str_trunc': 48, 'str_longer': 2, 'num_or_other': 6} | +2, +34 |
| m5f | 300 | 132 | 0 | 67 | 22 | 8 | 71 | 233 / 22 / 45 | 0.677 | 0.470 | {'str_other': 45, 'str_trunc': 50, 'num_or_other': 9} | +7, +40 |
| x_m3_pad | 300 | 149 | 0 | 65 | 9 | 3 | 74 | 235 / 30 / 35 | 0.743 | 0.486 | {'str_other': 46, 'str_trunc': 55, 'num_or_other': 10} | -3, +43 |
| os_ar6 | 178 | 136 | 0 | 0 | 0 | 0 | 42 | 178 / 0 / 0 | 1.000 | 0.764 | {'str_other': 16, 'num_or_other': 4, 'str_trunc': 9, 'str_longer': 17} | - |
| os_r2_ar8 | 178 | 136 | 0 | 0 | 0 | 0 | 42 | 178 / 0 / 0 | 1.000 | 0.764 | {'str_other': 19, 'num_or_other': 4, 'str_trunc': 15, 'str_longer': 7} | - |
| osw_ar6 | 178 | 151 | 0 | 0 | 0 | 0 | 27 | 178 / 0 / 0 | 1.000 | 0.848 | {'str_other': 20, 'num_or_other': 4, 'str_longer': 2, 'str_trunc': 2} | - |
| osw_r2_ar8 | 178 | 149 | 0 | 0 | 0 | 0 | 29 | 178 / 0 / 0 | 1.000 | 0.837 | {'str_other': 22, 'num_or_other': 4, 'str_longer': 3, 'str_trunc': 1} | - |
| os_m4 | 178 | 110 | 0 | 0 | 0 | 0 | 68 | 178 / 0 / 0 | 1.000 | 0.618 | {'str_other': 21, 'num_or_other': 8, 'str_longer': 30, 'str_trunc': 22} | - |
| osh_m4 | 178 | 87 | 0 | 0 | 0 | 0 | 91 | 178 / 0 / 0 | 1.000 | 0.489 | {'str_other': 64, 'str_longer': 17, 'str_trunc': 29, 'num_or_other': 16} | - |
| osw_m4 | 178 | 145 | 0 | 0 | 0 | 0 | 33 | 178 / 0 / 0 | 1.000 | 0.815 | {'str_other': 22, 'num_or_other': 8, 'str_longer': 5, 'str_trunc': 1} | - |
| osws_m4 | 178 | 139 | 0 | 0 | 0 | 0 | 39 | 178 / 0 / 0 | 1.000 | 0.781 | {'str_other': 28, 'num_or_other': 8, 'str_longer': 5, 'str_trunc': 2} | - |
| os_m4p | 178 | 112 | 1 | 0 | 0 | 0 | 65 | 178 / 0 / 0 | 1.000 | 0.629 | {'str_other': 27, 'str_longer': 28, 'str_trunc': 22, 'num_or_other': 2} | - |
| osws_m4p | 178 | 141 | 1 | 0 | 0 | 0 | 36 | 178 / 0 / 0 | 1.000 | 0.792 | {'str_other': 31, 'str_longer': 4, 'num_or_other': 2, 'str_trunc': 1} | - |
| os_m5 | 178 | 101 | 0 | 0 | 0 | 0 | 77 | 178 / 0 / 0 | 1.000 | 0.567 | {'str_other': 39, 'num_or_other': 10, 'str_trunc': 50, 'str_longer': 2} | - |
| os_m5_2f | 178 | 101 | 0 | 0 | 0 | 0 | 77 | 178 / 0 / 0 | 1.000 | 0.567 | {'str_other': 39, 'num_or_other': 10, 'str_trunc': 50, 'str_longer': 2} | - |
| os_m5f | 178 | 93 | 0 | 0 | 0 | 0 | 85 | 178 / 0 / 0 | 1.000 | 0.522 | {'str_other': 49, 'num_or_other': 12, 'str_trunc': 54} | - |
| os_m2 | 178 | 80 | 0 | 0 | 0 | 0 | 98 | 178 / 0 / 0 | 1.000 | 0.449 | {'str_other': 67, 'num_or_other': 20, 'str_longer': 25, 'str_trunc': 26} | - |
| osw_m2 | 178 | 134 | 0 | 0 | 0 | 0 | 44 | 178 / 0 / 0 | 1.000 | 0.753 | {'str_other': 28, 'num_or_other': 13, 'str_longer': 6} | - |
| osws_m2 | 178 | 122 | 0 | 0 | 0 | 0 | 56 | 178 / 0 / 0 | 1.000 | 0.685 | {'str_other': 36, 'num_or_other': 20, 'str_longer': 6} | - |
| os_m3 | 178 | 105 | 1 | 0 | 0 | 0 | 72 | 178 / 0 / 0 | 1.000 | 0.590 | {'str_other': 39, 'str_longer': 19, 'str_trunc': 26, 'num_or_other': 2} | - |
| osws_m3 | 178 | 139 | 1 | 0 | 0 | 0 | 38 | 178 / 0 / 0 | 1.000 | 0.781 | {'str_other': 39, 'str_longer': 2, 'num_or_other': 2} | - |

## Value accuracy per slot kind, gold structure
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | enum | number | string | format |
|---|---|---|---|---|
| os_ar6 | 107/115 = 0.93 | 46/50 = 0.92 | 74/104 = 0.71 | 2/6 = 0.33 |
| os_r2_ar8 | 107/115 = 0.93 | 46/50 = 0.92 | 75/104 = 0.72 | 2/6 = 0.33 |
| osw_ar6 | 107/115 = 0.93 | 46/50 = 0.92 | 92/104 = 0.88 | 2/6 = 0.33 |
| osw_r2_ar8 | 107/115 = 0.93 | 46/50 = 0.92 | 90/104 = 0.87 | 2/6 = 0.33 |
| os_m4 | 107/115 = 0.93 | 42/50 = 0.84 | 45/104 = 0.43 | 0/6 = 0.00 |
| osh_m4 | 99/115 = 0.86 | 34/50 = 0.68 | 16/104 = 0.15 | 0/6 = 0.00 |
| osw_m4 | 114/115 = 0.99 | 42/50 = 0.84 | 83/104 = 0.80 | 0/6 = 0.00 |
| osws_m4 | 107/115 = 0.93 | 42/50 = 0.84 | 83/104 = 0.80 | 0/6 = 0.00 |
| os_m4p | 99/115 = 0.86 | 47/50 = 0.94 | 48/104 = 0.46 | 1/6 = 0.17 |
| osws_m4p | 99/115 = 0.86 | 47/50 = 0.94 | 89/104 = 0.86 | 1/6 = 0.17 |
| os_m5 | 106/115 = 0.92 | 40/50 = 0.80 | 28/104 = 0.27 | 0/6 = 0.00 |
| os_m5_2f | 106/115 = 0.92 | 40/50 = 0.80 | 28/104 = 0.27 | 0/6 = 0.00 |
| os_m5f | 97/115 = 0.84 | 38/50 = 0.76 | 25/104 = 0.24 | 0/6 = 0.00 |
| os_m2 | 99/115 = 0.86 | 30/50 = 0.60 | 8/104 = 0.08 | 0/6 = 0.00 |
| osw_m2 | 107/115 = 0.93 | 37/50 = 0.74 | 84/104 = 0.81 | 0/6 = 0.00 |
| osws_m2 | 99/115 = 0.86 | 30/50 = 0.60 | 84/104 = 0.81 | 0/6 = 0.00 |
| os_m3 | 89/115 = 0.77 | 47/50 = 0.94 | 51/104 = 0.49 | 1/6 = 0.17 |
| osws_m3 | 89/115 = 0.77 | 47/50 = 0.94 | 94/104 = 0.90 | 1/6 = 0.17 |

## Width accuracy by source (struct_ok call rows)
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm (width source) | string | enum | number | format |
|---|---|---|---|---|
| m4 (pointer, selected wsrc) | 47/94 = 0.50 | 76/80 = 0.95 | 27/29 = 0.93 | 1/5 = 0.20 |
| m4w (M4 width head) | 20/94 = 0.21 | 71/80 = 0.89 | 19/29 = 0.66 | 1/5 = 0.20 |
| m2 (M2 frozen width head) | 10/94 = 0.11 | 73/77 = 0.95 | 24/29 = 0.83 | 1/5 = 0.20 |
| os_m4 (pointer, gold structure) | 50/104 = 0.48 | 108/115 = 0.94 | 47/50 = 0.94 | 1/6 = 0.17 |
| osh_m4 (M4 width head, gold structure) | 21/104 = 0.20 | 100/115 = 0.87 | 33/50 = 0.66 | 1/6 = 0.17 |
| os_m2 (M2 frozen width head, gold structure) | 10/104 = 0.10 | 105/115 = 0.91 | 41/50 = 0.82 | 1/6 = 0.17 |

## Terciles by r3a best_ratio
(always refuse: 114/300 = 0.380 on all rows, 0.000 on call rows, 1.000 on refusal rows)
| arm | T1 (best_ratio 0.41-0.53, n 100) | T2 (best_ratio 0.53-0.60, n 100) | T3 (best_ratio 0.60-0.75, n 100) |
|---|---|---|---|
| ar6 | 0.500 (/AR6 1.000) | 0.590 (/AR6 1.000) | 0.720 (/AR6 1.000) |
| r2_ar8 | 0.540 (/AR6 1.080) | 0.570 (/AR6 0.966) | 0.730 (/AR6 1.014) |
| m2 | 0.310 (/AR6 0.620) | 0.350 (/AR6 0.593) | 0.530 (/AR6 0.736) |
| m3 | 0.430 (/AR6 0.860) | 0.570 (/AR6 0.966) | 0.680 (/AR6 0.944) |
| m4 | 0.370 (/AR6 0.740) | 0.460 (/AR6 0.780) | 0.600 (/AR6 0.833) |
| m4w | 0.290 (/AR6 0.580) | 0.390 (/AR6 0.661) | 0.560 (/AR6 0.778) |
| m4p | 0.360 (/AR6 0.720) | 0.480 (/AR6 0.814) | 0.600 (/AR6 0.833) |
| m4poe | 0.370 (/AR6 0.740) | 0.460 (/AR6 0.780) | 0.610 (/AR6 0.847) |
| m4k2 | 0.380 (/AR6 0.760) | 0.460 (/AR6 0.780) | 0.620 (/AR6 0.861) |
| m5 | 0.420 (/AR6 0.840) | 0.440 (/AR6 0.746) | 0.630 (/AR6 0.875) |
| m5_2f | 0.420 (/AR6 0.840) | 0.440 (/AR6 0.746) | 0.630 (/AR6 0.875) |
| m5f | 0.370 (/AR6 0.740) | 0.340 (/AR6 0.576) | 0.610 (/AR6 0.847) |
| x_m3_pad | 0.390 (/AR6 0.780) | 0.460 (/AR6 0.780) | 0.640 (/AR6 0.889) |

