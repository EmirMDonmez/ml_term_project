# Round 6 errata tables (r6_errata.py; stored per-row files only)

## Label sensitivity, heldout_fresh3 (corrected OS arms; every verdict recomputed by r6_report)
| scenario | n | r2_ar8 | AR6 | M2 | M3 | M1-S2 | H6a ratio | H6b ratio (margin rows, noninf p) | H6c-1 | H6c-2/M2 | H6c-2/M3 | H6c-3 | H6c-3w | H6c-4 | H6c-5 | decision M2 / M3 | flipped rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as scored (errata tables) | 300 | 160 | 155 | 106 | 146 | 109 | 0.6625 **FAIL** | 0.9125 **PASS** (+2.0, p 0.408) | +0.087 inconclusive | -0.060 inconclusive | +0.047 holds | +0.970 holds | +0.602 fails | +0.765 fails | +0.063 holds | inconclusive / fill | - |
| at/on rows: train form accepted | 300 | 161 | 157 | 106 | 148 | 109 | 0.6584 **FAIL** | 0.9193 **PASS** (+3.1, p 0.362) | +0.087 inconclusive | -0.060 inconclusive | +0.047 holds | +0.956 holds | +0.593 fails | +0.769 fails | +0.063 holds | inconclusive / fill | ar6: 0107,0113; r2_ar8: 0113; m3: 0107,0113; os_ar6: 0107,0113 |
| at/on rows dropped (4) | 296 | 160 | 155 | 106 | 146 | 109 | 0.6625 **FAIL** | 0.9125 **PASS** (+2.0, p 0.410) | +0.084 inconclusive | -0.057 inconclusive | +0.047 holds | +0.962 holds | +0.602 fails | +0.765 fails | +0.064 holds | inconclusive / fill | - |
| 10 ambiguous rows: alternate accepted | 300 | 161 | 156 | 106 | 148 | 109 | 0.6584 **FAIL** | 0.9193 **PASS** (+3.1, p 0.359) | +0.090 inconclusive | -0.063 inconclusive | +0.043 holds | +0.970 holds | +0.602 fails | +0.773 fails | +0.067 holds | inconclusive / fill | ar6: 0149; r2_ar8: 0149; m3: 0109,0254 |
| 10 ambiguous rows dropped | 290 | 159 | 153 | 105 | 146 | 109 | 0.6604 **FAIL** | 0.9182 **PASS** (+2.9, p 0.374) | +0.083 inconclusive | -0.066 inconclusive | +0.048 holds | +0.962 holds | +0.608 fails | +0.783 fails | +0.066 holds | inconclusive / fill | - |
| both: accepted | 300 | 162 | 158 | 106 | 150 | 109 | 0.6543 **FAIL** | 0.9259 **PASS** (+4.2, p 0.314) | +0.090 inconclusive | -0.063 inconclusive | +0.043 holds | +0.956 holds | +0.593 fails | +0.776 fails | +0.067 holds | inconclusive / fill | ar6: 0107,0113,0149; r2_ar8: 0113,0149; m3: 0107,0109,0113,0254; os_ar6: 0107,0113 |
| both: dropped (12) | 288 | 159 | 153 | 105 | 146 | 109 | 0.6604 **FAIL** | 0.9182 **PASS** (+2.9, p 0.370) | +0.080 inconclusive | -0.062 inconclusive | +0.049 holds | +0.954 holds | +0.608 fails | +0.783 fails | +0.066 holds | inconclusive / fill | - |
| only 0149 accepted (worst case for H6b) | 300 | 161 | 156 | 106 | 146 | 109 | 0.6584 **FAIL** | 0.9068 **PASS** (+1.1, p 0.450) | +0.090 inconclusive | -0.063 inconclusive | +0.043 holds | +0.970 holds | +0.602 fails | +0.765 fails | +0.063 holds | inconclusive / fill | ar6: 0149; r2_ar8: 0149 |
| 0149 + 0109 accepted, schema-invalid 0254 not | 300 | 161 | 156 | 106 | 147 | 109 | 0.6584 **FAIL** | 0.9130 **PASS** (+2.1, p 0.404) | +0.090 inconclusive | -0.063 inconclusive | +0.043 holds | +0.970 holds | +0.602 fails | +0.773 fails | +0.067 holds | inconclusive / fill | ar6: 0149; r2_ar8: 0149; m3: 0109 |

## Oracle-width arm, heldout_fresh3
- M2|OSW rows that need no forward (structure + widths decide every token): 32 of 178, exact 32 (AR6|OS 31); 18 of them have no argument slot.
- On the 146 rows that need the model: M2|OSW 97, AR6|OS 102, ratio 0.951.
- Ceiling of m2's structure with a gold-width fill (struct_ok and (refusal or M2|OSW exact)): 140 of 300 = 0.467.
- Ceiling of m3's structure with a gold-width fill (struct_ok and (refusal or M2|OSW exact)): 166 of 300 = 0.553.

## Verdicts that changed, heldout_fresh3: as registered vs errata
| quantity | r6_verdicts.json | r6_verdicts_ERRATA.json |
|---|---|---|
| H6a (m2) | 0.6625 FAIL | 0.6625 FAIL |
| H6b (m3) | 0.9125 PASS | 0.9125 PASS |
| decision table M2 / M3 | inconclusive / fill | inconclusive / fill |

## Label sensitivity, heldout_fresh2 (corrected OS arms; every verdict recomputed by r6_report)
| scenario | n | r2_ar8 | AR6 | M2 | M3 | M1-S2 | H6a ratio | H6b ratio (margin rows, noninf p) | H6c-1 | H6c-2/M2 | H6c-2/M3 | H6c-3 | H6c-3w | H6c-4 | H6c-5 | decision M2 / M3 | flipped rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as scored (errata tables) | 300 | 184 | 181 | 119 | 168 | 114 | 0.6467 **FAIL** | 0.9130 **PASS** (+2.4, p 0.374) | +0.127 holds | -0.067 inconclusive | +0.037 holds | +0.985 holds | +0.588 fails | +0.784 fails | +0.047 inconclusive | inconclusive / fill | - |
| at/on rows: train form accepted | 300 | 188 | 183 | 119 | 172 | 115 | 0.6330 **FAIL** | 0.9149 **PASS** (+2.8, p 0.354) | +0.127 holds | -0.067 inconclusive | +0.037 holds | +0.986 holds | +0.580 fails | +0.801 fails | +0.057 holds | inconclusive / fill | m3: 0105,0111,0112,0116; os_ar6: 0105,0112; osw_m2: 0105,0116; ar6: 0105,0112; r2_ar8: 0105,0111,0112,0116; m1_S2: 0112 |
| at/on rows dropped (4) | 296 | 184 | 181 | 119 | 168 | 114 | 0.6467 **FAIL** | 0.9130 **PASS** (+2.4, p 0.377) | +0.125 holds | -0.064 inconclusive | +0.037 holds | +0.971 holds | +0.588 fails | +0.784 fails | +0.047 inconclusive | inconclusive / fill | - |

## Oracle-width arm, heldout_fresh2
- M2|OSW rows that need no forward (structure + widths decide every token): 32 of 178, exact 32 (AR6|OS 32); 19 of them have no argument slot.
- On the 146 rows that need the model: M2|OSW 102, AR6|OS 104, ratio 0.981.
- Ceiling of m2's structure with a gold-width fill (struct_ok and (refusal or M2|OSW exact)): 160 of 300 = 0.533.
- Ceiling of m3's structure with a gold-width fill (struct_ok and (refusal or M2|OSW exact)): 189 of 300 = 0.630.

## Verdicts that changed, heldout_fresh2: as registered vs errata
| quantity | r6_verdicts_fresh2_SEEN.json | r6_verdicts_fresh2_SEEN_ERRATA.json |
|---|---|---|
| H6a (m2) | 0.6467 FAIL | 0.6467 FAIL |
| H6b (m3) | 0.9130 PASS | 0.9130 PASS |
| decision table M2 / M3 | inconclusive / fill | inconclusive / fill |

## Verdicts that differ between fresh3 and fresh2 (errata files)
| quantity | r6_verdicts_ERRATA.json | r6_verdicts_fresh2_SEEN_ERRATA.json |
|---|---|---|
| H6c-1 struct AR6 - M1-S2 >= 0.10 | +0.087 inconclusive | +0.127 holds |
| H6c-5 M2P - M2 >= 0.05 (width head + fill vs pointer) | +0.063 holds | +0.047 inconclusive |
| m2p >= 0.9 x AR6 | +0.806 inconclusive | +0.735 fails |
| cross >= 0.9 x AR6 | +0.813 inconclusive | +0.801 fails |
| m2ptr >= 0.9 x AR6 | +0.806 inconclusive | +0.762 fails |
| M2P|OSW >= 0.9 x AR6|OSW | +0.939 holds | +0.921 inconclusive |

## H6b (M3 vs the ARs) per hand-written set and pooled
| rows | n | M3 | r2_ar8 | ratio [95% CI] | margin over 0.9 bar (rows) | noninf p | AR6 | ratio |
|---|---|---|---|---|---|---|---|---|
| heldout_clean (dev) | 300 | 181 | 213 | 0.8498 [0.777, 0.925] | -10.7 | 0.901 | 200 | 0.905 |
| heldout_fresh (dev) | 300 | 182 | 202 | 0.9010 [0.829, 0.975] | +0.2 | 0.493 | 198 | 0.919 |
| heldout_fresh2 (seen) | 300 | 168 | 184 | 0.9130 [0.836, 0.995] | +2.4 | 0.374 | 181 | 0.928 |
| heldout_fresh3 (test) | 300 | 146 | 160 | 0.9125 [0.812, 1.021] | +2.0 | 0.408 | 155 | 0.942 |
| dev (clean + fresh) | 600 | 363 | 415 | 0.8747 [0.824, 0.925] | -10.5 | 0.838 | 398 | 0.912 |
| pooled (1200) | 1200 | 677 | 759 | 0.8920 [0.852, 0.932] | -6.1 | 0.653 | 734 | 0.922 |

## Speed, recomputed from r5_bench_r6b_*.json (64 fresh3 rows; ratios AR / arm, paired bootstrap)
| arm | device | AR fwd/row as run -> fused | decode-only [CI] | decode-only, AR lead removed (est.) | prefill + decode [CI] (AR vs arm ms) | same, AR lead removed | engine t1b/cpu [CI] | engine, lead removed | engine + head | engine + head, lead removed |
|---|---|---|---|---|---|---|---|---|---|---|
| m3 | cpu1 | 6.33 -> 5.33 | 18.49x [15.56, 21.35] | 15.96x [13.05, 18.83] | 1.38x [1.31, 1.44] (282 vs 205) | 1.32x [1.26, 1.39] | undefined (0 forwards) | undefined (0 forwards) | 5.54x [4.74, 6.32] | 5.09x [4.28, 5.87] |
| m3 | cpu4 | 6.33 -> 5.33 | 20.27x [17.15, 23.31] | 17.88x [14.77, 20.93] | 1.51x [1.42, 1.60] (262 vs 173) | 1.45x [1.36, 1.54] | undefined (0 forwards) | undefined (0 forwards) | 5.23x [4.46, 5.96] | 4.80x [4.03, 5.54] |
| m3 | mps (AR on MPS vs M3 heads on CPU) | 6.33 -> 5.33 | 68.29x [57.82, 78.79] | 58.07x [47.61, 68.60] | 5.63x [4.89, 6.38] (446 vs 79) | 4.93x [4.19, 5.68] | undefined (0 forwards) | undefined (0 forwards) | 4.38x [3.75, 5.00] | 4.02x [3.38, 4.64] |
| m2 | cpu1 | 6.33 -> 5.33 | 3.52x [3.04, 4.10] | 3.05x [2.59, 3.58] | 1.25x [1.21, 1.30] (283 vs 226) | 1.21x [1.16, 1.26] | 1.10x [0.96, 1.31] | 1.01x [0.88, 1.19] | 0.80x [0.71, 0.93] | 0.74x [0.65, 0.85] |
| m2 | cpu4 | 6.33 -> 5.33 | 3.73x [3.21, 4.36] | 3.29x [2.79, 3.87] | 1.35x [1.29, 1.41] (255 vs 189) | 1.29x [1.23, 1.36] | 1.10x [0.96, 1.31] | 1.01x [0.88, 1.19] | 0.78x [0.68, 0.91] | 0.72x [0.62, 0.83] |
| m2 | mps (launch-bound) | 6.33 -> 5.33 | 7.88x [6.79, 9.27] | 6.73x [5.70, 8.00] | 3.70x [3.31, 4.12] (451 vs 122) | 3.25x [2.85, 3.67] | 1.10x [0.96, 1.31] | 1.01x [0.88, 1.19] | 0.76x [0.68, 0.88] | 0.70x [0.62, 0.81] |
