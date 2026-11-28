# Round 7 zero-training dev facts (r7_design.md 5.2 step 2)

Written 2026-11-27 23:10 by `r7_make_prereg.py dev-facts`, before any round-7 pilot or training (asserted: no `ckpt/r7_m4*`, `ckpt/r7_m5*` or `r7_pilot_*.json` existed). heldout_clean + heldout_fresh pooled (600 rows; OS arms on the OS subset).
Recorded facts, not choices: nothing in `r7_selection_rule.md` 2-6 depends on them. No test set is involved.
Fixed checkpoints of `r7_selection_rule.md` 7. Gold-structure arms run in the order their trunk trained on; `_canon` = tool-list order (round 6 as run); `_oco` = head structure in gold call order (upper bound); `osws_unif` = uniform choice among gold-width candidates (expected number right).

| arm | n | right | exact | call rows |
|---|---|---|---|---|
| r2_ar8 | 600 | 415 | 0.6917 | 267/372 = 0.7177 |
| ar6 | 600 | 398 | 0.6633 | 256/372 = 0.6882 |
| m3 | 600 | 363 | 0.6050 | 197/372 = 0.5296 |
| m2 | 600 | 294 | 0.4900 | 146/372 = 0.3925 |
| m2_oco | 600 | 296 | 0.4933 | 148/372 = 0.3978 |
| x_m3_pad | 600 | 330 | 0.5500 | 164/372 = 0.4409 |
| x_m3_pad_oco | 600 | 336 | 0.5600 | 170/372 = 0.4570 |
| os_r2_ar8 | 365 | 318 | 0.8712 | 318/365 = 0.8712 |
| os_ar6 | 365 | 310 | 0.8493 | 310/365 = 0.8493 |
| osw_r2_ar8 | 365 | 337 | 0.9233 | 337/365 = 0.9233 |
| osw_ar6 | 365 | 337 | 0.9233 | 337/365 = 0.9233 |
| os_m2 | 365 | 198 | 0.5425 | 198/365 = 0.5425 |
| os_m2_canon | 365 | 193 | 0.5288 | 193/365 = 0.5288 |
| osw_m2 | 365 | 319 | 0.8740 | 319/365 = 0.8740 |
| osw_m2_canon | 365 | 310 | 0.8493 | 310/365 = 0.8493 |
| os_m5f | 365 | 221 | 0.6055 | 221/365 = 0.6055 |
| os_m5f_canon | 365 | 212 | 0.5808 | 212/365 = 0.5808 |
| osws_m3 | 365 | 304 | 0.8329 | 304/365 = 0.8329 |
| osws_m2p | 365 | 287 | 0.7863 | 287/365 = 0.7863 |
| osws_m2 | 365 | 299 | 0.8192 | 299/365 = 0.8192 |
| osws_unif | 365 | 237.5 | 0.6506 |  |

Source files: `eval_r7_r7z_<split>_<arm>.json`.
