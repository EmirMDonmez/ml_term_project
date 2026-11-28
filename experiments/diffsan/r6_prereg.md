# Round 6 pre-registration (r6_prereg.md)

Written 2026-11-26 after selection (runbook step 8) and before any model was run on heldout_fresh3.
Frozen by `chmod 444`; the sha256 block in §6 binds the test set, the selected checkpoints and the code.
The hypotheses, bars, three-way rule, decision table, OS arms, factorial and secondaries are those of
`r6_design.md` §1, §2.3, §5.4, §5.5 and §5.6, adopted verbatim; `r6_design.md` is hashed in §6. Where
§1 names AR6 as the primary comparator, Decisions D1 (§3 below) supersedes it for H6a / H6b only.

## 1. Hashes
See §6 (heldout_fresh3 jsonl `24b2d18c…`, src `1d7a5c01…`, equal to `r6_selection_rule.md` §1).

## 2. Selected configs (criterion: hc+hf mean exact, ties -> earlier, then smaller tail)
- AR6: `ckpt/r6_ar6_s2000.pt` (s2000 0.6633, s3000 0.6467, s4000 0.6450)
- M2: `ckpt/r6_m2_heads_s1000.pt`, tail 0 (s1000 0.4900 t0 = t8; s2000 0.4733; s3000 0.4583)
- M2-ptr: `ckpt/r6_m2ptr_s1000.pt` (s1000 0.5533, s2000 0.5300, s3000 0.5467)
- M3: `ckpt/r6_m3_s4000.pt` (s2000 0.5383, s3000 0.5917, s4000 0.6050)
- M1 fixed: `ckpt/r5_diff8_s4000.pt`, configs S1 and S2_rr4-align-l2-smix-fa. r2_ar8 fixed: `ckpt/r2_ar8.pt`.
- For reference only (not a selection input): r2_ar8 copy_range hc 0.710, hf 0.673, mean 0.692.

Selection log lines (progress.log):
```
2026-11-26 01:13:32 [r6:m3:train] selection (m3, hc+hf mean exact, ties -> earlier): s1000_t0 0.4900 s1000_t8 0.4900 s2000_t0 0.4733 s2000_t8 0.4733 s3000_t0 0.4583 s3000_t8 0.4583 -> SELECTED s1000_t0
2026-11-26 01:13:33 [r6:m3:train] selection (m3, hc+hf mean exact, ties -> earlier): s1000 0.5533 s2000 0.5300 s3000 0.5467 -> SELECTED s1000
2026-11-26 01:13:34 [r6:m3:train] selection (m3, hc+hf mean exact, ties -> earlier): s2000 0.5383 s3000 0.5917 s4000 0.6050 -> SELECTED s4000
2026-11-26 01:13:35 [r6:ar6:train] selection (ar6, hc+hf mean exact, ties -> earlier): s2000 0.6633 s3000 0.6467 s4000 0.6450 -> SELECTED s2000
```

## 3. Comparator for H6a / H6b (user decision, r6_design.md Decisions D1)

- The comparator is the **stronger of AR6 and r2_ar8 on heldout_fresh3**, both decoded with `r4_constrained_ar.py --cfg copy_range` on all 300 rows.
- **Bar:** PASS iff exact(M2) ≥ 0.9 × max(exact(AR6), exact(r2_ar8)) for H6a, and the same with exact(M3) for H6b. Point estimate, as in r4/r5.
- "Stronger" = the higher fresh3 exact. On a tie it is AR6.
- The stronger AR's per-row vector is the comparator in the descriptive statistics (`r5e_primary_stats.py --ar <stronger AR json>`: paired bootstrap B = 10,000 with `default_rng(0)`, one-sided non-inferiority p on x_i = d_i − 0.9 a_i with Holm over {M2, M3}, exact McNemar). The run with the other AR is reported next to it.
- H6c, the OS arms and the secondaries keep AR6 (and AR6|OS) as their comparator, as the design states. Both ARs appear on every table.
- r6_prereg.md must repeat this section word for word.

## 4. Bars, rules, ceilings, decisions taken during the run
- **H6a / H6b:** §3 above (point estimate vs 0.9 × the stronger AR on fresh3; CIs and Holm p printed, descriptive).
- **H6c-1..5, the secondaries with bars, the three-way rule (holds / fails / inconclusive with slack 0.05) and the
  decision table (rows in order, first match):** `r6_design.md` §1 verbatim. Comparator AR6 (AR6|OS on the OS subset;
  H6c-4 on OS ∩ M3-reachable).
- **H6d:** decode forwards/row M2 ≤ 1, M3 = 0; C1 = CI lower bound of AR/M3 latency > 1 on cpu1, mps and cpu4;
  C2 = the same for M2 on cpu1 (`r6_design.md` §5.6).
- **M3 structure:** no candidate-based pruning (`r6_design.md` §2.3); the pruned variant is a labelled secondary.
- **struct_ok:** `r4e_report.stage` is exact or "structure right, a value wrong"; additionally, for r6_eval arms, a row
  whose decoded structure equals gold but whose values could not be rendered (`render_failed`: empty M3 candidate list,
  no Viterbi path, no width) counts as struct_ok and not exact. This follows `r6_design.md` §1's definition of
  structure (refusal decision, tool multiset, per-call key sets). Decided 2026-11-25, before any training.
- **Row sets:** every quantity is computed on one fixed row set (all 300 rows, or the OS subset); two arms on different
  row sets stop the report; H6a/H6b are "missing" unless both AR files are loaded and cover the same rows.
- **Ceilings (data only):** Grammar4 copy+range 292/300 = 0.9733 (OS subset 178/186 call rows); M3 words=True
  286/300 = 0.9533 (172/186), words=False 0.9400; OS ∩ M3-reachable 170 rows.
- **LR pilot "diverges" reading (decided 2026-11-25, before the pilots ran):** pilot loss = mean over heldout_clean +
  heldout_fresh (AR CE for AR6, head loss for M3) at steps 0/100/200/300; diverged iff a loss or grad norm is
  non-finite, or the final pilot loss exceeds the minimum of the pilot curve by more than 0.5.
  Verdicts:
```
2026-11-25 18:37:24 [r6:m3:pilot] PILOT m3 lr 0.0001: hc+hf loss [5.032, 3.7114, 3.801, 2.9855] -> stable: run with --lr 0.0001
2026-11-25 19:33:42 [r6:ar6:pilot] PILOT ar6 lr 0.0001: hc+hf loss [0.2017, 0.1762, 0.1513, 0.1446] -> stable: run with --lr 0.0001
2026-11-26 01:13:10 [r6:m3:train] extension rule (m3): hc+hf exact s3000 0.5917 s4000 0.6050 diff +0.0133 -> no rerun (select among 2000/3000/4000)
2026-11-26 01:13:11 [r6:ar6:train] extension rule (ar6): hc+hf exact s3000 0.6467 s4000 0.6450 diff -0.0017 -> no rerun (select among 2000/3000/4000)
```
  Both arms trained at lr 1e-4 for 4000 steps; neither was rerun (extension rule: M3 +0.0133, AR6 −0.0017, bar > 0.02).
- **Expected outcomes (stated, not bars), from the dev numbers in §2:** fresh3 is less train-like than fresh2, so all
  arms should drop. On hc+hf, M3/AR ≈ 0.605/0.692 = 0.87 and M2/AR ≈ 0.49/0.692 = 0.71 against the stronger AR, so
  H6b is near the bar and H6a is expected to fail.

## 5. Run order on heldout_fresh3 (runbook steps 11–15, placeholders filled)
1. `r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r6_ar6_s2000.pt --ar-name ar6 --threads 1 --tag r6p`, and
   the same with `--ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8`. The stronger (AR6 on a tie) is `<AR>`.
2. `r6_eval.py --split heldout_fresh3 --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r6p --ar-ref <AR>`.
3. `r6_eval.py --split heldout_fresh3 --arms m2,m3 --m2-heads ckpt/r6_m2_heads_s1000.pt --m3-ckpt ckpt/r6_m3_s4000.pt --tail 0 --threads 4 --tag r6p --ar-ref <AR>`.
4. `r5e_primary_stats.py --ar <AR> --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary.json`
   (then chmod 444); the same with the other AR -> `r6_primary_vs_other.json`; M1 reference -> `r6_m1_ref.json`.
5. Secondaries as in runbook step 12 with s2000 / s1000 / s1000 / s4000 / tail 0.
6. `r6_report.py` as in runbook step 13.
7. fresh2 SEEN (runbook step 14) and speed (runbook step 15) with the same checkpoints.

## 6. sha256
```
24b2d18c551ea6a00af9e546a4883b4ba5db182071ae1c0d2825927d62c1ad56  ../../data_dl/diffsan/heldout_fresh3.jsonl
1d7a5c01e1975394e75fcbef028ed3cfc28faf0084d13f4c2d975e40c25ad129  heldout_fresh3_src.py
6aa660d0d5834f7bf39e9f176fe67a839ddd2f0fa8b6c55c7d00c9abfc518264  ckpt/r2_ar8.pt
c6d4441e129b99be046afafbad97fcc77752dd7819b59d6dbe25f46a769d90c1  ckpt/r5_diff8_s4000.pt
b0f56c936f9efae40465aedd4e8c70fb55526d3911fdf5e859eb619e088b82bd  ckpt/r6_ar6_s2000.pt
513a358334e6a34ba4b8b84cfb0553b02d82e836fd45305df58d1f9ed91472be  ckpt/r6_m2_heads_s1000.pt
5f255b7a8b5bdfb06080de4b6b4a9b4747f09253ebe25d412a156890cc73b50f  ckpt/r6_m2ptr_s1000.pt
65e6e8da74dfd85af6d96f23dad921269021c21bdab30ff69b485a7c7efa3387  ckpt/r6_m3_s4000.pt
8b4a4fad1ac759555510b48b2ae07be6810bf13d519add4ebfac0e4bf2971daf  r6_bench.py
4cc9396521b8816e93f0e4d39e058d2fab022122b6997ba93650d480a7b76b5c  r6_common.py
339c3e1c5bd7c9419ae695f86f33507a544533f2442ba2b2924e08f0b74ddab1  r6_decode.py
63c4c49526608e07f06592abbf24560c89dedc05164420f535b78618aa22e086  r6_eval.py
eeeb1976aa2ae6c6049d678da556a992594d556a665b22082d7e4c11821833ab  r6_feats.py
934b25f3876cf3989d0f95fb9b6c88dd7082d1287a6f6373e316e6516976ee4c  r6_guarded.py
fbde1bc38c71a650342cffeed215951c1eeae2dabc2861b8298625e6cbec6022  r6_report.py
52f1b4052099f59725b44961fdc9dd93b9101f7c39bf6f06b1de75bf28791b1d  r6_train_ar6.py
9d69014561a8a036f2b966b68d7475d0ba4ccbd79b82c9c424a3b66121d8b5cd  r6_train_heads.py
48f90b95cc6dc1f07c640d1795ba69c94850eafa8d232202e90c453c17031ec3  r6_train_m3.py
4464befd5bc56f218e5aa0f5e2ff91e9725ae6c354a506f23ce61471084c549d  r6_design.md
89d9ca5d4fe763aac27b5f9567240507b2a84cdcaa05ae47c1bebb80b0e7c740  r6_selection_rule.md
cba12ccd7ff86157ae9023d4f017433da9235318284b834ee0819e47071ad0e3  common.py
cfeae7db60887001f6735eec0e3838b4f28545c29e479ca6ccc807eca874f1f5  data.py
7e84415650371ecfb20f1696df023e262b90bf05ad18555d3e2b365196bcfe8a  evaluate.py
6e2674ea7958a934713b04f1dfe594e1d975153457427ffb1eb5d8f2389e626a  constrained.py
eeda746b8c52b786f23fdb7b755725722a6223f80c92981f744bcb48e5911418  r4_decode.py
a274aa1b4b29ad084e6ee1e051c4239e14f7b85c6efb1b4f33df262695f309b9  r5_decode.py
d571b9e0dcf8b2699c5db24db8f5b3adcada702710ccfeb0db12c29a7d323a10  r3_common.py
d2725269471d65a40cf84dc2ade50aeac492075f10b774adda301ff8dfc22781  r4_constraints.py
8a5fac6092cbd43f5424b0b4ccd6bbd823ffcaec54752e2237cb86907b170eef  r4_constrained_ar.py
4039df0195d2e68655e01740ac7829110ed59985dfccc3e6e03ee1ffc508085e  r5e_primary.py
d4cf8197c79dc7130af9d692f927735f6c456f5433e8c28b043e83ce84940c07  r5e_primary_stats.py
f14b87346f5c932b35aaa73117b3cebf2a107e9ebb7dae473c8a6536199237db  r4e_stats.py
33b10b2aa99247f44501cf8ac789eccf9244c1de48e48860f09d09a98454db1c  r4e_report.py
97350f1bf6e00999a1308ae89a9ceb01d20a005f9c176ad67769f1b5b8831ca9  r5_bench.py
afb077dcaf75a8fce663e3e60559233693c6a06c3998b66985ffec447e4ecbbb  kvcache.py
e3514545c15b1f2be3a71a41024650b39bb848e17bfd2b6041aa1787b794eba0  diffusion.py
09c12cb173ef1dea3b63a6849c542ca56cd8ab86b33695f75b1d5f3b53b3f433  engine_timing.json
```
