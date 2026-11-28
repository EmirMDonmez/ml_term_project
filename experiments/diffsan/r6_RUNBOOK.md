# Round 6 runbook: the real runs, in order

The spec is `r6_design.md`. The rules are in `r6_selection_rule.md` (read-only). This file only orders the commands.
Every command runs from `experiments/diffsan/` with:

```bash
cd "experiments/diffsan"; P=../../.venv-torch/bin/python
```

**Hard rules**
- **Run MPS jobs one at a time** (steps 1, 3, 4, 5, and the mps leg of 15). They are marked **[MPS]**. r2 swap-thrashed when two ran at once.
- CPU jobs (`--threads 4`) can run next to an MPS job if swap stays under 8 GB (`sysctl vm.swapusage`). Timing runs (step 15) need the machine idle.
- **No command may touch heldout_fresh3 before step 10.** Every fresh3 model run in steps 11–15 goes through a guard: `r6_eval.py`, `r6_bench.py`, or `r6_guarded.py <script> ...` (for the one `r4_constrained_ar.py` run, copy_range+vr). Each refuses fresh3 unless `r6_prereg.md` (that exact name) exists, is read-only and contains the step-10 `## 6. sha256` block with the fresh3 hash. The AR comparators and M1 run as r6_eval's `ar` and `m1` arms, which test_r6 check 24 proves identical to `r4_constrained_ar.py` (copy_range, copy_appear) and `r5e_primary.py`. Never call `r4_constrained_ar.py` or `r5e_primary.py` directly on fresh3: they have no guard.
- Trainers never overwrite a checkpoint. Use `--overwrite` only on purpose.
- Times below were measured in the integration smoke run (2026-11-25) or taken from the trainer reports. `NNNN` and `T` are filled in at step 9.

The smoke check of this whole pipeline is `/private/tmp/claude-501/r6int/smoke.sh`: about 5 min, scratch only, 30 steps per arm, 8 heldout_clean rows per arm.

---

## 0. Preflight (about 12 min, CPU plus one short MPS check)

```bash
$P test_r6.py --equiv-rows 300          # every check; 11 skips until step 8
```
- Expect `ALL REQUESTED CHECKS PASSED` (656 s on 2026-11-25).
- Check 24 is the §5.2 step-2 equivalence check: `m1` gives 300/300 on heldout_fresh and `ar` gives 300/300 on fresh2.
- If this check is run again later, it must happen before step 10.

## 1. Feature cache [MPS] (about 14 min)

```bash
$P r6_feats.py
```
- Builds `cache/r6_feats_c6d4441e.pt`: train_r3, r5_aug, dev, heldout_clean and heldout_fresh, about 18k rows, fp32, about 3 GB.
- The smoke run did 240 rows in 11 s.
- Writes `[r6:feats]` lines to progress.log.

## 2. Heads, M2 and M2-ptr (CPU, about 20 min each)

The two can run side by side, or alongside step 3/4 if swap stays low.
```bash
$P r6_train_heads.py --arm m2      # -> ckpt/r6_m2_heads_s{1000,2000,3000}.pt
$P r6_train_heads.py --arm m2ptr   # -> ckpt/r6_m2ptr_s{1000,2000,3000}.pt
```
- Output: progress.log `[r6:heads:*]` and results.jsonl `kind train`.
- The run asserts that the unreachable slot share stays under 3%.

Then run feature parity part 2 (design check 12, about 1 min, short MPS):
```bash
$P test_r6.py --checks 12 --m2-heads ckpt/r6_m2_heads_s3000.pt
```
- The structure and widths must match for both feature sources. If they don't, recompute r6_feats on CPU (`--device cpu`, about 1 h) and retrain the heads.

## 3. LR pilots [MPS] (about 6–10 min each, one after the other; four 600-row evals each)

**User decision needed first.** The selection rule only says "if dev loss diverges". The trainer's proposed reading (changed after review): the pilot loss is the mean over heldout_clean + heldout_fresh (AR CE for AR6, the head loss for M3), logged at steps 0, 100, 200, 300; the arm diverged iff a loss or grad norm is non-finite, or the final pilot loss is more than 0.5 nats above the **minimum** of the pilot curve. Confirm or change this before running the pilots, and write the confirmed reading into r6_prereg.md (step 10).

Why not dev256 and step 0: dev256 is in r2_ar8's training set (AR6's dev CE starts at about 1e-4), and M3's step-0 loss includes a freshly initialised head (a few nats), so "final > step 0 + 0.5" could hide a trunk divergence. hc and hf are the selection sets anyway, so using them leaks nothing new.
```bash
$P r6_train_m3.py  --pilot 300     # -> r6_pilot_m3_lr0.0001.json   ("stable" | "DIVERGED: run with --lr 5e-5")
$P r6_train_ar6.py --pilot 300     # -> r6_pilot_ar6_lr0.0001.json
```
- If a pilot says DIVERGED, add `--lr 5e-5` to that arm in steps 4, 5 and 7. The two arms are decided independently.

## 4. M3 [MPS] (about 70 min)

```bash
$P r6_train_m3.py  [--lr 5e-5]     # -> ckpt/r6_m3_s{2000,3000,4000}.pt
```
- Runs at 0.9–1.0 s/step at B 8, using 10–11 GB of driver memory. It logs dev256/hc/hf monitoring every 500 steps (monitoring only).

## 5. AR6 [MPS] (about 70 min, after step 4 finishes)

```bash
$P r6_train_ar6.py [--lr 5e-5]     # -> ckpt/r6_ar6_s{2000,3000,4000}.pt (r2_ar8 format)
```
- Runs at about 1.0 s/step, using about 13–14 GB.

## 6. Dev evals for selection (CPU, about 50 min in total)

Only heldout_clean (hc) and heldout_fresh (hf) are used, 300 rows each. heldout_fresh2 and fresh3 are never used here. Each `r6_eval` call takes about 1.5 min (0.22 s/row). Each `r4_constrained_ar` call takes about 2.5 min (0.4 s/row, `--threads 1`).

```bash
for s in heldout_clean heldout_fresh; do
  for n in 1000 2000 3000; do
    for t in 0 8; do                                     # M2: 12 calls, about 18 min
      $P r6_eval.py --split $s --arms m2 --m2-heads ckpt/r6_m2_heads_s$n.pt --tail $t --tag r6d_m2_s${n}_t${t}_$s; done
    $P r6_eval.py --split $s --arms m2ptr --m2ptr-heads ckpt/r6_m2ptr_s$n.pt --tag r6d_m2ptr_s${n}_$s   # about 9 min
  done
  for n in 2000 3000 4000; do                            # M3 about 9 min, AR6 about 15 min
    $P r6_eval.py --split $s --arms m3 --m3-ckpt ckpt/r6_m3_s$n.pt --tag r6d_m3_4k_s${n}_$s
    $P r4_constrained_ar.py --split $s --cfg copy_range --threads 1 --ckpt ckpt/r6_ar6_s$n.pt --tag r6d_ar6_4k_s${n}_$s
  done
done
```
- Output files:
  - `eval_r6_r6d_<...>_<split>_<arm>.json`
  - `eval_r6d_ar6_4k_s<n>_<split>_copy_range_SNone.json`
- The runs also write progress.log `[r6:eval]` / `[r4:taskB]` lines and results.jsonl rows.

## 7. Extension rule (seconds), then a possible rerun [MPS] (about 140 min per arm)

```bash
$P r6_train_m3.py --decide-extension \
  eval_r6_r6d_m3_4k_s3000_heldout_clean_m3.json,eval_r6_r6d_m3_4k_s3000_heldout_fresh_m3.json \
  eval_r6_r6d_m3_4k_s4000_heldout_clean_m3.json,eval_r6_r6d_m3_4k_s4000_heldout_fresh_m3.json
$P r6_train_ar6.py --decide-extension \
  eval_r6d_ar6_4k_s3000_heldout_clean_copy_range_SNone.json,eval_r6d_ar6_4k_s3000_heldout_fresh_copy_range_SNone.json \
  eval_r6d_ar6_4k_s4000_heldout_clean_copy_range_SNone.json,eval_r6d_ar6_4k_s4000_heldout_fresh_copy_range_SNone.json
```
- The verdict is RERUN iff s4000 − s3000 > 0.02.
- For each arm that says RERUN, keep the 4000-step run as the logged curve and retrain:
  ```bash
  mkdir -p ckpt/r6_m3_run4k && mv ckpt/r6_m3_s{2000,3000,4000}.pt ckpt/r6_m3_run4k/
  $P r6_train_m3.py --steps 8000 [--lr 5e-5]        # -> ckpt/r6_m3_s{1000..8000}.pt, about 140 min [MPS]
  ```
  AR6 works the same way: use `ckpt/r6_ar6_run4k` and `r6_train_ar6.py --steps 8000`.
- Then repeat step 6 for that arm with s ∈ {2000, …, 8000} and tags `r6d_m3_8k_s<n>_<split>` / `r6d_ar6_8k_s<n>_<split>`. That costs about 3 min per M3 checkpoint and about 5 min per AR6 checkpoint. Selection is then among the rerun's checkpoints only.

## 8. Selection (seconds) and check 11 (about 1 min)

Give the candidates **in preference order**: earlier checkpoint first, then the smaller tail. The highest hc+hf mean exact wins, and a tie goes to the earliest candidate.
```bash
c() { echo "$1=eval_r6_$2_heldout_clean_$3.json,eval_r6_$2_heldout_fresh_$3.json"; }
$P r6_train_m3.py --arm m3 --select $(for n in 1000 2000 3000; do for t in 0 8; do c s${n}_t$t r6d_m2_s${n}_t$t m2; done; done)
$P r6_train_m3.py --arm m3 --select $(for n in 1000 2000 3000; do c s$n r6d_m2ptr_s$n m2ptr; done)
$P r6_train_m3.py --arm m3 --select $(for n in 2000 3000 4000; do c s$n r6d_m3_4k_s$n m3; done)     # or the 8k run's 2000..8000
$P r6_train_m3.py --arm ar6 --select $(for n in 2000 3000 4000; do
  echo "s$n=eval_r6d_ar6_4k_s${n}_heldout_clean_copy_range_SNone.json,eval_r6d_ar6_4k_s${n}_heldout_fresh_copy_range_SNone.json"; done)
```
- Each call logs `selection (...) -> SELECTED <label>` to progress.log. The `--arm` value only sets the log tag; `--arm m3` is used for both head arms.
- The selected checkpoints fill in `NNNN` below. The selected M2 tail is `T`.

```bash
$P test_r6.py --checks 11 --m2ptr-heads ckpt/r6_m2ptr_sNNNN.pt --m3-ckpt ckpt/r6_m3_sNNNN.pt
```
This is design check 11: no violations on 20 dev rows, other than failed calls.

## 9. Fill in the placeholders

Selected configs:
- AR6: `ckpt/r6_ar6_sNNNN.pt`
- M2: `ckpt/r6_m2_heads_sNNNN.pt`, tail `T`
- M2-ptr: `ckpt/r6_m2ptr_sNNNN.pt`
- M3: `ckpt/r6_m3_sNNNN.pt`
- M1 is fixed: `ckpt/r5_diff8_s4000.pt`, S1 + S2_rr4-align-l2-smix-fa.
- r2_ar8 is fixed.

## 10. Write and freeze r6_prereg.md (agent time, plus seconds of compute)

1. `cp r6_prereg_template.md r6_prereg.md`, then edit it:
   - Delete the "TEMPLATE / no authority" lines.
   - §2: the selected configs (step 9) and the selection log lines (step 8).
   - §3: **paste `r6_selection_rule.md` §3 word for word**. That rule requires it.
   - §4: H6a–d with their bars, the three-way rule, the decision table (design §1), the M3 no-candidate-pruning rule (§2.3), both ceilings (Grammar4 0.9733, OS 178/186; M3 0.9533 / 0.9400, OS ∩ reach 170), the secondaries with their bars (§1, §5.4–5.5), and the expected outcomes. Also record the confirmed pilot "diverges" reading and both pilot verdicts (step 3), and whether either arm was rerun (step 7).
   - §5: the run order of steps 11–15 with the placeholders filled in.
2. Append the hashes. This is the design §5.2 step-3 list, plus the selected checkpoints:
   ```bash
   { echo; echo '## 6. sha256'; echo '```'
     shasum -a 256 ../../data_dl/diffsan/heldout_fresh3.jsonl heldout_fresh3_src.py ckpt/r2_ar8.pt ckpt/r5_diff8_s4000.pt \
       ckpt/r6_ar6_sNNNN.pt ckpt/r6_m2_heads_sNNNN.pt ckpt/r6_m2ptr_sNNNN.pt ckpt/r6_m3_sNNNN.pt \
       r6_*.py common.py data.py evaluate.py constrained.py r4_decode.py r5_decode.py r3_common.py r4_constraints.py \
       r4_constrained_ar.py r5e_primary.py r5e_primary_stats.py r4e_stats.py r4e_report.py r5_bench.py kvcache.py \
       diffusion.py engine_timing.json
     echo '```'; } >> r6_prereg.md
   ```
   The fresh3 jsonl/src hashes must equal the ones in `r6_selection_rule.md` §1 (`24b2d18c…`, `1d7a5c01…`).
3. Freeze it:
   ```bash
   chmod 444 r6_prereg.md && test ! -w r6_prereg.md && echo frozen
   ```
   Then log one `[r6:P]` line with the prereg sha256:
   ```bash
   $P -c "import hashlib;from diffusion import log_progress as L;print(L('r6_prereg.md frozen, sha256 '+hashlib.sha256(open('r6_prereg.md','rb').read()).hexdigest(),tag='r6:P'))"
   ```
   From here on, r6_*.py and the hashed files must not change.

## 11. Fresh3 primary (CPU, about 15 min)

1. Run the comparators through r6_eval's guarded `ar` arm (copy_range; about 3 min each):
   ```bash
   $P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6    --threads 1 --tag r6p
   $P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r2_ar8.pt     --ar-name r2_ar8 --threads 1 --tag r6p
   ```
   This writes `eval_r6_r6p_ar6.json` and `eval_r6_r6p_r2_ar8.json`.
2. Pick the D1 comparator: the higher exact, with AR6 winning a tie. The other AR is `OTHER`.
   ```bash
   A6=eval_r6_r6p_ar6.json; A2=eval_r6_r6p_r2_ar8.json
   AR=$($P -c "import json,sys;e=lambda f:json.load(open(f))['summary']['exact'];print(sys.argv[1] if e(sys.argv[1])>=e(sys.argv[2]) else sys.argv[2])" $A6 $A2)
   OTHER=$([ "$AR" = "$A6" ] && echo $A2 || echo $A6); echo "AR=$AR"
   ```
3. Run the M1 reference through r6_eval's guarded `m1` arm (about 3 min). It writes `eval_r6_r6p_m1_S1.json` and `eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json`.
   ```bash
   $P r6_eval.py --split heldout_fresh3 --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r6p --ar-ref $AR
   ```
4. Run M2 and M3 (about 3 min). This writes `eval_r6_r6p_m2.json` and `eval_r6_r6p_m3.json`.
   ```bash
   $P r6_eval.py --split heldout_fresh3 --arms m2,m3 --m2-heads ckpt/r6_m2_heads_sNNNN.pt --m3-ckpt ckpt/r6_m3_sNNNN.pt --tail T --threads 4 --tag r6p --ar-ref $AR
   ```
5. Compute the stats (seconds):
   ```bash
   $P r5e_primary_stats.py --ar $AR    --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary.json
   chmod 444 r6_primary.json
   $P r5e_primary_stats.py --ar $OTHER --diff M2=eval_r6_r6p_m2.json --diff M3=eval_r6_r6p_m3.json --prereg r6_prereg.md --out r6_primary_vs_other.json
   $P r5e_primary_stats.py --ar $AR --diff M1_S1=eval_r6_r6p_m1_S1.json \
       --diff M1_S2=eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json --prereg r6_prereg.md --out r6_m1_ref.json
   ```
   The M1 call is outside the Holm family.

## 12. Fresh3 secondaries (CPU, about 25 min)

```bash
H="--m2-heads ckpt/r6_m2_heads_sNNNN.pt --m2ptr-heads ckpt/r6_m2ptr_sNNNN.pt --m3-ckpt ckpt/r6_m3_sNNNN.pt --tail T"
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 4 $H \
  --arms m2p,m2ptr,m2lang,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,fact          # about 5 min
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms os_ar --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6     # about 3 min
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms os_ar --ar-ckpt ckpt/r2_ar8.pt     --ar-name r2_ar8  # about 3 min
$P r6_eval.py --split heldout_fresh3 --tag r6p --threads 1 --arms ar --ar-cfg copy_appear --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6_copy_appear  # about 3 min
$P r6_guarded.py r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range+vr --threads 1 --ckpt ckpt/r6_ar6_sNNNN.pt --tag r6p_ar6_fresh3   # about 3 min
```
Output files:
- `eval_r6_r6p_<arm>.json`, including the 15 `fact_*` cells, `os_ar6` and `os_r2_ar8`;
- `eval_r6_r6p_ar6_copy_appear.json`;
- `eval_r6p_ar6_fresh3_copy_range+vr_SNone.json` (r4_constrained_ar via r6_guarded; r6_eval's `ar` arm does not do `+vr`).

## 13. Report (seconds)

```bash
$P r6_report.py --tag r6p --split heldout_fresh3 --overlap r3a_overlap_heldout_fresh3.json \
  --file ar6=eval_r6_r6p_ar6.json --file r2_ar8=eval_r6_r6p_r2_ar8.json \
  --file m1_S1=eval_r6_r6p_m1_S1.json --file m1_S2=eval_r6_r6p_m1_S2_rr4-align-l2-smix-fa.json \
  --file ar6_copy_appear=eval_r6_r6p_ar6_copy_appear.json \
  --file "ar6_copy_range_vr=eval_r6p_ar6_fresh3_copy_range+vr_SNone.json" \
  --out RESULTS_r6_tables.md --json r6_verdicts.json > /dev/null
```
- The H6a/H6b verdicts in `r6_verdicts.json` must agree with `r6_primary.json`: same comparator, same pass/fail.
- No cell may say `missing` (H6a/H6b print "Comparator missing" unless both AR files are loaded and cover the same rows).
- struct_ok of r6_eval rows counts a right decoded structure whose values failed to render (`render_failed`); r4/r5 files use `r4e_report.stage`.

## 14. Heldout_fresh2, labelled SEEN (CPU, about 20 min)

The r2_ar8 and M1 fresh2 files already exist and are reproduced by checks 10 and 24, so they are reused.
```bash
$P r4_constrained_ar.py --split heldout_fresh2 --cfg copy_range,copy_appear,copy_range+vr --threads 1 --ckpt ckpt/r6_ar6_sNNNN.pt --tag r6s2_ar6_fresh2   # about 8 min
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 4 $H \
  --arms m2,m3,m2p,m2ptr,m2lang,m3pruned,cross,os_m2,osw_m2,os_m2p,os_m3,os_m1,osw_m1,fact      # about 6 min
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 1 --arms os_ar --ar-ckpt ckpt/r6_ar6_sNNNN.pt --ar-name ar6
$P r6_eval.py --split heldout_fresh2 --tag r6s2 --threads 1 --arms os_ar --ar-ckpt ckpt/r2_ar8.pt     --ar-name r2_ar8
$P r6_report.py --tag r6s2 --split heldout_fresh2 --overlap r3a_overlap_heldout_fresh2.json \
  --file ar6=eval_r6s2_ar6_fresh2_copy_range_SNone.json --file r2_ar8=eval_r5p_car_fresh2_copy_range_SNone.json \
  --file m1_S1=eval_r5_r5p_primary_fresh2_S1.json --file m1_S2=eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json \
  --file ar6_copy_appear=eval_r6s2_ar6_fresh2_copy_appear_SNone.json \
  --file "ar6_copy_range_vr=eval_r6s2_ar6_fresh2_copy_range+vr_SNone.json" \
  --out RESULTS_r6_tables_fresh2_SEEN.md --json r6_verdicts_fresh2_SEEN.json > /dev/null
```

## 15. Speed, H6d (about 45 min; the machine must be idle; the mps leg is [MPS])

There are 6 runs: {M2, M3} × {cpu1, mps, cpu4}. Each uses 64 fresh3 rows, 5 reps and rotated arm order, and each includes the AR6 arm.
```bash
R="--rows-file ../../data_dl/diffsan/heldout_fresh3.jsonl --ar-ckpt ckpt/r6_ar6_sNNNN.pt --steps 1"
REF="--ref car_copy_range=eval_r6_r6p_ar6.json"
for d in "cpu --threads 1:cpu1" "mps:mps" "cpu --threads 4:cpu4"; do
  dev=${d%%:*}; nm=${d##*:}
  $P r6_bench.py --device $dev --tag r6b_m2_$nm $R $REF --ref m2_S1=eval_r6_r6p_m2.json --diff-name m2 \
    --diff-ckpt ckpt/r5_diff8_s4000.pt --diff-decoder r6_bench:m2_factory --diff-cfg '{"heads": "ckpt/r6_m2_heads_sNNNN.pt", "tail": T}'
  $P r6_bench.py --device $dev --tag r6b_m3_$nm $R $REF --ref m3_S1=eval_r6_r6p_m3.json --diff-name m3 \
    --diff-ckpt ckpt/r6_m3_sNNNN.pt --diff-decoder r6_bench:m3_factory --diff-cfg '{"ckpt": "ckpt/r6_m3_sNNNN.pt"}'
done
```
- Output: `r5_bench_r6b_{m2,m3}_{cpu1,mps,cpu4}.json`, plus progress.log `[r5:D-bench]` lines.
- `summary.verification` must show text_equal = forwards_equal = rows for every `--ref`.
- The claims to read off: C1 = AR/M3 CI lower bound > 1 on all three devices; C2 = AR/M2 on cpu1.
- The design's expected M2 engine ratio of about 1.3× is not a bar. The 3-row smoke run gave 0.77× on t1b/cpu engine cost.

---

## Budget (single machine, MPS jobs sequential)

| Step | Wall-clock |
|---|---|
| 0 preflight | 12 min |
| 1 feats [MPS] | 14 min |
| 2 heads (CPU) + check 12 part 2 | 20 min (both together) + 1 min |
| 3 pilots [MPS] | 16–20 min |
| 4 M3 [MPS] | 70 min |
| 5 AR6 [MPS] | 70 min |
| 6 dev evals (CPU) | 50 min |
| 7 extension | seconds (+140 min per rerun arm, +15–35 min of extra dev evals) |
| 8–10 selection, check 11, prereg | 2 min + agent time |
| 11–13 fresh3 primary, secondaries, report | 40 min |
| 14 fresh2 SEEN | 20 min |
| 15 bench | 45 min |
| **Total** | **≈ 6.3 h without reruns; ≈ 11.5 h if both AR6 and M3 rerun** |

Step 2 can overlap step 3 or 4, and step 6's M2/M2-ptr evals can start once step 2 is done, while step 4/5 runs. Doing that saves about 40 min.
