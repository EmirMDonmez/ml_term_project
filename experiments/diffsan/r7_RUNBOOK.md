# Round 7 runbook: the real runs, in order

The spec is `r7_design.md`. The rules are in `r7_selection_rule.md` (read-only). This file orders the commands.
Four chain scripts run them unattended; each section below names the chain step, the commands it runs, the files it writes and the time it takes.

```bash
cd experiments/diffsan; P=../../.venv-torch/bin/python
```

## Hard rules

- **One chain at a time, and nothing else heavy on the machine while a chain runs.** Every chain runs its jobs strictly one after the other, so no CPU job ever runs beside an MPS training. Round 6 lost 3 hours because evals ran next to the M3 training (1.0 → 3.3 s/step).
- A chain takes a lock (`r7_chain.lock/`) and removes it when it ends.
- **To stop a chain, kill its python step by pid** (`pgrep -fl 'ython r7_'` shows it). The chain then stops by itself and removes its lock. Killing the chain's bash instead leaves the python step running and removes the lock. A real chain therefore refuses to start while any `python r7_*.py` or `test_r7.py` process is alive, also one started by hand (the 8000-step rerun). The lock directory only stays behind after `kill -9` or a reboot; remove it only when `pgrep` shows no round-7 step. Do not use `pkill -f r7_train.py` on a shared machine: it also kills another session's run.
- Before every MPS job that is still to run, a chain waits until the 1-minute load average is below 6 (up to 20 minutes, then it goes on with a warning). Before every speed leg that is still to run it waits for a load below 2.0 (up to 4 hours, then it stops). A step whose output exists is skipped without a wait.
- **No model may touch heldout_fresh4 before `r7_prereg.md` is frozen.** Every fresh4 model run goes through `r7_eval.py`, `r7_bench.py` or `r7_guarded.py`. Each refuses fresh4 unless a file named exactly `r7_prereg.md` exists in this directory, is read-only and carries the fresh4 hash in its `## 6. sha256` block. There is no option to name another prereg file. Never call `r6_eval.py`, `r6_bench.py`, `r4_constrained_ar.py` or `r5e_primary.py` on fresh4 directly: they have no guard.
- The guards know fresh4 by split name or file name in any letter case, by path, by sha256, and by content once the rows are loaded (a cut, reordered or renamed copy still holds the frozen prompts). All of this happens before a model is loaded.
- **On fresh4 only registered checkpoints run.** Every checkpoint a fresh4 run loads must have its sha256 in the `## 6. sha256` block of `r7_prereg.md` (the selected M4, M5, M5F and M4P\* files and the fixed references), or in the read-only `r7_prereg_addendum.md` (seeds 1–2). `r7_report.py` stops if a fresh4 eval file was not decoded from the checkpoint and knob of `r7_selected.json`.
- **No model runs on heldout_fresh3.** The round-7 scripts refuse it always, by name and by content.
- Nothing is overwritten: trainers, evals, reports, bench and decision files all refuse an existing output.

## How the chains work

| Chain | What | Device | Time |
|---|---|---|---|
| `r7_chain_a.sh` | steps 0–7: reach report, zero-training dev arms, M5F, pilots and γ, M4 and M5, dev evals, extension rule, selection | MPS + CPU | 5–8 h |
| (by hand) | step 8: `r7_make_prereg.py prereg`, read, `chmod 444` | — | 20 min |
| `r7_chain_b.sh` | steps 9–12: fresh4 primary, statistics, secondaries, report with pooled analysis, fresh2 SEEN | CPU | 1.5–2 h |
| `r7_chain_c.sh` | step 13: M4 seeds 1–2, their dev and fresh4 evals | MPS + CPU | 3.5–5.5 h |
| `r7_chain_d.sh` | step 14: speed, 20 legs | CPU, MPS, idle machine | 1.5–2 h |

- Launch: `nohup ./r7_chain_a.sh > /dev/null 2>&1 &`. The chain writes its own log, `r7_chain_a.out` (appended on a relaunch). Do not redirect stdout to that file.
- **Resumable.** A step whose output files all exist is skipped (`--- skip, output exists`). After a crash: read the last lines of the log, fix the cause, relaunch the same script.
- If a step was interrupted and left only some of its outputs, the chain stops and names them. Move them aside (do not delete a checkpoint without looking), then relaunch. A training that stopped half-way has no resume: move its `ckpt/r7_<arm>_s*.pt` aside and the chain trains it again from the init. An 8000-step run also saves `s1000`, which no rule reads; move it aside too.
- If a checkpoint is trained again after its dev evals exist, move those `eval_r7_r7d_<run>_s<N>_*` files aside as well. Every eval file records the sha256 of the checkpoints it loaded, and `r7_select.py` stops when a candidate's eval files do not match the checkpoint on disk.
- Every step prints a header `=== <date> <time> [chain] <step> | load <1-minute load average>`, the command line, and `--- done in N s`.
- Dry run: `./r7_chain_X.sh --smoke` (30-step trainings, 8 rows, everything under `/private/tmp/claude-501/r7b/chain`; set `R7_SMOKE_DIR` for another directory). The dry run never opens heldout_fresh4 with a model. Run a, b, c, d in that order; all four take about 20 minutes together. `r7_smoke_log.md` is the record of the dry runs of 2026-11-27.
- Use a new `R7_SMOKE_DIR` after a code change to `r7_eval.py`: eval files written before the review fixes carry no checkpoint hash, and `r7_select.py` and `r7_report.py` now stop on them.
- What the dry run cannot exercise, because its test set is heldout_clean: the checkpoint-hash check of a fresh4 run (`r7_eval.prereg_binds`), step 10.5, the launch guard and the idle gates. `test_r7.py` check 13 covers the first with stand-in checkpoint files and no model; the last two were run on scratch copies of the chain scripts with stub commands.

Times below: "measured" = this machine during the build (2026-11-27, load average 6–15 from other jobs); "smoke × N" = an 8-row dry-run step scaled to the real row count; "design" = `r7_design.md` §6.3.

---

## 0. Preflight (about 40 min, CPU)

```bash
$P test_r7.py            # 26 checks; measured 1768 s in one pass at load 3 (1913 s on a busier machine)
$P test_r6.py            # round 6 still reproduces; 24 checks, measured 444 s
```
- Expect `ALL REQUESTED CHECKS PASSED` twice. Check 4 of `test_r7` is 13 min; `--train-rows 400` cuts it to 2.
- Run both before chain A. They load no model on fresh4.
- Wait for them to end before launching a chain: a real chain refuses to start while `test_r7.py` or any `r7_*.py` is running.

## Chain A: `./r7_chain_a.sh` (steps 0–7)

### 0. Reach report (data only, 10 s)
```bash
$P r7_eval.py --reach --split heldout_fresh4        # -> r7_reach_fresh4.json
```
Expected: 300 rows, 186 call rows, OS 178, M3-reachable 172 / 168, 7 reordered two-call rows, set (b) 285.

### 1. Zero-training dev arms (CPU, about 20 min; smoke × 37.5: 3 min per 15-arm call, 3 min per AR call)
For `S` in heldout_clean, heldout_fresh, tag `r7z_S`:
```bash
$P r7_eval.py --split S --tag r7z_S --threads 4 --m2-heads ckpt/r6_m2_heads_s1000.pt --m2ptr-heads ckpt/r6_m2ptr_s1000.pt \
   --m3-ckpt ckpt/r6_m3_s4000.pt --tail 0 \
   --arms m2,m2_oco,m3,x_m3_pad,x_m3_pad_oco,os_m2,osw_m2,os_m5f,os_m2_canon,osw_m2_canon,os_m5f_canon,osws_m3,osws_m2p,osws_m2,osws_unif
$P r7_eval.py --split S --tag r7z_S --threads 1 --arms ar,os_ar,osw_ar --ar-ckpt ckpt/r6_ar6_s2000.pt --ar-name ar6
$P r7_eval.py --split S --tag r7z_S --threads 1 --arms ar,os_ar,osw_ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8
$P r7_make_prereg.py dev-facts                       # -> r7_dev_facts.md
```
- Output: `eval_r7_r7z_<S>_<arm>.json`, `r7_dev_facts.md`.
- `dev-facts` refuses to run once a round-7 pilot file or `ckpt/r7_m4*` / `ckpt/r7_m5*` exists: the file states "before any training".

### 2. M5F (MPS 14 min, then CPU 15 min to 1.8 h)
```bash
$P r7_train_heads.py --make-feats --device mps      # [MPS] -> cache/r6_feats_02d9b614.pt, about 0.9 GB
$P r7_train_heads.py                                # CPU   -> ckpt/r7_m5f_heads_s{1000,2000,3000}.pt
```
- Measured: 9 s per 200 rows for the cache (about 18,000 rows); 0.28–0.33 s/step for the heads. Round 6 needed 109 min for the same 3000 steps on a shared machine.
- Log lines carry `[r6:feats]` and `[r6:heads:r7_m5f]`.

### 3. Pilots and the γ rule (MPS, 8–9 min per pilot, four pilots; `r7_selection_rule.md` §3)
For `ARM` in m4, m5:
```bash
$P r7_train.py --arm ARM --pilot 300 --gamma 1.0 --lr 1e-4     # -> r7_pilot_ARM_g1_lr0.0001.json
$P r7_train.py --arm ARM --pilot 300 --gamma 0.1 --lr 1e-4     # -> r7_pilot_ARM_g0.1_lr0.0001.json
$P r7_train.py --arm ARM --decide-gamma                        # -> r7_gamma_ARM.json, or "run the 5e-5 pilots"
```
- The chain applies the decision from the json files. If `--decide-gamma` writes no file (both 1e-4 pilots diverged), the chain runs the two pilots with `--lr 5e-5` (`…_lr5e-05.json`) and decides again.
- `r7_gamma_ARM.json` has `status` = `chosen` (with `gamma`, `lr`) or `not_trained`. A `not_trained` arm is skipped in steps 4–7 and written as `null` in `r7_selected.json`; chain B then refuses to start. **Tell the lead.**
- Measured: 1.1–1.45 s/step, 33 s per 600-row measurement.

### 4. M4 seed 0, then M5 (MPS, 1.6–2.5 h each)
```bash
$P r7_train.py --arm m4          # γ and lr from r7_gamma_m4.json -> ckpt/r7_m4_s{2000,3000,4000}.pt
$P r7_train.py --arm m5          # -> ckpt/r7_m5_s{2000,3000,4000}.pt
```
- Measured in 30-step runs: 1.11 s/step on a quieter machine, 1.45 s/step at load 8. 4000 steps = 1.2–1.6 h plus eight monitoring evals.
- Watch `progress.log` (`[r7:m4:train]`): `s/step` should stay below 2. If it climbs, something else is running.

### 5. Dev evals of every candidate (CPU, about 30 min; smoke × 37.5: 1.5 min per call, 18 calls)
For `S` in heldout_clean, heldout_fresh:
```bash
$P r7_eval.py --split S --tag r7d_m5f_sN_S --arms m5f --m5f-heads ckpt/r7_m5f_heads_sN.pt --threads 4         # N = 1000, 2000, 3000
$P r7_eval.py --split S --tag r7d_m4_sN_S --arms m4_top,m4_marg,m4p --m4-ckpt ckpt/r7_m4_sN.pt --threads 4    # N = 2000, 3000, 4000
$P r7_eval.py --split S --tag r7d_m5_sN_S --arms m5_sum,m5_norm --m5-ckpt ckpt/r7_m5_sN.pt --threads 4
```
Output: `eval_r7_r7d_<run>_s<N>_<S>_<arm>.json`.

### 6. Extension rule (`r7_selection_rule.md` §4; seconds)
```bash
$P r7_select.py ext --arm m4     # = r7_train.py --arm m4 --decide-extension <s3000 hc,hf of m4_top> <s4000 hc,hf>  -> r7_extension_m4.json
$P r7_select.py ext --arm m5     # the same with m5_sum -> r7_extension_m5.json
```
- **If `rerun` is true the chain prints the rerun command and exits with code 3. The rerun is the lead's call:**
  ```bash
  $P r7_train.py --arm ARM --steps 8000      # [MPS] 3–5 h -> ckpt/r7_ARMx_s{2000..8000}.pt
  ```
  Then relaunch `./r7_chain_a.sh`. It evaluates the rerun's seven checkpoints (step 5 with run name `ARMx`) and selects among them only.

### 7. Selection (`r7_selection_rule.md` §2; CPU, about 10 min)
```bash
$P r7_select.py base             # r7_train --select for m4, m5, m5f, m4p -> r7_selected_base.json
# at the selected M4 checkpoint and wsrc, and the selected M5 checkpoint and score, for S in hc, hf:
$P r7_eval.py --split S --tag r7d_m4_sN_S --arms m4k2_sum,m4k2_mean,m4w,m4poe --m4-ckpt ckpt/r7_m4_sN.pt --wsrc W --threads 4
$P r7_eval.py --split S --tag r7d_m5_sN_S --arms m5_2f --m5-ckpt ckpt/r7_m5_sN.pt --score SC --threads 4
$P r7_select.py final            # + k2 -> r7_selected.json
$P test_r7.py --checks 15,17 --m4-ckpt ... --m5-ckpt ... --m5f-heads ...      # post-training checks, about 2 min
```
- `r7_select.py` implements no rule. It builds the file lists and calls `r7_train.py --select`, which checks that each file is the `r7_eval` file of that arm, knob and checkpoint, and logs the `SELECTED` line.
- `r7_train.py --select` also reads `r7_extension_<arm>.json`: after a rerun every candidate must be a checkpoint of the rerun (`r7_<arm>x_s2000..8000`), without one none may be. `r7_select.py` checks each candidate's eval files against the sha256 of the checkpoint on disk.
- `r7_selected.json` holds, per arm: checkpoint, sha256, step, knob, γ, lr, the pilot curves, the extension record, every candidate's hc + hf exact and the trainer's logged losses at the selected step.

## 8. Pre-registration (by hand, about 20 min)

```bash
$P r7_make_prereg.py prereg      # -> r7_prereg.md, NOT frozen
# read it; add any run-time deviation to section 7
chmod 444 r7_prereg.md
$P r7_make_prereg.py verify      # every hash still matches; the fresh4 guard accepts the file
```
- The script pastes `r7_selection_rule.md` §1, §5, §6 and `r7_design.md` §1.1–§1.6, §5.5, §5.6 word for word (headings two levels down), fills section 2 from `r7_selected.json`, and writes the `## 6. sha256` block (fresh4 files, every checkpoint, all round-7 code, the chains, this runbook, the round-6 files of the rule's §7).
- It fails if a template placeholder is left or if a round-6 file differs from the rule's hash list (the difference is then printed in the block and must be explained).
- **After the freeze, do not edit any hashed file** (this runbook and the chain scripts included). Until `r7_primary.json` exists, chain B starts with `verify` and stops on a changed file; the fix then needs a new prereg. That is clean only while no fresh4 eval file exists; if one does, tell the lead and state it in section 7.
- Once `r7_primary.json` exists, a changed hashed file gives a warning and the chain goes on, so that a crash in a late step (10.5, 11, 12) can be fixed and the chain relaunched. **Record every such change in the errata with the file and the reason.** The fresh4 guards and their checkpoint hashes stay in force.

## Chain B: `./r7_chain_b.sh` (steps 9–12, CPU, 1.5–2 h)

Tag `r7p`. Checkpoints and knobs are read from `r7_selected.json`.

### 9. Primary (about 25 min)
```bash
$P r7_eval.py --split heldout_fresh4 --tag r7p --arms ar --ar-ckpt ckpt/r6_ar6_s2000.pt --ar-name ar6 --threads 1
$P r7_eval.py --split heldout_fresh4 --tag r7p --arms ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8 --threads 1
# A* = the file with more rows right, AR6 on a tie
$P r7_eval.py --split heldout_fresh4 --tag r7p --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --ar-ref <A*>
$P r7_eval.py --split heldout_fresh4 --tag r7p --arms m2,m3 <reference heads> --threads 4 --ar-ref <A*>
$P r7_eval.py --split heldout_fresh4 --tag r7p --arms m4,m5 --m4-ckpt <M4> --wsrc <W> --m5-ckpt <M5> --score <SC> --threads 4 --ar-ref <A*>
$P r7_report.py --tag r7p --json r7_primary_verdicts.json      # H7a / H7b by the integer rule + call-row co-verdicts
chmod 444 r7_primary_verdicts.json                             # THE VERDICT OF RECORD
$P r5e_primary_stats.py --ar <A*> --diff M4=eval_r7_r7p_m4.json --diff M5=eval_r7_r7p_m5.json --prereg r7_prereg.md --out r7_primary.json
chmod 444 r7_primary.json        # THE PRIMARY RESULT IS FIXED
# the same against the other AR -> r7_primary_vs_other.json; M3, M2, M1_S1, M1_S2 -> r7_refs.json
```
- **`r7_primary_verdicts.json` is the verdict of record** (`primary.results.m4.all.verdict`, `.call.verdict`, the same for `m5`): the registered rule 10 × right(arm) ≥ 9 × right(A\*) on integer row counts, written before any secondary arm runs. `r7_primary.json` holds the statistics; its `verdict` / `pass_point` fields are a float test (`r4e_stats.paired`) that says FAIL where the rule says PASS at eight exact boundaries (for example 108 against 120 of 300).
- The chain stops if the report's A\* is not the chain's, here and again after step 11.
- An AR eval file that cannot be read stops the chain; A\* is never chosen from a failed count.

### 10. Secondaries, gold-structure arms, controls (about 35 min)
```bash
$P r7_eval.py ... --arms m4w,m4p,m4p_pruned,m4poe,m4k2,m5_2f,m5f,m5f_oco,x_m3_pad,x_m3_pad_oco,m2_oco,m2p,m2ptr,m3pruned
$P r7_eval.py ... --tag r7p_star --arms m4p --m4-ckpt <M4P* checkpoint>
$P r7_eval.py ... --arms os_m4,osh_m4,osw_m4,osws_m4,os_m4p,osws_m4p,os_m5,os_m5_2f,os_m5f,os_m5f_canon
$P r7_eval.py ... --arms os_m2,os_m2_canon,osw_m2,osw_m2_canon,osws_m2,os_m2p,osw_m2p,osws_m2p,os_m3,osws_m3,os_m1,osw_m1,osws_unif
$P r7_eval.py ... --arms os_ar,osw_ar --ar-name ar6 --threads 1          # and --ar-name r2_ar8
$P r7_guarded.py r4_constrained_ar.py --split heldout_fresh4 --cfg copy_range+vr --threads 1 --ckpt ckpt/r6_ar6_s2000.pt --tag r7p_ar6_fresh4
$P r7_guarded.py r4_constrained_ar.py --split heldout_fresh4 --cfg copy_range+vr --threads 1 --ckpt ckpt/r2_ar8.pt --tag r7p_r2_ar8_fresh4
```
The last two write `eval_r7p_<ar>_fresh4_copy_range+vr_SNone.json`. They are the only step the dry run cannot exercise (`r4_constrained_ar.py` has no scratch mode); the same command ran in round 6 through `r6_guarded.py`.

### 11. Report (about 2 min)
```bash
$P r7_report.py --tag r7p --split heldout_fresh4 --overlap r3a_overlap_heldout_fresh4.json --pool-tag r6p --pool-os-tag r6fix \
   --file m4p_star=eval_r7_r7p_star_m4p.json --file ar6_vr=eval_r7p_ar6_fresh4_copy_range+vr_SNone.json \
   --file r2_ar8_vr=eval_r7p_r2_ar8_fresh4_copy_range+vr_SNone.json --out RESULTS_r7_tables.md --json r7_verdicts.json
```
The pooled fresh3 + fresh4 analysis re-reads the existing `eval_r6_r6p_*` / `eval_r6_r6fix_*` files. No model runs on fresh3.

### 12. heldout_fresh2, labelled SEEN (about 25 min)
Tag `r7s2`: both ARs, `m2,m3,m4,m5,m4w,m4p,m4poe,m4k2,m5_2f,m5f,x_m3_pad`, the gold-structure arms, then `r7_report.py --tag r7s2 --split heldout_fresh2 … --out RESULTS_r7_tables_fresh2_SEEN.md --json r7_verdicts_fresh2_SEEN.json`. The ARs, M2 and M3 are rerun through `r7_eval.py` so the report reads one file format.

## Chain C: `./r7_chain_c.sh` (step 13, MPS + CPU, 3.5–5.5 h; after chain B)

```bash
$P r7_train.py --arm m4 --seed 1 --steps <4000, or 8000 after a rerun>     # [MPS] -> ckpt/r7_m4_seed1_sNNNN.pt
$P r7_train.py --arm m4 --seed 2 --steps <the same>
$P r7_eval.py --split S --tag r7d_m4_seedK_sN_S --arms m4 --m4-ckpt ckpt/r7_m4_seedK_sN.pt --wsrc <W>      # hc, hf
$P r7_make_prereg.py addendum       # -> r7_prereg_addendum.md (hashes, dev numbers); the chain makes it read-only
$P r7_eval.py --split heldout_fresh4 --tag r7p_seedK --arms m4 --m4-ckpt ckpt/r7_m4_seedK_sN.pt --wsrc <W>
$P r7_report.py <as step 11> --seed seed1=eval_r7_r7p_seed1_m4.json --seed seed2=... --out RESULTS_r7_seeds.md --json r7_verdicts_seeds.json
```
- The chain refuses to start without `r7_primary_verdicts.json`, `r7_primary.json` and `r7_verdicts.json`: the seeds cannot delay or change the primary result. `r7_train.py --seed 1|2` itself refuses to run without `r7_primary.json`.
- `addendum` refuses to run once a seed's fresh4 eval file exists.

## Chain D: `./r7_chain_d.sh` (step 14, 1.5–2 h; last, machine idle)

Per leg (64 fresh4 rows, 5 reps, about 4–5 min):
```bash
$P r7_bench.py --device cpu --threads 1 --tag r7b_m4_cpu1 --rows-file ../../data_dl/diffsan/heldout_fresh4.jsonl --steps 1 \
   --ar-ckpt <A* checkpoint> --ref car_copy_range=eval_r7_r7p_<A*>.json --diff-name m4 --diff-ckpt <M4> \
   --diff-decoder r7_bench:m4_factory --diff-cfg '{"ckpt": "<M4>", "wsrc": "<W>", "k2": "<K2>"}' --ref m4_S1=eval_r7_r7p_m4.json
```
- Legs: m4, m4w, m4p, m4k2, m5, m5_2f on cpu1, cpu4 (`--threads 4`) and mps; m4 and m5 again on cpu1 against the other AR (`r7b_<arm>_cpu1_other`). Output `r5_bench_r7b_<arm>_<device>.json` (the name and the `[r6:bench]` log prefix come from the round-6 harness).
- A* is read from `r7_verdicts.json`.
- Before launching, check `sysctl -n vm.loadavg`: the first number must be below 2.0. No recorded bench on this machine started below 3.3, so close other apps and stop other sessions first.
- Each leg that is still to run waits for a 1-minute load average below 2.0, for up to 4 hours; then the chain stops and can be relaunched. A finished leg is skipped without a wait.
- **To repeat a leg** that the report flags `REPEAT` (load average at start above 2.0): rename its `r5_bench_r7b_<arm>_<device>.json` (keep the file), move `RESULTS_r7_speed.md` and `r7_verdicts_speed.json` aside, relaunch. The chain refuses to run a leg while a speed report exists, so a report can never be older than a leg.
- Then `r7_report.py <as step 11> --bench <all 20 files> [--seed …] --out RESULTS_r7_speed.md --json r7_verdicts_speed.json` prints S1, S2 and S3 side by side.

---

## Files written by a full run

| Step | Files |
|---|---|
| A | `r7_reach_fresh4.json`, `eval_r7_r7z_*`, `r7_dev_facts.md`, `cache/r6_feats_02d9b614.pt`, `ckpt/r7_m5f_heads_s*.pt`, `r7_pilot_*.json`, `r7_gamma_m{4,5}.json`, `ckpt/r7_m{4,5}_s*.pt`, `eval_r7_r7d_*`, `r7_extension_m{4,5}.json`, `r7_selected_base.json`, `r7_selected.json`, `r7_posttrain_check.ok`, `r7_chain_a.out` |
| 8 | `r7_prereg.md` (444) |
| B | `eval_r7_r7p_*`, `eval_r7_r7p_star_m4p.json`, `eval_r7p_*_fresh4_copy_range+vr_SNone.json`, `r7_primary_verdicts.json` (444), `r7_primary.json` (444), `r7_primary_vs_other.json`, `r7_refs.json`, `RESULTS_r7_tables.md`, `r7_verdicts.json`, `eval_r7_r7s2_*`, `RESULTS_r7_tables_fresh2_SEEN.md`, `r7_verdicts_fresh2_SEEN.json`, `r7_chain_b.out` |
| C | `ckpt/r7_m4_seed{1,2}_s*.pt`, `eval_r7_r7d_m4_seed*`, `r7_prereg_addendum.md` (444), `eval_r7_r7p_seed{1,2}_m4.json`, `RESULTS_r7_seeds.md`, `r7_verdicts_seeds.json`, `r7_chain_c.out` |
| D | `r5_bench_r7b_*.json`, `RESULTS_r7_speed.md`, `r7_verdicts_speed.json`, `r7_chain_d.out` |

Real runs also append to `progress.log` (`[r7:…]`) and `results.jsonl`. The dry runs do not.

## Dry-run record (2026-11-27)

All four chains ran with `--smoke`, twice: once when they were built, and once after the review fixes into a new directory (`/private/tmp/claude-501/r7b/fix/chain`, 21:46–22:06, load 3–5). The second run: chain A 7 min 50 s, stopped with exit 3 on an M5 extension rerun (the same 16-row artefact), links stood in for the rerun, relaunch 3 min 9 s; chain B 2 min 46 s; chain C 2 min 30 s; chain D 2 min 35 s; relaunches of B and D skipped every step. `test_r7.py` passed all 26 checks in 1768 s before it. The table below is the first run.

Condensed log: `r7_smoke_log.md`. Full logs: `/private/tmp/claude-501/r7b/chain/r7_chain_{a,b,c,d}.out` and `/private/tmp/claude-501/r7b/fix/chain/r7_chain_{a,b,c,d}.out`.

| Chain | Wall | What it exercised |
|---|---|---|
| a | 1 min 27 s + 7 min 20 s + 3 min 11 s (three launches) | launch 1 stopped on a bug in the dev-facts writer and resumed; launch 2 stopped with exit 3 on an extension rerun for M5 (16 dev rows); the rerun's checkpoints were stood in by links to the 30-step checkpoint and launch 3 selected among them |
| b | 2 min 58 s | prereg written and verified (unfrozen: the guard refuses it), A\*, references, M4 + M5, statistics, 37 secondary and gold-structure arms, report with pooled analysis, the SEEN step on heldout_fresh |
| c | 2 min 41 s | seeds 1–2 (30 steps), dev evals, addendum, seed evals, seed report |
| d | 2 min 42 s | 20 bench legs on 3 rows (texts and forward counts equal the eval's), speed report |

A second dry run of chain A with fabricated diverged pilot files exercised the automatic 5e-5 pilots and an arm that is not trained (`/private/tmp/claude-501/r7b/chain5/r7_chain_a.out`).
