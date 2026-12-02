# Diffusion and Non-Autoregressive Simple Attention Networks for On-Device Tool Calling

CS436/536 Introduction to Machine Learning, term project. Team: Emir Mete Donmez, Yigit Aydogan, Anton Kalinin.

Tiny on-device models turn a request such as "set the living-room lights to 40%" into a JSON tool call. The released model we build on, **Needle 3**, writes that call autoregressively (AR), one token per forward pass. This project asks whether the same network can write the whole call in zero, one or two forward passes instead, and what that costs in accuracy.

Starting from Needle 3's released AR weights, we built three variants of its 8-layer Simple Attention Network (SAN) subnetwork (52.2M parameters):

| Name | What it is | Decode forwards per request (mean on the final test set) |
|---|---|---|
| **M1** | Masked-diffusion SAN: the call block is predicted from a masked canvas under a JSON/schema automaton | 0.75 (S=1) or 1.51 rounds (S=2; 3.75 block passes, round 2 is a batch of up to four) |
| **M2** | Structure heads on the prompt states decide refusal, tools, keys and value widths; one diffusion forward fills the values | 0.61 |
| **M3** | Schema-conditioned non-autoregressive predictor: the same kind of structure heads, trained jointly with the trunk, plus pointer heads that pick enum values, query spans and query numbers. No token generation | 0 |

Each is compared with the **same subnetwork decoded autoregressively under the same grammar and value constraints** (constrained AR with jump-forward over forced tokens; M3's pointers are stricter on numbers, which must occur in the request), on newly written test sets that the models never saw, with the test plan registered before each final run (rounds 3 to 6), on one Apple M3 Max laptop.

The result is mostly negative and is reported as such: the diffusion variants do not reach 90% of the AR baseline's accuracy; the pointer model M3 gets close, but the evidence for it is weak. See [Headline results](#headline-results).

## Links required by the course

| | |
|---|---|
| Original paper | Ndubuaku et al., *A Controlled Study of Attention-Only Transformers*, arXiv:2607.18363, <https://arxiv.org/abs/2607.18363> |
| Original model | Needle 3 (Cactus Compute), model card <https://huggingface.co/Cactus-Compute/needle3> |
| Original source code | <https://github.com/cactus-compute/needle> |
| This repository | <https://github.com/EmirMDonmez/ml_term_project> |
| Long paper (rounds 1-5, 17 pages) | [`paper/main.pdf`](paper/main.pdf), sources in [`paper/`](paper/) |
| Final 4-page course report (rounds 1-6) | [`paper/report/report.pdf`](paper/report/report.pdf), sources in [`paper/report/`](paper/report/); every number with its source file in [`paper/report/NUMBERS.md`](paper/report/NUMBERS.md) |

The directory [`needle/`](needle/) **is the original code base**. It is a git submodule pinned to upstream commit `482361d8d9f94d161dae27317162e5ccc717af74` and is not modified. This submodule is how the original code is included as the base code of the project (clone with `--recurse-submodules`). Everything we wrote is outside it, under `experiments/`, `data_dl/diffsan/`, `notebooks/` and `paper/`.

## Team

| Member | GitHub account | Contribution |
|---|---|---|
| Emir Mete Donmez | `EmirMDonmez` (owner of this repository). **TODO: confirm this is Emir's account** | **TODO: contribution** |
| Yigit Aydogan | **TODO: GitHub account** | **TODO: contribution** |
| Anton Kalinin | **TODO: GitHub account** | **TODO: contribution** |

**TODO (team):** the commits made so far appear in `git log` under the single author name `Baydogan`. State here which member that is, and make sure each member's own commits are in the history before submission.

## What we changed relative to the original model

Needle 3 is a 20-layer SAN trained in JAX/Flax and shipped as a 2-bit C++ engine that decodes autoregressively under a grammar. We kept its architecture and weights as the starting point and changed how the output is produced. The important changes, with where to find them:

**1. PyTorch port of the SAN, with parity tests** ([`experiments/san/`](experiments/san/))
- [`san_torch.py`](experiments/san/san_torch.py): the SAN re-implemented in PyTorch (grouped-query attention with causal conv taps, Hadamard MLP, engram n-gram memory, 4-lane hyper-connections).
- [`flax_reference.py`](experiments/san/flax_reference.py) and [`test_parity.py`](experiments/san/test_parity.py): activations of the original Flax model are dumped and compared layer by layer with the port (agreement about 5e-6 in fp32). [`PARAMS.md`](experiments/san/PARAMS.md) is the parameter inventory.
- [`experiments/diffsan/load_needle.py`](experiments/diffsan/load_needle.py) loads the official `needle3.safetensors` checkpoint into the port, optionally as a ladder subnetwork. We use the 8-layer rung (layers 0, 4, 6, 9, 11, 14, 16, 19). [`kvcache.py`](experiments/diffsan/kvcache.py) adds a prefix/KV cache that matches the uncached forward to 9.1e-13 in fp64.

**2. Masked-diffusion training of the SAN (M1)** ([`experiments/diffsan/`](experiments/diffsan/))
- [`diffusion.py`](experiments/diffsan/diffusion.py): `DiffSAN`, a wrapper that keeps the prompt causal and cached and makes the tool-call block bidirectional. The vocabulary has no mask token, so an unused token (id 22) is re-initialised and used as the mask; engram n-grams that contain a mask read zero; position r is predicted from the hidden state at r-1, which keeps the AR output head.
- Trainers by round: [`r2_train.py`](experiments/diffsan/r2_train.py) (2,000 AR steps: the AR baseline `r2_ar8`, also the initialisation of everything else), [`r3_train.py`](experiments/diffsan/r3_train.py) (12,000 diffusion steps and a block-length head), [`r4_train.py`](experiments/diffsan/r4_train.py) (PAD-slot layout), [`r5_train.py`](experiments/diffsan/r5_train.py) with [`r5_aug.py`](experiments/diffsan/r5_aug.py) (4,000 more steps, the first 2,000 with value-substitution augmentation; this checkpoint is M1).

**3. Constrained decoding for diffusion, and an equally constrained AR baseline**
- [`constrained.py`](experiments/diffsan/constrained.py): one token-level automaton per tool list, built from the JSON grammar and the tool schemas, so every output parses.
- [`r3_decode.py`](experiments/diffsan/r3_decode.py), [`r4_decode.py`](experiments/diffsan/r4_decode.py), [`r5_decode.py`](experiments/diffsan/r5_decode.py): Viterbi plan over the automaton with a predicted block length, value constraints derived from the prompt (free-text arguments must be spans of the user query, numbers must lie in the schema range), and top-k plan reranking in one batched forward.
- [`r2e_constrained_ar.py`](experiments/diffsan/r2e_constrained_ar.py), [`r4_constraints.py`](experiments/diffsan/r4_constraints.py), [`r4_constrained_ar.py`](experiments/diffsan/r4_constrained_ar.py): the AR baseline under the same automaton and the same value constraints, with jump-forward (forced tokens are appended without a model call). This is the comparison that matters: an unconstrained AR baseline would have made diffusion look better than it is.

**4. Structure heads and the non-autoregressive predictor (M2, M3; round 6)**
- [`r6_common.py`](experiments/diffsan/r6_common.py): `SchemaHead` (0.73M parameters for M2, 0.86M with pointer heads), skeleton construction, pointer candidates and rendering.
- [`r6_train_heads.py`](experiments/diffsan/r6_train_heads.py) trains the M2 heads on the frozen M1 trunk (features cached by [`r6_feats.py`](experiments/diffsan/r6_feats.py)); [`r6_train_m3.py`](experiments/diffsan/r6_train_m3.py) trains M3 jointly with its trunk; [`r6_train_ar6.py`](experiments/diffsan/r6_train_ar6.py) trains a second AR baseline (AR6) with the same data, sampler and training schedule as M3 (the evaluated AR6 is the step-2,000 checkpoint of that run; M3 is its step-4,000 checkpoint, both selected on the development sets).
- [`r6_decode.py`](experiments/diffsan/r6_decode.py), [`r6_eval.py`](experiments/diffsan/r6_eval.py), [`r6_report.py`](experiments/diffsan/r6_report.py): decoders, the accuracy runner (all arms, including oracle-structure arms) and the report that applies the registered verdict rules. Design: [`r6_design.md`](experiments/diffsan/r6_design.md).

**5. Pre-registered evaluation on new test sets**
- Four test sets of 300 rows each used in rounds 3 to 6 (`heldout_clean`, `heldout_fresh`, `heldout_fresh2`, `heldout_fresh3`), plus a fifth (`heldout_fresh4`) prepared for round 7 and not yet used; all written for this study and not produced by the training template generator: sources `experiments/diffsan/heldout_*_src.py`, builders `experiments/diffsan/build_heldout_*.py`, data [`data_dl/diffsan/heldout_*.jsonl`](data_dl/diffsan/). Overlap with the training data is checked by [`r3a_overlap.py`](experiments/diffsan/r3a_overlap.py) and [`r4c_overlap.py`](experiments/diffsan/r4c_overlap.py).
- Plans frozen before each test run: [`r3_eval_plan.md`](experiments/diffsan/r3_eval_plan.md), [`r4_prereg.md`](experiments/diffsan/r4_prereg.md), [`r5_prereg.md`](experiments/diffsan/r5_prereg.md), [`r6_prereg.md`](experiments/diffsan/r6_prereg.md) (rounds 4-6 read-only, with sha256 hashes of data, checkpoints and code). The round-3 plan is an ordinary file written after the AR comparator had been scored on that test set (its 0.703 set the bar) and before the round-3 diffusion model was run on it. The order plan-then-test is evidenced by file times and by the log lines and sha256 values in `progress.log`, not by git: in every round the plan and its results entered git together in a later commit. Statistics: [`r5e_primary_stats.py`](experiments/diffsan/r5e_primary_stats.py) (paired bootstrap, non-inferiority, McNemar, Holm).
- Post-run audit of round 6: [`r6_ERRATA.md`](experiments/diffsan/r6_ERRATA.md), computed by [`r6_errata.py`](experiments/diffsan/r6_errata.py). It changed no registered verdict but corrected several readings; the corrected readings are the ones quoted below.

**6. Speed measurement on the same machine**
- [`r5_bench.py`](experiments/diffsan/r5_bench.py) and [`r6_bench.py`](experiments/diffsan/r6_bench.py): per-row latency of every arm and the AR baseline in one process, on the M3 Max CPU (1 and 4 threads) and GPU (MPS).
- [`engine_timing.py`](experiments/diffsan/engine_timing.py): cost model calibrated on the official 2-bit engine in [`data_dl/needle3_engine/`](data_dl/needle3_engine/).

**7. Walkthrough, paper, report**
- [`notebooks/diffsan_walkthrough.ipynb`](notebooks/diffsan_walkthrough.ipynb): the base paper's idea, the task and data, the training objective, diffusion decoding, the constrained AR baseline, a small live evaluation and the saved final results.
- [`paper/main.tex`](paper/main.tex) / [`paper/main.pdf`](paper/main.pdf): long paper covering rounds 1-5; tables and figures are regenerated from the per-row result files by [`paper/scripts/make_tables.py`](paper/scripts/make_tables.py) and [`paper/scripts/make_figures.py`](paper/scripts/make_figures.py). [`paper/report/report.tex`](paper/report/report.tex) / [`paper/report/report.pdf`](paper/report/report.pdf): the 4-page course report, which adds round 6; build with `paper/report/build.sh`.

## Headline results

Final test set `heldout_fresh3`: 300 new rows (186 that need a call, 114 where the right answer is to refuse, i.e. `[]`). Same machine, same environment, same rows for every model. "Exact" is exact match of the set of calls. Brackets are 95% paired bootstrap intervals. The registered bar is 0.9 x the stronger AR baseline, which is 0.480 (144 of 300 rows).

| Model | Exact, all 300 rows | Ratio to AR `r2_ar8` | Call rows (186) | Refusal rows (114) | Decode forwards / row | Registered verdict |
|---|---|---|---|---|---|---|
| AR `r2_ar8`: original Needle 3 weights (8-layer subnetwork) after 2,000 AR fine-tuning steps, constrained AR decoding | 0.533 [0.477, 0.590] | 1.000 | 0.516 | 0.561 | 5.24 | comparator |
| AR6: `r2_ar8` + 2,000 more AR steps (checkpoint selected on the development sets from a 4,000-step run with M3's data and recipe) | 0.517 [0.460, 0.573] | 0.969 | 0.505 | 0.535 | 5.46 | (weaker AR) |
| AR6e: the AR6 recipe retrained without truncated targets, checkpoint (step 250) selected on the development sets; post hoc, trained after this test set was used | 0.530 | 0.994 | 0.538 | 0.518 | 5.48 | (post hoc) |
| M1 diffusion, S=1 | 0.327 [0.277, 0.380] | 0.613 | 0.156 | 0.605 | 0.75 | reference |
| M1 diffusion, S=2 | 0.363 [0.310, 0.420] | 0.681 | 0.226 | 0.588 | 1.51 rounds (3.75 block passes) | reference |
| M2 heads + one diffusion fill | 0.353 [0.300, 0.410] | 0.662 [0.573, 0.757] | 0.204 | 0.596 | 0.61 | **FAIL** |
| M3 non-autoregressive pointer predictor | 0.487 [0.430, 0.543] | 0.913 [0.812, 1.021] | 0.398 | 0.632 | 0 | **PASS**, at the point estimate only |
| M3 with pruned structures (registered secondary; the registered M3 emits an empty, wrong output on 15 rows). The AR in this ratio has no matching refusal rule; with it the original AR scores 165/300 and the ratio is 0.939 [0.840, 1.049] (post hoc) | 0.517 | 0.969 [0.861, 1.091] | 0.398 | 0.711 | 0 | secondary |
| Always answer `[]` (floor) | 0.380 | 0.713 | 0.000 | 1.000 | 0 | |

How to read this table (corrected by two audits: [`r6_ERRATA.md`](experiments/diffsan/r6_ERRATA.md) and [`AUDIT_20261202.md`](experiments/diffsan/AUDIT_20261202.md)):

- **M2 fails the bar**: 0.353 against 0.480.
- **M3 passes by 2 rows** (146 against 144.0) and the pass is **not statistically established** (one-sided non-inferiority p = 0.41 unadjusted, 0.82 after the registered Holm correction; the interval of the ratio reaches down to 0.81). It is carried by refusal rows. On the 186 rows that need a call, M3 is at 0.77 [0.64, 0.92] of the AR baseline. If the AR is given the refuse-when-no-valid-number rule that the pruned-M3 row gives to M3 (165 of 300, post hoc, `eval_r6p_r2_ar8_fresh3_copy_range+vr_SNone.json`), the registered M3 is at 0.885 [0.786, 0.993], 2.5 rows under the bar. Pooled over the four written sets of rounds 3 to 6 (1,200 rows; two of them were used for model selection and one had been seen in round 5) the ratio is 0.892 [0.852, 0.932], below the bar.
- **M1 and M2 score below the always-refuse floor** (0.380). Their accuracy on call rows is 0.16 to 0.23, against 0.52 for AR.
- **Is M2's value stage good once structure is given?** No, at equal information it is below the bar. With the gold structure and the gold widths of the text values on both sides, M2 gets 0.646 of the 178 rows (115) and AR6 0.831 (148): ratio 0.78 [0.70, 0.85], on `heldout_fresh2` 0.81 [0.73, 0.88] (post hoc). This arm still uses M2's own width head for enumeration and number slots, so it does not isolate the fill; on text slots alone the fill is right on 77 of 104 against 88 of 104 for AR6. Two earlier readings are withdrawn because they gave the fill more information than the AR: "0.96 of the AR" (AR not given any width) and "0.87, inconclusive" (the fill given the widths of every slot, 0.725, the AR only those of its text values). M2's width head itself is right on 0.19 of text-value widths on `heldout_fresh3`, the rate of one constant guess; its 0.99 (168 of 170) on the 256-row split is on values that all occur in training ([`audit_width.out`](experiments/diffsan/audit_width.out)).
- **Speed** (64 `heldout_fresh3` rows, M3 Max, one CPU thread, against AR6). The benchmark charged the AR one forward more than the accuracy run. Without it (per-row estimate) M3 is about 1.3x and M2 about 1.2x faster per request, prompt prefill included (as run: 1.38x [1.31, 1.44] and 1.25x [1.21, 1.30]; four threads 1.45x and 1.29x, as run 1.51x and 1.35x). Decode-only ratios (16x for M3, 3x for M2; as run 18.5x and 3.5x) leave out the prefill, which is 71% of an AR request, and must not be quoted as the speed-up. On the engine cost model M2 is not shown to be faster than the AR (1.01x [0.88, 1.19] without that forward; as run 1.10x [0.96, 1.31]), and it is slower once its head and search time are counted (0.74x [0.65, 0.85]). The stored runs started at a 1-minute load average of 3.3 to 4.1 (16 cores) and were not repeated on an idle machine. M1 in round 5 was 3.2x (S=1) and 0.8x (S=2) decode-only as run, which is about 1.2x and 0.9x per request.
- **Earlier rounds, M1 only** ([`PAPER_NUMBERS.md`](experiments/diffsan/PAPER_NUMBERS.md)): the ratio of diffusion to constrained AR was 0.626 / 0.649 (round 3, `heldout_clean`), 0.688 / 0.782 (round 4, `heldout_fresh`) and 0.538 / 0.620 (round 5, `heldout_fresh2`: 0.330 / 0.380 against 0.613) at S=1 / S=2. Every registered test failed the 0.9 bar. Decode-only speed in round 5 (as run, with the AR's extra benchmark forward) depended on the hardware: 4.94x / 1.92x on the Apple GPU, where each forward has a fixed launch cost (2.8x / 1.6x per request), 3.23x / 0.81x on one CPU thread (1.2x / 0.9x per request), and 0.67x / 0.13x in the engine cost model (about 0.61x / 0.12x without that forward).

Full tables: [`RESULTS_r6_tables_ERRATA.md`](experiments/diffsan/RESULTS_r6_tables_ERRATA.md), [`r6_errata_tables.md`](experiments/diffsan/r6_errata_tables.md), [`r6_primary.json`](experiments/diffsan/r6_primary.json) (round 6); [`RESULTS_r5.md`](experiments/diffsan/RESULTS_r5.md), [`RESULTS_r4.md`](experiments/diffsan/RESULTS_r4.md), [`RESULTS_r3.md`](experiments/diffsan/RESULTS_r3.md), [`RESULTS.md`](experiments/diffsan/RESULTS.md) (rounds 5 to 1). The tables as registered, before the audit, are kept in [`RESULTS_r6_tables.md`](experiments/diffsan/RESULTS_r6_tables.md).

Limits. One seed and one laptop; 300-row test sets; decoders of different accuracy are compared for speed. Every test set uses the six tool lists of the training data, so no registered test measures new tools. The only unseen-tool set (DroidCall, 200 rows, run in rounds 2 to 4 only, out of domain in other ways too) gave 46 of 200 for the constrained AR and 23, 5 and 2 of 200 for the round-2, round-3 and round-4 diffusion checkpoints; M2 and M3 were not run on it, and M3's pointer code cannot express its boolean arguments. All test sets follow one per-row plan (same category at each row and, on most call rows, the same tool and argument keys: 170 and 155 of the 186 call rows between `heldout_fresh2` and `heldout_fresh3`), so they test new wording and values, not new structure. The 256-row "development split" had already trained the original AR, so numbers on it are seen-data numbers. M2 and M3 differ in starting weights, frozen or trained network, and value mechanism at once, and no non-SAN control was run, so nothing here shows that the SAN architecture causes the gap. M2's fill lays two-call rows out in tool-list order although its network was trained on the order of mention; with an oracle order it gains one row (0.357), a weak bound because only 5 of the 300 rows are exposed. AR baseline: AR6's saved checkpoints (steps 2,000 to 4,000) all score below its starting point on the development sets and a 56-token block truncated 2.3% of its training targets. AR6e has no truncated target and one checkpoint above the start, step 250, again the earliest saved (419 of 600 development rows; later checkpoints 392 to 402; original AR 415; AR6 398); the original AR, from which it starts and which stays the registered comparator, was trained with the same 56-token block (162 of 8,984 rows cut), and that is not repaired. AR6e scores 159 against the original AR's 160 on `heldout_fresh3` (post hoc), where M3's ratio to it is 0.918 on all rows and 0.74 on call rows. The best M1 on `heldout_fresh2` was the round-4 PAD-layout checkpoint (0.470, ratio 0.766 [0.684, 0.853]), which the round-5 selection rule excluded; the M1 rows above use the round-5 checkpoint. Round 7 (two more diffusion variants, a stronger-AR check and a fifth test set: [`r7_design.md`](experiments/diffsan/r7_design.md), [`r7_ar6e_rule.md`](experiments/diffsan/r7_ar6e_rule.md)) is running and has no test-set result yet; so far it has only development-set numbers ([`r7_dev_facts.md`](experiments/diffsan/r7_dev_facts.md) and the AR6e selection above).

## How to reproduce

### Environments

```bash
git clone --recurse-submodules https://github.com/EmirMDonmez/ml_term_project.git
cd ml_term_project

python3.11 -m venv .venv-torch                      # main environment (Python 3.11.5, PyTorch 2.12.1)
.venv-torch/bin/python -m pip install -r requirements.txt

python3.11 -m venv .venv-jax                        # only for the Flax reference of the parity test
.venv-jax/bin/python -m pip install -r requirements-parity.txt
.venv-jax/bin/python -m pip install --no-deps -e ./needle
```

All measurements were made on an Apple M3 Max: training on the GPU (MPS), accuracy evaluation on the CPU. Details and troubleshooting: [`docs/SETUP.md`](docs/SETUP.md).

### What is not in git

| Item | Path | How to get it |
|---|---|---|
| Needle 3 float checkpoint (242 MB) | `data_dl/needle3/checkpoints/needle3.safetensors` | download from the Hugging Face model repository, command in [`docs/SETUP.md`](docs/SETUP.md) |
| Our trained checkpoints (about 5.7 GB) | `experiments/diffsan/ckpt/` | retrain with the commands below; the files used in the final tests and their sha256 are listed in [`r5_prereg.md`](experiments/diffsan/r5_prereg.md) and [`r6_prereg.md`](experiments/diffsan/r6_prereg.md) |
| Flax reference activations | `experiments/san/reference*.npz` | `JAX_PLATFORMS=cpu .venv-jax/bin/python experiments/san/flax_reference.py` |
| Frozen-trunk feature cache for the M2 heads (0.9 GB) | `experiments/diffsan/cache/r6_feats_c6d4441e.pt` | `r6_feats.py` (below) |
| Virtual environments | `.venv-*` | see above |

In git: all code, the training and test data ([`data_dl/diffsan/`](data_dl/diffsan/)), the tokenizer and config ([`data_dl/needle3/`](data_dl/needle3/)), the official engine binary used for timing ([`data_dl/needle3_engine/`](data_dl/needle3_engine/)), every per-row evaluation file (`experiments/diffsan/eval_*.json`), benchmark files (`experiments/diffsan/r5_bench_*.json`), training logs and the run log [`progress.log`](experiments/diffsan/progress.log).

### Checks that need no checkpoint

```bash
.venv-torch/bin/python experiments/diffsan/test_diffusion.py --fast   # masking, ladder, engram modes on tiny random SANs
.venv-torch/bin/python experiments/san/test_parity.py                 # port vs Flax; needs reference.npz (see above)
```

### Rebuild the tables from the stored per-row files (no model, seconds)

```bash
cd experiments/diffsan
../../.venv-torch/bin/python r6_errata.py --suffix _ERRATA2      # round-6 tables, label sensitivity, speed table
cd ../..
python3 paper/scripts/make_tables.py                             # rounds 1-5 tables, expect "133 checks, 0 differences"
python3 paper/scripts/make_figures.py
cd paper && latexmk -pdf main.tex
```

`r6_errata.py` refuses to overwrite an existing output, hence the new suffix.

### Retrain and re-evaluate

Run from `experiments/diffsan/` with `P=../../.venv-torch/bin/python`. Run GPU jobs one at a time. The ordered commands with expected run times are in [`r6_RUNBOOK.md`](experiments/diffsan/r6_RUNBOOK.md); the exact commands of the registered runs are in section 5 of [`r6_prereg.md`](experiments/diffsan/r6_prereg.md) and section 1 of [`RESULTS_r5.md`](experiments/diffsan/RESULTS_r5.md). In short:

```bash
# Training lineage (each step starts from the previous checkpoint; options are in each script's --help and in the logs)
#   r2_train.py  -> ckpt/r2_ar8.pt            AR baseline and common initialisation (2,000 steps)
#   r3_train.py  -> ckpt/r3_diff8_s12000.pt   diffusion, 12,000 steps
#   r5_train.py  -> ckpt/r5_diff8_s4000.pt    M1 (4,000 more steps)

# Round 6
$P r6_feats.py                                   # prompt states of the frozen M1 trunk
$P r6_train_heads.py --arm m2                    # -> ckpt/r6_m2_heads_s{1000,2000,3000}.pt
$P r6_train_m3.py                                # -> ckpt/r6_m3_s{2000,3000,4000}.pt
$P r6_train_ar6.py                               # -> ckpt/r6_ar6_s{2000,3000,4000}.pt

# Final test (CPU). Use a new --tag: the runners refuse to overwrite stored results.
$P r6_eval.py --split heldout_fresh3 --arms ar --ar-ckpt ckpt/r2_ar8.pt --ar-name r2_ar8 --threads 1 --tag NEW
$P r6_eval.py --split heldout_fresh3 --arms m1 --m1-ckpt ckpt/r5_diff8_s4000.pt \
   --m1-configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag NEW --ar-ref eval_r6_NEW_r2_ar8.json
$P r6_eval.py --split heldout_fresh3 --arms m2,m3 --m2-heads ckpt/r6_m2_heads_s1000.pt \
   --m3-ckpt ckpt/r6_m3_s4000.pt --tail 0 --threads 4 --tag NEW --ar-ref eval_r6_NEW_r2_ar8.json
$P r5e_primary_stats.py --ar eval_r6_NEW_r2_ar8.json --diff M2=eval_r6_NEW_m2.json --diff M3=eval_r6_NEW_m3.json \
   --prereg r6_prereg.md --out r6_primary_NEW.json

# Self-checks of the round-6 code (about 11 minutes, CPU plus one short GPU check)
$P test_r6.py --equiv-rows 300
```

Speed runs (`r6_bench.py`, runbook step 15) need an otherwise idle machine; the stored round-6 runs started at a 1-minute load average of 3.3 to 4.1 and were not repeated. The round-6 audit re-evaluations are in [`r6_errata_chain.sh`](experiments/diffsan/r6_errata_chain.sh).

## Repository map

```text
.
├── README.md                    this file
├── needle/                      ORIGINAL code base: Cactus Needle, git submodule, pinned, unmodified
├── dust/                        upstream Dust, git submodule (earlier track only)
├── experiments/
│   ├── san/                     PyTorch port of the SAN, Flax parity tests, Dust estimator for the SAN
│   ├── diffsan/                 main work: diffusion training, constrained decoding, AR baseline, heads,
│   │                            M3, pre-registrations, test-set sources, evaluation files, results, audit
│   ├── discrete/                earlier track: hard discrete bottleneck benchmark
│   ├── old_absmax/              earlier track: archived quantizer experiments
│   └── *.py, *.jsonl, *.log     earlier track: low-bit activation scans and Dust probes
├── data_dl/
│   ├── diffsan/                 training pool, development and test sets (heldout_*.jsonl), tool schemas
│   ├── needle3/                 Needle 3 config and tokenizer (checkpoint not in git)
│   ├── needle3_engine/          official 2-bit engine and library, used for the cost model
│   ├── droidcall/               out-of-domain secondary set (source files and card)
│   └── mobile_actions/          source data and card
├── notebooks/diffsan_walkthrough.ipynb   code walkthrough used for the presentation
├── paper/                       long paper (rounds 1-5): main.tex, tables/, figures/, scripts/, refs.bib
│   └── report/                  final 4-page course report (rounds 1-6): report.tex, report.pdf, NUMBERS.md
├── docs/                        setup notes; documents of the October 16 snapshot (earlier tracks);
│                                README_2026-10-16.md is the previous version of this file
├── patches/                     local device patch for upstream Dust
├── DESIGN.md, FEASIBILITY.md    planning notes of the earlier tracks
├── THIRD_PARTY.md               upstream code, model and data sources with their licenses
└── requirements.txt, requirements-parity.txt
```

## Earlier exploratory tracks (Dust, low-bit activations, discrete bottleneck)

The project began with a different base idea: Dust, a method that trains transformers without backpropagation by perturbing activations. We tried three uses of it before moving to the work above. All three were negative, and none of them is part of the final model.

- **Low-bit activations.** On a 4-layer GPT, after 200 steps, plain backpropagation with a straight-through estimator lost 0.055 / 0.167 / 0.277 nats at 4 / 3 / 2 bits against full precision, while Dust at full precision alone lost 0.643 nats. The estimator's variance costs more than the quantization it was meant to handle. Code: [`experiments/scan_ste.py`](experiments/scan_ste.py), [`experiments/train_compare.py`](experiments/train_compare.py); notes: [`FEASIBILITY.md`](FEASIBILITY.md).
- **Hard discrete bottleneck.** On a copy task through 32 discrete codes, the straight-through estimator reached 99% accuracy in 50 steps (150 decoder forward-equivalents). The best Dust setting that solved all three seeds needed 250 steps and 70,750 forward-equivalents. Code and full tables: [`experiments/discrete/`](experiments/discrete/), [`results.md`](experiments/discrete/results.md), [`findings.md`](experiments/discrete/findings.md).
- **Dust estimator for the SAN.** We derived and implemented the estimator for Needle's architecture ([`experiments/san/dust_san.py`](experiments/san/dust_san.py), [`dust_san_results.md`](experiments/san/dust_san_results.md), design in [`DESIGN.md`](DESIGN.md)). The gradient reassembly is exact to 2.6e-15 when given true site errors, but the full estimate has cosine 0.3 to 0.6 with the backpropagation gradient for most parameter groups, and a step costs 9.8 s against 0.19 s for backpropagation.

What survived from this phase is the verified PyTorch port of the SAN, which the diffusion work is built on. The paper's Appendix A reports the track; the October 16 documents in [`docs/`](docs/) ([`RESULTS.md`](docs/RESULTS.md), [`METHODS.md`](docs/METHODS.md), [`REPRODUCING.md`](docs/REPRODUCING.md), [`DATA.md`](docs/DATA.md)) and the [previous README](docs/README_2026-10-16.md) describe it in detail.

## Attribution

Needle (Apache-2.0) and Dust (MIT) are upstream projects and keep their licenses; sources of the model, tokenizer and datasets are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md). No license has been chosen for the code written for this project.
