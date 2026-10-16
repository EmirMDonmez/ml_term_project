# Recorded results and evidence

**Snapshot: October 16, 2026. Diffusion/AR cutoff: 16:34:16 EDT.** This report reads existing experiment artifacts; it is not a claim that every historical run was re-executed during documentation. Values are rounded from the linked files. Logs can continue to append after this snapshot. Diffusion/AR records are preserved in [an immutable documentation snapshot](diffsan_results_snapshot.json); selected input hashes are in [the artifact manifest](artifact_manifest.json).

## 1. Activation quantization

### Tuned STE scans

Small GPT: 4 layers, width 256, context 512, batch 8; AdamW, zero weight decay; candidate learning rates 0.001, 0.003, and 0.01. Every row below selected LR 0.003. `blocks` means quantized linear outputs at attention output, MLP hidden, and MLP output sites.

| Source | Steps | Bits | Sites | Best validation CE | Gap to fp32 |
|---|---:|---:|---|---:|---:|
| `scan_ste_adam.jsonl` | 200 | 0 | none | 5.788571 | 0 |
| same | 200 | 4 | blocks | 5.843588 | +0.055018 |
| same | 200 | 3 | blocks | 5.955452 | +0.166882 |
| same | 200 | 2 | blocks | 6.065650 | +0.277079 |
| `scan_ste_adam600.jsonl` | 600 | 0 | none | 5.218931 | 0 |
| same | 600 | 2 | blocks | 5.323129 | +0.104198 |

Evidence: [200-step scan](../experiments/scan_ste_adam.jsonl), [600-step scan](../experiments/scan_ste_adam600.jsonl).

The scans establish observed quantization penalties in this implementation. They select both settings and checkpoints on the reported validation data. Validation rows depend on step count; therefore the difference between +0.277 and +0.104 cannot by itself establish recovery on a fixed held-out set. Single-seed and quantizer-placement caveats apply.

### Short Dust runs

The following are **step-200 evaluations**, rather than the scan's validation-selected best checkpoints:

| Method | Bits | Ratio | LR | Validation CE | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| Dust + AdamW, P=256 | 0 | 0 | 0.003 | 6.432057 | 2,059.96 |
| Dust + AdamW, P=256 | 0 | 0 | 0.001 | 6.502826 | 2,078.86 |
| Dust + AdamW, P=256 | 2 | 0 | 0.003 | 7.117795 | 1,831.49 |
| Dust + AdamW, P=256 | 2 | 1 | 0.003 | 7.184590 | 1,202.20 |

Evidence: [`train_adam.jsonl`](../experiments/train_adam.jsonl); launch settings are also recorded in [`run_adam_A.sh`](../experiments/run_adam_A.sh) and [`run_adam_B.sh`](../experiments/run_adam_B.sh).

The fp32 Dust endpoint is about 0.6435 nats above the 200-step backprop scan's best fp32 result. This is a motivation for variance/optimizer controls, not a proof that every tuned Dust configuration fails. Quantized ratios also change dynamic scale behavior. Concurrent device contention makes these elapsed times unsuitable as a clean method cost comparison.

`FEASIBILITY.md` is the historical review of this track. Its proposed matched-start protocol and quantizer fixes remain follow-up work. Archived absolute-max runs and untuned SGD scans should not be promoted to headline results.

## 2. Discrete bottleneck benchmark

The canonical `results.jsonl` contains 249 run records at this snapshot: 141 copy, and 36 each for sort, recall, and compression. Extra control records and probe files also exist. These counts are records, not unique configurations or independent seeds; the report deduplicates configuration records and filters known invalid early oracle evaluations.

Selected copy configuration: V=16, K=32, length 8, width 64, two encoder and two decoder layers, bounded cosine-logit scale 6, batch 64, held-out set of 512 sequences, evaluation every 25 steps.

| Method/configuration | Seeds reaching 99% | Steps to 99%, seeds 0/1/2 | Decoder forwards/step | Median decoder forwards to threshold |
|---|---:|---|---:|---:|
| STE, tau 0.5, LR 0.003 | 3/3 | 50 / 50 / 75 | 1 | 50 |
| Dust jitter, P=256, sigma 2, +pd8, LR 0.001 | 3/3 | 150 / 250 / 275 | 265 | 66,250 |

Evidence: [`results.jsonl`](../experiments/discrete/results.jsonl), [full tables](../experiments/discrete/results.md), [findings](../experiments/discrete/findings.md). `+pd8` means eight additional decoder-training draws; the method is not the clean-decoder-only variant.

The selected STE setting reaches the threshold with far fewer decoder evaluations. The broader findings describe collisions/dead codes, sensitivity to perturbation scale and decoder training, and difficulty on sort. Recall is inconclusive when even its oracle control fails. The K=16 copy tables were partial when the historical report text was written; inspect per-row seed counts rather than assuming a complete three-seed grid.

Every method trains the decoder by backpropagation. Forward-count accounting is more portable than comparing CPU and MPS time from different run groups, but it still does not measure all encoder/backward costs.

## 3. SAN estimator validation

Evidence: [`dust_san_results.md`](../experiments/san/dust_san_results.md).

| Check | Saved observation | Scope |
|---|---|---|
| Functional forward vs SAN forward | Max per-token-loss difference 4.77e-7 | Tiny fp32 configuration |
| Resume at R0/R1, zero jitter | Max difference 0 | Every layer of tested tiny model |
| Reassembly, d=64 | Worst relative error 1.86e-15 | Float64, true site errors, 116 nonzero reference-gradient tensors |
| Reassembly, padded d=96 | Worst relative error 2.57e-15 | Checks padding/structured mapping as well |
| Local oracle q at K=1024 | Cosine 0.992 | True downstream target |
| Local oracle gate at K=1024 | Cosine 0.999 | Antithetic local estimate |
| Local oracle out-projection path at K=1024 | Cosine 0.970 | True downstream target |
| SAN-dev 20-step smoke | Dust 7.326 vs backprop 7.233 final minibatch loss | Single trajectory, no held-out claim |
| SAN-dev smoke step cost | Dust ~14.5 s vs backprop ~0.33 s, ~44× | Recorded MPS run and recipe |

Exact reassembly validates formulas once errors at sites are known. Actual end-to-end error estimates remain noisy: for example the saved P=1024 out-projection gradient cosine is 0.320, despite its much stronger true-target local-oracle cosine. This separates correct local algebra from useful global credit assignment.

The report also records finite-Sinkhorn projection bias, frozen gains in the smoke run, untuned perturbation scales, and deviations from the original design. None of the saved checks constitutes the proposed SAN-S8 multi-seed pretraining experiment.

## 4. Masked diffusion adaptation

All rows below come from [`experiments/diffsan/results.jsonl`](../experiments/diffsan/results.jsonl), preserved at the cutoff in [`diffsan_results_snapshot.json`](diffsan_results_snapshot.json). The diffusion training rows use depth 8, response length 56, effective batch 8 with two microbatches, LR 0.0002, seed 0, and unweighted masked-token CE. Pilot warm-up is 20 steps; the 500-step run uses 50.

| Run | Engram mode | Steps | Final window loss | Final window masked accuracy | Minutes |
|---|---|---:|---:|---:|---:|
| `pilot_hash` | hash_mask | 100 | 5.233178 | 0.300459 | 4.465 |
| `pilot_zero` | zero_masked | 100 | 5.080738 | 0.468426 | 4.029 |
| `diff8_zero_masked` | zero_masked | 500 | 1.575275 | 0.741167 | 13.028 |

The pilot shell workflow chooses a mode using the mean loss of its last two logged windows; these table entries show only the final window. Training loss decreasing demonstrates adaptation to the masked objective, not successful free generation. The recorded run uses 8,984 template-target examples and reports 162 truncated targets at L=56.

The matched `ar8` training run completed at 16:32:44, recording final-window next-token loss **0.019489**, token accuracy **0.994852**, and **11.825 minutes**. Its lower training loss cannot be compared directly with masked-token CE because the loss positions and visibility differ.

The first main diffusion evaluations are available:

| Run | Passes per batch | Examples | Exact match | Name match | Parse failure | Wall seconds | Total batch forwards |
|---|---:|---:|---:|---:|---:|---:|---:|
| `diff8` | 1 | 192 | 0 | 0 | 1.0 | 7.413 | 12 |
| `diff8` | 2 | 192 | 0 | 0 | 1.0 | 10.797 | 24 |
| `diff8` | 4 | 192 | 0 | 0 | 1.0 | 22.873 | 48 |

These are negative generation results: all responses fail the parser at these settings, despite the improved masked-token training statistics. They do not identify the cause; output inspection and objective/decoding checks are required before assigning it to the architecture or estimator. Higher-pass configurations and the adapted AR evaluation are not yet present in the frozen snapshot.

`smoke_ar_pre8` remains a separate unadapted AR diagnostic on 16 examples: exact 0.25, names 0.375, parse failure 0.5625. It is not the matched adapted AR control. Absence of a later row from this snapshot is not evidence that an external or subsequent run never occurred.

## 5. Base-model and native-engine diagnostics

Separate saved diagnostic files evaluate 32 smart-home cases:

| Decoder | Matches environment truth | Source |
|---|---:|---|
| Native Needle engine | 25/32 | [`official_engine.json`](../experiments/diffsan/official_engine.json) |
| Raw PyTorch greedy, 20 layers | 19/32 | [`decode_20L.json`](../experiments/diffsan/decode_20L.json) |
| Raw PyTorch greedy, 8 layers | 15/32 | [`decode_8L.json`](../experiments/diffsan/decode_8L.json) |

These are base-model diagnostics with different decoding/postprocessing behavior, not adapted diffusion results. The native record identifies `cactus-needle` 3.2.4; other historical files refer to different package/engine versions. Preserve the version attached to each artifact rather than assigning one version to every teacher result.

## 6. What is supported

The artifacts support implementation-level correctness checks, observed optimization gaps in short runs, and substantial perturbation cost/variance in selected configurations. They do not support broad novelty claims, compute superiority, unseen tool-call generalization, or a diffusion quality/speed win. Those require the controls and follow-ups in [the roadmap](ROADMAP.md).
