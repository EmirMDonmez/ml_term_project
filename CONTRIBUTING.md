# Contributing and recording experiments

This repository is a research workspace. Changes should make the relationship between code, settings, and evidence easier to inspect.

## Code and documentation changes

Keep original project work under `experiments/`, documentation under `docs/`, and upstream projects in their pinned submodules. Record upstream modifications as a reviewable patch or an intentional submodule revision update. A parent-repository commit does not automatically include modified files inside `dust/` or `needle/`.

Use repository-relative paths in code and portable paths in examples. Preserve historical design documents and results when a newer interpretation supersedes them; explain the discrepancy in the current report. Check flags against the actual script before adding a recipe.

## Experiment records

Use a unique tag and output path. A useful record includes:

- Research question and primary metric, including what would count as a negative/inconclusive outcome.
- Parent/submodule commits, patches, Python/dependency versions, hardware, device, and seed.
- Input source/revision/hash, split construction, tokenizer, target format, and cache provenance.
- Model, trainable parameters, optimizer, learning rate/schedule, effective batch, sequence/response budget, and stopping rule.
- Population, perturbation scale, extra decoder draws, clipping/quantization conventions, or other estimator-specific settings.
- Full curve, checkpoint selection policy, per-example evaluation outputs, wall-clock scope, and relevant forward/backward counts.

Do not silently overwrite canonical results with exploratory runs. Some older entry points append to a shared file; inspect output destinations first. Do not add local environments, excluded model files, large reference tensors, or credentials to Git. Hashes and download instructions are preferable to committing model binaries.

## Validation

For masking, generation, or ladder changes:

```bash
python experiments/diffsan/test_diffusion.py --fast
```

For discrete-estimator or bottleneck changes:

```bash
python experiments/discrete/test_bottleneck.py
```

Run toy-learning tests, Flax parity, or DUSTSAN reassembly/oracle checks when the changed behavior needs them; see `docs/REPRODUCING.md` for prerequisites. Avoid launching large sweeps to validate a documentation-only edit. For documentation, verify local links and code examples and reconcile numbers with raw records.

## Reporting conventions

Distinguish training loss from held-out generation, a true-error oracle from a noisy estimator, and a smoke check from a benchmark. State seed counts and incomplete grids. Report both sample/update budgets and computation. Keep invalid historical runs labeled or filtered with an explicit reason. Give attribution to upstream code, data, and model sources; a project-wide license has not yet been selected.
