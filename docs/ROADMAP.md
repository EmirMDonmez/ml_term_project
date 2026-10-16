# Research roadmap

This is a prioritized list of follow-up work, not a record of completed experiments. Historical proposals remain in `DESIGN.md` and `FEASIBILITY.md`.

## 1. Establish a reproducible baseline

- Complete fresh-clone installation checks on the intended target system using the supplied submodule metadata and environment files.
- Archive exact dependency locks, model revision/hash, tokenizer hash, token-data provenance, and local submodule patches.
- Replace historical absolute-path shell wrappers with portable, configurable launchers and separate output directories.
- Validate accumulation/batch divisibility and create save/cache directories in the entry points.
- Add content-based cache invalidation; the current loader trusts an existing cache without checking source changes.

Completion criterion: a second environment can execute the quick checks and reconstruct a selected experiment without relying on unrecorded workstation state.

## 2. Finish the tool-calling comparison

- Evaluate the completed matched-start AR adaptation using the same evaluation rows and response budget as diffusion.
- Inspect the early diffusion outputs that all fail parsing at S=1,2,4; verify marker/termination behavior, shifted prediction alignment, and the relation between teacher-forced masked training and free generation before attributing the failure to model capacity.
- Evaluate every diffusion pass count and remasking setting on the same rows; report exact match, name match, parse failure, and output truncation.
- Use the external DroidCall split and implement a Mobile Actions evaluation adapter; the environment suite is an acceptance set.
- Separate template generalization from schema/environment overlap; add held-out template families or environments.
- Report per-category results, refusal behavior, and uncertainty across training seeds.
- Measure warm-up, synchronization, batch size, hardware, and p50/p95 latency at matched quality. Include a KV-cached AR baseline before making deployment-speed claims.

Completion criterion: one quality-versus-cost table with matched adaptation, explicit test-set provenance, and complete per-example outputs. Training masked accuracy alone does not satisfy this criterion.

## 3. Make the quantization question decisive

- Move quantization to deployment-relevant matmul inputs and document signed/unsigned grid conventions.
- Freeze quantizer scales during perturbation draws so the noise-ratio sweep does not also alter the quantization grid.
- Fix the attention/local-error path before validating Dust's `all` site set.
- Expose seeds and fixed validation/test slices in the CLI.
- Implement matched warm-start recovery, a no-block control, and jitter-before versus jitter-after controls proposed in `FEASIBILITY.md`.
- Compare optimizer effects and useful gradient direction at matched starts; report both token and compute budgets.

Completion criterion: a replicated result that separates quantizer bias, estimator variance, optimizer choice, and model undertraining. Keep any negative result if the controls are sound.

## 4. Scale SAN estimation only after diagnostics

- Calibrate router and writer perturbation scales rather than transferring an untuned smoke setting.
- Evaluate row-only versus double-centered Sinkhorn perturbations as population increases.
- Track per-group cosine and norm inflation so an apparently improving global statistic does not hide noisy router/engram groups.
- Add the unimplemented strict-local and other design ablations where they resolve a specific claim.
- Tune strong backprop baselines and run matched-token, multiple-seed SAN training with held-out checkpoint selection.

Completion criterion: an architecture/estimator comparison with explicit deviation accounting, meaningful learned blocks, and wall-clock/FLOP reporting.

## 5. Prepare a final term-project release

- Refresh the evidence-linked result report and regenerate the artifact manifest after final data/results are frozen.
- Write the term report around completed questions, keeping proposals and inconclusive findings labeled.
- Verify literature claims and bibliographic metadata from primary sources before asserting novelty.
- Decide a license for original project contributions and complete author/contributor metadata with the project team.
- Tag a frozen release with source, documentation, dependency information, and an external location for any publishable model artifacts.
