# Documentation validation record

Checked locally on October 16, 2026 using the existing Python 3.11.5 / PyTorch 2.12.1 environment. This records verification of the documentation and its quick-start paths, not reproduction of every historical experiment.

| Check | Result |
|---|---|
| `test_diffusion.py --fast` | 7/7 passed on CPU |
| `test_bottleneck.py` | All four checks passed; logit-error/soft-gradient cosine 0.805 |
| README synthetic copy example | Completed on CPU; 100% held-out token and exact accuracy by step 75 in this local smoke run |
| Documented CLI entry points | `--help` loaded for discrete run, STE scan, training comparison, SAN parity, DUSTSAN tests, diffusion training/evaluation, checkpoint loader, and timing |
| Markdown links and examples | Local targets/anchors checked; shell snippets passed syntax checking |
| Dependency files | Requirement specifications parsed; versions matched recorded installed environments |
| Citation file | Validated against the [official CFF 1.2.0 schema](https://raw.githubusercontent.com/citation-file-format/citation-file-format/main/schema.json) |
| Upstream MPS patch | Reverse-application check matched the existing local Dust changes |
| Result figure | PNG inspected visually; editable SVG included |
| Data/result claims | Selected values and counts reconciled with raw files; diffusion/AR snapshot frozen at 16:34:16 EDT |

The diffusion fast suite emitted a non-failing PyTorch warning about scalar conversion in an assertion. No training implementation was changed for that warning.

The CPU copy run is an executable-example check; its threshold step differs from the recorded MPS seed-0 row. Backend/version effects and reproducibility limits remain relevant. The run was written to a temporary output path, leaving the canonical benchmark records intact.

Fresh package installation, a fresh recursive clone, checkpoint downloading, complete Flax-reference regeneration, full DUSTSAN runs, and all historical training sweeps were not performed for this documentation update. Their instructions and prerequisites are recorded in the setup and reproduction guides.
