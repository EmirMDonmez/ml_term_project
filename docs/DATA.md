# Data and artifact inventory

This page describes the repository snapshot inspected on October 16, 2026. Counts are local file counts, not claims about an upstream dataset's total size. A file being called `gold` does not by itself make it an unseen evaluation set.

## Source data

| Source | Local location | Role | Attribution |
|---|---|---|---|
| FineWeb, `sample-10BT` | Prepared separately under `dust/data/` | Language-model token training and validation | [Hugging Face FineWeb dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb) |
| DroidCall | `data_dl/droidcall/` | Android-intent examples, tool schemas, public train/test pools | [DroidCall project](https://github.com/UbiquitousLearning/DroidCall), [paper](https://arxiv.org/abs/2412.00402), local source card |
| Mobile Actions | `data_dl/mobile_actions/` | Mobile tool schemas and metadata-defined train/eval examples | [Google dataset card](https://huggingface.co/datasets/google/mobile-actions) |
| Needle environment acceptance cases | `data_dl/diffsan/env_tools.json`, `env_testcases.jsonl` | Six environment schemas and curated acceptance examples | Pinned `needle/needle/environments/` |
| Template-generated environment requests | `data_dl/diffsan/synth_env_prompts.jsonl` | Main diffusion/AR adaptation inputs | `experiments/diffsan/gen_prompts.py`, seed 0 |

The DroidCall source card identifies Apache-2.0; Mobile Actions identifies CC-BY-4.0. Preserve the source cards and attribution when redistributing derived data. See [third-party notices](../THIRD_PARTY.md) for the broader provenance record.

## Normalized JSONL files

Each row carries an ID, source, system context, tool schemas, user query, targets, and metadata. Typical normalized structure:

```json
{
  "id": "example_0001",
  "source": "documented_source",
  "system": null,
  "tools": [],
  "query": "A user request",
  "gold_calls": [{"name": "tool_name", "arguments": {}}],
  "meta": {}
}
```

Synthetic rows use `template_calls` rather than `gold_calls`. Empty call lists represent a refusal/no applicable tool. Examples above illustrate the schema and are not measured dataset rows.

| File under `data_dl/diffsan/` | Rows | Meaning / current use |
|---|---:|---|
| `env_testcases.jsonl` | 192 | Exported environment acceptance cases |
| `gold_env_suite.jsonl` | 192 | Normalized six-environment suite; `split=gold` |
| `gold_droidcall.jsonl` | 200 | Normalized DroidCall test set; `split=gold_droidcall` |
| `gold_mobile_actions.jsonl` | 961 | Rows with original metadata `eval`; not yet exposed by `build_examples` |
| `pool_droidcall_train.jsonl` | 10,071 | Normalized public training pool; not main diffusion training |
| `pool_mobile_actions_train.jsonl` | 8,693 | Metadata-defined public training pool; not main diffusion training |
| `synth_env_prompts.jsonl` | 9,000 | 1,500 generated requests per environment before overlap filtering |
| `teacher_gold_env_suite.jsonl` | 192 | Teacher output for the environment suite |
| `teacher_gold_droidcall.jsonl` | 200 | Teacher output for DroidCall gold |
| `teacher_gold_mobile_actions.jsonl` | 172 | Partial labeling of the 961-example gold file |
| `teacher_synth_env.jsonl` | 134 | Partial labeling of the 9,000 synthetic requests |

The environments are `data_capture`, `kitchen_appliance`, `media_player`, `productivity`, `smart_home`, and `wearable`.

## Actual adaptation split

`experiments/diffsan/common.py::build_examples("train")`:

1. Reads synthetic requests and the environment gold suite.
2. Compares `query.strip().lower()` values.
3. Removes synthetic queries appearing in the gold query set.
4. Renders targets from **template calls** and tokenizes the call-only response.

This retains **8,984** examples. It does not train on the 134 teacher-labeled synthetic rows. Exact-query removal is not semantic deduplication: the same templates, schemas, slot distributions, and paraphrase families may occur across the sets. The environment suite is also distributed with the pretrained model's code. Report it as an acceptance-suite adaptation experiment, not an unseen generalization benchmark.

At response length 56, the recorded run reports **162 truncated targets**. Report truncation alongside accuracy, and rerun with an adequate response budget before drawing conclusions about long tool calls. Prompt lengths add to the response budget; `L=56` does not mean total sequence length 56.

## Formatting, teacher outputs, and scoring

`experiments/diffsan/data.py` normalizes schemas and implements prompt rendering, call parsing, and comparison. The main target format is:

```text
<tool_call>[{"name":"tool_name","arguments":{...}}]</tool_call><|im_end|>
```

Teacher files additionally record reasoning, returned and suppressed calls, confidence, performance fields, tokenized variants, and the system text including the engine's date fact. Native-engine grammar, repair, and gating can change returned calls. Teacher answers and intended dataset calls must remain distinguishable.

`stats.json` summarizes teacher-derived files; the row counts above were checked directly from JSONL. A historical aggregate can lag appending files. `report_stats.py` requires Python 3.12+ because of its f-string syntax.

## Prepared tokens and caches

| Artifact | How it is produced | Reproduction concern |
|---|---|---|
| `dust/data/train_1M.pt`, `train_10M.pt` | `dust/prepare_data.py` | Training prefixes share one prepared pool; streaming fallback differs |
| `dust/data/val.pt`, `test.pt` | Same preparation script | Required by SAN estimator tests; outside the main tracked data tree |
| `experiments/diffsan/cache/train.pt`, `gold.pt`, `gold_droidcall.pt` | `build_examples` | Existing cache bypasses JSONL rebuilding; no automatic input-hash invalidation |
| `experiments/san/reference*.npz` | `flax_reference.py` | Large reference arrays excluded from Git; regenerate with pinned submodule/environment |

Caches may embed old paths, formatting choices, or target lengths in their content. Retain an original cache for provenance and regenerate a separate one when inputs change. Only load tensor caches/checkpoints from a source you trust; some current loaders use `torch.load` with serialized Python objects.

## Model and binary artifacts

| Artifact | Availability / role |
|---|---|
| `data_dl/needle3/config.json` and `tokenizer/` | Included model metadata and SentencePiece vocabulary |
| `data_dl/needle3/checkpoints/needle3.safetensors` | Excluded; restore from the official model repository |
| `experiments/diffsan/ckpt/*.pt` | Excluded; pilot/main adaptation tensors, not self-contained full models |
| `experiments/san/reference*.npz` | Excluded; Flax reference tensors, approximately 54 MiB each |
| `data_dl/needle3_engine/needle3.cact` | Included native-engine model artifact; different format from float checkpoint |
| `data_dl/needle3_engine/libneedle.dylib` and wheel | Included platform-specific engine material; not a portable dependency specification |
| `.venv-*` | Excluded local environments; recreate from dependency files |

[`artifact_manifest.json`](artifact_manifest.json) records hashes and sizes of selected source, result, tokenizer, and local excluded artifacts at documentation time. It is an inventory, not a distribution of the excluded files or a complete data-versioning system. [`diffsan_results_snapshot.json`](diffsan_results_snapshot.json) freezes the complete diffusion/AR records available by 16:34:16 EDT so later live appends do not change the report's evidence. Git history and the dependency notes should accompany these files.

## Regenerating normalized data

`build_gold.py` rebuilds the normalized gold sets and public training pools from local source files. `gen_prompts.py` creates the synthetic requests using environment schemas, a seed, and a count per environment. Both write data; inspect their destinations before running them on the canonical artifacts. Teacher labeling needs a supported native Needle environment and can take substantially longer. The old teacher shell wrappers contain the original workstation paths.
