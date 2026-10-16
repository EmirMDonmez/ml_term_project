# Third-party sources and attribution

The project combines original experimental scripts with upstream code, models, tokenizers, data, and binary artifacts. The following sources retain their own terms. This inventory does not select a license for the original project contributions.

## Code

| Component | Source and recorded revision | Notice |
|---|---|---|
| Dust | [qlabs-eng/dust](https://github.com/qlabs-eng/dust), `b20f7c03eac630b6441ba6f254128c1761dc45ad` | MIT; see `dust/LICENSE`, copyright 2026 The DUST Authors |
| Needle | [cactus-compute/needle](https://github.com/cactus-compute/needle), `482361d8d9f94d161dae27317162e5ccc717af74` | Apache-2.0; see `needle/LICENSE` |

`experiments/san/san_torch.py` ports the pinned Needle SAN architecture, and the experiment code adapts or imports Dust's estimator/model interfaces. Keep those relationships visible when redistributing derived code. The optional MPS patch changes Dust device selection in its training entry points.

## Model and tokenizer

[Cactus-Compute/needle3](https://huggingface.co/Cactus-Compute/needle3) supplies the float checkpoint, configuration, SentencePiece files, and native model/engine material used by the tool-calling experiments. The included model card identifies Apache-2.0. Consult the actual model card and any per-file notices for the revision being used. The float checkpoint and `.cact` engine file are different artifacts with different loading paths.

The Dust tokenizer is included in the Dust submodule. Its recipe is documented in `dust/tokenizer/README.md`; the GPT experiments use its BPE vocabulary rather than Needle's SentencePiece vocabulary.

## Datasets

| Dataset/source | Project use | Source notice |
|---|---|---|
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Streamed token data via Dust preparation/fallback | Consult the upstream dataset card and corpus provenance |
| [DroidCall project](https://github.com/UbiquitousLearning/DroidCall), [paper](https://arxiv.org/abs/2412.00402) | Public Android-intent train/test examples and normalized derivatives | Included source card: Apache-2.0; download provenance in `build_gold.py` names `mllmTeam/DroidCall` |
| [Google Mobile Actions](https://huggingface.co/datasets/google/mobile-actions) | Metadata-defined train/eval rows and normalized derivatives | Included and upstream cards: CC-BY-4.0 |
| Needle environment suites | Tool schemas and 192 acceptance examples | From the pinned Needle source; preserve its Apache-2.0 notice |

Normalized datasets change schemas and formatting. Synthetic environment prompts derive from the tool schemas and local templates. Teacher records add native-engine outputs and metadata. These transformations do not make the source material license-free; preserve source identity and describe transformations with redistributed derivatives.

## Citation and research context

Use [`CITATION.cff`](CITATION.cff) for this repository's software metadata and cite each upstream method/model/dataset involved in a result. The citation credits the repository contributors collectively; individual author names, a release version, and a DOI have not been invented. Add verified authors and release identifiers when the project team establishes them.

`DESIGN.md` and `FEASIBILITY.md` contain broader literature discussion and working novelty assessments. Those historical notes are not a verified bibliography. Check primary papers and their current metadata before reusing those assessments in a final report.
