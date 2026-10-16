# Forward Perturbation, Discrete Bottlenecks, and Diffusion SAN

A machine learning term project investigating how small language models learn when an intermediate operation is discrete, quantized, or trained through forward perturbations. The repository combines **Dust-style zeroth-order estimation**, **straight-through and score-function baselines**, a **PyTorch port of Needle's Simple Attention Network (SAN)**, and **masked response diffusion for structured tool calling**.

The work is experimental. Its strongest completed artifacts are correctness checks, estimator comparisons on synthetic tasks, and short training runs. The repository does **not** establish that Dust beats backpropagation in compute efficiency or that diffusion beats autoregressive tool calling.

**Documentation snapshot: October 16, 2026.** Diffusion/AR records are frozen at **16:34:16 EDT** in [`docs/diffsan_results_snapshot.json`](docs/diffsan_results_snapshot.json); the live experiment files may contain later results.

## Contents

- [Research questions](#research-questions)
- [What is implemented](#what-is-implemented)
- [Recorded results](#recorded-results)
- [Quick start](#quick-start)
- [Repository map](#repository-map)
- [Experimental workflows](#experimental-workflows)
- [Evaluation and limitations](#evaluation-and-limitations)
- [Documentation and attribution](#documentation-and-attribution)

## Research questions

1. **Low-bit activations:** Can forward perturbation provide useful credit through a quantizer, and how do its variance and cost compare with a straight-through estimator (STE)?
2. **Hard bottlenecks:** Which estimators learn useful discrete codes when a decoder can see only the encoder's hard argmax codes?
3. **SAN credit assignment:** Can Dust's direct perturbation, local rewards, and gradient reassembly be adapted to grouped-query attention, engrams, structured MLPs, and multi-lane routing?
4. **Tool-call generation:** Can a pretrained causal SAN be adapted to predict a masked response block, and how does quality vary with the number of decoding passes?

These questions share infrastructure but have different training objectives and evidence. In particular, **the diffusion experiments use ordinary backpropagation**. They are not a demonstration of Dust training a diffusion model.

```mermaid
flowchart TD
    Q["Learning through discrete or structured computation"]
    Q --> A["Low-bit GPT activations"]
    Q --> B["Hard code bottleneck"]
    Q --> C["Needle SAN architecture"]
    A --> A1["STE scans and Dust gradient probes"]
    B --> B1["STE, Gumbel, REINFORCE, and Dust-style jitter"]
    C --> C1["PyTorch parity and DUSTSAN estimator"]
    C --> C2["Masked response diffusion and AR control"]
```

## What is implemented

| Track | Main implementation | Evidence and status |
|---|---|---|
| Activation quantization | [`experiments/common.py`](experiments/common.py), [`train_compare.py`](experiments/train_compare.py), [`scan_ste.py`](experiments/scan_ste.py) | Short GPT training runs and gradient diagnostics; substantial variance and quantizer-design caveats |
| Discrete bottleneck | [`experiments/discrete/`](experiments/discrete/) | Copy, sort, recall, and capacity-limited compression; multiple seeds and estimator controls |
| SAN port | [`experiments/san/san_torch.py`](experiments/san/san_torch.py) | Flax parameter mapping, intermediate-activation parity harness, and parameter inventory |
| SAN forward estimator | [`experiments/san/dust_san.py`](experiments/san/dust_san.py) | Exact reassembly checks, local-oracle probes, cosine diagnostics, and a 20-step MPS smoke run |
| Diffusion tool calling | [`experiments/diffsan/`](experiments/diffsan/) | Masking/ladder tests, checkpoint loader, synthetic-data adaptation, AR baseline, and evaluation code; comparative evaluation incomplete in the recorded snapshot |

The linked upstream projects are [Q Labs Dust](https://github.com/qlabs-eng/dust) and [Cactus Needle](https://github.com/cactus-compute/needle). This repository's experiment code lives under `experiments/`; the upstream directories are Git submodules pinned to specific commits.

## Recorded results

![Two panels showing recorded validation losses and decoder evaluation costs](docs/figures/experiment_summary.png)

The panels cover different experiments. Panel A uses validation-selected settings from the 200-step scan; panel B shows three seeds for each selected copy setting. The forward-count metric omits encoder/backward cost. An [editable SVG](docs/figures/experiment_summary.svg) is included for reports.

### Activation quantization

For the small GPT configuration (4 layers, width 256, sequence length 512), the recorded AdamW learning-rate scan reports:

| Activation setup | Steps | Validation CE, nats/token | Gap to same-scan fp32 |
|---|---:|---:|---:|
| fp32 backprop | 200 | 5.7886 | — |
| 4-bit STE, block sites | 200 | 5.8436 | +0.0550 |
| 3-bit STE, block sites | 200 | 5.9555 | +0.1669 |
| 2-bit STE, block sites | 200 | 6.0656 | +0.2771 |
| fp32 backprop | 600 | 5.2189 | — |
| 2-bit STE, block sites | 600 | 5.3231 | +0.1042 |

Sources: [`scan_ste_adam.jsonl`](experiments/scan_ste_adam.jsonl) and [`scan_ste_adam600.jsonl`](experiments/scan_ste_adam600.jsonl). These select a learning rate and checkpoint using validation loss. **The 200- and 600-step scans use different validation slices**, so the two gaps are separate observations, not a controlled recovery curve.

At 200 steps, fp32 Dust with population 256 and AdamW at learning rate 0.003 records validation CE **6.4321**, versus the scan's fp32 backprop value **5.7886**. That roughly 0.64-nat gap motivates treating estimator variance as a central issue. It is a short, exploratory comparison, not a multi-seed conclusion. See [`docs/RESULTS.md`](docs/RESULTS.md).

### Discrete codes

On copy with vocabulary 16 and codebook size 32:

| Selected setting | Steps to 99% token accuracy, seeds 0/1/2 | Decoder forwards per step |
|---|---|---:|
| STE, temperature 0.5, LR 0.003 | 50 / 50 / 75 | 1 |
| Dust-style jitter, population 256, sigma 2, 8 decoder-training draws, LR 0.001 | 150 / 250 / 275 | 265 |

Both settings reach the threshold in these three runs, but the perturbation method requires many more decoder evaluations. The decoder is trained by backpropagation in **every** arm, and the encoder also uses backpropagation to consume the supplied logit error. This is an estimator-through-a-bottleneck experiment, not an entirely backprop-free network. Full tables and caveats are in [`experiments/discrete/results.md`](experiments/discrete/results.md).

### SAN estimator and diffusion

- The saved SAN reassembly report records worst relative errors of **1.86e-15** and **2.57e-15** against float64 autograd references for two tiny configurations. These test the algebra given reference site errors, not the quality of an estimated training gradient.
- A 20-step SAN-dev smoke run records final minibatch losses **7.326** for Dust and **7.233** for backprop, with roughly **44×** greater per-step time for Dust on the recorded MPS setup. This is a smoke test, not a held-out benchmark.
- The 500-step `diff8_zero_masked` adaptation run records final logging-window masked-token loss **1.5753** and masked-token accuracy **0.7412**, taking about **13.03 minutes**. These are training statistics, not generated tool-call exact match.
- The matched 500-step `ar8` training run completed with final logging-window next-token loss **0.01949** and accuracy **0.99485**. Its training metric has a different objective from masked diffusion.
- The first main diffusion evaluations, at **1, 2, and 4 passes** over **192 environment-suite examples**, each record **zero exact matches** and **100% parse failures**. The adapted AR evaluation was not yet in the frozen snapshot. The 16-example pre-adaptation AR smoke result (exact match 0.25) is a separate diagnostic, not that final baseline.

## Quick start

### 1. Clone the project and initialize its dependencies

```bash
git clone --recurse-submodules https://github.com/EmirMDonmez/ml_term_project.git
cd ml_term_project
# For an existing clone:
git submodule update --init --recursive
```

### 2. Create the PyTorch environment

```bash
python3.11 -m venv .venv-torch
source .venv-torch/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

[`requirements.txt`](requirements.txt) records versions observed in the local Python 3.11.5 environment. It is not a complete lockfile or a guarantee of availability for every platform. Most local work used an Apple M3 Max with MPS; small correctness tests can run on CPU. See [`docs/SETUP.md`](docs/SETUP.md) for optional JAX setup, device selection, and the supplied upstream MPS patch.

### 3. Run correctness checks without downloading model weights

```bash
python experiments/diffsan/test_diffusion.py --fast
python experiments/discrete/test_bottleneck.py
```

The first command checks seven structural behaviors using tiny random SANs. The second also trains tiny synthetic examples and checks that estimator signals reach the encoder. Neither needs the pretrained Needle checkpoint or FineWeb. To include diffusion toy-learning tests, omit `--fast`.

### 4. Try one synthetic bottleneck run

```bash
mkdir -p runs
python experiments/discrete/run.py \
  --task copy --method ste --K 32 --V 16 --L 8 \
  --tau 0.5 --lr 0.003 --logit_scale 6 \
  --seed 0 --steps 100 --device cpu \
  --out runs/copy_ste.jsonl
```

Longer reproduction recipes, dataset preparation, and checkpoint restoration are in [`docs/REPRODUCING.md`](docs/REPRODUCING.md). A clone includes recorded results but **does not include the large pretrained weights or adaptation checkpoints**. Download the base weights or retrain before running pretrained SAN evaluation.

## Repository map

```text
.
├── README.md                   Project overview and quick start
├── DESIGN.md                   Original SAN estimator design and proposed study
├── FEASIBILITY.md              Historical activation-quantization review
├── docs/                       Setup, methods, data, results, and reproduction
├── requirements*.txt           Observed PyTorch and optional JAX dependencies
├── patches/dust-mps.patch      Local device-entry-point changes for upstream Dust
├── dust/                       Upstream Dust submodule
├── needle/                     Upstream Needle submodule
├── data_dl/
│   ├── diffsan/                Normalized gold sets, synthetic queries, teacher outputs
│   ├── droidcall/              Source DroidCall files and dataset card
│   ├── mobile_actions/         Source Mobile Actions data and card
│   ├── needle3/                Config/tokenizer; large checkpoint excluded
│   └── needle3_engine/         Platform-specific native-engine artifacts
└── experiments/
    ├── common.py               GPT setup, quantizers, and token loading
    ├── scan_ste.py             Tuned backprop/STE baseline scans
    ├── train_compare.py        Short Dust/backprop training comparisons
    ├── probe_*.py              Estimator direction and perturbation diagnostics
    ├── discrete/              Hard-bottleneck benchmark and reports
    ├── san/                   PyTorch SAN, estimator, and reference tests
    ├── diffsan/               Tool-call data, diffusion, training, decoding, timing
    └── old_absmax/            Archived quantizer experiments with known limitations
```

## Experimental workflows

| Goal | Starting point | Additional inputs |
|---|---|---|
| Inspect findings | [`docs/RESULTS.md`](docs/RESULTS.md) | None |
| Learn the estimators and SAN changes | [`docs/METHODS.md`](docs/METHODS.md) | None |
| Run synthetic estimator comparisons | `experiments/discrete/run.py` | PyTorch |
| Prepare GPT token data | `dust/prepare_data.py` | FineWeb access or local parquet shards |
| Run STE scans | `experiments/scan_ste.py` | Prepared tokens or streaming fallback |
| Regenerate Flax references | `experiments/san/flax_reference.py` | Separate JAX environment and Needle submodule |
| Check the SAN estimator | `experiments/san/test_dust_san.py` | `dust/data/val.pt` |
| Adapt Needle to masked responses | `experiments/diffsan/train.py` | Base checkpoint, tokenizer, normalized data |
| Evaluate tool-call outputs | `experiments/diffsan/evaluate.py` | Base checkpoint and optional adaptation checkpoint |

Prefer the direct commands in the reproduction guide. Several historical shell wrappers contain machine-specific paths and shared output filenames.

## Evaluation and limitations

The main metrics differ by task: language-model cross-entropy, hard-code token and sequence accuracy, gradient cosine and relative error, and normalized tool-call exact match. Training masked-token accuracy is not interchangeable with generated-call accuracy. Forward-pass count is not interchangeable with latency.

The 192-example environment suite ships with Needle and is an acceptance suite, **not evidence of an unseen model test set**. Removing exact normalized query overlap from synthetic training removes 16 queries but does not remove template or schema overlap. Teacher labeling is incomplete for some files, and the diffusion training set uses template targets rather than the partial teacher labels.

Other known limitations include single-seed GPT runs, validation-based setting selection, output-site fake quantization, dynamic quantizer scale drift during perturbation, SAN router noise and projection bias, and a no-KV-cache AR comparison. Details and prioritized follow-ups are in [`docs/METHODS.md`](docs/METHODS.md), [`docs/DATA.md`](docs/DATA.md), and [`docs/ROADMAP.md`](docs/ROADMAP.md).

`DESIGN.md` and `FEASIBILITY.md` preserve the project's planning history. Commands or claims in those notes may describe proposals rather than implemented features. The reproduction guide uses the current command-line interfaces.

## Documentation and attribution

| Document | Purpose |
|---|---|
| [Setup](docs/SETUP.md) | Environments, submodules, devices, downloads, and troubleshooting |
| [Reproduction guide](docs/REPRODUCING.md) | Commands for each track, input/output locations, and evaluation |
| [Methods](docs/METHODS.md) | Objectives, estimators, architecture, metrics, and confounds |
| [Data and artifacts](docs/DATA.md) | Provenance, row counts, splits, partial labeling, and excluded files |
| [Results](docs/RESULTS.md) | Evidence-linked numerical snapshot and interpretation |
| [Roadmap](docs/ROADMAP.md) | Work required before stronger research claims |
| [Validation record](docs/VALIDATION.md) | Checks performed for this documentation update |
| [Contributing](CONTRIBUTING.md) | Experiment records and change-validation conventions |
| [Third-party attribution](THIRD_PARTY.md) | Upstream code, model and dataset sources, and license notices |
| [Citation metadata](CITATION.cff) | Repository citation metadata |

No project-wide license has been selected in this repository. Third-party components retain their own licenses; see their included notices and source cards. Cite the upstream methods, model, and datasets in addition to this repository when reporting an experiment.
