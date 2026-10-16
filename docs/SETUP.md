# Environment and setup

Run commands from the repository root unless a command explicitly changes directory. The project consists of research scripts rather than an installable top-level Python package.

## Submodules

```bash
git submodule update --init --recursive
git submodule status
```

The recorded Git links are:

| Directory | Upstream | Pinned commit |
|---|---|---|
| `dust/` | https://github.com/qlabs-eng/dust | `b20f7c03eac630b6441ba6f254128c1761dc45ad` |
| `needle/` | https://github.com/cactus-compute/needle | `482361d8d9f94d161dae27317162e5ccc717af74` |

Use these revisions to reproduce the recorded implementation. Updating a submodule to its latest branch can change architecture helpers, checkpoint layouts, or prompt formatting. Existing local modifications inside a submodule are separate from the parent repository's commit.

The supplied `patches/dust-mps.patch` preserves the local changes to Dust's two training entry points. It adds MPS device selection; it does not redesign the estimator or certify all upstream training paths for MPS.

```bash
git -C dust apply --check ../patches/dust-mps.patch
git -C dust apply ../patches/dust-mps.patch
```

Only apply it to an unpatched checkout. On the original workspace these changes may already be present. The project experiment scripts import Dust's classes directly and do not invoke those patched entry points.

## Main PyTorch environment

```bash
python3.11 -m venv .venv-torch
source .venv-torch/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('MPS:', torch.backends.mps.is_available()); print('CUDA:', torch.cuda.is_available())"
```

The dependency file records locally observed versions: Python 3.11.5, PyTorch 2.12.1, NumPy 1.26.4, safetensors 0.8.0, SentencePiece 0.2.0, tokenizers 0.22.2, datasets 5.0.0, and huggingface-hub 1.22.0. It omits transitive dependencies and platform wheel hashes. A fresh installation of this exact set has not been certified on other platforms. If a PyTorch wheel is unavailable for your system, choose a supported platform build and record the version change with your results.

The root requirements differ from `dust/requirements.txt`, which belongs to the upstream CUDA recipe. Avoid installing both sets into the same environment and silently replacing the observed versions.

### Device behavior

| Scripts | Current behavior |
|---|---|
| `experiments/common.py` consumers | Select MPS if available, otherwise CPU; do not automatically select CUDA |
| `experiments/discrete/run.py` | `--device`, default `mps`; pass `--device cpu` for portability |
| `experiments/diffsan/train.py`, `evaluate.py`, `speed.py` | `--device`, generally default `mps` |
| `experiments/diffsan/test_diffusion.py` | Tiny CPU tests |
| `experiments/san/test_dust_san.py` | CPU tests; `--mps` adds the SAN-dev smoke run |

The recorded hardware was an Apple M3 Max with 48 GB unified memory. CPU correctness checks use small models. Training the full pretrained SAN on CPU can be slow; recorded MPS timings should not be used as forecasts for other devices. CUDA is not benchmarked by these local results.

## Optional Flax parity environment

Use a separate environment because the observed JAX stack uses NumPy 2.4.6, whereas the recorded PyTorch environment uses NumPy 1.26.4.

```bash
python3.11 -m venv .venv-jax
.venv-jax/bin/python -m pip install --upgrade pip
.venv-jax/bin/python -m pip install -r requirements-parity.txt
.venv-jax/bin/python -m pip install --no-deps -e ./needle
```

The recorded JAX versions are jax/jaxlib 0.10.2, Flax 0.12.8, and Optax 0.2.8. Set `JAX_PLATFORMS=cpu` when generating the references. See [the parity recipe](REPRODUCING.md#san-port-and-estimator).

## Restore pretrained weights

The base model source is [Cactus-Compute/needle3](https://huggingface.co/Cactus-Compute/needle3). The PyTorch adaptation loader expects its float-master checkpoint at the following exact path:

```text
data_dl/needle3/checkpoints/needle3.safetensors
```

With the main environment active:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="Cactus-Compute/needle3",
    filename="checkpoints/needle3.safetensors",
    local_dir="data_dl/needle3",
)
PY
```

The previously used file is 242,047,978 bytes; it is excluded from Git. The download command follows the model repository's current default revision. For exact reproduction, record a model revision and SHA-256 and pass `revision=...` to `hf_hub_download`; the original download revision was not recorded. A similarly named newer model is not automatically equivalent.

The local checkpoint's SHA-256 is `c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c`. This and selected other hashes are recorded in [`artifact_manifest.json`](artifact_manifest.json).

The SentencePiece files and configuration are present under `data_dl/needle3/`. A `.cact` file is a native-engine artifact and cannot replace the float checkpoint in `load_model`. Adaptation files under `experiments/diffsan/ckpt/` store only selected trainable tensors and require the base checkpoint too.

## Prepared data and writable directories

```bash
mkdir -p runs experiments/diffsan/cache experiments/diffsan/ckpt
```

The diffusion helper caches examples in `experiments/diffsan/cache/<split>.pt`. Existing caches take precedence over JSONL inputs. After changing a dataset, tokenizer, or formatting code, move the corresponding cache aside and rebuild it. Do not mistake a successful cached run for validation of the changed source data.

The GPT scripts use prepared `dust/data/train_10M.pt` or `train_1M.pt`. When neither exists, `load_tokens` can stream FineWeb. SAN estimator tests specifically require `dust/data/val.pt`; they do not use that fallback. See [reproduction](REPRODUCING.md) for preparation commands.

## Known setup issues

| Symptom | Check or remedy |
|---|---|
| `No module named dust`, `model`, or Needle helpers | Initialize submodules and launch scripts using the paths in the guide; generic module names make arbitrary working directories unreliable |
| MPS not available | Pass `--device cpu` where supported; omit `--mps` for SAN tests |
| Missing `needle3.safetensors` | Restore the float checkpoint above; Git intentionally excludes it |
| Missing `reference.npz` | Generate it in the JAX environment; both reference archives are excluded from Git |
| Saving a checkpoint fails | Create `experiments/diffsan/ckpt/`; the training script does not create the save parent directory |
| A historical shell wrapper fails to change directory | It contains an original machine path; use the direct commands in `REPRODUCING.md` |
| `report_stats.py` raises a Python 3.11 f-string syntax error | This auxiliary reporter uses Python 3.12 f-string syntax; use Python 3.12+ for it. Core recipes below use 3.11-compatible entry points |
| Native `.dylib` or wheel cannot load | Bundled native artifacts are macOS/ARM-specific; use a supported Needle engine for your platform |

No checkpoint download, full retraining, native-engine installation, or clean package installation is implied by the lightweight checks reported in this documentation.
