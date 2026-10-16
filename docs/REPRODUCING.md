# Reproducing the experiments

This guide uses implemented flags, writes new runs to separate output locations where supported, and distinguishes correctness checks from long experiments. Activate `.venv-torch` and run from the repository root. Complete [setup](SETUP.md) first.

## Minimal checks

```bash
python experiments/diffsan/test_diffusion.py --fast
python experiments/discrete/test_bottleneck.py
```

The diffusion fast suite checks ladder order, attention visibility, default SAN equivalence, mHC/exit-depth behavior, masked-loss scope, engram modes, and generation shapes/pass counts. The bottleneck suite checks isolation of the code channel, corruption sensitivity, gradient reachability for all estimators, and alignment with a soft-relaxation diagnostic.

Run the additional toy diffusion learning checks with:

```bash
python experiments/diffsan/test_diffusion.py
```

Those tests train random tiny networks on copy and multimodal rotation. They do not validate the pretrained Needle model or real tool-call accuracy.

## Discrete bottleneck benchmark

### Selected copy settings

The recorded copy setting uses bounded cosine logits (`--logit_scale 6`); the CLI default is 0, so include this flag explicitly.

```bash
mkdir -p runs
for seed in 0 1 2; do
  python experiments/discrete/run.py \
    --task copy --method ste --K 32 --V 16 --L 8 \
    --logit_scale 6 --tau 0.5 --lr 0.003 \
    --seed "$seed" --steps 2000 --device cpu \
    --out runs/copy_ste.jsonl
done
```

The selected perturbation setting adds training of the decoder on eight perturbed code draws:

```bash
for seed in 0 1 2; do
  python experiments/discrete/run.py \
    --task copy --method dust --K 32 --V 16 --L 8 \
    --logit_scale 6 --population 256 --sigma 2 --dec_draws 8 \
    --lr 0.001 --seed "$seed" --steps 2000 --device cpu \
    --out runs/copy_dust.jsonl
done
```

Pass `--device mps` on a supported Mac to use the backend of the main saved sweep. CPU and MPS wall times are not directly comparable. `run.py --help` lists all estimators and task options. Sort and recall are not equivalent to copy: their credit structure and difficulty differ.

### Reports

```bash
python experiments/discrete/report.py
```

This reads the canonical `experiments/discrete/results.jsonl`, the extra results file, and probe files, then rewrites `experiments/discrete/results.md`. It does **not** automatically include `runs/*.jsonl` from the commands above. Preserve the original records and deliberately choose which new records to include before regenerating a canonical report. Avoid launching `sweep.py` as a quick check: it schedules many training jobs.

## GPT activation quantization

### Prepare the tokenizer data

```bash
python dust/prepare_data.py --tokens both --output dust/data
```

The script streams FineWeb's `sample-10BT` configuration, skips an initial document prefix, encodes a roughly 20.5-million-token training pool, and saves the requested training prefixes plus shared validation/test files. `--tokens 1M` reduces saved training output but still constructs the common pool before the held-out splits. This is a real data preparation job, not a small download.

`experiments/common.py::load_tokens` prefers `train_10M.pt`, then `train_1M.pt`, and reshapes token rows to the requested context length. Its streaming fallback starts a different data path and must not be treated as exact reproduction of a prepared-token run. Record which file was used.

### Backprop/STE scans

```bash
python experiments/scan_ste.py \
  --models small --optimizer adam --steps 200 \
  --bits 4 3 2 --lrs 0.001 0.003 0.01 \
  --out runs/scan_ste_adam_200.jsonl

python experiments/scan_ste.py \
  --models small --optimizer adam --steps 600 \
  --bits 2 --lrs 0.001 0.003 0.01 \
  --out runs/scan_ste_adam_600.jsonl
```

Each invocation includes an fp32 cell and both `blocks` and `all` site sets. The model uses batch 8, and its validation slice begins after `8 * steps` rows. Consequently, changing `--steps` changes validation examples. No CLI `--seed` or fixed-validation-slice option is currently exposed here.

### Short Dust comparison

```bash
python experiments/train_compare.py \
  --model small --methods dust --bits 0 --population 256 \
  --optimizer adam --lr 0.003 --steps 200 \
  --out runs/dust_fp32_adam.jsonl
```

For exploratory quantized block-site runs, use `--bits 2 --ratio 1.0 --sites blocks`. The ratio scales perturbations relative to a quantizer step; it is not a guarantee of a fixed quantization grid. Do not run Dust with `--sites all` as a validated comparison: the local attention error path has a documented mismatch with those quantized caches.

`FEASIBILITY.md` proposes `--warm`, `--freeze-scale`, `--jitter-after`, `--noblock`, and multi-seed recovery arms. Those are **proposals**, not accepted options in the current `train_compare.py`. Implement them before using that protocol.

## SAN port and estimator

### Regenerate Flax references

```bash
JAX_PLATFORMS=cpu .venv-jax/bin/python experiments/san/flax_reference.py
JAX_PLATFORMS=cpu .venv-jax/bin/python experiments/san/flax_reference.py --perturb
```

The first command writes `reference.npz`, `config.json`, and `PARAMS.md` beside the script. The second writes a perturbed reference and its configuration. These commands intentionally regenerate tracked reference descriptions as well as ignored large tensors; inspect resulting differences before committing.

Check the references in PyTorch:

```bash
python experiments/san/test_parity.py
python experiments/san/test_parity.py --npz experiments/san/reference_perturbed.npz
```

The harness prints intermediate discrepancies and checks final-logit tolerance. Read its output, including the parameter-count comparison; do not assume every printed discrepancy is independently enforced as a failing exit code. Add `--mps` only when measuring a supported MPS device.

### Validate DUSTSAN

Prepare `dust/data/val.pt` first. Use a new report filename so the historical report remains intact:

```bash
python experiments/san/test_dust_san.py \
  --only 0,1,2,3 --out runs/san_correctness.md
```

Tests cover functional-forward/resume parity, exact parameter-gradient reassembly with true site errors, local-oracle convergence, and population-dependent cosine diagnostics. They include a 30-step Adam warm-up for a tiny model. The cosine ladder costs more than a pure unit test.

For the recorded kind of MPS smoke experiment:

```bash
python experiments/san/test_dust_san.py \
  --mps --only 4 --steps 20 --lr 0.1 --out runs/san_mps_smoke.md
```

This measures a small training trajectory and step cost. It does not implement the full multi-seed SAN pretraining study proposed in `DESIGN.md`.

## Masked-diffusion tool calling

### Restore inputs and inspect the base model

Restore the float checkpoint as described in [setup](SETUP.md#restore-pretrained-weights). The normalized JSONL inputs and tokenizer are already included.

```bash
mkdir -p experiments/diffsan/cache experiments/diffsan/ckpt
python experiments/diffsan/load_needle.py selftest
python experiments/diffsan/load_needle.py sanity --depth 8 --device cpu
```

The loader maps the official weights to the PyTorch port and can select ladder subnetworks. This needs the Needle submodule but does not require JAX for the ordinary PyTorch forward.

### Main diffusion adaptation

Training saves relative checkpoint paths against the current directory. Change to the experiment directory for the following commands:

```bash
cd experiments/diffsan
python train.py \
  --objective diffusion --engram-mode zero_masked \
  --steps 500 --batch 8 --accum 2 --L 56 --depth 8 \
  --lr 0.0002 --warmup 50 --weight none --seed 0 --device mps \
  --log-every 50 --tag reproduce_diff8_zero \
  --save ckpt/reproduce_diff8_zero.pt
```

`--batch` is the effective requested batch; `--accum 2` splits batch 8 into two microbatches of 4. Choose a positive accumulation count dividing the batch size exactly: the current script uses integer division and does not validate this constraint. `--L` is the response-block length, not the total prompt-plus-response length. At L=56 the recorded training setup reports 162 targets longer than the available response block.

The dataset consists of 8,984 synthetic examples after normalized exact-query overlap removal. Targets are `template_calls`, not the partial `teacher_synth_env.jsonl` outputs. The loader first initializes the full 20-layer checkpoint; the eight-layer ladder path selects which blocks execute and which parameters train.

Use a fresh tag and checkpoint filename for each run. Training appends records to the shared `results.jsonl` and `progress.log`; it does not expose an alternate result path. Checkpoints contain selected trainable tensors, arguments, and the logged curve, but no optimizer/RNG state for exact continuation.

### Matched AR control

Start from the same base weights rather than from the diffusion checkpoint:

```bash
python train.py \
  --objective ar --engram-mode zero_masked \
  --steps 500 --batch 8 --accum 2 --L 56 --depth 8 \
  --lr 0.0002 --warmup 50 --seed 0 --device mps \
  --log-every 50 --tag reproduce_ar8 --save ckpt/reproduce_ar8.pt
```

The objective and visibility differ, so the two training losses are not directly comparable. Compare generated-call accuracy on the same evaluation rows instead.

### Evaluation and speed

```bash
python evaluate.py \
  --mode diffusion --ckpt ckpt/reproduce_diff8_zero.pt \
  --engram-mode zero_masked --depth 8 --L 56 \
  --steps 1,2,4,8,16,32 --split gold --device mps \
  --tag reproduce_diff8

python evaluate.py \
  --mode ar --ckpt ckpt/reproduce_ar8.pt \
  --engram-mode zero_masked --depth 8 --max-new 56 \
  --split gold --device mps --tag reproduce_ar8
```

Add `--remask low_conf` to diffusion evaluation for the revision heuristic. Use `--split gold_droidcall` for the implemented external gold-set option. `gold_mobile_actions` exists as a normalized file, but `build_examples` does not currently expose it as an evaluation split. `--limit 16` makes a smoke check and must be reported as such.

`evaluate.py` writes per-example JSON files and appends summary rows to `results.jsonl`. `speed.py --help` lists length, pass-count, and repetition options. Its model-loading default is `hash_mask`, so record/check engram behavior before interpreting its timings for a `zero_masked` checkpoint. AR uses full re-forwards without a KV cache; speed comparisons apply only to this implementation.

Return to the root with `cd ../..` after these commands. Avoid the historical `run_all.sh`, `run_main.sh`, and teacher wrappers without inspecting their hard-coded original paths and shared output files.

## Recording a reproducible run

For each run retain the command, parent and submodule SHAs, local patches, environment versions, device, seed, input hashes, target formatting, effective batch, checkpoint identity, complete curve, evaluation split, and wall-clock scope. Separate tuning data from final evaluation, use multiple seeds for research conclusions, and report whether a result was measured locally or merely read from a saved artifact.
