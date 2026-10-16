# Methods and interpretation

## 1. The common problem

A hard quantizer or argmax has an unhelpful ordinary derivative almost everywhere. This project compares surrogate gradients, score-function methods, and forward perturbation as ways to learn despite that obstacle. SAN adds structured components whose credit-assignment rules need separate validation.

The tracks use different assumptions. Dust's upstream implementation and the SAN estimator reconstruct parameter updates through forward perturbation and local algebra. The discrete benchmark backpropagates through the encoder and decoder around a hard interface. Diffusion adaptation uses standard autograd throughout its differentiable model.

## 2. Forward perturbation and local reassembly

Let `y` be an activation, `a` standard Gaussian noise, `sigma` its scale, and `r = loss_clean - loss_perturbed`. A direct estimate has the form

```text
g_hat_y = -(1 / (K * sigma)) * sum_i r_i * a_i
```

The implementation uses per-token rewards at selected sites, rather than a single unrestricted whole-sequence loss derivative. Local estimators perturb an internal activation and score the resulting downstream change against an estimated downstream error:

```text
score_i = inner_product(g_hat_downstream, delta_downstream_i)
g_hat_internal = (1 / (K * sigma)) * sum_i score_i * a_i
```

For a linear map, a site error and cached input can be reassembled into its weight gradient by an outer-product sum. `DUSTSAN` generalizes this to embeddings, diagonal scales, biases, causal conv taps, Kronecker factors, and scalar gates. It also uses exact transposes through activation-linear maps inside a submodule. Nonlinearities, attention, and block boundaries receive perturbation-based credit.

The SAN implementation corrects shrinkage from centering over a finite group of draws by `nrep / (nrep - 1)`, and head centering by `B / (B - 1)`. This affects effective learning-rate transfer from upstream Dust. The exact reassembly tests supply true site errors from autograd; therefore tiny algebraic errors do not establish low-variance estimated site errors.

## 3. GPT activation quantization

`experiments/common.py` attaches hooks to selected linear **outputs**. The default `blocks` sites are `attn.c_proj`, `mlp.c_fc`, and `mlp.c_proj`. `all` additionally includes query, key, and value projections.

The RMS quantizer uses a detached per-token scale:

```text
step = alpha[bits] * RMS(x)
q(x) = step * clamp(round(x / step), -2^(bits-1), 2^(bits-1)-1)
```

The integer range is asymmetric, despite the helper's historical "symmetric" description. The alpha constants are 0.996, 0.586, 0.335, and 0.035 for 2, 3, 4, and 8 bits. STE uses identity gradient through rounding; clipping can still block gradients. Dust registers perturbation hooks before quantization so the perturbed output passes through the quantizer.

`BinAwareDUST` chooses a site's perturbation scale from a ratio times its quantizer step. The perturbed forward still recomputes dynamic quantization scales; a ratio sweep can change the effective grid as well as the crossing rate. Output-site quantization also does not match a deployed integer-matmul input interface. These are research confounds documented in `FEASIBILITY.md`, not solved deployment features.

The absolute-maximum quantizer experiments in `old_absmax/` have a documented near-zero-bin degeneration at low bit widths. Keep them as historical diagnostics rather than primary evidence. The `--sites all` Dust path also needs a local-attention cache correction before use as a validated comparison.

## 4. Hard discrete bottleneck

The encoder is a small transformer that emits a code logit vector at each position. A hard argmax selects a code embedding. The decoder receives only these embeddings and, for recall, a query token; it cannot directly inspect the original input tokens.

The benchmark includes copy, sort, key/value recall, and capacity-limited compression. Controls include oracle codes and a frozen random encoder. Learning methods include STE, Gumbel straight-through, soft relaxation/annealing, REINFORCE, leave-one-out multi-sample REINFORCE, and Dust-style Gaussian jitter on code logits.

The decoder uses backpropagation in all methods. Dust-style jitter estimates a logit error, which is backpropagated through the encoder. `dec_draws` additionally trains the decoder on perturbed code sequences; it changes the training procedure and must appear in a result label. A large perturbation population or extra decoder draws increases computation even when optimizer-step counts match.

For the recorded main setting, logits are bounded by `6 * cosine(hidden, code_weight)`. This is an explicit flag, not the current CLI default. Held-out evaluation uses hard codes for all non-oracle methods, and true codes for the oracle control. Historical oracle rows scored with encoder argmax were invalid; the report filters those rows and includes corrected extra records.

Token accuracy measures individual positions. Exact accuracy requires the entire output sequence to match. `steps_to_99tok` is the first logged evaluation at or above 99%, so its resolution is the evaluation interval. Failure to reach the threshold is a censored run, not a zero-step solution.

## 5. PyTorch Simple Attention Network

The port mirrors the pinned Needle architecture: grouped-query attention, causal q/k/v depthwise convolution, learned zero-centered RMSNorm gains, rotary position encoding, gated attention, a structured Hadamard/Kronecker MLP, hashed n-gram engrams, and multi-lane mHC routing with finite Sinkhorn iterations. The output projection is tied to the token embedding.

Flax dense kernels use `(in, out)` storage and need transposition for PyTorch linear weights. Layer-scanned tensors have a leading layer dimension. Engram table mapping and mHC lane layout require explicit handling. `flax_reference.py` captures intermediate activations, and `test_parity.py` helps locate the first discrepancy. `PARAMS.md` documents the actual SAN-dev parameter layout.

The SAN estimator has two remaining distinctions between correctness and usefulness:

- Several local-oracle cosines approach one when true downstream targets are provided, but end-to-end estimates inherit noise from estimated writer/hub targets.
- The default double-centered Sinkhorn noise projection removes variance but can remove a component of the true finite-iteration gradient. Row-only projection is the documented less-biased alternative.

The historical smoke run freezes normalization gains and uses an untuned shared learning rate. It does not instantiate every ablation or model size in `DESIGN.md`.

## 6. Masked response diffusion

`DiffSAN` subclasses the PyTorch SAN and changes visibility, ladder execution, and engram handling. With default causal arguments it is tested against SAN's ordinary forward.

An example is laid out as prompt plus a fixed-length response block, with validity masking for padding. The prompt remains causal; response tokens can see one another bidirectionally and see the prompt. For each training sequence, a masking probability is sampled and at least one response token is masked. The loss covers only masked response positions. `weight=none` takes the mean over masked tokens; `weight=1/t` implements an inverse-mask-rate weighting. These objectives have different normalization.

The pretrained next-token head is retained through a shifted-logit convention: a response token is predicted from the previous position's hidden state. Mask ID 22 reuses an existing modality marker rather than adding a vocabulary row. This is an adaptation choice, not a pretrained diffusion capability.

Engram alternatives are:

| Mode | Behavior |
|---|---|
| `hash_mask` | Mask tokens participate in hashed n-gram indices |
| `zero_masked` | An n-gram table contribution is zeroed if its n-gram contains a mask |

The eight-layer ladder rung executes original block IDs `(0, 4, 6, 9, 11, 14, 16, 19)`. mHC offsets follow position within the selected subnetwork; global-attention and engram assignments follow original block IDs. Merely taking the first eight layers would be a different model.

Decoding begins with a masked response block. Across `S` passes it greedily fills the most confident remaining positions according to a fixed schedule. `low_conf` remasking allows visible tokens to be revised, but their confidence benefits from seeing their current values; this is a heuristic. The decoder forbids the mask ID as an output.

The AR control uses causal next-token training. Its reference decoding implementation performs full forwards without a KV cache. A measured diffusion/AR latency difference therefore does not establish a gain over a production cached AR engine.

## 7. Tool-call scoring

Targets use a compact `<tool_call>[...]</tool_call><|im_end|>` representation, with no reasoning text for the main adaptation. The parser extracts structured calls before scoring.

| Metric | Meaning |
|---|---|
| `exact` | All predicted calls match after normalization; call order ignored, duplicate multiplicity preserved |
| `names` | Sorted tool-name lists match; arguments ignored and names compared as written |
| `parse_fail` | No parseable tool-call list recovered |
| `token_acc` | Position-aligned accuracy for markers, structure, names, keys, and values |
| `forward_passes` | Sum of model passes over batches for an evaluation configuration |

Exact matching case-folds string values, normalizes integral floats to integers, sorts dictionary keys, and ignores extra call-envelope fields. It preserves order within argument lists. This is the repository's harness-style comparison, not byte-exact JSON equality or proof of successful real-world execution.

The native teacher adds grammar constraints, argument repair, and confidence/grounding gates. Its returned calls are product outputs. Raw greedy PyTorch outputs omit those layers, so engine agreement and model quality are different comparisons.

## 8. Reporting boundaries

Report matched data, token/update budgets, tuning, seeds, and computation together. Do not infer compute efficiency from token efficiency, held-out task quality from training loss, or statistical significance from one favorable setting. The local feasibility analysis contains theoretical and literature claims requiring independent source review before publication; this documentation treats it as a historical analysis and uses saved artifacts for numerical statements.
