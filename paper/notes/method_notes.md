# Method notes for the paper (code-grounded)

Written 2026-10-17 from the frozen code. Paths are relative to `experiments/diffsan/` unless they start with
`experiments/san/`, `needle/` or `data_dl/`. `file:N` = line N, `file:N-M` = lines N to M. Every number below was
read from code, a log, or a JSON next to the code. Accuracy and speed numbers are not repeated here: take them from
`PAPER_NUMBERS.md`. Section 10 lists the places where the code disagrees with, or adds a caveat to, the RESULTS
files and the agreed story.

Base paper: arXiv:2607.18363 is "A Controlled Study of Attention-Only Transformers" (Ndubuaku et al., Cactus
Compute, 2026; `refs.bib` key `ndubuaku2026san`). It defines the Simple Attention Network (SAN). Needle 3, the
released model we adapt, is a *laddered* SAN by the same team (`needle3`). One point for the related-work text: the
paper studies FFN-free decoders, while Needle 3 has a small Monarch-Hadamard MLP in each block. That MLP has
25,600 parameters per layer, against 1,796,544 for attention (section 1.3). So "attention-only" holds to about 1.4%
of the block parameters. Do not call the Needle 3 block strictly FFN-free.

---

## 1. The SAN as used (Needle 3, PyTorch port)

### 1.1 Port and checkpoint
- **Port.** `experiments/san/san_torch.py` is a module-by-module PyTorch port of Needle's Flax `architecture.py`.
  The Flax line numbers are cited in the comments.
- **Parity.** `experiments/san/test_parity.py:45-46` reports max |logit diff| of about 5e-6 in fp32 against Flax
  reference activations. Caveat: this parity was measured on the 4-layer, d=256 SAN-dev config
  (`experiments/san/config.json`), not on Needle 3 itself.
- **Real checkpoint.** `load_needle.py` maps the released `needle3.safetensors` into the port (strict, every tensor
  consumed: `load_needle.py:185-194`). It also checks agreement against the official engine on 32 smart-home test
  cases (`decode_20L.json`: 19/32 match env truth and 17/32 match the official engine; 8L: 15/32 and 16/32).
- **Checkpoint facts.**
  - The file holds float16 master weights.
  - Config, read from the safetensors metadata: vocab 8192, d=768, 20 layers, 12 query / 2 KV heads, qk 48 / v 64,
    engram layers (3,7,11,15,19), global layers (4,9,14,19), sliding window 1024, 4 mHC lanes, 3 qkv conv taps,
    `kv_window` 256 (engine only). Source: `load_needle.py:13-17`.
  - The run metadata says stage `qapt` with `ladder_depths []`. **The final training stage did not train the
    ladder.** The ladder claim comes from the Needle README (`load_needle.py:17`).

### 1.2 Tokenizer and prompt format
- **Tokenizer.** SentencePiece with 8192 pieces. Ids 0..27 are control pieces and 28..283 are byte fallbacks
  (`diffusion.py:11-12`). PAD=0, EOS=1, BOS=2, UNK=3, `<|im_end|>`=5 (`diffusion.py:75-76`).
  `add_dummy_prefix=False` and the identity normaliser are set (`r4_decode.py:26-27`), so a value tokenised in
  isolation equals its tokenisation inside `"..."`.
- **Prompt.** The prompt is `[<|im_start|>system\n{system}<|im_end|>\n]<|im_start|>user\n<tools>{tools JSON}</tools>\n{query}<|im_end|>\n<|im_start|>assistant\n`
  (`data.py:47-53`).
- **Target.** Every model uses a call-only target: `<tool_call>[{"name":..,"arguments":{..}},..]</tool_call><|im_end|>`.
  There is no `<think>` (`data.py:56-61`; `common.py:7-8`). A refusal is `[]`.
- **Lengths** (computed from `cache/*.pt`):

  | set | prompt length (BOS + prompt, tokens) | target + EOS (tokens) |
  |---|---|---|
  | heldout_fresh2 | 330-670, median 583 | median 19, mean 18.1, max 55 |
  | train | 325-691 | mean 24.8, max 81 |

### 1.3 Block structure (`san_torch.py`)
- **Embedding.** The token embedding is scaled by sqrt(d) (`san_torch.py:522-524`). It is tied to the LM head, with
  no softcap (`san_torch.py:450-451, 549-552`).
- **mHC lanes** (`MHCLayer`, `san_torch.py:396-437`). The residual stream is 4 lanes × d.
  - Each layer reads the lane-major flattened, RMS-unit stream `nx`. From it, it computes:
    - pre weights `hpre = σ(a_pre·Φ_pre nx + b_pre + pre_off)`, which mix the lanes into the block input `u`;
    - post weights `hpost = 2σ(...)`;
    - a residual lane mixer `hres = Sinkhorn(a_res·Φ_res nx + b_res)` (20 iterations, rows then columns,
      `san_torch.py:172-177`).
  - The output is `hres·stream + hpost ⊗ (Block(u) − u)` (`san_torch.py:432-434`).
  - Lane offsets: `pre_off = 8·e_lane − 4`, `post_off = −4(1 − e_lane)` with `lane = layer mod 4`
    (`san_torch.py:410-412`).
  - The final hidden state is `final_norm(mean over lanes)` (`san_torch.py:543-545`).
- **Block** (`san_torch.py:356-392`). Order of operations: optional engram injection, then
  `x + σ(attn_gate)·post_attn_norm(Attn(norm0 x))`, then `x + HadamardMLP(pre_hada_norm x)`. All norms are
  ZC-RMSNorm with zero-init gain used as (1+scale) (`san_torch.py:144-152`).
- **Attention** (`san_torch.py:250-313`). GQA with 12 query and 2 KV heads, head dims qk 48 / v 64.
  - q/k/v projections are followed by a 3-tap causal depthwise conv (identity init, `san_torch.py:270-285`), then
    QK-RMSNorm with a learned gain before RoPE (half-split, θ=1e5; `san_torch.py:184-197, 289-294`).
  - The output is gated by `σ(gate_proj x)` (`san_torch.py:308-310`).
  - Sliding window 1024 on non-global layers, full attention on the global layers (`san_torch.py:530-539`).
  - **In our experiments the window is inert.** Every sequence is shorter than 1024 tokens (max prompt 691 +
    block ≤ 160), so local and global layers behave identically.
- **Monarch/Hadamard MLP** (`san_torch.py:317-352`). Three Kronecker-factored 16×16 ⊗ 16×16 mixes (Walsh init) with
  fixed permutations p1 and p2, diagonals d1..d4 and bias b2, and a SiLU. A rank-8 softmax condition
  `1 + cond_u softmax(cond_v x)` multiplies the pre-activation.
- **Engram n-gram memory** (`san_torch.py:200-246, 502-514`; `diffusion.py:229-250`).
  - Orders (2,3) × 3 heads = 6 tables, each with 18,432 slots × 128 dims. Geometry:
    `heads = d/(2·128) = 3` (`san_torch.py:105-109`).
  - The index is a uint32 multiplicative hash of the last 2 or 3 token ids (`san_torch.py:200-212`).
  - The 6 fetched rows are concatenated (768) and projected to a key and a value. The value then goes through a
    4-tap causal conv with dilation 3 (`san_torch.py:232-246`).
  - At engram layers the block input gets `σ(<rms(x), rms(k)>/sqrt(d))·v` (`san_torch.py:369-375`).
  - Engram is left-context only by construction: hash over p-1, p-2 and conv over p-3j.

### 1.4 Parameter counts (port, computed from `SAN(cfg).named_parameters()`)

| component | 20L full | 8L rung |
|---|---|---|
| token embedding (tied head) | 6,291,456 | 6,291,456 |
| engram tables | 70,778,880 (5 sites × 14,155,776) | 28,311,552 (2 sites) |
| engram key/value proj + taps | 5,913,600 | 2,365,440 |
| attention | 35,930,880 (1,796,544 / layer) | 14,372,352 |
| mHC router | 1,475,100 (73,755 / layer) | 590,040 |
| Hadamard MLP | 512,000 (25,600 / layer) | 204,800 |
| norms, gates, final norm | 46,868 | 19,208 |
| **total** | **120,948,784** | **52,154,848** |
| total excluding engram tables | 50,169,904 | 23,843,296 |

- 52,154,848 is the `trainable=` value logged by every round-1/2 run, e.g. `r2_train_diff8.log:2`.
- Rounds 3-5 add the length head (231,296 parameters), for 52,386,144 (`r3_train.log:2`).
- The checkpoint also holds a 71,077-parameter `confidence_head/*`. It is dropped (`load_needle.py:97-99`).

### 1.5 The 8-layer ladder rung
- **Layer order.** `ladder_order(20)` is bisection order: 0, 19, 9, 14, 4, 6, 11, 16, 2, 7, ...
  (`load_needle.py:58, 69-79`; `diffusion.py:91-108`). Depth 8 keeps the sorted first 8:
  **(0,4,6,9,11,14,16,19)**. This is asserted in `load_needle.py:319`.
- **In the sub-network:**
  - engram sites survive at original layers 11 and 19 (sub-positions 4 and 7);
  - global layers are original 4, 9, 14, 19 (sub-positions 1, 3, 5, 7), from `progress.log:10`;
  - mHC lane offsets are taken from the **sub-network position** (`sub_pos mod 4`), not from the original index,
    exactly as in Flax (`diffusion.py:46-50, 212-215, 277-286`).
- **How it is used.** Training and inference load the full 20L model and run `exit_depth=8`. `ladder_parameters`
  returns only the parameters the 8 active blocks and their 2 engram sites touch, plus embedding and final norm
  (`diffusion.py:126-136`). All 52.15M of these are fine-tuned; nothing is frozen.
- **Prior quality.** `load_needle.py` slices the same sub-network as a standalone 8L config (`build_config`,
  `load_needle.py:106-122`). Before any fine-tuning, the 8L rung is weaker than 20L: mean call NLL on refusals
  3.44 vs 2.79, argmax acc 0.794 vs 0.833 (`progress.log:9,12`).

---

## 2. Diffusion adaptation (`diffusion.py`, `DiffSAN`)

- **Wrapper.** `DiffSAN(SAN)` overrides only `hidden` (mask override + exit depth) and `_engram_kv` (engram mask
  mode). `diffusion.py:218-297`.
- **Attention mask** (`build_attention_mask`, `diffusion.py:140-156`). The mask is causal everywhere, plus
  response×response fully visible. The prompt never sees the block (`prompt_sees_response=False` everywhere), so
  the prompt can be KV-cached. Pad-tail keys are hidden.
  - The same mask drives three things (`_mask_diag`, `san_torch.py:161-169`): attention, the qkv conv tap gating,
    and the engram n-gram/tap gating.
  - For the bidirectional block every diagonal is visible, so the **depthwise convs and the engram stay
    left-context only inside the block**. Only attention is bidirectional.
- **Shift convention** (`diffusion.py:33-37, 317-321`). The token at block position r is predicted from the hidden
  state at r-1. Block position 0 is predicted from the last prompt state, which is causal.
  - This is the DiffuLLaMA/Dream convention, chosen to keep the AR head semantics.
  - At inference: `constrained._block_logp` reads `h[plen-1 : plen+L-1]` (`constrained.py:803`), and the cached
    path prepends the prefill's last logits (`kvcache.py:394-404`).
  - Block position 0 is always the forced `<tool_call>` and is never a training target in rounds 3-5
    (`r3_train.py:102`).
- **MASK token** (`diffusion.py:11-17, 77`). Id 22 = `<imagen>`. The vocab has no reserved piece. Needle 3 is
  text-only, and rows 20-23 (`<imagen>`, `</imagen>`, `<tts>`, `</tts>`) sit in the untrained norm cluster.
  - Row-22 norm is 1504.5 against a median token norm of 665.9. Round 1 kept the row; it moved only about 0.25 in
    500 steps (`r2_train.py:4-7`).
  - From round 2 on, `--mask-init norm` sets the row to the mean direction of rows 284+ scaled to the median norm
    (`r2_train.py:116-125`; `r3_common.py:139-146`; logged `1504.5 -> 665.9`, `r2_train_diff8.log:1`,
    `r3_train.log:1`).
  - The MASK id is set to −∞ at every decoding step (`constrained.py:805`; `r5_decode.py:614`).
- **Engram under [MASK]** (`diffusion.py:26-29, 229-250`).
  - `hash_mask`: MASK participates in the hash as an ordinary token, so "n-grams with a hole" become new keys.
  - `zero_masked`: a table fetch is multiplied by 0 when any token of its 2-/3-gram is MASK. This is the
    mechanism Flax uses at the sequence start.
  - Exact effect at a fully masked position: the engram key is 0, so the gate is σ(0) = 0.5. The value is the
    dilated conv over earlier positions, `Σ_j taps_j · v_pre[p−3j]`, and only unmasked n-grams contribute. So the
    injection is **reduced, not zeroed**.
  - **Choice of `zero_masked`.** It was picked from one 100-step pilot per mode (seed 0): final loss 5.08 and
    masked tok-acc 0.468 against 5.23 and 0.300 for `hash_mask` (`progress.log:63-76`). Every later model,
    including the AR control, uses it. AR inputs contain no MASK, so for AR it is a no-op.
- **Objective.** LLaDA masked diffusion on response tokens only.
  - `mask_response` (`diffusion.py:324-337`): per sequence t ~ U(0,1); each eligible position is masked w.p. t;
    at least one position is always masked.
  - Loss = cross-entropy on masked positions with the shift. Round 1 used `--weight none`, a plain mean over masked
    tokens (`train.py:22, 83-84`). The 1/t LLaDA weighting exists (`diffusion.py:351-354`) but **was not used**.
  - Round 2 used a weighted mean with PAD targets at weight 0.25 (`r2_train.py:57-68`).
  - Rounds 3-5 use a per-example weighted mean over its masked positions, averaged over the batch. So each example
    counts once whatever its noise type (`r3_train.py:120-132`; `r4_train.py:150-162`; `r5_train.py:141-153`).
- **Attention annealing** (`r2_train.anneal_mask`, `r2_train.py:40-54`). DiffuLLaMA-style: future in-block keys are
  visible w.p. step/N. Used with N=300 in round 2 and N=500 in round 3 (from the causal AR init). Round 4 used 0;
  round 5 is fully bidirectional (`r5_train.py:144`).
- **Optimiser, all rounds.** AdamW β=(0.9, 0.95), weight decay 0, gradient clipping at 1.0, linear warmup, then
  cosine to 10% of peak lr (`train.py:50-56`; `r3_train.py:247-251`). fp32 on MPS, no autocast. Sequences are
  padded to a multiple of 64 (`--pad-T 64`).
  - In rounds 3-5 the length head gets a 10× lr multiplier.

### 2.1 Training layouts and runs, per round (exact settings from the logs)

| round | script / ckpt | init | layout of the response block | noise mixture | steps, batch, lr, warmup | other |
|---|---|---|---|---|---|---|
| 1 | `train.py` → `ckpt/diff8_zero_masked.pt` (+ AR control `ar8.pt`) | needle3 base | **contiguous, fixed canvas** L=56: canonical tokenisation `render_target` + EOS + PAD to 56 (`diffusion.layout`, `diffusion.py:159-189`); 162 train targets truncated | LLaDA t~U(0,1) over all 56 positions | 500 steps, batch 8 (`--accum 2`, micro-batch 4), lr 2e-4, warmup 50 (`run_main.sh:6`) | weight none, MASK row kept, no anneal |
| 2 | `r2_train.py` → `ckpt/r2_diff8.pt` (+ AR control `r2_ar8.pt`, same data order and schedule) | needle3 base (**not** the AR model) | as round 1 (L=56 canvas) | LLaDA; PAD targets weight 0.25 | 2000 steps (log; `r2_main.sh` default 3000 was overridden), batch 8, lr 3e-4, warmup 100 (`r2_train_diff8.log:2`) | mask-init norm, anneal 300 |
| 3 | `r3_train.py` → `ckpt/r3_diff8_s12000.pt` | **`r2_ar8.pt` (AR fine-tune)** + mask-init norm | **contiguous segment-wise**: `add_seg` tokenises every literal run of the skeleton grammar and every value in isolation (merges=False; differs from canonical on about 13% of train rows, `r3_common.py:4-9`), then EOS, then a slack of PADs, slack ~ U{0..4} w.p. 0.5, else U{0..24}; max 96 | per example: **plan-canvas** 0.40 (all positions but 0 masked); **skeleton-slot** 0.40 (literals visible, value tokens masked w.p. t, t=1 w.p. 0.5; rows without values fall back to plan); std 0.20 (LLaDA). See `r3_train.py:5-22, 71-117` | 12000 steps (6 h cap not binding), batch 8, lr 2e-4, warmup 300, 258 min on MPS (`r3_train.log:2,4,143`) | pad weight 0.5, len weight 0.25, anneal 500, train_r3 = 8728 rows |
| 4 | `r4_train.py` → `ckpt/r4_diff8_pad_s2739.pt` | r3 s12000 | **PAD-slot**: literals as round 3; every value slot has a schema-fixed width W (number 6, free string 16, enum/bool = longest value) filled with value + PAD×(W−k); EOS + slack (`r4_train.py:59-95`; `r4_layout.md`). 64 rows with a string >16 tokens dropped | plan / skel (slot PADs masked too, so the model learns where a value ends) / std = 0.4/0.4/0.2 | 2739 steps (75-min cap hit), batch 8, lr 1e-4, warmup 100 (`r4_train.log:1`; `ckpt/r4_train.DONE`) | slot-PAD weight 1.0, tail-PAD 0.5, anneal 0, length target = PAD-slot block length |
| 5 | `r5_train.py` → `ckpt/r5_diff8_s4000.pt` (final) | r3 s12000 | contiguous segment-wise (as round 3) | **plan_gen** 0.30 (EOS masked, slack U{0..32}); **plan_exact** 0.20 (slack 0, EOS visible at the last position); skel 0.35; std 0.15. Literal/EOS targets ×2 in the plan types; PAD 0.5 for the first 4 after EOS, 0.1 beyond. See `r5_train.py:16-32, 82-138` | phase 1: 2000 steps, lr 1e-4, warmup 200, cosine horizon 5370 (stopped at 2000); phase 3: from s2000, lr 5e-5, warmup 100, horizon 4617, optimiser state **not** restored; **s4000 = 2000 steps into phase 3, mid-schedule** (`r5_train.log:1,15`; `r5_train_p3.log:1,13,67`; `ckpt/r5_train.DONE`) | sampling weights: refusal ×2, parallel ×1.5 (sampled shares single/parallel/refusal = 0.46/0.30/0.24); phase 1 value-substitution augmentation p=0.35 (`r5_aug.py`), phase 3 p=0. Phase 2 (aug 0.6, `r5_diff8_p2aug_s4000.pt`) was abandoned |

- **Final model lineage:** needle3 → `r2_ar8` (2000 AR steps) → r3 (12000 diffusion steps) → r5 phase 1 (2000)
  → phase 3 (2000). That is 16,000 diffusion steps at batch 8.
- **AR control** (`r2_ar8.pt`). Same `r2_train.py`, objective `ar`: teacher-forced next-token CE on target+EOS
  under a causal mask (`common.ar_loss`, `common.py:127-140`). It uses the same seed, data order and lr schedule,
  2000 steps, with the MASK row kept.

### 2.2 Length head (rounds 3-5)
- **Architecture.** `r3_common.LenHead` (`r3_common.py:104-128`): LayerNorm(768) → Linear(768, 256) → GELU →
  Linear(256, 128).
  - It reads the final hidden state at the **last prompt position**. That state is causal, so it is exactly the
    prefill state and costs no extra forward.
  - The output layer is zero-initialised with its bias set to the log length prior.
  - Without the LayerNorm, the 0.14-norm state barely trained.
- **Target.** Round 3 and 5: `len(seg_ids)+1`. Round 4: the PAD-slot length.
- **Inference.** `L_b = smallest ℓ with CDF ≥ q`, q = 0.9, clamped to [5, 127] (`choose_len`, `r3_common.py:131-136`).
  - **A row whose L_b only fits `[]` is decided at zero forwards** (`r3_decode.py:21-23`). In the final primary,
    68/300 rows are like this. They include 55 of the 70 correct refusals at S=2, and 13 positive rows refused
    wrongly (computed from `eval_r5_r5p_primary_fresh2_S2_rr4-align-l2-smix-fa.json`).
  - So the "refusal at parity" result is carried mostly by the length head reading the causal prompt state, not by
    the bidirectional block.

---

## 3. Grammar automaton (`constrained.py`, `Grammar`)

- **What the language contains** (`constrained.py:15-49, 267-463`). The automaton is a finite Mealy NFA built from
  the **prompt's** tool schemas. Its language:
  - `[]`, or 1..`max_calls`=2 calls with **distinct** tools;
  - argument keys in schema order; every required key present; any subset of optional keys before/between them
    (`_args_open` / `_after_value`, `constrained.py:315-338`);
  - values by type:
    - enum / const / bool: the listed values, each tokenised in isolation, as a token trie;
    - integer / number: 1..`m_num`=6 pieces from `[0-9.-]`, run through a 6-state JSON-number DFA;
    - string: 1..`m_str`=16 "string-safe" pieces (no `"` or `\`, no control chars; safe byte-fallbacks allowed,
      `constrained.py:171-185`).
- **Literal runs.** Each maximal literal run between value slots is tokenised as **one string**, and alternatives
  are merged into a token trie (`_attach`, `constrained.py:350-390`).
- **Boundary merges.** `merges=True` (AR and the round-2 grammar mode) also admits SentencePiece boundary-merge
  pieces such as `":3` and `1","`. `merges=False` (every diffusion decoder from round 2 skeleton on) accepts only
  the segment-wise tokenisation, which is what training uses from round 3.
- **Accept states.** The EOS node, and a PAD self-loop after EOS (`constrained.py:283-286`).
- **Emissions** (`emissions`, `constrained.py:499-510`; the fast gather version is `r3_decode.FastG`,
  `r3_decode.py:50-67`). `Em[p,c]` = max log-prob over the tokens of edge class c at position p, and `Am` = that
  argmax token.
- **Viterbi** (`constrained.py:512-543`). Exact max over the finite language of length P of
  Σ_p log p_p(token_p), i.e. the joint MAP under the product of per-position marginals (mean-field). Committed
  positions are clamped (`r5_decode.clamp_lp`, `r5_decode.py:143-151`). The algorithm optionally takes a per-position
  edge mask (pinning).
- **Forced positions** (`grammar_mask`, `active_edges`, `forced_positions`; `constrained.py:561-635`).
  Forward/backward reachability over the automaton for the fixed block length gives, per position, the exact set of
  tokens that occur in some accepted completion. A position with exactly one such token is committed for free.
  - Every commit is a token of the current mask, and the Viterbi path is always an accepted path. So **every output
    parses and satisfies every constraint by construction**: `violations` = 0 rows in the primary, checked
    independently by `r4_decode.violations`, `r4_decode.py:896-946`.
- **Skeleton** (`skeleton_from_path`, `constrained.py:718-756`). From a plan path:
  - literal tokens become visible, pinned to edges entering the same automaton node;
  - value positions become MASK, pinned to the content edges of their slot (`tag`);
  - then EOS and the PAD tail.
  - `slot_len='plan'` keeps the plan's value token length. This is the contiguous layout and the source of the
    truncation problem.

## 4. Prompt-derived value constraints (round 4, `r4_decode.py` `Grammar4`; AR adapter `r4_constraints.py`)

- **Query recovery.** The query text is recovered from the prompt tokens only (`query_of_prompt`,
  `r4_decode.py:546-549`). Gold is never read by a decoder (only `oracle_len`, used by the upper-bound arms).
- **Copy-from-query spans** (`copy_spans`, `r4_decode.py:129-151`; doc `r4_decode.py:15-28`).
  - Atoms come from the regex `\w+|[^\w\s]`. A span is `query[start(atom a) : end(atom b)]` for a ≤ b: the exact
    substring, case preserved.
  - Spans that start or end on `,` `;` `:` are dropped. `!` `?` `.` are kept.
  - Spans JSON would escape are dropped, and so are spans with a non-string-safe token.
  - Tokens = `tok.encode(span)` **in isolation**, at most 16 tokens, deduplicated by text.
  - The spans form a token trie per slot (`Grammar4._slot`, `r4_decode.py:396-412`).
  - Copy applies to `type: string` without enum/const/format. `create_contact.email` (`format: email`) stays a free
    string (`slot_kind`, `r4_decode.py:357-383`).
  - **Contiguous layout at S≥2:** the plan freezes the value's token length, so only spans of that length survive
    (`r4_decode.py:54-58`). This is the truncation that "open" addresses.
- **Numeric range automaton** (`RangeDFA`, `r4_decode.py:228-296`; `range_transitions`, `r4_decode.py:302-331`;
  bounds `r4_decode.py:179-195`).
  - The digit-string DFA intersected with [minimum, maximum], with exclusive variants. There is no sign and no
    exponent, `.digits` only for `type: number` (≤ 8 fraction digits), and no leading zeros.
  - Non-integer bounds are rounded outward. A field with no lower bound, or a negative one, falls back to the free
    JSON-number DFA.
  - The DFA is lifted to SentencePiece number pieces: one edge class per (state → state), with any piece split of
    ≤ 6 pieces allowed.
  - Variant `appear`: only numbers written in the query (`query_numbers`, `number_candidates`,
    `r4_decode.py:163-224`). It is used in secondaries only.
- **Equal constraints for AR** (`r4_constraints.py:1-29`; `r4_constrained_ar.CNFA`, `r4_constrained_ar.py:119-225`).
  The value sets are computed with the same functions. Only the tokenisation freedom differs: AR walks the
  merges=True automaton and may use the in-context span tokenisation and merged exit pieces.
  - Slots with no admissible value are removed by pruning to nodes that still reach accept. `[]` always survives.

## 5. Decoders

### 5.1 Accounting (`r5_decode.py:9-15`)
- **forwards** (rounds) = sequential model calls per row. This is the latency unit when the cost per forward is
  flat, as on MPS.
- **batch_rows** = canvases forwarded.
- **positions** = Σ batch × L_b. This is the CPU/engine cost unit.
- The prefill and length head are not counted as forwards. Rows decided at construction (L_b fits only `[]`)
  cost 0.
- Final primary (`eval_r5_r5p_primary_fresh2_*.json`):

  | arm | rounds/row | batch rows/row | positions/row | mean L_b |
  |---|---|---|---|---|
  | S=1 | 0.77 | 0.77 | 25.2 | 26.3 |
  | S=2 | 1.55 | 3.84 | 125.6 | 26.3 |

### 5.2 History
- **Round 1.** Top-k confidence unmasking without a grammar (`generate_diffusion`, `diffusion.py:391-434`).
- **Round 2.** Skeleton (1 plan forward + S fill forwards) and grammar mode (S forwards, greedy confidence commits
  under the grammar mask with EOS/PAD deferral; `constrained.py:887-921, 936-1051`) on the L=56 canvas.
- **Round 3** (`r3_decode.RowDecoder`, `r3_decode.py:87-165`). The length-matched canvas
  `<tool_call>` + MASK×(L_b−1).
  - S=1: the Viterbi path of the plan forward is the output.
  - S≥2: plan Viterbi → plan-length skeleton → fill forwards. Each fill commits ceil(masked/forwards_left) of the
    most confident masked tokens of the pinned Viterbi path, with confidence = log p of the path token, and the last
    forward commits everything.
- **Round 4** (`r4_decode.RowDecoder4`, `r4_decode.py:639-762`). Adds the value constraints, the PAD-slot layout
  (S=1 joint Viterbi over structure and span; S≥2 slot-level fill), the `hybrid` layout, and `len_mode='exact'`
  (EOS pinned at L−1).
  - The round-4 primary was layout `pad`, fill `slot`, score `sum`, q=0.9, copy+range.

### 5.3 Round 5 (`r5_decode.RowDecoder5`, `r5_decode.py:308-562`)
This is the final decoder; `notes/algorithm.tex` gives it as pseudocode.

- **Round 1 (plan).** One forward on the canvas, with the forced `<tool_call>` committed. Then:
  - S=1: output the Viterbi path (`r5_decode.py:465-468`).
  - S≥2: take the top-k candidate plans (`topk_structures`, `r5_decode.py:218-253`).
- **Top-k plans.** Exact max-marginals `m(p,e) = α_p(src e) + Em[p, cls e] + β_{p+1}(dst e)` over **literal** edges
  (`fwd_bwd`, `r5_decode.py:154-186`).
  - Literal (p,e) pairs are visited in descending m, skipping pairs already covered by a reconstructed path. The
    best path through each pair is rebuilt from the forward/backward back-pointers (`path_through`,
    `r5_decode.py:189-205`). A path is kept if its signature is new.
  - Signature `align` = the (position, literal token) sequence, so equal structures with different value lengths
    count as different plans.
  - The search stops at k plans or after 64 reconstructions. Candidate 1 is the ordinary Viterbi plan.
  - This is a max-marginal k-best **heuristic**. Only the first path is guaranteed to be the global best, and later
    candidates are not guaranteed to be the true 2nd..k-th best structures.
- **Branch per candidate** (`_next_branch`, `r5_decode.py:449-454`).
  - With `open='none'` (the primary): the round-3 skeleton of that plan at its own widths, keeping already committed
    positions, then forced positions (`_skel_branch`, `r5_decode.py:438-447`).
  - With `open`: an "open" canvas (`_open_branch`, `r5_decode.py:413-436`). Before the opened slot, the canvas is
    pinned to the path. The slot start is committed or masked (`open_start`). Everything after it is masked and
    pinned only to the path's **structure**, through a position-free edge mask (`struct_edge_mask`,
    `r5_decode.py:256-271`). The next Viterbi then scores span length with an explicit end-of-value term.
  - `open_where` ∈ {first, tail, both} selects the slot (`_open_plan`, `r5_decode.py:382-411`). The registered
    secondary used `open='copy', open_start='mask', open_prev='mask', open_where='tail'`.
- **Round 2 (rerank)** (`_after_rerank`, `_cand_score`; `r5_decode.py:484-521`).
  - With `rr_fwd_all=True`, **all** k candidate canvases are forwarded in one batched round, including fully
    committed ones such as `[]`.
  - Score `mix` = Σ_{committed p} log p_plan(c_p) + λ · Σ_{all p} log p_round2(ĉ_p), with λ=2. Here ĉ is the
    canvas with masked positions filled by the round-2 pinned Viterbi path.
  - The best candidate continues. If no round is left, all its masked positions are committed from that pinned
    Viterbi path.
- **Later rounds** (`_commit`, `r5_decode.py:527-562`). The round-3 token-level fill commits ceil(|masked|/left) of
  the most confident positions. An open branch commits through the end of the opened slot and the literal run after
  it, then the next canvas is laid out again from the new path.
  - Safety rule: the decoder never exceeds S rounds; leftover masked positions are filled from the last Viterbi
    path (`r5_decode.py:359-362`).
- **Registered primary configuration** (`r5_prereg.md`):
  - checkpoint `ckpt/r5_diff8_s4000.pt`;
  - `Opts(layout='contig', copy=True, trim_punct=True, copy_formats=False, num_mode='range')`;
  - q=0.9, max_calls 2;
  - S=1: `Dec5(S=1)`;
  - S=2: `Dec5(S=2, rerank=4, rr_sig='align', rr_score='mix', rr_lam=2.0, rr_fwd_all=True)`, with **`open='none'`**.
- **Runners.**
  - Accuracy runs: `r5e_primary.py:64-79`, on CPU with one prefix KV-cached prefill per row. Rerank candidates are
    computed as memoised batch-1 cached forwards.
  - Bench: `r5_bench.py:344-385` runs them as one batched forward over a replicated cache (`expand_cache`). Texts
    and forward counts agree 64/64 (`RESULTS_r5.md:122-124`).

## 6. AR baseline

- **KV cache** (`kvcache.py:1-46, 78-117, 147-345`). The cache holds:
  - per active layer, K and V after conv → k_norm → RoPE, per KV head;
  - the last 2 raw q/k/v projections, because of the 3-tap conv;
  - per engram site, the last 9 pre-conv value rows and the last 2 token ids.
- **Diffusion through the same cache.** The block runs as `forward_chunk(intra='full', commit=False)` against the
  cached prompt (`diffusion_step_cached`, `kvcache.py:394-404`). Cached vs uncached equivalence: max |Δlogit| 5e-4
  in fp32 and 9e-13 in fp64, with identical decoded ids (`kvcache_equiv_fp32.log`, `kvcache_equiv_fp64.log`).
- **Constrained AR with jump-forward** (`r2e_constrained_ar.py:1-20`; `r4_constrained_ar.decode_row`,
  `r4_constrained_ar.py:228-276`).
  - The decoder tracks the NFA node set plus the constraint state: a span-trie node, or the number text so far.
  - A position with exactly one allowed token is **forced**. It is appended without a forward and fed to the cache
    together with the next decision as one chunk, with logits only at the last position.
  - At a decision position the output is the greedy argmax over the allowed set. `max_new` = 56.
  - Forwards are counted including the prefill. On heldout_fresh2: 4.72 decode forwards/row, with 14.23 of
    18.95 emitted tokens forced (75%) (`eval_r5p_car_fresh2_copy_range_SNone.json`).
  - In the bench the prefill is split off. The first decision uses the prefill logits when no forced token precedes
    it (`r5_bench.py:216-265`).
- **Configurations.**
  - Comparator from round 3: constrained AR.
  - Rounds 4-5: cfg `copy_range`, the same value sets as diffusion, without `+vr`.
  - `+vr` (numeric-violation refusal) is an extra decision rule, used only in secondaries
    (`r4_constrained_ar.py:31-36`).

## 7. Cost models and timing

- **Port bench** (`r5_bench.py:1-62`; claims in `r5_prereg.md`).
  - Rows: 64 heldout_fresh2 rows, `idx = i·300//64`.
  - Setup: fp32, 8 layers for both arms, batch 1, no compile, one process and device per run.
  - Prefill code is identical for both arms and is **excluded**. Decode is timed from after the prefill to host
    token ids, with device synchronisation (`run_once`, `r5_bench.py:387-403`).
  - The length head, decoder construction and grammar/Viterbi time are inside diffusion decode. The AR per-env
    automaton is cached and not charged.
  - One untimed warm-up pass over all rows and arms, plus 2 rows. Then 5 reps with the arm order rotated.
  - Per-row latency = median over reps; summary = mean over rows. The 95% CI is a paired bootstrap of the ratio of
    means over rows (Python `random.Random(0)`, B=10,000; `boot_ratio`, `r5_bench.py:421-431`).
  - The accuracy statistics use numpy `default_rng(0)` instead (`r4e_stats.py:25-48`).
  - **Load rule** (prereg): if a CPU run starts at a 1-minute load average > 16 (the core count), repeat it once.
- **MPS calibration** (`r5e_mps_calib.py`, `r5e_mps_calib.json`). Same kernels, real dev prompts, s4617 weights
  (weights do not affect cost). The port is launch-bound:
  - AR 1-token step 73.5 ms;
  - diffusion (1, 24) block forward 86.2 ms;
  - (1, 56) 87.5 ms;
  - (4, 24) 92.2 ms.

  The machine load during calibration was 6 → 18.6. This file fed the selection gate (MPS forwards-equivalent
  advantage > 1, `r5e_selection_rule.md`).
- **Engine timing** (`engine_timing.py:1-20`, `engine_timing.md`).
  - Engine: official libneedle 3.3.1 via cactus-needle 3.2.4, `needle3.cact` (20 layers, 2-bit weights, 8-bit
    KV/activations).
  - Only `needle_init/reset/complete` exist. `needle_init(system, tools)` caches a 583-token prefix. Each call is
    `needle_reset()` + `needle_complete(query, max_new)`.
  - **Decode cost d:** OLS slope of time against max_new ∈ {1..16} for a fixed 8-token query.
  - **Forward cost C(k):** d + median paired difference T(k_s0 + k − 1) − T(k_s0), using token-exact query
    suffixes (3 paragraphs, 27 sizes, max_new = 1).
  - 60 rounds of all 95 conditions in seeded random order, 3 warm-up rounds discarded.
  - **Threads:** the engine sizes its pool from `std::thread::hardware_concurrency()`. `engine_threads_interpose.c`
    is a DYLD `__interpose` of `hardware_concurrency` and `sysctlbyname` that returns `NEEDLE_FAKE_NCPU`; checked
    with `ps -M`.
  - Primary clock: 1-thread process CPU time, run t1b (d = 1.98 ms, C(18) = 20.3, C(56) = 66.2 ms).
- **Engine-calibrated cost** (`r3_cost.c_of`, `r3_cost.py:21-34`: linear interpolation over the measured k, linear
  extrapolation above 56 using the 32→56 slope; `r5_bench.engine_costs`, `r5_bench.py:406-418`).
  - AR = Σ C(chunk) over decode chunks.
  - Diffusion = Σ over rounds of C(batch × L_b). A rerank round is costed by its total positions, assuming cost is
    linear in positions. Those totals are often above 56, so they rely on the extrapolation.
  - Full-logits variant: C′(L) = C(L) + (L−1)·h·p, with h = 0.069 (20L) or 0.17 (8L).
  - Prefill is excluded and grammar is assumed native (≈ 0) on both sides.
  - **Caveats.**
    - The C(k) were measured on the **20-layer** engine, and their C(k)/d ratios are applied to the 8-layer
      student.
    - The forwards timed are causal prefill chunks with logits at the last position. No bidirectional block forward
      ran in the engine.
    - The machine load was 39-213 during the engine runs (`engine_timing.md`, runs table).

## 8. Data

- **Training pool** (`gen_prompts.py:1-12, 390-422`). 9000 template rows (1500 per environment × 6, seed 0): 62%
  single call, 23% parallel (2 calls), 15% negatives (irrelevant / negated / missing / out-of-bounds).
  - Slot fillers are drawn from schema enums and bounds and from small hand-written pools.
  - Targets = the generator's own `template_calls`, not teacher labels; teacher labelling was stopped after 134 rows
    (`common.py:3-6`).
  - The 16 queries that equal a gold_env_suite query are dropped, leaving 8984 rows (`common.py:74-79`).
  - From round 3, a 256-row dev split (seed 20261016) is held out, leaving train_r3 = 8728 (`r3_common.py:35, 67-89`).
  - Training targets are longer than eval targets (mean 24.8 vs about 18 tokens). The share of parallel rows is
    also higher: about 23%, rising to 30% sampled in round 5, against 6% in the held-out sets.
- **gold_env_suite** (192 rows, `build_gold.py:8-9`). The environments' acceptance `TEST_CASES` from the needle
  repo. **Not held out**: it shares templates with training.
- **Hand-written held-out sets.** heldout_clean (round 3, `heldout_clean_src.py`), heldout_fresh (round 4) and
  heldout_fresh2 (round 5, `heldout_fresh2_src.py`). 300 rows each, 50 per environment, with the mix positive 28 /
  parallel 3 / missing 6 / irrelevant 5 / negation 5 / invalid 3 (`build_heldout_fresh2.py:46`).
  - Builders validate every row (`build_heldout_fresh2.py:1-34`):
    - schemas equal `env_tools.json`;
    - jsonschema 2020-12 with `additionalProperties=false`;
    - the environment's own Python tool function accepts the call;
    - grounding per value;
    - refusal rows carry a would-be call `wb` that is checked (missing lacks a required argument; invalid fails the
      schema; negation is schema-valid);
    - exact category mix and no duplicates;
    - no query equal (strip + casefold) to any reference file.
  - heldout_clean requires every free-string and numeric value to appear verbatim in the query.
  - heldout_fresh and fresh2 deliberately include about 15% normalised values (e-mail spoken as words, phone
    format, split names, number words or units). These are flagged `value_not_in_query` (20 rows each), and 8 of the
    fresh2 golds lie outside the copy + range language.
- **Overlap audit** (`r3a_overlap.py:1-13`; `r4c_overlap.py:1-12`; `r5c_overlap.sh`). Per eval row, against
  same-tool-list reference queries:
  - best difflib ratio and best word-Jaccard;
  - value-masked template (values → `<v>`, digits → `<n>`) match;
  - template + call structure match;
  - free-string gold values found verbatim in a reference query.
  - **heldout_fresh2 against train:** max ratio 0.748 (median 0.563), 0 masked-template matches, 0 of 122 free
    values seen in train queries (`r3a_overlap_heldout_fresh2.out`). Enum values are necessarily shared.
- **Scorer** (`evaluate.score`, `evaluate.py:63-89`; `data.calls_match`, `data.py:114-137`). An order-insensitive
  exact call-set match: strings casefolded, float == int, refusal exact iff `[]`. The same scorer is used for
  every arm.

## 9. Pre-registration protocol

| round | file | written / frozen | hashes | test set | primary |
|---|---|---|---|---|---|
| 3 | `r3_eval_plan.md` | mtime 2026-10-17 00:35:17, while training ran (00:31-04:50); **not set read-only, no hashes** | none | heldout_clean (built in round-3 task A) | final ckpt s12000, skel, head q=0.9, S=1,2; bar 0.9 × 0.703; "checkpoint not selected on heldout_clean" |
| 4 | `r4_prereg.md` | "Written ~12:40" before any heldout_fresh run; read-only, mtime 12:39:19 | sha256 of data, ckpt, AR ckpt and 4 code files; all still match | heldout_fresh | `r4_diff8_pad_s2739.pt`, pad/slot/sum, copy+range, q=0.9; vs AR copy_range |
| 5 | `r5e_selection_rule.md` → `r5_prereg.md` | rule 17:54:56 (r/o) before the selection runs; prereg 18:17:58 (r/o); first heldout_fresh2 model run 18:19:49; `r5_primary.json` 18:24:03 (r/o) | 16 hashes (data, 2 ckpts, 13 code/json files); I re-hashed 13 of them today and all match | heldout_fresh2 | see 5.3 |

- **Pass rule** (all rounds): diffusion exact ≥ 0.9 × comparator exact, per S, on point estimates.
- **Statistics, reported but not gating** (`r4e_stats.paired`, `r4e_stats.py:25-48`; Holm in
  `r5e_primary_stats.py:18-25`): paired percentile bootstrap (10,000 resamples, numpy seed 0); one-sided
  non-inferiority test on x_i = d_i − 0.9 a_i; one-sided exact McNemar.
- **Round 5 selection.** 5 contiguous checkpoints × 6 S=2 decoders, plus S1, on heldout_clean + heldout_fresh only.
  - Eligible if the MPS forwards-equivalent advantage is > 1 on both sets.
  - Objective: mean exact over the 600 dev rows; the winner scored 322/600 against 320/600 for the runner-up.

---

## 10. Where the code contradicts or qualifies the RESULTS files and the agreed story

1. **The truncation fix is not in the final primary.** The registered S=2 primary is
   `S2_rr4-align-l2-smix-fa` with `open='none'` (`r5_prereg.md`, "Selected configuration"). "open" appears only in
   secondaries:
   - `S2_open` 0.350, against 0.337 without it;
   - `S2_open_rr4` 0.400, a task-F arm chosen after seeing the test set.

   Contribution (2) must not say that the final decoder uses the truncation fix.
2. **"Zero parse failures by construction" holds for diffusion only.** The AR has 0 parse failures empirically, but
   its `max_new` = 56 cap (`r4_constrained_ar.py:333`) could cut an output. Its validity is not guaranteed by
   construction.
3. **The ladder rung was not trained as a ladder in the released checkpoint.** The metadata says
   `ladder_depths []` (`load_needle.py:17`). The 8L sub-network works (15/32 env-truth matches against 19/32 for
   20L), but "laddered" comes from the README and was not verified for this stage.
4. **The sliding-window / global distinction is inert here.** All sequences are shorter than 1024 tokens (section
   1.3). Do not present local/global attention as an issue the adaptation had to handle.
5. **`zero_masked` does not remove the engram signal at masked positions.** The gate becomes 0.5 and earlier
   unmasked n-grams still enter through the dilated value conv (section 2). The mode was chosen from a single
   100-step pilot per mode. The convs and the engram are left-context only even inside the bidirectional block.
6. **The 1/t LLaDA loss weighting is implemented but was never used.** Round 1 used a plain mean over masked
   tokens, round 2 a PAD-weighted mean, rounds 3-5 a per-example weighted mean (section 2). If the method section
   describes "the LLaDA objective", say it is unweighted.
7. **AR initialisation starts in round 3.** The round-2 diffusion model was trained from the base needle3 weights,
   not from `r2_ar8` (`r2_main.sh:7-8`).
8. **The final checkpoint s4000 is a mid-schedule snapshot.** It was taken at 2000 of 2617 phase-3 steps, on a
   cosine horizon of 4617, after an optimiser restart. Phase 1's horizon was 5370 but it stopped at 2000. "r5
   fine-tune" is correct, but there is no single clean schedule to report.
9. **heldout_clean and heldout_fresh shaped round-5 training, not only the selection.**
   - `r5_train.py` evaluates hc64 at every log step and both full sets at every checkpoint
     (`r5_train.py:396-430`).
   - Phase 2 was killed because "heldout fell" (`ckpt/r5_train.DONE`).
   - `RESULTS_r5.md` calls them development sets, which is correct. The paper must not call them held out for
     round 5.
10. **Round-3 pre-registration is weaker than rounds 4-5.** `r3_eval_plan.md` is writable and has no hashes. Its
    mtime (00:35) predates the end of training and every evaluation, but it cannot be integrity-checked like the
    round-4 and round-5 files.
11. **The rerank top-k is a heuristic, not exact k-best.** The docstring says "exact max-marginals", which is true
    for the m(p,e) values. The candidate list itself is greedy (covered-pair skipping, a cap of 64 reconstructions),
    and only the first candidate is guaranteed optimal. Describe it as "k diverse high-scoring plans from
    max-marginals".
12. **The `mix` rerank score sums the plan term over committed positions only.** That set differs in size between
    candidates; a refusal has every position committed. The ranking therefore has a length-dependent bias. This is a
    design property to state, not a bug.
13. **The refusal parity comes largely from the length head.** 55 of 70 correct S=2 refusals, and 13 false
    refusals of positive rows, are decided with 0 block forwards (section 2.2). `RESULTS_r5.md:111` mentions the 68
    zero-forward rows but not this split.
14. **Wrong figures in the `load_needle.py:11-12` docstring.** It says the confidence head is "12.4k params" and the
    LM is "121,007,xxx". The file actually has 71,077 confidence-head parameters and 120,948,784 LM parameters (the
    loaded count, `progress.log:8`). Use 120.9M (20L) and 52.2M (8L).
15. **The engine cost model is extrapolated beyond 56 positions.** A batched rerank round costs C(batch × L_b) with
    batch × L_b often 100-150 positions, computed with the linear extrapolation in `r3_cost.c_of`. Together with the
    20L → 8L transfer and the never-run bidirectional block, this makes C3 a model estimate. PAPER_NUMBERS already
    says so in general; the extrapolation is an additional point.
16. **Stutter wording.** `RESULTS_r4.md:25` says "Stutter is gone". The numbers (51 → 31 → 2 in round 4; 72 → 6 with
    and without constraints in round 5, `RESULTS_r5.md:282`) and the e-mail example `RESULTS_r4.md:153` support
    "almost eliminated", as the story says. The remaining cases are format-constrained free strings, which copy does
    not cover.
17. **Smaller points, consistent but worth a footnote.**
    - The Flax parity of 5e-6 was measured on the dev config, not on Needle 3.
    - Round 1 used `--accum 2` (micro-batch 4).
    - The MPS calibration used the s4617 weights (cost does not depend on the weights).
    - The bench bootstrap uses Python `random(0)`, the accuracy statistics numpy `default_rng(0)`.
