# Round 6 design: is the deficit caused by diffusion, or by the flat token sequence?

Status: design only, written 2026-11-25, revised the same day after review (see the Review log at the end). No round-6 code, data or model run exists yet.
Paths are relative to `experiments/diffsan/` unless they start with `data_dl/`.
Every code reference below was checked by reading the file at the line given.
New measurements here came from read-only scratch runs that touched data only, never a model: the reach numbers in §3.4, the fresh2 quota counts in §5.1, the tokenizer check in §2.1 and the checkpoint `args` in §4.

---

## 0. Short version

- **Question.** Round 5 measured diffusion at 0.380 (S2) against constrained AR at 0.613 on heldout_fresh2. Is that gap caused by diffusion itself, or by asking one masked-token canvas to decide structure (refusal, tools, keys, value widths) and values together?
- **Method.** Three one-pass models on the same 8-layer Needle-3 trunk and the same scorer, plus one data- and budget-matched AR comparator (**AR6**). Everything is evaluated on a new hand-written test set, `heldout_fresh3`, that is frozen before any round-6 model is trained.

| Model | Structure from | Values from | Trunk weights | New params |
|---|---|---|---|---|
| **AR6** (primary comparator) | AR decode, copy+range | AR decode, copy+range | `r2_ar8` + 4000 AR steps on train_r3 + r5_aug | 0 |
| `r2_ar8` (continuity comparator) | same | same | `r2_ar8` as is (the r4/r5 comparator) | 0 |
| **M1** masked-diffusion SAN | diffusion plan forward + Viterbi | same forward (S1) or one fill forward (S2) | `r5_diff8_s4000`, as is | LenHead 0.231M (already there) |
| **M2** hierarchical SAN | parallel heads on prompt states (SchemaHead) | width head (attention over query tokens), then ONE diffusion fill forward of `r5_diff8_s4000` on a deterministic skeleton (copy+range) | `r5_diff8_s4000`, **frozen** | 0.734M |
| **M2P** (contrast arm) | M2's structure | pointer heads trained on the same frozen `r5_diff8_s4000` features | `r5_diff8_s4000`, **frozen** | +0.857M (M2-ptr head) |
| **M3** schema-conditioned NAR predictor | SchemaHead | pointers: enum values, copy spans, query numbers. No token generation. | `r2_ar8` + 4000 steps on train_r3 + r5_aug | 0.857M |

- **Contrasts, stated only as strongly as the design supports.**
  - **M1 vs M2:** the same frozen diffusion network. What changes is how structure (and widths) is decided. The fill canvas matches S2's round-2 canvas (forced positions committed, §2.5).
  - **M2 vs M2P:** the same frozen trunk and the *same decoded structure*. Only the value mechanism changes (diffusion fill vs pointer). This is the clean diffusion-vs-pointer contrast. It is still not language-matched by default; the language-matched variant M2-lang (§5.4) closes that.
  - **M3 vs AR6:** the same init, data, sampler, optimizer and trunk-step budget. Only the output representation changes (structured NAR vs AR token sequence).
  - **M2-ptr vs M3:** an identical head architecture on a frozen diffusion trunk vs a jointly tuned AR-initialised trunk. This is a trunk contrast, not a value-mechanism contrast.
  - M2 vs M3 directly mixes trunk, head training regime, value mechanism and value language. It is reported, but it is not used for attribution.
- A factorial of {structure source} × {value filler} comes almost free, because every filler is a pure function of the structure (§5.4). It also gives oracle-structure arms for every model, including both ARs.

---

## 1. Research question and hypotheses

**RQ6.** Given the structure, can the masked-diffusion SAN fill values accurately in one pass? And is the round-5 deficit mostly structural, coming from the undifferentiated sequence representation?

**Primary metric.** Exact match from `evaluate.score` / `D.calls_match` on all 300 heldout_fresh3 rows.
**Primary comparator: AR6** decoded with `r4_constrained_ar.py --cfg copy_range` (§3.6). `r2_ar8` with the same cfg is reported next to it on every table, for continuity with r4/r5. Its verdicts are secondary and never change the RQ6 answer.

| Id | Hypothesis | Bar (pre-registered) |
|---|---|---|
| **H6a** | M2 (heads + one diffusion value-fill pass) is non-inferior to the stronger AR | PASS iff exact(M2) ≥ 0.9 × max(exact(AR6), exact(r2_ar8)) on fresh3, point estimate (Decisions D1) |
| **H6b** | M3 (schema-conditioned NAR) is non-inferior to the stronger AR | PASS iff exact(M3) ≥ 0.9 × max(exact(AR6), exact(r2_ar8)) on fresh3, point estimate (Decisions D1) |
| **H6c** | Structural-error decomposition (below) | three-way rule below |
| **H6d** | One-pass speed | decode forwards/row: M2 ≤ 1, M3 = 0 (AR 4.72 on fresh2). Engine-calibrated and measured decode latency below AR's |

**Why 0.9 × AR, and what a point verdict means.**
- It is the bar of rounds 4 and 5 (r5_prereg.md:98), so the verdicts stay comparable across rounds.
- At n = 300 the paired-difference CI half-width is about 0.06 (protocol brief §5). That is as large as the whole margin (0.1 × 0.61 ≈ 0.06). So a point-estimate verdict close to the bar is close to a coin flip. H6a/H6b stay point-estimate verdicts, as in `r5e_primary_stats` (`verdict = pass_point`, r5e_primary_stats.py:42). Their CIs are always printed next to them.
- Statistics are reported alongside, as in r5 and **descriptive only**: paired bootstrap B = 10,000, `default_rng(0)`; one-sided non-inferiority p on x_i = d_i − 0.9 a_i with Holm over the family {M2, M3}; exact one-sided McNemar (`r4e_stats.paired/compare`, r4e_stats.py:25,52). M1 is re-run on fresh3 as a *reference replication* (S1, S2), with the same statistics but outside the Holm family.

**H6c, structural decomposition.** struct_ok(row) means `r4e_report.stage(row)` is `"exact"` or `"structure right, a value wrong"`: the refusal decision, the tool-name multiset and the per-call key sets are all right. struct_acc is the mean over 300 rows. On fresh2 it was AR 0.723, M1-S2 0.580, M1-S1 0.557.

- **H6c-1 (replication):** struct_acc(AR6) − struct_acc(M1-S2) ≥ 0.10.
- **H6c-2 (heads fix structure):** struct_acc(M2) − struct_acc(AR6) ≥ −0.05, and separately the same for M3.
- **H6c-3 (diffusion fill adequate given structure AND widths):** on the OS subset (§5.4), call-row exact of **M2|OSW** ≥ 0.9 × AR6|OS.
- **H6c-3w (width decision adequate):** M2|OS ≥ 0.9 × AR6|OS on the same subset. M2|OS uses the width head; M2|OSW uses gold widths.
- **H6c-4 (pointer adequate given structure):** M3|OS ≥ 0.9 × AR6|OS on the intersection of the OS subset and the M3-reachable rows (§3.4). The full-OS number is a secondary.
- **H6c-5 (diffusion vs pointer at a fixed trunk and structure):** exact(M2P) − exact(M2) ≥ 0.05 on all 300 rows means "the diffusion fill is worse than a pointer on the same states".
- **Secondary arms the table refers to** get an explicit bar, so their reading is not chosen after the fact: exact ≥ 0.9 × exact(AR6) on all 300 rows for M2P, the cross arm "M3 heads × diffusion fill", and M2-ptr (own structure). The same holds for M3|OS on its subset.

**Three-way rule (every H6c quantity and every referenced secondary).** It uses the paired bootstrap CI above (`r4e_stats.paired` on the per-row 0/1 vectors: `ratio_ci` for ratio bars, `paired_diff_ci` for difference bars).
- **holds:** the point estimate clears the bar AND the 95% CI lower bound clears (bar − 0.05). For a difference bar, the slack is 0.05 in the same units.
- **fails:** the 95% CI upper bound is below the bar.
- **inconclusive:** anything else. A table cell that rests on an inconclusive quantity is reported as **inconclusive**; it is never rounded to holds or fails.

**How to read the outcome (pre-registered).** The rows are evaluated in order, and the first matching row gives the answer.

| H6c-2 (M2 structure) | H6c-3 (fill, gold widths) | H6c-3w (width head) | Answer to RQ6 |
|---|---|---|---|
| holds | holds | holds | The deficit came from the representation. Diffusion can fill values in one pass once structure is decided outside the canvas. (H6a is reported with it.) |
| holds | holds | fails | Structure was fixable, and the diffusion fill is adequate given widths. The remaining cause is **the length/width decision**, not diffusion. |
| holds | fails | any | Structure was fixable; the diffusion value fill is the remaining cause. It is attributed to **diffusion specifically** only if H6c-5 holds (a pointer on the same frozen states does better). If H6c-5 fails, the cause is the frozen trunk's value information, not the fill mechanism. |
| fails | holds | any | The frozen r5 prompt state does not carry the structure decision. If the cross arm "M3 heads × diffusion fill" holds its bar, the fix needs a trained trunk, not a different value mechanism. |
| fails | fails | any | Both. Report the factorial cell by cell. |

The same table is applied to M3 with H6c-4 in the H6c-3 column. If both M2 and M3 fail H6a/H6b while their OS arms hold, the answer is "one-pass structure prediction without sequential conditioning", not diffusion.

**Prior expectation (stated, not a bar).** The teacher-forced skel t = 1 value-slot exact of `r5_diff8_s4000` was 0.623 on hc64 (unconstrained, gold widths; progress.log:1888-1889). With copy+range constraints it should be higher, but M2|OSW may still fall below 0.9 × AR6|OS. So H6c-3 is genuinely uncertain. That is the point of the test.

---

## 2. Model 2: hierarchical SAN (structure heads + one diffusion value-fill pass)

### 2.1 Hidden states used (all from the ONE causal prompt prefill)

The prompt is causal and never sees the block (`diffusion.build_attention_mask`, prompt_sees_response=False). Prompt states therefore come from the prefill alone, so the heads cost no extra forward.

- **h_last** = final-norm state at the last prompt position. This is the state LenHead reads (r5_train.py:154 and r5_decode.prefill_row:590). It has seen the system prompt, all tool schemas and the whole query.
- **Query-token states** h_i for every prompt token whose char span overlaps the user query. M2's width head attends over them (§2.2); M2-ptr and M3 point at them.
- **Schema anchors** = final-norm states at fixed token positions inside `<tools>…</tools>`:
  - tool anchor a_t: the token holding the last char of the tool name inside `"name":"<tool>"`;
  - key anchor a_k: the token holding the last char of `<key>` inside `"<key>":{` within that tool's `"properties":{`;
  - M2-ptr and M3 additionally use enum anchors a_v: the last char of `<v>` inside that key's `"enum":[`.
- **Char spans.** `D.Tokenizer.encode_with_spans` (data.py:241-252) crashes with the installed sentencepiece 0.2.0. `sp.encode(..., out_type="proto")` returns bytes, so `.pieces` raises `AttributeError` (verified). `r6_common.token_spans(tok, text)` therefore:
  - calls `tok.sp.encode_as_immutable_proto(text)` and reads `.pieces[i].id/.begin/.end`;
  - maps those BYTE offsets to char offsets with the same b2c map data.py builds (queries can contain non-ASCII);
  - encodes the rendered prompt string `D.render_prompt(tools, query, system)` (data.py:47) directly, not `tok.decode(prompt_ids)`;
  - asserts that the ids equal `tok.encode(text)` and `prompt_ids` (verified equal on a non-ASCII sample).
  - This lives in r6_common. data.py is on the hash list and is not edited.
- The JSON is compact and escapes inner quotes, so the patterns `"<key>":{` and `"<v>"` cannot match inside description strings. Assert exactly one match per item in its region.
- Because the prefix up to `</tools>` (special token 9) is identical for every row of an environment, the anchor states are per-environment constants for a fixed trunk. Assert this in test_r6.py (tol 1e-5 on CPU).
- **Getting all prompt states in one pass:** `r6_common.prefill_states(model, rv)`. It is a copy of `R5.prefill_row` (r5_decode.py:590) that calls `kvcache.prefill(..., logits="all")` with the grab hook returning `orig(h[:, -1:])`. The hook captures h (1, T, 768) but unembeds only the last position, and `forward_chunk` still sets `cache.last_logits = out[:, -1]` correctly (kvcache.py:309-320). The function returns (cache, h_all). Self-check: h_all[:, -1] equals prefill_row's h exactly.

### 2.2 SchemaHead (r6_common.py), one class for M2, M2-ptr and M3

Notation: d = 768, k = 256, LN = LayerNorm. The LN is required: h_last has norm about 0.14, and a bare linear head does not train (LenHead docstring, r3_common.py:105-110).

```
u      = GELU(ctx(LN_c(h_last)))                 ctx: Linear(768,256)
a(x)   = anc(LN_a(h_x))                          anc: Linear(768,256), shared by every anchor / query token
z(t,k) = GELU(slot([u ; a_k]))                   slot: Linear(512,256)   (one vector per value slot)

n-calls logits   = ncalls(u)                     Linear(256,3)            classes 0 / 1 / 2 calls
tool score  s_t  = (W_tool u) · a_t              W_tool: Linear(256,256,bias=False)
key score   s_k  = (W_key  u) · a_k              W_key : Linear(256,256,bias=False)  (optional keys only)
[M2] width:  q = W_q z;  c = Σ_i softmax_i(q·a_i/16) a_i   over query tokens i     W_q: Linear(256,256,bias=False)
             width logits = width([z ; c])       Linear(512,16)           width w = 1..16 tokens
[ptr] enum score  = (W_enum z) · a_v             Linear(256,256,bias=False)
[ptr] span score  = (W_start z)·a_i + (W_end z)·a_j   two Linear(256,256,bias=False); i, j = first / last
                                                 prompt token of the candidate's query span
```

The width head attends over the query tokens because a copy-slot width is a property of the query span, which [h_last ; a_k] alone cannot locate.

**Parameter counts** (assert them in test_r6.py):

| Part | Params |
|---|---|
| LN_c + ctx | 198,400 |
| LN_a + anc | 198,400 |
| slot | 131,328 |
| ncalls | 771 |
| W_tool, W_key | 2 × 65,536 |
| W_q + width (M2 only) | 65,536 + 8,208 |
| W_enum, W_start, W_end (M2-ptr, M3) | 3 × 65,536 |

- M2 SchemaHead = **733,715**. M2-ptr and M3 SchemaHead = **856,579** each. The class is built with flags (`widths`, `values`), so unused parts do not exist.
- Init: PyTorch defaults. The `ncalls` bias is set to the log marginal of n-calls in train_r3 (like `LenHead.set_prior`).

### 2.3 Structure decode: exact joint MAP over the enumerated structure set (M2, M2-ptr, M3)

A structure is {∅ (refusal)} or a set T of 1–2 distinct tools from the row's 5, plus for each t ∈ T a key set equal to required(t) ∪ any subset of optional(t). This is exactly the language of `Grammar._args_open/_call_close` (constrained.py:315-348; distinct, max_calls 2, keys in schema order).

- Enumerate the whole set per row (small: a few dozen per env).
- **Admissibility is the same for every arm and comes from the AR's copy+range language only.** A tool is dropped iff a required slot is EMPTY in Grammar4 copy+range, and an optional key is dropped iff its slot is EMPTY there. This mirrors the AR's EMPTY-slot pruning in `CNFA` (r4_constrained_ar.py:119-147). In practice it prunes only on schema-level emptiness (enum/range) or a query with no copy span. It never prunes because the query mentions no in-range number. For M2 the test is `slot_widths(g, uid) ≠ ∅`.
  - M3's pointer candidates are **not** used for pruning. If the decoded structure has a slot with an empty M3 candidate list, M3 renders a failed call (`calls = None`), which scores wrong. Structure therefore comes from the heads alone.
  - The pruned variant (M3 with candidate-based pruning, which acts as an "appear" prior) is a labelled secondary only. It is reported next to AR6 `copy_appear` and `copy_range+vr` (r4_constrained_ar.py:60-72), which carry the same kind of prior.
- Score:
  ```
  score(T, K) = log softmax(ncalls)[|T|]
              + Σ_{t ∈ row tools} log σ(±s_t)             (+ if t ∈ T)
              + Σ_{t ∈ T} Σ_{k ∈ optional(t)} log σ(±s_k) (+ if k ∈ K_t)
  ```
  The output is the argmax, which is exact.
- Calls are emitted in **tool-list order**. The scorer is order-insensitive (data.py:132), and train has both orders (about 50/50), so the canonical order keeps the skeleton in distribution.

### 2.4 Deterministic skeleton rendering (M2)

The grammar is `g = R4.get_grammar4(tools, query, tok, R4.Opts(layout="contig", num_mode="range"))`: copy + trim_punct + range, max_calls 2. It is the same grammar M1 uses (r5e_primary.py:61).

1. Dummy calls: for each t ∈ T in tool-list order, `{"name": t, "arguments": {k: dummy(k) for k in schema order if k ∈ K_t}}`. Dummy values are `"x"` for strings, `1` for numbers, and the first listed value for enums.
2. `toks, tags, _ = g.segment_tokens(calls)` (constrained.py:638). Literal runs are tokenized independently of the values (`items` 'lit' vs 'val'), so the literal tokens depend only on the structure. Slot uid = (used_tools, tool, key_index).
3. `segs` = `('lit', t)` for each literal token and `('slot', uid, [MASK]*w_uid)` for each value run. Then `committed, edge_mask, spans = R4.skeleton_from_segs(g, segs, L=len+1+tail, slot_len="plan")` (r4_decode.py:569). That gives literals pinned to their token's literal edges, value positions pinned to the slot's tag, EOS, then a PAD tail.
4. `slot_widths(g, uid)` = set of feasible widths:
   - BFS over edges with `g.tag[e] == uid`, starting from `g.slots[uid]["entry"]` nodes and recording the depths that reach `g.slots[uid]["exits"]` (r4_decode.py:385-467).
   - Self-check: this equals `{len(ids)}` of the candidates for copy and literal slots.
   - The width head's logits are masked to this set before the argmax.

Refusal and zero-argument structures need no forward: their canvas has no masked position, and the output is rendered directly.

### 2.5 The ONE value-fill pass

```
cache, h_all = prefill_states(model, rv)                      # shared with the heads
for p, t in g.forced_positions(committed, edge_mask).items(): committed[p] = t   # as S2's _force
canvas = [MASK_ID if c < 0 else c for c in committed]
lp = R5.cached_forward(model, cache, [canvas])[0]             # one forward, MASK logit -inf
path = g.viterbi(*R5.fast_g(g).emissions(R5.clamp_lp(lp, committed)), edge_mask)
resp = R3._finish(path["tokens"]); text = tok.decode(resp)
```

- **Canvas choice (pre-registered): forced positions are committed before the forward.** That matches the round-2 canvas of r5 S2: `_skel_branch` calls `_force` (r5_decode.py:371, 438-447), which uses `Grammar.forced_positions` (constrained.py:626). S2's skeleton is built by `CD.skeleton_from_path` from the plan path; M2's is built by `skeleton_from_segs` from the heads' structure. Apart from that the fill step is the same as S2's round-2 commit (`RowDecoder5._path` + `_commit(left=1)`, r5_decode.py:375 and :527-537). It is not claimed to be identical.
- The canvas is close to the **skel noise kind with t = 1** (r5_train.make_batch:82-121: literals, EOS and the PAD tail visible, value tokens masked, tail slack drawn from U{0..32}). It differs only in the few forced value positions, exactly as S2 does. It is in distribution for `r5_diff8_s4000`, so the fill weights are reused **as is** and are not fine-tuned. That keeps M1 and M2 the same diffusion network.
- Dev knob, pre-registered: tail ∈ {0, 8} PADs. Both lie inside the trained slack support.
- copy+range constraints apply through the edge mask:
  - copy slots: word-boundary query spans of exactly width w (`R4.copy_spans`);
  - range slots: `RangeDFA` with schema bounds;
  - enum slots: listed values;
  - email: `str_free` (format), as in the AR.

### 2.6 What is trained (M2 and M2-ptr)

- **Trunk:** frozen `r5_diff8_s4000`. No trunk step is added.
- **Feature cache, `r6_feats.py`:** one no-grad prompt forward per row (`model.hidden`, causal, exit_depth 8, MPS, B 8).
  - Rows: `common.build_examples(split, tok)` + `r3_common.add_seg(rows, tok)` (r3_common.py:47) for train_r3 (8,728; via `load_split`, which accepts it), `cache/r5_aug.pt` (8,447), dev (256), heldout_clean and heldout_fresh (300 each). This is how r5e_primary builds rows. `load_split` raises ValueError for heldout_fresh (r3_common.py:84-111), so it is not used for those splits.
  - Store h_last per row (fp16), the query-token states per row (fp16, about 1.6 GB), and the 6 per-env anchor sets.
  - test_r6 check 12 bounds the MPS-batched vs CPU-kvcache difference of these states.
- **Targets** per row, from `grammar_for(tools).segment_tokens(calls)` (r3_common.py:43-53):
  - n_calls;
  - tool labels (5);
  - optional-key labels for the gold tools;
  - M2: width per gold slot = run length of its uid in `tags`. This is identical to the r5 seg widths, because values are tokenized in isolation;
  - M2-ptr: the value positives of §3.5.
- **Loss** = CE(ncalls) + mean BCE(tools) + mean BCE(optional keys of gold tools) + mean CE(width over gold slots) for M2. M2-ptr uses the pointer loss of §3.5 in place of the width term.
- **Sampling** is the r5 mix: refusal kinds ×2, parallel ×1.5, a call row swapped for an r5_aug variant with p .35 (r5_train.py:437).
- **Optimizer:** AdamW lr 1e-3, wd 0.01, B 256, 3000 steps on CPU. Save checkpoints at 1000, 2000 and 3000.
- **Selection** is by the round-6 rule (§5.2): mean exact over heldout_clean + heldout_fresh, ties to the earlier checkpoint. For M2 the candidates are {1000, 2000, 3000} × tail {0, 8}; for M2-ptr they are {1000, 2000, 3000}. dev256 loss is logged but never used for selection: it is in-template (dev64 value-slot exact 0.980 vs hc64 0.623, progress.log:1888-1911), and all 256 dev rows are in r2_ar8's training set.
- **Param delta:** M2 adds +733,715 to the 52,154,848 trunk, for **52,888,563 (+1.41% vs AR)**. LenHead is not used by M2. M2P uses both heads at decode (structure and widths from M2, values from M2-ptr): 52,154,848 + 733,715 + 856,579 = 53,745,142 (+3.05%). It is a contrast arm, not a candidate model.

---

## 3. Model 3 and the comparator AR6

### 3.1 One forward (M3)

- `h_all = model.hidden([BOS]+prompt_ids, causal, exit_depth=8)`. At inference this is the same `prefill_states` (§2.1); a KV cache is not needed, but the shared code path keeps it.
- No block, no MASK, no decoding loop. **Decode forwards per row = 0**, beyond the prefill every arm already pays.

### 3.2 Outputs (M3; M2-ptr uses the same value decode)

- **Structure:** SchemaHead with the decode of §2.3. Pruning comes from the AR language only, never from M3's candidates.
- **Values, per slot (t, k) of the decoded structure, argmax over that slot's candidate list C(t, k).** If C(t, k) is empty, the row renders as a failed call.

| Slot kind | Candidates | Score |
|---|---|---|
| enum (19 args) | `R4._literal_values(schema)` (constrained.py:250) | (W_enum z)·a_v |
| free string, including email | every occurrence of every `R4.copy_spans(query, tok, vocab, 16, trim_punct=True)` text (r4_decode.py:133). This is the same span set the AR and M1/M2 copy slots allow, except that AR/M1/M2 treat email as `str_free`. | span score at its first/last prompt tokens; max over occurrences |
| integer / number | numbers mentioned in the query: matches of `R4._NUM_RE` and the number words of `R4._WORD_RE` (r4_decode.py:156-176, i.e. `query_numbers(words=True)`) kept iff `R4.in_range(v, schema)` (r4_decode.py:198) | span score over the surface tokens; max over occurrences |

- `copy_spans_pos(query)` mirrors `R4.copy_spans` but keeps char offsets. Self-check: its text set equals `R4.copy_spans`'s.
- Query char offsets map to prompt token indices through `token_spans` (§2.1).

### 3.3 Rendering to the exact scored JSON

- `calls = [{"name": t, "arguments": {k: value for k in schema order if k ∈ K_t}} for t in tool-list order]`. Values are:
  - the copy-span text, verbatim;
  - the schema's enum value;
  - for numbers, `int(v)` if the schema type is integer or v is integral, else `float(v)`.
- `text = D.TOOL_CALL_START + D.compact(calls) + D.TOOL_CALL_END`, and `resp = tok.encode(text)`.
- Score with `score(rows, [(resp, tok.encode(text + D.IM_END) + [EOS_ID])], tok, 56)`. This is the diffusion convention of r5e_primary.py:82. The same length cap of 56 applies to every arm (§5.1 caps gold at 54).
- Run `R4.violations(text, tools, query, opts, tok)` as for every arm. It should be 0 by construction; assert it.

### 3.4 Non-verbatim values: accepted ceiling (measured, data only)

A call row is reachable when every gold value is an enum value, a casefold-equal copy span, or a query number in range. Scratch check (no model):

| Set | Call rows reachable | Missing |
|---|---|---|
| heldout_fresh2, words=True | 172/186 | 11 strings (dictated email, phone with "plus", names given in parts), 3 numbers ("two hours"→120, "half a liter"→500) |
| heldout_fresh2, words=False | 168/186 | — |
| heldout_clean | 186/186 | — |
| heldout_fresh, words=True | 173/186 | — |
| train_r3 | 7,323/7,387 | 64/5,416 strings |

- **M3 ceiling on fresh2** = (172 + 114)/300 = **0.953**. The AR copy+range ceiling is 292/300 = 0.973 (r5c_checkgold).
- M3 is **not** given a normaliser for e-mail, phone or unit words. That limit is part of "fully NAR with pointers", and it is reported as is.
- The same ceilings are measured on fresh3 as part of its freeze (§5.1). They go into the selection rule and the prereg.
- Training slots whose gold is not in C(t, k) are skipped in the value loss (1.2% of train strings). Count them in the log and assert the share is < 3%.

### 3.5 Training (M3)

- **Init:** `ckpt/r2_ar8.pt`, the same init lineage as M1 (M1 = r2_ar8 → r3 → r5). Load with `common.load_model("zero_masked", dev, ckpt)` (common.py:43).
- **Trained:** all ladder parameters (`diffusion.ladder_parameters(model, 8)`, the same 52,154,848) plus SchemaHead.
- **Save** as `{state_dict: ladder only, schema_head, args, step, round: 6}`. A head inside state_dict trips `assert not unexpected` (common.py:50). Load it the way `load_r3` loads `len_head` (r3_common.py:149).
- **Loss** = CE(ncalls) + mean BCE(tools) + mean BCE(optional keys of gold tools) + mean over reachable gold slots of −log Σ_{positive candidates} softmax.
  - A positive is a candidate equal to the gold value: casefold for strings (the scorer casefolds), float equality for numbers.
  - All teacher-forced on gold structure.
- **Data and sampling** as M2 (§2.6): train_r3 + r5_aug, p_aug .35, refusal ×2, parallel ×1.5.
- **Optimizer** = the r5 phase-1 recipe (r5_train.py): AdamW (0.9, 0.95), wd 0, trunk lr 1e-4, heads ×10, warmup 200, cosine to 10%, clip 1.0, B 8, `torch.set_num_threads(4)`, `mps.empty_cache` every 10 steps.
- **Steps:** 4000. Save checkpoints at 2000, 3000 and 4000.
- **Pre-registered extension:** if hc+hf mean exact at s4000 exceeds s3000 by > 0.02, **rerun from r2_ar8** with steps = 8000, the same warmup and a cosine over the 8000-step horizon, saving checkpoints every 1000. Selection is then among that run's {2000, …, 8000} only. The 4000-step run is kept only as a logged curve.
- Every 500 steps, log dev256 + hc + hf with the real decoder (pure head decode, batched on MPS). These are monitoring only; selection uses the saved checkpoints.
- **Param delta:** +856,579 = **53,011,427 (+1.64% vs AR)**.

### 3.6 AR6: the data- and budget-matched AR comparator

- **Why:** r2_ar8 never saw `cache/r5_aug.pt`, the value-substitution augmentation built to fix exactly the copy/value generalisation under test. Its trunk budget (2,000 steps) also differs from M3's (r2_ar8 + 4,000). Without AR6, an M3 PASS could come from r5_aug rather than from the structured representation.
- **Recipe:** `r6_train_ar6.py`. Init `ckpt/r2_ar8.pt`. Next-token CE on the canonical target (the AR branch of r2_train.py), L 56. Data, sampler, optimizer, B, warmup, cosine, clip, threads, steps (4000), checkpoints {2000, 3000, 4000}, LR pilot and extension rule are all **identical to M3** (§3.5). The sampler code is shared with r6_train_m3.
- **Decode:** `r4_constrained_ar.py --ckpt ckpt/r6_ar6_sNNNN.pt --cfg copy_range` (it already takes any ckpt).
- **Selection:** the same hc+hf mean exact rule, ties to the earlier checkpoint.
- AR6 is the comparator for H6a, H6b and H6c. r2_ar8 is reported on every table for continuity with r4/r5.

---

## 4. Fairness

Checkpoint `args` read for this table: r2_ar8 = 2000 AR steps; r3_diff8_s12000 = r2_ar8 + 12000; r5_diff8_s2000 = +2000 with p_aug .35; r5_diff8_s4000 = r5_diff8_s2000 + 2000 at lr 5e-5 with **p_aug 0.0**.

| | AR6 | r2_ar8 | M1 | M2 / M2-ptr | M3 |
|---|---|---|---|---|---|
| Trunk | Needle-3 8-layer ladder {0,4,6,9,11,14,16,19}, 52,154,848 | same | same | same | same |
| Init lineage | r2_ar8 → +4000 AR (≤ 8000 on rerun) | needle3 → AR 2000 | r2_ar8 → +16,000 diffusion | = M1, frozen | r2_ar8 → +4000 (≤ 8000 on rerun) |
| Total params | 52,154,848 | 52,154,848 | 52,386,144 (+0.44%) | 52,888,563 (+1.41%) / 53,011,427 | 53,011,427 (+1.64%) |
| Train data | train 8,984 (r2_ar8, includes the 256 dev rows) → train_r3 8,728 + r5_aug, p_aug .35 on all 4000 steps | train 8,984 (includes dev) | train_r3 8,728; **r5_aug only on 2,000 of 16,000 diffusion steps** | trunk = M1; heads: train_r3 + r5_aug, p_aug .35 | train_r3 + r5_aug, p_aug .35 on all steps |
| Trunk optimizer steps | 6,000 (≤ 10,000) | 2,000 | 18,000 | 18,000 (inherited) + 0 | 6,000 (≤ 10,000) |
| Value language | copy + range (`RowConstraints`); email `str_free` | same | copy + range (Grammar4 contig); email `str_free` | M2: same as M1. M2-ptr: as M3 | copy spans (email too), enum lists, numbers = query numbers in range |
| Selection | hc+hf exact over {2k,3k,4k} | fixed | fixed (r5 configs) | hc+hf exact over {1k,2k,3k} (× tail {0,8} for M2) | hc+hf exact over {2k,3k,4k} |
| Scorer | `evaluate.score`, cap 56 | same | same | same | same |

- **Parameters.** Every candidate model is within +2% of the AR trunk. 28.3M of the 52.2M are sparse engram tables, which every arm shares. M2P (+3.05%) is a contrast arm, not a candidate.
- **Steps per token.** Every step is B = 8 prompts (prompt-dominated, median 581 tokens), so steps are comparable units.
- **Data and budget.** AR6 and M3 match exactly: init, data, sampler, optimizer and steps. M1 saw r5_aug less, which is part of the "as is" replication; M2 inherits M1's trunk and adds heads trained with r5_aug.
- **The value language differs in both directions for M3.** M3 loses rows whose value needs normalisation ("two hours" → 120, dictated emails). Unlike the AR it can copy an email span verbatim. And it can never invent an in-range number the query does not contain, which the AR can do on 'invalid' rows. §2.3 removes that last effect from M3's *structure*, but not from its values. Two pre-registered secondaries bound it:
  1. M3 against AR6 `copy_appear` (the same number prior; r2_ar8 fresh2 reference: eval_r4e_car_fresh2_copy_appear_SNone.json);
  2. H6b recomputed without the 'invalid' category (fresh2: 18 rows; AR copy_range got 2/18 there, eval_r5p_car_fresh2_copy_range_SNone.json).
- **M2-lang (secondary).** M2 decoded with M3's value language: Grammar4 with `num_mode="appear", num_words=True` (r4_decode.py:41, 114-115; the same `query_numbers` function M3 uses), and email as a copy slot. Email becomes a copy slot by dropping `"format"` from a grammar-only copy of the schema; the prompt stays unchanged. M2-lang vs M2P is then the language-matched diffusion-vs-pointer contrast.

---

## 5. Evaluation protocol

### 5.1 New test set heldout_fresh3 (300 hand-written rows), frozen FIRST

Copy `heldout_fresh2_src.py` → `heldout_fresh3_src.py` (new scenarios, phrasings and free-string values, written by hand) and `build_heldout_fresh2.py` → `build_heldout_fresh3.py`. Changes:

- **REFS** (line 44-45) gain `heldout_fresh2.jsonl`. So do the `ref_vals` loop (line 233) and the source docstring's exclusion list.
- **Output:** `OUT = data_dl/diffsan/heldout_fresh3.jsonl`, `CACHE = cache/heldout_fresh3.pt`. The builder deletes the cache on every rewrite, as now.
- **Exact quotas, matched to fresh2 (counted from heldout_fresh2.jsonl `meta` and `value_not_in_query_detail`); the builder asserts each one:**
  - MIX per env: positive 28, parallel 3, missing 6, irrelevant 5, negation 5, invalid 3;
  - 2-call rows: exactly 3 per env (the parallel rows);
  - number_not_in_query rows (number words/units): smart_home 2, media_player 1, kitchen_appliance 2, data_capture 2, productivity 0, wearable 0;
  - string value_not_in_query rows: data_capture 13 (normalized 11, case 2), all other envs 0;
  - rows with an email value: data_capture 6, all other envs 0.
- **Length cap:** assert `len(target_ids) ≤ 54` for every row, the maximum on fresh, fresh2 and clean. So no arm is truncated by the AR's `--max-new 56` (r4_constrained_ar.py:333).
- **Value novelty:** **reject** any row whose free-string gold value (not enum) appears, casefolded, in the train or r5_aug value pools or in any earlier heldout's gold values. A reported match is not enough.
- **Validation:** all of build_heldout_fresh2's steps 1-8 unchanged (schema equality with `needle.environments`, jsonschema + env function, grounding, wb checks, exact mix, no duplicates or REFS overlap).
- **common.py:** add one `elif split == "heldout_fresh3"` branch to `build_examples` (common.py:66-106) with key "gold_calls". This is a code change to a file the AR and M1 runners import, so hash common.py and data.py this time (r5 did not).
- **Unseen-phrasing audit** (data only):
  - `r5c_overlap.sh` adapted with fresh2 as an extra reference (r3a_overlap vs train + gold_env_suite; r4c_overlap vs hc, hf, fresh2, teacher_synth_env).
  - Every row must have 0 exact and 0 masked-template matches and a nearest difflib ratio < 0.8 against every reference.
  - `r6_ngram.py` (new, ports the protocol reader's check): the mean share of query word 3-grams seen in same-env train must be ≤ 0.11 (fresh2 0.109). Report 2-, 3- and 4-gram shares and words per query.
  - Record per-row best difflib ratio and 3-gram share for the tercile secondary (§5.5).
- **Order, fixed:**
  1. Author rows. Run the validation, quotas, length cap, value novelty and the overlap/n-gram audits. Rewrites are allowed **only in this step**.
  2. Measure the gold-language ceilings. These are measurements only, and **nothing is edited after them**:
     - `r4_constrained_ar.py --check-gold --split heldout_fresh3 --cfg copy_range` (AR/M1/M2 language);
     - `r6_eval.py --reach --split heldout_fresh3` (M3 language, §3.4). `--reach` loads no model and is explicitly exempt from the fresh3 guard (§5.2 step 4).
  3. `chmod 444` the jsonl and src. Write the sha256s and both ceilings into `r6_selection_rule.md`.
- All of this happens **before any round-6 model is trained or any round-6 dev output is produced**. The author has seen the fresh2 failure anatomy, and M3's candidate design came from fresh2 misses. The fixed quotas and the freeze-before-training order are the guards against that knowledge steering the set.
- Until the prereg exists, log only `[r6:C]` lines about fresh3. The fresh2 jsonl was left rw; the hash was the only guard.

### 5.2 Selection (dev only) and pre-registration

1. **`r6_selection_rule.md`**, written and chmod 444 **after the fresh3 freeze and before any training.** It fixes:
   - the fresh3 hashes and ceilings (§5.1);
   - **one criterion for every trained arm:** mean exact over heldout_clean + heldout_fresh (both already seen dev sets), ties to the earlier checkpoint, then the smaller tail;
   - candidates: AR6 and M3 {2000, 3000, 4000}, or {2000, …, 8000} after a rerun; M2 {1000, 2000, 3000} × tail {0, 8}; M2-ptr {1000, 2000, 3000};
   - the extension rule (§3.5), applied to AR6 and M3 independently;
   - the LR pilot rule (§6.4 item 4), applied to AR6 and M3 independently;
   - M1 fixed to the r5 configs `S1` and `S2_rr4-align-l2-smix-fa`, with no re-selection; r2_ar8 fixed;
   - heldout_fresh2 is **never** used for selection.
2. **Equivalence check before the prereg:** `r6_eval.py --arms m1` on heldout_fresh must reproduce, 300/300 for S1 and S2, the round-5 texts of `r5_diff8_s4000` on heldout_fresh: the r5_dev / r5e_primary outputs that r5e_verify.out compared. Confirm the file's `ckpt` field before using it, because the `eval_r5_r5b_final_*` files may come from another checkpoint.
3. **`r6_prereg.md`**, written and chmod 444 before any model touches fresh3. It contains:
   - sha256 of the fresh3 jsonl + src (repeating the selection rule), the ckpts `r2_ar8.pt` (6aa660d0…), `r5_diff8_s4000.pt` (c6d4441e…), the selected `r6_ar6_sNNNN.pt`, `r6_m2_heads_sNNNN.pt`, `r6_m2ptr_sNNNN.pt` and `r6_m3_sNNNN.pt`;
   - sha256 of the code: `r6_*.py`, common.py, data.py, evaluate.py, constrained.py, r4_decode.py, r5_decode.py, r3_common.py, r4_constraints.py, r4_constrained_ar.py, r5e_primary.py, r5e_primary_stats.py, r4e_stats.py, r4e_report.py, r5_bench.py, kvcache.py, diffusion.py, engine_timing.json;
   - the selected configs, the bars and H6a-d, the three-way rule, the decision table, both language ceilings, the M3 no-candidate-pruning rule (§2.3), the run order, the secondaries list (each with its bar if the decision table uses it), and the expected outcomes.
4. **Guard:** for split `heldout_fresh3`, `r6_eval.py` asserts that `r6_prereg.md` exists and is not writable (`not os.access(p, os.W_OK)`). The one exception is `--reach`, which is data only and runs no model.

### 5.3 Run order on fresh3 (CPU, as in r5)

1. Comparators: `r4_constrained_ar.py --split heldout_fresh3 --cfg copy_range --threads 1`, once with `--ckpt ckpt/r6_ar6_sNNNN.pt --tag r6p_ar6_fresh3` and once with `--ckpt ckpt/r2_ar8.pt --tag r6p_car_fresh3`.
2. M1 reference: `r5e_primary.py --ckpt ckpt/r5_diff8_s4000.pt --split heldout_fresh3 --configs S1,S2_rr4-align-l2-smix-fa --threads 4 --tag r6p_m1_fresh3 --ar-ref <ar6 json>`.
3. M2 and M3: `r6_eval.py --split heldout_fresh3 --arms m2,m3 --threads 4 --tag r6p --ar-ref <ar6 json>`.
4. Stats:
   - `r5e_primary_stats.py --ar <ar6> --diff M2=<m2> --diff M3=<m3> --prereg r6_prereg.md --out r6_primary.json`. Holm family = {M2, M3}. Then chmod 444 `r6_primary.json`.
   - Continuity: the same call with `--ar <r2_ar8>`, `--out r6_primary_vs_r2.json`.
   - M1 reference: a separate call with `--out r6_m1_ref.json`.
5. Only then the H6c arms and secondaries (§5.4, §5.5) and speed (§5.6). `r6_report.py` applies the three-way rule and the decision table mechanically, using `r4e_stats.paired` on the per-row vectors.

### 5.4 Oracle-structure (OS) ablations and the factorial

- **OS subset:** call rows whose gold block is in the Grammar4 copy+range language: `g.target_block(calls)` succeeds and the gold path is recovered by Viterbi on oracle logits, following the recipe in the decode brief (178/186 on fresh2). The same subset is used for every arm. H6c-4 uses the subset ∩ M3-reachable rows; M3|OS on the full subset is a secondary.
- **OS arms:**

| Arm | What it does |
|---|---|
| **AR6\|OS**, r2_ar8\|OS | AR decode with a reduced grammar: tools = gold tools only, properties restricted to the gold keys, all marked required, max_calls = n_gold. Build `GInfo(NFA(CD.get_grammar(reduced, …, merges=True)))` + `RowConstraints(reduced, …)` exactly as `cn_of` does (r4_constrained_ar.py:357-372), on the **unchanged prompt**. `allowed` is wrapped to (a) mask the refusal token (`[]` = id 3331, the second of `REFUSAL_IDS`) and (b) mask every token that closes the call list (the list-closing `]`-bearing tokens, `TOOL_CALL_END`, EOS) while fewer than n_gold calls have been emitted. Each mask applies whenever another token remains allowed. So the AR cannot close early on 2-call rows. |
| **M1\|OS** | M1's plan forward on an all-MASK canvas with **L = L_head only**. A gold block that does not fit is scored wrong. Viterbi runs under `sm = R5.struct_edge_mask(g, gold_path)` broadcast to every position: `em = sm[None].expand(P, -1)`. `struct_edge_mask` returns an (E,) mask (r5_decode.py:256-271), but `Grammar.viterbi` indexes `edge_mask[p]` (constrained.py:520-522), as `_open_branch` does row by row (r5_decode.py:420-433). Widths are free and chosen by the same marginals. This is S1 with the structure fixed. |
| **M1\|OSW** | M1's plan forward on an all-MASK canvas of L = len(gold block) + 1. Viterbi runs under the per-position pin `em[p] = R5.pin_row(g, gold_path, p)` (r5_decode.py:274), so structure and widths are gold and only the value tokens are chosen. It is paired with M2\|OSW; the difference is that M2's canvas shows the literals. |
| **M2\|OS** | gold structure → width head → fill (§2.5) |
| **M2\|OSW** | gold structure + gold widths → fill. This is the skel t = 1 ceiling; the gap M2\|OS − M2\|OSW is the width-head cost. |
| **M2P\|OS** | gold structure → M2-ptr pointer values |
| **M3\|OS** | gold structure → M3 pointer values |

- **Factorial (secondary).** Structure source {M1-S1 plan (parsed from its output text), M2 heads, M2-ptr heads, M3 heads, gold} × value filler {diffusion fill (M2 width head + §2.5), frozen-trunk pointer (M2-ptr), tuned-trunk pointer (M3)}: 15 cells on all 300 rows (gold structure: call rows of the OS subset). Each pointer filler reads the prefill of its own trunk. The cells M2-heads × fill = M2, M2-heads × M2-ptr = M2P and M3-heads × M3-pointer = M3 are the named arms. "M3 heads × diffusion fill" is the cross arm of the decision table.
- **Language secondaries:** M2-lang (§4); M3-pruned vs AR6 `copy_appear` and AR6 `copy_range+vr` (§2.3); H6b without the 'invalid' category (§4).
- **Decomposition per arm:**
  - first-failing stage counts (`r4e_report.stage`), refusal decisions (`r4e_report.decisions`), struct_acc, value accuracy given struct_ok, `r5_dev.str_anatomy` (truncated / longer / other);
  - the excess call-row errors over AR6, split into structural and value parts, as in the decode brief §7.

### 5.5 Other secondaries (cannot change the verdict)

- Call-row and refusal-row exact, and their ratio to AR6.
- Two-call rows.
- value_not_in_query rows.
- Terciles of fresh3 by r3a best_ratio: model/AR6 ratio per tercile. Prediction: the M1 ratio is lowest on the least train-like tercile, as on fresh2. If the heads close the gap, M2/M3 should flatten that slope.
- **heldout_fresh2** (labelled **SEEN**: it was used as the round-5 test, but never for training or selection): all arms, the same tables.

### 5.6 Speed (H6d)

- **Accounting:** decode forwards per row excludes the prefill, which is identical for every arm. M2 uses one forward on rows with value slots and 0 otherwise; M3 uses 0.
- **Engine cost:** `r5_bench.engine_costs` over `fwd_shapes` (t1b/cpu C_ms from engine_timing.json; M2 also gets the full-logits variants ms_fl8 / ms_fl20; M3's `fwd_shapes` = [], so its cost is 0, plus the measured head time).
- **Measured latency, `r6_bench.py`:**
  - It reuses `r5_bench.main` and only patches two things: `r5_bench.prompt_prefill` is replaced by the `prefill_states` variant, which sets `cache.h_all`; and the `DiffArm` subclass `R6Arm.decode` passes `cache.h_all` to the factory before calling `DiffArm.decode`.
  - The M2 factory follows the plug-in protocol (requests/update; one request of the skeleton canvas). The M3 factory has no requests.
  - Protocol as r5: 64 rows (idx = i·300//64), cpu1 / mps / cpu4, 5 reps with rotated arm order, median per row, ratio AR/model with bootstrap CI. The AR arm is AR6; AR6 and r2_ar8 have identical architecture and decode, so their per-row cost differs only through emitted length.
- **Claims:**
  - C1: M3 decode latency is below AR's on all three devices (CI lower bound of AR/M3 > 1).
  - C2: M2's is below AR's on cpu1.
  - Expected M2 engine ratio about 1.3× (≈ C(23) on about 60% of rows vs AR's 20.8 ms/row). That is stated, not a bar.

---

## 6. Implementation plan

### 6.1 New files (no existing file changes except the one `common.py` branch)

| File | Contents | Reuses |
|---|---|---|
| `heldout_fresh3_src.py`, `build_heldout_fresh3.py` | §5.1 | build_heldout_fresh2.py, as a copy |
| `r6_ngram.py` | n-gram containment audit (about 40 lines) | `r3a_overlap` pools |
| `r6_common.py` | `token_spans` (§2.1); `prefill_states`; `schema_anchors(tools, spans)` and `query_tokens(spans)`; `copy_spans_pos`, `number_cands`; `enum_structures(tools, admissible)`; `row_targets(row)` (n, tools, keys, widths, value positives); `SchemaHead(widths, values)`; `decode_structure`; `render_calls`; `load_r6(ckpt)`; the shared r5 sampler | data.py, r4_decode (copy_spans, query_numbers regexes, in_range, _literal_values), r3_common.grammar_for/add_seg, constrained.segment_tokens, r5_train sampling |
| `r6_feats.py` | frozen feature cache (h_last, query-token states, anchors) → `cache/r6_feats_<sha8>.pt` | `common.load_model`, `common.build_examples` + `add_seg`, `cache/r5_aug.pt` |
| `r6_train_heads.py` | M2 and M2-ptr head training (CPU) → `ckpt/r6_m2_heads_s*.pt`, `ckpt/r6_m2ptr_s*.pt` | r6_common |
| `r6_train_m3.py` | M3 joint training (MPS) → `ckpt/r6_m3_s*.pt` | r5_train optimizer and schedule code (copied), `diffusion.ladder_parameters` |
| `r6_train_ar6.py` | AR6 training (MPS) → `ckpt/r6_ar6_s*.pt`, saved in the r2_ar8 format so `r4_constrained_ar.py` loads it unchanged | r6_common sampler, the r2_train AR loss branch, r6_train_m3 optimizer code |
| `r6_decode.py` | `slot_widths`, `m2_skeleton`, `m2_fill`, `ptr_values`, OS/OSW variants (with the broadcast struct mask and `pin_row`), `ar_oracle_cn` (reduced grammar + refusal and early-close masks), M2-lang grammar | `R4.get_grammar4/skeleton_from_segs/target_block`, `R5.cached_forward/clamp_lp/fast_g/struct_edge_mask/pin_row`, `Grammar.forced_positions`, `R3._finish`, r4_constrained_ar (GInfo, NFA, CNFA, decode_row, RowConstraints) |
| `r6_eval.py` | runner for arms m1 (S1/S2 via R5, identical to r5e_primary), m2, m2p, m2ptr, m2lang, m3, m3pruned, os_*, osw_*, cross_*, ar_os; `--reach` (data only, guard-exempt); `--rows-file` or `--split`; fresh3 guard; writes `eval_r6_<tag>_<arm>.json` with the r5e_primary row fields, plus `struct_ok`, `structure`, `widths`, `forwards` | `evaluate.score`, `R4.violations`, `r4e_report.stage/decisions`, `r5_dev.str_anatomy/paired`, `common.append_result` |
| `r6_report.py` | decomposition, factorial, tercile and OS tables; the three-way rule and the decision table → `RESULTS_r6.md` tables | r4e_report, r4e_stats.paired |
| `r6_bench.py` | §5.6 | r5_bench |
| `test_r6.py` | assert-based self-checks (below) | — |

The primary stats need no new code: `r5e_primary_stats.py` takes any `--diff NAME=FILE` list and `--prereg`.

### 6.2 Self-checks in test_r6.py (run on train/dev only, before any training unless marked)

1. `prefill_states` h_last == `R5.prefill_row` h, bit-exact on CPU. `cache.last_logits` equals prefill_row's.
2. Spans and anchors: `token_spans` ids equal `tok.encode(prompt)` and `prompt_ids` for all 6 envs and 200 train rows (including non-ASCII queries). For every env, each anchor's token span overlaps its item's last char, and each pattern matches exactly once in its region. Anchor states are identical for two rows of the same env (tol 1e-5).
3. Structures: the gold structure of every train_r3, dev, hc, hf and fresh2 row is in `enum_structures` (dev subset after EMPTY pruning; report any pruned gold). Print the count per env.
4. Render round-trip: for all train_r3 + dev rows, `render_calls(gold structure, gold values)` gives `D.calls_match` True and passes `evaluate.score`'s target_ids assert.
5. M2 skeleton: with gold structure + gold widths, the committed literals equal `seg_ids` at the literal positions, the length equals `seg_len` (+ tail), and pinned Viterbi on oracle logits returns `seg_ids + [EOS]` (on all dev rows).
6. `slot_widths`: equals the candidate widths for copy and literal slots, and is a subset of 1..6 for range slots containing the width of every train gold number.
7. M3 candidates: the `copy_spans_pos` text set equals `R4.copy_spans`. Reach on fresh2 is 172/186 (words=True) and 168/186 (words=False), pinned to §3.4. M2-lang's appear set equals `number_cands` on dev rows.
8. AR|OS: with the reduced grammar, `gold_accepted` holds on at least 178/186 fresh2 call rows. On the 2-call rows, a forced-gold walk confirms that the early-close mask never removes the gold token and that no list-closing token is allowed after the first call.
9. Param counts: SchemaHead(M2) 733,715, SchemaHead(M2-ptr/M3) 856,579. The saved ckpt state_dict loads into `load_model` with no unexpected keys, for both M3 and AR6.
10. Equivalence (§5.2 step 2): the m1 arm in r6_eval reproduces the r5 heldout_fresh texts 300/300.
11. (after training) M3 and M2-ptr on 20 dev rows: `violations == []` for every output.
12. Feature parity: on 32 train rows, the h_last and query-token states stored by r6_feats (fp16, MPS-batched, right-padded) match CPU `prefill_states` with max abs diff < 3e-5 (the across-prompt std of h_last is about 6e-4, r3_common.py:105-110). Same for the anchors. (After head training:) the head's decoded structure and widths are identical from both sources on all 32 rows. If this fails, r6_feats is recomputed on CPU.
13. OS oracles: M1|OS with the broadcast mask, and M1|OSW with `pin_row`, on oracle logits (one-hot gold) return the gold block on all dev call rows.

### 6.3 Wall-clock on the M3 Max (48 GB; one MPS job at a time, since concurrent runs swap-thrashed in r2)

Measured in r5: pure train step 1.05 s at B 8 (PROBE lines); 1.63-1.84 s/step including the 100-step dev evals with the Viterbi decoder (progress.log:1887-1911); r5 fresh2 primary on CPU about 5 min for 300 rows × 2 configs; speed runs about 35 min.

| Step | Estimate |
|---|---|
| fresh3 authoring + validation + audits + ceilings + freeze | 2-3 h of agent time + ~10 min compute |
| test_r6 (checks 1-10, 12 part 1, 13) + equivalence | ~20 min |
| r6_feats (≈18.0k rows / 8 per batch × ~0.35 s forward-only; +query-token states) | ~15 min |
| r6_train_heads: M2 and M2-ptr (CPU, 3000 steps each) | ~20 min |
| LR pilots (300 steps each, AR6 and M3) | ~12 min |
| r6_train_m3: 4000 × ~1.1 s + 8 monitoring head-decode evals (~40 s each) | ~80 min (+~150 min if rerun at 8000) |
| r6_train_ar6: 4000 × ~1.1 s (AR loss, L 56; monitoring = loss only) | ~75 min (+~150 min if rerun at 8000) |
| dev selection: M2 6 configs × 600 rows CPU fill (~0.3 s/row); M2-ptr and M3 ≤ 3-7 ckpts batched head decode; AR6 3-7 ckpts × 600 rows constrained AR CPU (~1 s/row) | ~60 min (~100 min after reruns) |
| fresh3 primary (AR6, r2_ar8, M1, M2, M3, stats) | ~30 min |
| secondaries (OS/OSW arms incl. 2 AR\|OS, M2P, M2-ptr, M2-lang, M3-pruned, copy_appear, +vr, factorial, fresh2 seen, report) | ~70 min |
| r6_bench (2 runs × 3 devices) | ~45 min |
| **Total compute** | **≈ 7.3 h (≈ 13 h if both AR6 and M3 trigger the 8000-step rerun)**, plus authoring |

CPU head training and CPU dev evals may run while an MPS training job runs, at `--threads 4`, if swap stays below 8 GB. Otherwise everything is sequential.

### 6.4 Risks and fallbacks

1. **The frozen r5 h_last may not carry the structure decision.** That is an answer, not a bug: the H6c-2 row of the table. The cross arm "M3 heads × diffusion fill" separates "the trunk needs training" from "diffusion is the problem". There is no rescue fine-tune of M2, which would break the same-network contrast.
2. **The width head is the M2 bottleneck.** It now attends over the query tokens. Any remaining cost shows up as H6c-3w failing while H6c-3 holds, which the table attributes to the width decision, not to diffusion.
3. **Tokenization or anchor mismatch.** `encode_with_spans` is broken under sentencepiece 0.2.0 and is not used. `token_spans` is asserted in test_r6 check 2. On a mismatch the runner raises; it never guesses.
4. **Instability at lr 1e-4** (r5 grad norms were 9-47, clipped every step). Run a 300-step pilot for AR6 and for M3; if dev loss diverges, that arm uses 5e-5 (the r5 phase-3 lr). The rule is in the selection rule, so the change needs no new decision.
5. **Anchors are per-env constants**, so the "schema conditioning" acts as learned tool embeddings on these 6 toolsets. The test set uses the same toolsets, so it is valid here. Generalization to unseen tools is **not** claimed.
6. **The value language differs in both directions for M3** (§4). The ceiling is stated in the prereg (fresh2: 0.953 vs 0.973). No normaliser is added. The two language secondaries and M2-lang bound the effect.
7. **AR6 may be weaker than r2_ar8 on fresh3** (for example, if r5_aug hurts the AR). It stays the primary comparator, because that is what "same dataset" means. The r2_ar8 verdicts are printed next to it, and any disagreement is reported, not resolved after the fact.
8. **fresh3 is less train-like than fresh2**, so every arm drops. The verdict uses the ratio, and the tercile secondary shows the slope.
9. **Memory/swap at 48 GB** (16-22 GB swap seen in r5). One MPS job at a time, B 8, `empty_cache` every 10 steps, feature cache in fp16.
10. **Stale caches** (`cache/*.pt` is reused blindly, common.py:71). The builder deletes `cache/heldout_fresh3.pt`; r6_feats writes a new file name keyed by ckpt sha prefix.

**Left out on purpose:** fine-tuning M2's trunk; multi-round fills; normalisers for e-mail, phone or units; unseen-toolset tests. None of these is needed to answer RQ6.

---

## Review log (2026-11-25)

Each issue was checked against the code, the data or the checkpoints before it was accepted.

| # | Issue | Status | One-line reason / where fixed |
|---|---|---|---|
| 1 | `encode_with_spans` crashes under sentencepiece 0.2.0 | **fixed** | Reproduced (`'bytes' object has no attribute 'pieces'`). §2.1 `token_spans` uses `encode_as_immutable_proto` + b2c on `render_prompt`, in r6_common; test check 2. |
| 2 | M1\|OS passes an (E,) mask to Viterbi, which indexes `edge_mask[p]` | **fixed** | Confirmed (r5_decode.py:256-271, constrained.py:520-522). §5.4 broadcasts `sm[None].expand(P,-1)`; test check 13. |
| 3 | M2 selected by in-template dev256 loss | **fixed** | dev64 0.980 vs hc64 0.623 confirmed. All trained arms use hc+hf mean exact (§2.6, §5.2), which is cheaper to state uniformly than a struct-only proxy. |
| 4 | M3's candidate pruning acts as an `appear` prior vs copy_range | **fixed** | Valid. Pruning was removed from M3's primary (see 10). Secondaries added: M3 vs AR6 `copy_appear`, and H6b without 'invalid'. The fairness table now says the asymmetry runs both ways. |
| 5 | Fresh3 guard blocks `--reach` scheduled before the prereg | **fixed** | `--reach` is data only and explicitly guard-exempt (§5.1, §5.2 step 4). |
| 6 | `load_split` raises for heldout_fresh | **fixed** | Confirmed (r3_common.py:84-111). r6_feats uses `common.build_examples` + `add_seg` (§2.6). |
| 7 | The extension rule's "horizon recomputed" re-warms the LR | **fixed** | Option (b): rerun from r2_ar8 with an 8000 horizon and select only within that run (§3.5); the same rule applies to AR6. |
| 8 | M2's canvas is not "exactly" S2's round-2 canvas (`_force`) | **fixed** | Confirmed (r5_decode.py:438-447). Pre-registered: forced positions committed, as S2 does; "exactly" removed (§2.5). |
| 9 | MPS-batched training features vs CPU-kvcache test features | **fixed** | Test check 12: max abs diff < 3e-5 and identical decoded structure on 32 rows; fallback is CPU features. |
| 10 | M3 gets free refusals on missing/invalid numeric rows | **fixed** | Valid. §2.3: admissibility comes from the copy+range language only; an empty M3 candidate list renders a failed call. The pruned variant is a labelled secondary next to `copy_appear` / `copy_range+vr`. |
| 11 | The comparator is not trained on the same data or budget | **fixed** | Confirmed (r5_diff8_s4000 args: p_aug 0.0, init s2000; r5_diff8_s2000 p_aug .35). AR6 is added as the primary comparator (§3.6); r2_ar8 is kept for continuity; §4 states M1's real aug exposure. |
| 12 | "M2 vs M3 differ only in values" is false | **fixed** | Valid. Added M2-ptr (frozen r5 features, M3 head architecture) and M2P (M2 structure × M2-ptr values) as the clean contrast, and M2-lang for language matching. §0 reworded; M2 vs M3 is not used for attribution. |
| 13 | Diffusion blamed when the width head is the bottleneck | **fixed** | H6c-3 is now on M2\|OSW; H6c-3w (M2\|OS) gets its own table row, "width decision". The width head attends over query-token states; params 733,715. |
| 14 | No uncertainty rule for the decision table | **fixed** | §1 three-way rule (holds / fails / inconclusive) on paired bootstrap CIs. Explicit bars for the referenced secondaries. H6a/H6b stated as point verdicts with Holm p descriptive; the "tightest margin" claim removed. |
| 15 | OS oracles are unequal across arms | **fixed** | M1\|OS uses L = L_head only; M1\|OSW added (gold length and widths via `pin_row`); AR\|OS masks early close until n_gold calls; H6c-4 is on OS ∩ M3-reachable. |
| 16 | The fresh3 freeze order allows tuning the test set | **fixed** | §5.1: freeze, hash and ceilings come before any r6 training; exact per-env quotas counted from fresh2; rewrites only before the ceiling checks; reused free-string values are rejected. |
| 17 | Output length budgets differ across arms | **fixed** | The builder asserts `len(target_ids) ≤ 54`; every arm is scored with cap 56. |
| 18 | Selection is inconsistent (dev256 seen in training, unequal freedom, ambiguous extension) | **fixed** | One hc+hf criterion; candidates are listed per arm in §5.2 (3 ckpts each, plus M2's 2 tails); the extension is defined exactly (see 7). The cadence is fixed checkpoints, not every 500 steps: an AR6 decode of 600 rows per evaluation would cost about 10 min. |

No issue was rejected. Two fixes differ from the suggested ones: issue 3 (exact instead of a struct proxy, so one criterion covers every arm) and issue 18 (fixed checkpoints instead of a 500-step cadence, for cost).

## Decisions (2026-11-25)

- **D1 (user): the H6a/H6b comparator is the STRONGER of AR6 and r2_ar8 on heldout_fresh3.** Bar = 0.9 × max(exact(AR6), exact(r2_ar8)), both decoded with `r4_constrained_ar.py --cfg copy_range` and scored on all 300 rows. The stronger AR is the one with the higher exact; on a tie it is AR6. Its per-row vector is the `a_i` of the descriptive statistics (paired bootstrap, x_i = d_i − 0.9 a_i, Holm over {M2, M3}, McNemar), so `r5e_primary_stats.py --ar` gets the stronger AR's json. This supersedes, for H6a/H6b only, "Primary comparator: AR6" (§1), the last bullet of §3.6 ("AR6 is the comparator for H6a, H6b and H6c"), `--ar-ref <ar6 json>` and `r5e_primary_stats.py --ar <ar6>` in §5.3 steps 2-4 (read: the stronger AR's json), and §6.4 item 7; H6c and the OS arms keep AR6 (AR6|OS), and both ARs are still reported on every table. Recorded in r6_selection_rule.md and to be copied into r6_prereg.md.
- **Implementation notes after code review (2026-11-25; no bar, hypothesis or selection criterion changes).**
  - §5.3 steps 1-2 run as r6_eval's guarded `ar` and `m1` arms (`--ar-name ar6 | r2_ar8`; test_r6 check 24 proves them identical to `r4_constrained_ar.py` copy_range / copy_appear and to `r5e_primary.py`). The one remaining `r4_constrained_ar.py` run on fresh3 (copy_range+vr) goes through `r6_guarded.py`. The §5.2 step-4 guard accepts only a read-only file named `r6_prereg.md` holding the runbook's `## 6. sha256` block with the fresh3 hash.
  - struct_ok (§1): a row whose decoded structure (heads, or gold for OS arms) equals gold but whose values could not be rendered (empty M3 candidate list §3.2, no Viterbi path or width for M2) counts as struct_ok and not exact (`render_failed` in the row). Arms without a decoded structure (AR, M1) use `r4e_report.stage` as written.
  - r6_report gives H6a/H6b no verdict unless both AR files are loaded on the same rows, and stops when two arms of one H6c quantity cover different rows.
  - LR pilot (§6.4 item 4), proposed reading pending user confirmation in the prereg: hc+hf mean loss (AR CE for AR6, head loss for M3); diverged iff non-finite, or final > minimum of the pilot curve + 0.5.
