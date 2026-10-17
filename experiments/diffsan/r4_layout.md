# Round 4 PAD-slot layout (task D, `r4_train.py`) — what `ckpt/r4_diff8_pad_s*.pt` was trained on

Written by task D before training, because `r4_decode.py` did not exist yet. A decoder that matches this layout
is in distribution for the checkpoints.

## Block layout (all three noise types: plan, skel, std)

```
<tool_call> [literal tokens] [slot 1: k1 value tokens + (W1-k1) PAD] [literal tokens] [slot 2 ...] ... </tool_call><|im_end|> EOS PAD*slack
```

**Literals** are the segment-wise tokenization: `constrained.Grammar.segment_tokens`, merges=False, i.e. the skeleton
grammar's literal pieces and the same tokens as round 3.

**Value slot widths** depend on the schema only:

| slot kind (`Grammar.slots[uid]["kind"]`) | width W |
|---|---|
| `number` (integer / number) | 6 (= grammar `m_num`) |
| `string` (free string, no enum/const) | 16 (= grammar `m_str`) |
| `literal` (enum / const / boolean) | `Grammar.slots[uid]["max_len"]`, the longest allowed value tokenized in isolation |

**Slot contents.** A value of k tokens (tokenized in isolation, as in `segment_tokens`) fills slot positions
0..k-1, and positions k..W-1 are PAD (id 0). A value is never empty (k >= 1).

**Compatibility check.** This layout is token-identical to
`constrained.skeleton_target(calls, tools, slot_len="max", m_str=16, m_num=6, merges=False)` and to the canvas that
`constrained.skeleton_from_path(..., slot_len="max")` builds, provided every slot is cut to exactly W positions.

- Checked on 256/256 dev rows: 0 mismatches.
- Every rendered block (+EOS) is accepted by `Grammar(..., slot_pad=True, merges=False)`.

**Dropped rows.** Training rows with a string value longer than 16 tokens cannot be rendered, and the grammar cannot
produce them either. They are dropped (count in the `[r4:train]` init log line).

**Tail after the call.** EOS, then `slack` trailing PADs, with slack ~ U{0..4} w.p. 0.5, else U{0..24}. This is the
same as round 3.

## Length head

Same architecture as `r3_common.LenHead`, stored under `len_head` in the checkpoint.

- **Target:** the PAD-slot block length including EOS, i.e. `len(literals) + sum(W) + 1`, clipped at 127. This is a
  function of the STRUCTURE alone (refusal / tools / key set): value lengths no longer enter.
- **Initialisation:** norm and fc come from the r3 head; the output layer is re-initialised to zero plus the log-prior
  of the new lengths.
- **Decoder use:** L_b = `r3_common.choose_len(len_logits, q)`, the same as round 3.

**Is the head still needed?**

- It sizes only the PLAN canvas.
- After the plan forward the structure is fixed, so the FILL canvas length follows deterministically. Rebuild it as
  literals + W per slot + EOS; no head is needed there.
- Without a head the plan would need a fixed or maximal canvas. Round 3 showed a fixed 56-token canvas collapses
  (0.18 vs 0.46), so keep the head for the plan.
- Analysis numbers are in the task D report.

## Recommended decoder (to match training)

1. **Plan.** `<tool_call>` + MASK*(L_b-1), with one forward.
   - Use the Viterbi / greedy path under `Grammar(slot_pad=True, merges=False, m_str=16, m_num=6)`, plus any value
     constraints.
   - Note: slot_pad's PAD self-loop is unbounded. A plan path may therefore put more than W positions in a slot, or
     put slack inside slots. Only the plan's literal tokens / structure are kept.
2. **Skeleton.** Each slot becomes exactly W MASK positions. Literals are pinned. Then EOS, then 0 trailing PADs.
   (Any number of trailing PADs is in distribution, but 0 is cheapest.)
   - Equivalently: `skeleton_from_path(slot_len="max")` with the slot length forced to W rather than
     `max(W, len(path slot))`.
3. **Fill.** Forwards on that canvas with the automaton pinned to the skeleton. Inside a slot the grammar allows
   value tokens and then only PAD. The model was trained to put the PAD boundary itself (skel noise, slot PADs
   masked and weighted 1.0).
   - Value tokens are therefore no longer frozen to the plan's length: k is decided in the fill.
4. **S=1** (plan only) is also in distribution. Its output is the plan path with PADs removed.

## Training settings (exact command in progress.log `[r4:train]` and `ckpt/r4_train.DONE`)

- **Init and steps:** init `ckpt/r3_diff8_s12000.pt`, 3000 steps (fewer if the 75-minute cap binds).
- **Optimiser:** lr 1e-4, 100 warmup steps, cosine down to 10%, batch 8.
- **Noise mix:** plan/skel/std = 0.4/0.4/0.2, skel t=1 w.p. 0.5.
- **Loss weights:** slot-PAD 1.0, tail-PAD 0.5, len-weight 0.25, len-lr-mult 10.
- **Attention:** fully bidirectional block attention (anneal 0), with the shift convention of round 3.

## Outcome (added after training, 2026-10-17 12:31)

**Training run.**
- The run hit the 75-minute cap at **step 2739**, not 3000. Wall time was 74.9 min.
- Speed was 0.93 s/step when measured early, then about 1.6 s/step. Other CPU jobs were running on the machine
  (load average 38).
- Checkpoints: `ckpt/r4_diff8_pad_s1000.pt`, `ckpt/r4_diff8_pad_s2000.pt` and `ckpt/r4_diff8_pad_s2739.pt` (final).
  There is **no s3000**.
- Status is in `ckpt/r4_train.DONE`.

**Is the head needed?**
- On the 256 dev rows, the gold PAD-slot length matches only the gold structure in 150/256 rows. On average 1.88
  structures share the gold length, out of about 53 candidate structures per row (up to 2 calls, distinct tools,
  optional-key subsets).
- So the head is in effect a structure classifier. Its accuracy on dev64 at s2739 is 0.984 (argmax) and its q=0.9
  coverage is 1.000.

**Dev sanity decode** (`r4_devdecode.py`, 256 dev rows, MPS, no copy/range constraints, head length):

| ckpt / decoder | S=1 | S=2 | S=4 | struct ok (S=2) | exact given struct (S=2) | wrong values (S=2) |
|---|---|---|---|---|---|---|
| r3_diff8_s12000, r3 decoder q.9 | 0.582 | 0.734 | 0.730 | 0.895 | 0.821 | 76 |
| r4 s2739, PAD-slot decoder q.9 (slot_pad grammar) | 0.570 | 0.699 | 0.695 | 0.797 | 0.877 | 25 |
| r4 s2739, PAD-slot **exact-length** decoder | 0.660 | **0.754** | **0.777** | **0.949** | 0.794 | 69 |

**Exact-length decoder.**
- The plan canvas length is the head's argmax length L*.
- It uses `r4_devdecode.BoundedGrammar(exact=True)`: every slot is exactly W positions, the block must end with EOS
  at position L*-1, and there are no trailing PADs. Only structures whose PAD-slot length is L* can be decoded.
- Rows where no structure has length L* would fall back to q=0.9 with the slot_pad grammar. None did: 0/256.

**Recommendation for the decoder:**
- **Use the exact-length plan.** With q=0.9 and the unbounded slot_pad grammar, the spare length lets the plan pick
  wrong structures: struct ok falls from 0.949 to 0.797.
- **Add the copy/range value constraints on top.** The values left wrong are mostly free strings; dev64 one-shot
  string slot exact match is 0.63.
