"""Shared helpers for the Task D feasibility experiment (train / eval / speed).

Data: the training set is data_dl/diffsan/synth_env_prompts.jsonl (9000 template-generated
queries over the six needle environments, targets = `template_calls`, i.e. the generator's
own gold calls, NOT teacher labels: the teacher labelling of this pool was killed after 134
rows).  Queries that also occur verbatim in the gold set are dropped.  Eval = gold_env_suite
(192 rows, targets = env truth `gold_calls`).  Response format = call-only
`<tool_call>[...]</tool_call><|im_end|>` (no <think>), see RESULTS.md for why.
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data_dl", "diffsan")
CKPT = os.path.join(ROOT, "data_dl", "needle3", "checkpoints", "needle3.safetensors")
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results.jsonl")

import data as D  # noqa: E402
from diffusion import (DiffSAN, SANConfig, layout, build_attention_mask, shift_logits,  # noqa: E402
                       log_progress as _log, PAD_ID, EOS_ID, IM_END_ID)

CFG20 = {"vocab_size": 8192, "d_model": 768, "num_heads": 12, "num_kv_heads": 2, "num_layers": 20,
         "qk_head_dim": 48, "v_head_dim": 64, "max_seq_len": 8192, "pad_token_id": 0,
         "rope_theta": 100000.0, "engram_orders": [2, 3], "engram_heads": 0, "engram_slots": 18432,
         "engram_seed_heads": 0, "engram_layers": [3, 7, 11, 15, 19], "global_layers": [4, 9, 14, 19],
         "sliding_window": 1024, "ladder_widths": [], "mhc_lanes": 4, "qkv_conv_taps": 3,
         "out_vocab": 0, "attn_impl": "explicit"}


def log(msg):
    print(_log(msg, tag="taskD"), flush=True)


def load_model(engram_mode="hash_mask", device="cpu", ckpt=None):
    cfg = SANConfig.from_dict(CFG20)
    model = DiffSAN(cfg, engram_mode=engram_mode)
    model.load_safetensors(CKPT, strict=True)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd["state_dict"], strict=False)
        assert not unexpected, unexpected
    return model.to(device).eval()


def append_result(rec):
    rec = dict(rec, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ----------------------------------------------------------------------------- data
def _rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def build_examples(split, tok=None):
    """split: 'train' (synth env minus gold-query overlap) | 'gold' (gold_env_suite) | 'gold_droidcall'
    | 'heldout_clean' (round 3 clean held-out env set) | 'heldout_fresh' (round 4 fresh held-out set #2)
    | 'heldout_fresh2' (round 5 fresh held-out set #3)."""
    cache = os.path.join(CACHE, f"{split}.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    tok = tok or D.Tokenizer()
    if split == "train":
        gold = _rows(os.path.join(DATA, "gold_env_suite.jsonl"))
        gq = {r["query"].strip().lower() for r in gold}
        rows = [r for r in _rows(os.path.join(DATA, "synth_env_prompts.jsonl"))
                if r["query"].strip().lower() not in gq]
        key = "template_calls"
    elif split == "gold":
        rows = _rows(os.path.join(DATA, "gold_env_suite.jsonl"))
        key = "gold_calls"
    elif split == "gold_droidcall":
        rows = _rows(os.path.join(DATA, "gold_droidcall.jsonl"))
        key = "gold_calls"
    elif split == "heldout_clean":
        # round 3 task A: hand-written held-out env set (heldout_clean_src.py -> build_heldout_clean.py),
        # same row format / gold semantics as gold_env_suite, disjoint from train (r3a_overlap.py)
        rows = _rows(os.path.join(DATA, "heldout_clean.jsonl"))
        key = "gold_calls"
    elif split == "heldout_fresh":
        # round 4 task C: fresh hand-written held-out set #2 (heldout_fresh_src.py -> build_heldout_fresh.py),
        # same row format / gold semantics as heldout_clean, disjoint from train AND heldout_clean
        # (r3a_overlap.py / r4c_overlap.py); rows also carry `value_not_in_query` (gold value not a query
        # span), copied into the example dict.  Reserved for the round-4 pre-registered primary.
        rows = _rows(os.path.join(DATA, "heldout_fresh.jsonl"))
        key = "gold_calls"
    elif split == "heldout_fresh2":
        # round 5 task C: fresh hand-written held-out set #3 (heldout_fresh2_src.py -> build_heldout_fresh2.py),
        # same row format / gold semantics / value_not_in_query fields as heldout_fresh, disjoint from train,
        # teacher_synth_env, gold_env_suite, heldout_clean and heldout_fresh (r3a_overlap.py / r4c_overlap.py,
        # r5c_overlap.sh).  Reserved for the round-5 pre-registered primary.
        rows = _rows(os.path.join(DATA, "heldout_fresh2.jsonl"))
        key = "gold_calls"
    elif split == "heldout_fresh3":
        # round 6: fresh hand-written held-out set #4 (heldout_fresh3_src.py -> build_heldout_fresh3.py),
        # same format as heldout_fresh2; frozen before any round-6 training (r6_design.md 5.1).
        rows = _rows(os.path.join(DATA, "heldout_fresh3.jsonl"))
        key = "gold_calls"
    elif split == "heldout_fresh4":
        # round 7: fresh hand-written held-out set #5 (heldout_fresh4_src.py -> build_heldout_fresh4.py),
        # same format as heldout_fresh3 (which is used).
        rows = _rows(os.path.join(DATA, "heldout_fresh4.jsonl"))
        key = "gold_calls"
    else:
        raise ValueError(split)
    out = []
    for r in rows:
        prompt = D.render_prompt(r["tools"], r["query"], r.get("system"))
        target = D.render_target(r[key])
        out.append({"id": r["id"], "meta": r.get("meta", {}), "calls": r[key], "tools": r["tools"],
                    "prompt_ids": tok.encode(prompt), "target_ids": tok.encode(target),
                    "target": target, **({"value_not_in_query": r["value_not_in_query"],
                                          "value_not_in_query_detail": r["value_not_in_query_detail"]}
                                         if "value_not_in_query" in r else {})})
    torch.save(out, cache)
    return out


def collate(examples, L, device, with_target=True):
    p = [e["prompt_ids"] for e in examples]
    t = [e["target_ids"] for e in examples] if with_target else None
    ids, resp, valid, plen, trunc = layout(p, t, L, device=device)
    return ids, resp, valid, plen, trunc


def ar_loss(model, ids, resp, valid, exit_depth=None, return_stats=False):
    """Standard next-token CE on target+EOS (response positions that are not pad)."""
    attn = build_attention_mask(torch.zeros_like(resp), valid)       # causal + hide pad tail
    logits = model(ids, attn_mask=attn, exit_depth=exit_depth)
    pred = shift_logits(logits, True)
    tgt = resp & (ids != PAD_ID)
    ce = torch.nn.functional.cross_entropy(pred.reshape(-1, pred.size(-1)).float(), ids.reshape(-1),
                                           reduction="none").view_as(ids)
    loss = (ce * tgt).sum() / tgt.sum().clamp(min=1)
    if return_stats:
        with torch.no_grad():
            acc = ((pred.argmax(-1) == ids) & tgt).sum().float() / tgt.sum().clamp(min=1)
        return loss, {"tokens": int(tgt.sum()), "acc": float(acc)}
    return loss


@torch.no_grad()
def generate_ar_batched(model, prompt_ids, max_new, exit_depth=None, stop_ids=(IM_END_ID,), device=None):
    """Greedy AR, batched, no KV cache (full re-forward per step); row b writes position plen_b+t."""
    device = device or next(model.parameters()).device
    ids, resp, valid, plen, _ = layout(prompt_ids, None, max_new, device=device)
    B, T = ids.shape
    x = ids.clone()
    x[resp] = PAD_ID
    stops = set(stop_ids) | {EOS_ID, PAD_ID}
    done = torch.zeros(B, dtype=torch.bool, device=device)
    plen_d = plen.to(device)
    passes = 0
    for t in range(max_new):
        # validity: prompt + the t tokens generated so far
        cur_valid = (torch.arange(T, device=device)[None] < (plen_d + t)[:, None])
        attn = build_attention_mask(torch.zeros_like(resp), cur_valid)
        logits = model(x, attn_mask=attn, exit_depth=exit_depth)
        passes += 1
        pos = plen_d + t - 1
        tok = logits[torch.arange(B, device=device), pos].argmax(-1)
        for b in range(B):
            if done[b]:
                continue
            if int(tok[b]) in stops:
                done[b] = True
            else:
                x[b, plen_d[b] + t] = tok[b]
        if bool(done.all()):
            break
    out = []
    for b in range(B):
        seq = x[b, plen[b]:plen[b] + max_new].tolist()
        o = []
        for v in seq:
            if v in stops:
                break
            o.append(v)
        out.append(o)
    return out, passes
