"""Round 3 shared code: segment-wise targets, splits, the length head, checkpoint I/O.

Design (see r3_train.py docstring and RESULTS/r3_eval_plan.md):
  * every diffusion target is the SEGMENT-WISE tokenization of the gold call (literals of the
    skeleton grammar tokenized as one string each, values tokenized in isolation:
    constrained.Grammar.segment_tokens with merges=False).  This is exactly the token sequence the
    skeleton decoder can produce (round 2 trained on the canonical tokenization, which differs on
    ~13% of train rows by SentencePiece merges like `":3`, and the skeleton grammar cannot emit
    those).  Decoded text is identical to the canonical target.
  * per-token flag `seg_isval`: True = the token belongs to an argument VALUE slot (masked in the
    skeleton-fill training examples), False = literal (markers, punctuation, tool name, keys).
  * block length = len(seg_ids) + 1 (EOS) + slack PADs; the LENGTH HEAD predicts len(seg_ids)+1
    from the final hidden state at the last prompt position (computed by the prefill anyway).
"""
from __future__ import annotations

import json
import os
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402
import constrained as CD  # noqa: E402
from common import load_model, build_examples, CACHE  # noqa: E402
from diffusion import log_progress  # noqa: E402

N_LEN = 128                       # length classes 0..127 (target tokens incl. EOS); longer = clipped
GRAMMAR_KW = dict(m_str=16, m_num=6, distinct=True, slot_pad=False, merges=False)
DEV_SEED, DEV_N = 20261016, 256
DEV_IDS = os.path.join(CACHE, "r3_dev_ids.json")


def log(msg, tag):
    print(log_progress(msg, tag=f"r3:{tag}"), flush=True)


def grammar_for(tools, tok, max_calls=2):
    return CD.get_grammar(tools, tok, max_calls=max_calls, **GRAMMAR_KW)


def add_seg(rows, tok, max_calls=2):
    """Adds seg_ids / seg_isval / seg_len (= len(seg_ids)+1 incl. EOS) to every row (in place).
    Rows whose calls cannot be segmented (non-schema keys, droidcall) fall back to the canonical
    target tokens with seg_ok=False (only their length is used, for the oracle-length decoder)."""
    n_bad = 0
    for r in rows:
        if "seg_ids" in r:
            continue
        try:
            g = grammar_for(r["tools"], tok, max(max_calls, len(r["calls"])))
            toks, tags, _ = g.segment_tokens(r["calls"])
            assert tok.decode(toks) == r["target"]
            r["seg_ids"], r["seg_isval"], r["seg_ok"] = toks, [t is not None for t in tags], True
        except Exception:                                    # noqa: BLE001
            n_bad += 1
            r["seg_ids"], r["seg_isval"], r["seg_ok"] = list(r["target_ids"]), [False] * len(r["target_ids"]), False
        r["seg_len"] = len(r["seg_ids"]) + 1
    return n_bad


def dev_ids(train_rows):
    if os.path.exists(DEV_IDS):
        return set(json.load(open(DEV_IDS)))
    rng = random.Random(DEV_SEED)
    ids = sorted(train_rows[i]["id"] for i in rng.sample(range(len(train_rows)), DEV_N))
    json.dump(ids, open(DEV_IDS, "w"))
    return set(ids)


def load_split(name, tok):
    """train_r3 (train minus the 256-row dev split) | dev | train | gold | gold_droidcall | heldout_clean.

    heldout_clean: common.build_examples('heldout_clean') (round 3 task A: 300 hand-written rows,
    data_dl/diffsan/heldout_clean.jsonl) when available, else the 111-row clean subset of gold_env_suite defined in
    round 2 task E (value-masked template not in train AND best difflib ratio < 0.8, r2e_overlap.json).
    Returns (rows, source_string)."""
    if name in ("train_r3", "dev", "train"):
        rows = build_examples("train", tok)
        if name == "train":
            return rows, "cache/train.pt"
        dv = dev_ids(rows)
        rows = [r for r in rows if (r["id"] in dv) == (name == "dev")]
        return rows, f"cache/train.pt {'dev' if name == 'dev' else 'minus dev'} ({DEV_IDS})"
    if name in ("gold", "gold_droidcall"):
        return build_examples(name, tok), f"cache/{name}.pt"
    if name == "heldout_clean":
        try:                                     # round 3 task A: common.build_examples('heldout_clean')
            return build_examples("heldout_clean", tok), "data_dl/diffsan/heldout_clean.jsonl (task A, via common.build_examples)"
        except ValueError:
            pass
        ov = {o["id"]: o for o in json.load(open(os.path.join(HERE, "r2e_overlap.json")))["rows"]}
        clean = {i for i, o in ov.items() if not o["masked_template_in_train"] and o["best_ratio"] < 0.8}
        rows = [r for r in build_examples("gold", tok) if r["id"] in clean]
        return rows, f"gold clean subset {len(rows)} rows (r2e_overlap.json criterion; cache/heldout_clean.pt absent)"
    raise ValueError(name)


class LenHead(nn.Module):
    """Length classifier on the final (post final_norm) hidden state of the last prompt position:
    LayerNorm -> Linear(d,256) -> GELU -> Linear(256, N_LEN).  The LayerNorm matters: that hidden
    state has norm ~0.14 (per-element ~0.004, across-prompt std ~0.0006; the tied unembedding has
    row norms ~666), so a bare linear head on it barely moves under Adam (pilot 1: len-ce 4.79 after
    50 steps).  The output bias is initialised to the log length marginal of the training targets
    (set_prior), so step 0 already predicts the marginal."""

    def __init__(self, d_model, n=N_LEN, hidden=256):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, hidden)
        self.out = nn.Linear(hidden, n)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def set_prior(self, lengths, smooth=0.5):
        cnt = torch.full((self.out.bias.numel(),), smooth)
        for l in lengths:
            cnt[min(int(l), cnt.numel() - 1)] += 1
        self.out.bias.copy_((cnt / cnt.sum()).log())

    def forward(self, h):
        return self.out(F.gelu(self.fc(self.norm(h.float()))))


def choose_len(len_logits, q=0.9, lo=5, hi=N_LEN - 1, margin=0):
    """Smallest length whose predicted CDF reaches q (+margin), clamped to [lo, hi]."""
    p = torch.softmax(len_logits.float(), -1)
    cdf = p.cumsum(-1)
    L = (cdf < q).sum(-1) + margin
    return L.clamp(lo, hi)


def mask_init_norm(model):
    with torch.no_grad():
        W = model.embedding.weight
        norms = W[284:].float().norm(dim=1)
        mean_dir = W[284:].float().mean(0)
        old = float(W[model.mask_id].norm())
        W[model.mask_id] = (mean_dir / mean_dir.norm() * norms.median()).to(W.dtype)
        return old, float(W[model.mask_id].norm())


def load_r3(ckpt, device, engram_mode="zero_masked"):
    """Model (common.load_model: needle3 base + the checkpoint's ladder tensors) + length head."""
    model = load_model(engram_mode, device, ckpt)
    lh = LenHead(model.config.d_model).to(device)
    sd = torch.load(ckpt, map_location="cpu")
    if "len_head" in sd:
        lh.load_state_dict(sd["len_head"])
    else:
        lh = None
    return model, lh.eval() if lh is not None else None, sd.get("args", {})
