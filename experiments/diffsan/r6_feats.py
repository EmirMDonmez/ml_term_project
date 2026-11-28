"""Round 6 frozen feature cache (r6_design.md 2.6): ONE no-grad causal prompt forward per row of the frozen
trunk (default ckpt/r5_diff8_s4000.pt; model.hidden, exit_depth 8, right-padded batches) ->
  h_last (N, d), the query-token states (flat, q_off offsets), q_first per row, and the per-env
  schema anchor states (tool / key / enum anchors, r6_common.schema_anchors), taken from the first row of
  each env; anchor_maxdev = max |anchor state - env anchor state| over all rows (they are per-env constants).
Rows: r6_common.load_rows (common.build_examples + add_seg; r3 load_split for train_r3 / dev).
heldout_fresh3 is refused (no model touches it before the prereg).
Storage dtype is float32, not the design's fp16: r5_diff8_s4000 states reach |h| = 1.54, so fp16 rounding alone
is 4.7e-4 > the 3e-5 parity bar of test_r6 check 12 (MPS-batched fp32 vs CPU prefill: 2.3e-5).  ~3 GB in RAM.

usage: r6_feats.py [--ckpt ckpt/r5_diff8_s4000.pt] [--splits train_r3,r5_aug,dev,heldout_clean,heldout_fresh]
                   [--device mps] [--batch 8] [--limit N] [--dtype float32] [--out PATH] [--smoke]   (default out: cache/r6_feats_<sha8>.pt)
Use: F = Feats(torch.load(path)); f = F.row(row_id)  -> the r6_common.row_feats dict (fp32 tensors).
"""
import argparse
import os
import time

import torch

import data as D
import r6_common as C
from common import CACHE, load_model
from diffusion import BOS_ID, PAD_ID, build_attention_mask, log_progress

SPLITS = "train_r3,r5_aug,dev,heldout_clean,heldout_fresh"


@torch.no_grad()
def compute_feats(model, rows, tok, device, B=8, exit_depth=8, log=None, dtype=torch.float32):
    lays = [C.prompt_layout(r, tok) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt_ids"]))
    d = model.config.d_model
    h_last = torch.zeros(len(rows), d, dtype=dtype)
    q_parts = [None] * len(rows)
    anchors, maxdev = {}, 0.0
    t0 = time.time()
    for bi in range(0, len(order), B):
        idx = order[bi:bi + B]
        plen = [1 + len(rows[i]["prompt_ids"]) for i in idx]
        T = max(plen)
        ids = torch.full((len(idx), T), PAD_ID, dtype=torch.long)
        for b, i in enumerate(idx):
            ids[b, :plen[b]] = torch.tensor([BOS_ID] + list(rows[i]["prompt_ids"]))
        valid = torch.arange(T)[None] < torch.tensor(plen)[:, None]
        attn = build_attention_mask(torch.zeros(len(idx), T, dtype=torch.bool), valid).to(device)
        h = model.hidden(ids.to(device), attn_mask=attn, exit_depth=exit_depth).float().cpu()
        for b, i in enumerate(idx):
            lay = lays[i]
            f = C.row_feats(h[b, :plen[b]], lay)
            h_last[i] = f["h_last"].to(dtype)
            q_parts[i] = f["q"].to(dtype)
            env = lay["env"]
            if env not in anchors:
                keys = sorted(f["anchors"], key=str)
                anchors[env] = {"index": {k: n for n, k in enumerate(keys)},
                                "states": torch.stack([f["anchors"][k] for k in keys]).to(dtype)}
            else:
                A = anchors[env]
                maxdev = max(maxdev, max(float((f["anchors"][k] - A["states"][n].float()).abs().max())
                                         for k, n in A["index"].items()))
        if device.type == "mps" and (bi // B) % 10 == 0:
            torch.mps.empty_cache()
        if log and (bi // B) % 200 == 0:
            log(f"{bi + len(idx)}/{len(rows)} rows {time.time() - t0:.0f}s")
    q_len = torch.tensor([p.shape[0] for p in q_parts])
    return {"ids": [r["id"] for r in rows], "h_last": h_last, "q_states": torch.cat(q_parts),
            "q_off": torch.cat([torch.zeros(1, dtype=torch.long), q_len.cumsum(0)]),
            "q_first": torch.tensor([l["q_first"] for l in lays]), "env": [l["env"] for l in lays],
            "anchors": anchors, "anchor_maxdev": maxdev, "exit_depth": exit_depth}


class Feats:
    """Row access to a feature cache: Feats(cache).row(row_id) == r6_common.row_feats (fp32)."""

    def __init__(self, cache):
        self.c = cache
        self.at = {rid: n for n, rid in enumerate(cache["ids"])}

    def row(self, rid):
        c, n = self.c, self.at[rid]
        A = c["anchors"][c["env"][n]]
        st = A["states"].float()
        return {"h_last": c["h_last"][n].float(), "q": c["q_states"][c["q_off"][n]:c["q_off"][n + 1]].float(),
                "q_first": int(c["q_first"][n]), "anchors": {k: st[i] for k, i in A["index"].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/r5_diff8_s4000.pt")
    ap.add_argument("--engram-mode", default="zero_masked")
    ap.add_argument("--splits", default=SPLITS)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="rows per split (smoke runs)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke", action="store_true", help="print only (no progress.log lines); needs --out")
    a = ap.parse_args()
    assert not a.smoke or a.out, "--smoke runs write to a scratch --out, never the default cache"
    L = (lambda m: print(m, flush=True)) if a.smoke else (lambda m: print(log_progress(m, tag="r6:feats"), flush=True))  # noqa: E731
    splits = [s for s in a.splits.split(",") if s]
    assert "heldout_fresh3" not in splits, "no model runs on heldout_fresh3 before the prereg (r6_design 5.2)"
    tok = D.Tokenizer()
    dev = torch.device(a.device)
    model = load_model(a.engram_mode, dev, a.ckpt)
    rows, by_split = [], {}
    for s in splits:
        rs = C.load_rows(s, tok)
        rs = rs[:a.limit] if a.limit else rs
        by_split[s] = [r["id"] for r in rs]
        rows += rs
    seen, uniq = set(), []
    for r in rows:                            # dev rows are not in train_r3; ids are unique per split anyway
        if r["id"] not in seen:
            seen.add(r["id"]); uniq.append(r)
    sha = C.sha8(a.ckpt)
    out = a.out or os.path.join(CACHE, f"r6_feats_{sha}.pt")
    L(f"ckpt={a.ckpt} sha8={sha} splits={ {s: len(v) for s, v in by_split.items()} } rows={len(uniq)} "
      f"device={a.device} batch={a.batch} -> {out}")
    t0 = time.time()
    feats = compute_feats(model, uniq, tok, dev, a.batch, log=L, dtype=getattr(torch, a.dtype))
    feats.update({"ckpt": a.ckpt, "ckpt_sha8": sha, "splits": by_split, "device": a.device, "batch": a.batch})
    torch.save(feats, out)
    L(f"done {len(uniq)} rows in {time.time() - t0:.0f}s, q tokens {feats['q_states'].shape[0]}, "
      f"anchor_maxdev {feats['anchor_maxdev']:.2e}, envs {len(feats['anchors'])} -> {out}")


if __name__ == "__main__":
    main()
