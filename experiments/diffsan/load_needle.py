"""Load the official Needle 3 float checkpoint (HF Cactus-Compute/needle3, checkpoints/needle3.safetensors)
into the verified PyTorch SAN port (experiments/san/san_torch.py), optionally as an intelligence-ladder
sub-network (depth 2..20), plus tokenizer + the repo's prompt rendering.

    .venv-torch/bin/python experiments/diffsan/load_needle.py selftest      # mapping == san_torch.load_flax
    .venv-torch/bin/python experiments/diffsan/load_needle.py sanity [--depth 20] [--device mps]
    .venv-torch/bin/python experiments/diffsan/load_needle.py decode [--depth 20] [--device mps] [--query ...]
    .venv-torch/bin/python experiments/diffsan/load_needle.py time --device {mps,cpu} [--threads 2] [--depths 20,8]

Checkpoint facts (read from the file, not assumed):
  * 64 tensors, all float16 (NOT bf16): 121,019,861 params incl. a 6-tensor `confidence_head/*` (12.4k params)
    that the plain LM forward does not use; the LM itself is 121,007,xxx.
  * safetensors metadata `config` = TransformerConfig.from_saved input: vocab 8192, d 768, 20 layers, 12q/2kv heads,
    qk 48 / v 64, max_seq_len 8192, engram_layers (3,7,11,15,19), global_layers (4,9,14,19), sliding_window 1024,
    mhc_lanes 4, qkv_conv_taps 3, out_vocab 8192 (== vocab, so a no-op slice), kv_window 256 (engine-only),
    weight_bits "embedding=4,stack/mhc=4,default=2" (QAT target bits; the float master weights are what we load),
    ladder_depths [] (this final 'qapt' stage did NOT train the ladder; the ladder claim comes from the README).
  * Flax layout: Dense kernels (in,out); everything under stack/layers/block/* and stack/mhc_* is stacked on a
    leading layer axis (20); engrams_{s}/embedding is (6 tables, 18432 slots, 128).

Ladder / exit depth (architecture.py: _ladder_layer_order, ladder_layer_indices, ladder_config, Stack.__call__):
  depth D keeps layers sorted(order[:D]) with order = bisection order (0,19,9,14,4,6,11,16,2,7,12,17,...).
  In the Flax forward with exit_depth, skipped layers are identity and the mHC lane offsets of the kept layers
  are recomputed from their POSITION IN THE SUB-NETWORK (sub_pre_off/sub_post_off from cumsum of active),
  engram sites and global-attention flags follow the ORIGINAL layer ids. `ladder_config` does exactly this
  remap for a sliced checkpoint, and san_torch's MHCLayer(cfg, l) uses `l % mhc_lanes` for its lane, so
  building an SANConfig with num_layers=D, remapped engram/global layers and slicing the stacked params by the
  selected ids reproduces the Flax exit_depth=D sub-network.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
SAN_DIR = os.path.join(ROOT, "experiments", "san")
NEEDLE_REPO = os.path.join(ROOT, "needle")
DATA = os.path.join(ROOT, "data_dl", "needle3")
CKPT = os.path.join(DATA, "checkpoints", "needle3.safetensors")
TOKENIZER = os.path.join(DATA, "tokenizer", "tokenizer.model")
ENV_JSON = os.path.join(HERE, "smart_home_env.json")
PROGRESS = os.path.join(HERE, "progress.log")

sys.path.insert(0, SAN_DIR)
sys.path.insert(0, NEEDLE_REPO)   # needle.model.{tokenizer,finetune} import no jax (render_example is pure python)
from san_torch import SAN, SANConfig  # noqa: E402
from needle.model.tokenizer import BOS_ID, EOS_ID, PAD_ID, TOOL_CALL_START, TOOL_CALL_END, IM_END  # noqa: E402
from needle.model.finetune import render_example  # noqa: E402

LADDER_ORDER_20 = (0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18)  # from .venv-jax run


def log(msg):
    line = f"{time.strftime('%F %T')} [taskA] {msg}"
    print(line, flush=True)
    with open(PROGRESS, "a") as f:
        f.write(line + "\n")


# ----------------------------------------------------------------------------- ladder (copy of architecture.py:131-180)
def ladder_layer_order(num_layers):
    selected = [0, num_layers - 1]
    order = list(selected)
    while len(order) < num_layers:
        selected.sort()
        _gap, left, right = max(((r - l, l, r) for l, r in zip(selected, selected[1:]) if r - l > 1),
                                key=lambda item: (item[0], -item[1]))
        cand = (left + right) // 2
        selected.append(cand)
        order.append(cand)
    return tuple(order)


def ladder_layer_indices(num_layers, depth):
    if not 2 <= depth <= num_layers:
        raise ValueError(f"ladder depth must be in [2, {num_layers}], got {depth}")
    return tuple(sorted(ladder_layer_order(num_layers)[:depth]))


# ----------------------------------------------------------------------------- checkpoint
def read_checkpoint(path=CKPT):
    """flat {flax_path: float32 ndarray}, saved config dict, run dict. Drops confidence_head/*."""
    from safetensors import safe_open
    flat, dropped = {}, {}
    with safe_open(path, framework="np") as h:
        md = h.metadata() or {}
        for k in h.keys():
            arr = h.get_tensor(k)
            if k.startswith("confidence_head/"):
                dropped[k] = arr.shape
                continue
            flat[k] = np.ascontiguousarray(arr.astype(np.float32))
    cfg = json.loads(md.get("config", "{}"))
    run = json.loads(md.get("run", "{}"))
    return flat, cfg, run, dropped


def build_config(saved, depth=None, attn_impl="explicit"):
    """SANConfig from the checkpoint's saved TransformerConfig dict (+ ladder slice when depth < num_layers)."""
    cfg = SANConfig.from_dict(saved)
    cfg.attn_impl = attn_impl
    if cfg.out_vocab == cfg.vocab_size:
        cfg.out_vocab = 0            # slicing the full head is a no-op; keep the tied lm_head path
    full_layers = cfg.num_layers
    selected = tuple(range(full_layers))
    if depth is not None and depth != full_layers:
        selected = ladder_layer_indices(full_layers, depth)
        remap = {l: i for i, l in enumerate(selected)}
        d = cfg.to_dict()
        d["num_layers"] = depth
        d["engram_layers"] = tuple(remap[l] for l in cfg.engram_layers if l in remap)
        d["global_layers"] = tuple(remap[l] for l in cfg.global_layers if l in remap)
        cfg = SANConfig.from_dict(d)
    return cfg, selected


@torch.no_grad()
def load_params(model, flat, selected, full_engram_layers, strict=True):
    """Mirror of san_torch.SAN.load_flax, but from a flat dict and with ladder slicing.

    `selected`: original layer ids kept (sorted). Stacked arrays take [selected]; engram site s is kept iff
    full_engram_layers[s] in selected and is renumbered in order.
    """
    src = flat
    used = set()

    def take(key):
        used.add(key)
        return torch.from_numpy(np.ascontiguousarray(src[key], dtype=np.float32))

    state = {"embedding.weight": take("embedding/embedding")}
    kept_sites = [s for s, l in enumerate(full_engram_layers) if l in set(selected)]
    assert len(kept_sites) == len(model.engrams), (kept_sites, len(model.engrams))
    for new_s, s in enumerate(kept_sites):
        pre = f"engrams_{s}/"
        tables = take(pre + "embedding")
        for i in range(tables.shape[0]):
            state[f"engrams.{new_s}.tables.{i}.weight"] = tables[i].contiguous()
        state[f"engrams.{new_s}.key_proj.weight"] = take(pre + "key_proj/kernel").t().contiguous()
        state[f"engrams.{new_s}.value_proj.weight"] = take(pre + "value_proj/kernel").t().contiguous()
        state[f"engrams.{new_s}.taps"] = take(pre + "taps")
    for s in range(len(full_engram_layers)):            # mark dropped sites as consumed
        if s not in kept_sites:
            used.update(k for k in src if k.startswith(f"engrams_{s}/"))
    state["final_norm.scale"] = take("stack/final_norm/scale")

    BLK = "stack/layers/block/"
    stacked = {k: take(k) for k in src if k.startswith(BLK) or k.startswith("stack/mhc_")}
    for new_l, L in enumerate(model.layers):
        l = selected[new_l]
        lp = {k[len(BLK):]: v[l] for k, v in stacked.items() if k.startswith(BLK)}
        hc = {k[len("stack/mhc_"):]: v[l] for k, v in stacked.items() if k.startswith("stack/mhc_")}
        t = f"layers.{new_l}."
        for nm in ("pre", "post", "res"):
            state[t + f"phi_{nm}.weight"] = hc[f"phi_{nm}"].t().contiguous()
            state[t + f"b_{nm}"] = hc[f"b_{nm}"]
            state[t + f"a_{nm}"] = hc[f"a_{nm}"]
        b = t + "block."
        state[b + "norm0.scale"] = lp["ZCRMSNorm_0/scale"]
        state[b + "post_attn_norm.scale"] = lp["post_attn_norm/scale"]
        state[b + "pre_hada_norm.scale"] = lp["pre_hada_norm/scale"]
        state[b + "attn_gate"] = lp["attn_gate"]
        a = b + "self_attn."
        for nm in ("q", "k", "v", "gate", "out"):
            state[a + f"{nm}_proj.weight"] = lp[f"self_attn/{nm}_proj/kernel"].t().contiguous()
        if L.block.self_attn.n_taps:
            for nm in ("q", "k", "v"):
                state[a + f"{nm}_taps"] = lp[f"self_attn/{nm}_taps"]
        state[a + "q_norm.scale"] = lp["self_attn/q_norm/scale"]
        state[a + "k_norm.scale"] = lp["self_attn/k_norm/scale"]
        m = b + "hadamard_mlp."
        for nm in ("w1a", "w1b", "w2a", "w2b", "w3a", "w3b", "d1", "d2", "b2", "d3", "d4"):
            state[m + nm] = lp[f"hadamard_mlp/{nm}"]
        state[m + "cond_v.weight"] = lp["hadamard_mlp/cond_v"].t().contiguous()
        state[m + "cond_u.weight"] = lp["hadamard_mlp/cond_u"].t().contiguous()

    unused = sorted(set(src) - used)
    own = dict(model.named_parameters())
    missing = sorted(set(own) - set(state))
    extra = sorted(set(state) - set(own))
    if strict and (unused or missing or extra):
        raise KeyError(f"unused={unused} missing={missing} extra={extra}")
    for k, v in state.items():
        if own[k].shape != v.shape:
            raise ValueError(f"{k}: module {tuple(own[k].shape)} vs ckpt {tuple(v.shape)}")
        own[k].copy_(v)
    return sorted(used)


def load_needle(depth=None, device="cpu", attn_impl="explicit", ckpt=CKPT, verbose=True):
    t0 = time.time()
    flat, saved, run, dropped = read_checkpoint(ckpt)
    cfg, selected = build_config(saved, depth, attn_impl)
    model = SAN(cfg)
    load_params(model, flat, selected, tuple(saved["engram_layers"]))
    model.eval().to(device)
    if verbose:
        n = model.num_params()
        log(f"loaded {os.path.basename(ckpt)} depth={cfg.num_layers} layers={selected} "
            f"engram_layers={cfg.engram_layers} global_layers={cfg.global_layers} params={n:,} "
            f"(dropped {sorted(dropped)}) in {time.time() - t0:.1f}s on {device}")
    return model, cfg, {"selected_layers": selected, "saved_config": saved, "run": run, "dropped": dropped}


# ----------------------------------------------------------------------------- tokenizer / rendering
class Tok:
    def __init__(self, path=TOKENIZER):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(path)

    def encode(self, s):
        return self.sp.Encode(s, out_type=int)

    def decode(self, ids):
        return self.sp.Decode([int(i) for i in ids])

    @property
    def vocab_size(self):
        return self.sp.GetPieceSize()


def load_env(path=ENV_JSON):
    with open(path) as f:
        return json.load(f)


def render(env, query, calls=None, system=True):
    """(prompt, target) via the repo's finetune.render_example (training template)."""
    ex = {"tools": env["tools"], "query": query, "answers": calls if calls is not None else []}
    if system:
        ex["system"] = env["system"]
    return render_example(ex)


def encode_pair(tok, prompt, target):
    """ids, call-token mask exactly like finetune._encode (BOS + prompt + target + EOS; mask on target+EOS)."""
    p, t = tok.encode(prompt), tok.encode(target)
    ids = [BOS_ID] + p + t + [EOS_ID]
    mask = [0.0] * (1 + len(p)) + [1.0] * (len(t) + 1)
    return ids, mask


@torch.no_grad()
def call_token_loss(model, tok, prompt, target, device):
    ids, mask = encode_pair(tok, prompt, target)
    x = torch.tensor([ids[:-1]], device=device)
    y = torch.tensor([ids[1:]], device=device)
    m = torch.tensor([mask[1:]], device=device)
    logits = model(x)
    nll = torch.nn.functional.cross_entropy(logits[0], y[0], reduction="none")
    call_nll = (nll * m[0]).sum() / m[0].sum()
    argmax_ok = ((logits[0].argmax(-1) == y[0]).float() * m[0]).sum() / m[0].sum()
    return float(call_nll), float(argmax_ok), int(m[0].sum()), len(ids)


@torch.no_grad()
def greedy_decode(model, tok, prompt, device, max_new_tokens=96, stop_on_im_end=True):
    """Full re-forward per step (san_torch has no KV cache; run.py's generate does the same)."""
    ids = [BOS_ID] + tok.encode(prompt)
    out = []
    im_end_id = tok.encode(IM_END)[0]
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        x = torch.tensor([ids + out], device=device)
        nxt = int(model(x)[0, -1].argmax())
        if nxt == EOS_ID:
            break
        out.append(nxt)
        if stop_on_im_end and nxt == im_end_id:
            break
    if device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    return out, tok.decode(out), dt, len(ids)


def parse_calls(text):
    if TOOL_CALL_START not in text:
        return None
    body = text.split(TOOL_CALL_START, 1)[1].split(TOOL_CALL_END)[0]
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return "UNPARSEABLE:" + body


def _fold(v):      # same normalisation as needle.environments._harness
    if isinstance(v, str):
        return v.casefold()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _fold(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_fold(x) for x in v]
    return v


def calls_equal(a, b):
    if not isinstance(a, list) or not isinstance(b, list):
        return False
    return sorted(json.dumps(_fold(c), sort_keys=True) for c in a) == \
        sorted(json.dumps(_fold(c), sort_keys=True) for c in b)


# ----------------------------------------------------------------------------- commands
def cmd_selftest(args):
    """Mapping check: load reference.npz (4L dev config) with san_torch.load_flax and with load_params -> identical."""
    assert ladder_layer_order(20) == LADDER_ORDER_20, ladder_layer_order(20)
    assert ladder_layer_indices(20, 8) == (0, 4, 6, 9, 11, 14, 16, 19)
    assert ladder_layer_indices(20, 4) == (0, 9, 14, 19)
    cfg = SANConfig.from_json(os.path.join(SAN_DIR, "config.json"))
    npz = os.path.join(SAN_DIR, "reference.npz")
    a = SAN(cfg); a.load_flax(npz)
    z = np.load(npz)
    flat = {k[len("param/"):]: z[k] for k in z.files if k.startswith("param/")}
    b = SAN(cfg); load_params(b, flat, tuple(range(cfg.num_layers)), cfg.engram_layers)
    sa, sb = dict(a.named_parameters()), dict(b.named_parameters())
    worst = max(float((sa[k] - sb[k]).abs().max()) for k in sa)
    print(f"selftest: load_params vs load_flax on reference.npz: {len(sa)} params, max|diff|={worst}")
    assert worst == 0.0
    # ladder slice of the 4L dev model to depth 2 -> layers (0,3); engram site at layer 1 dropped, global layer 3->1
    cfg2, sel = build_config(cfg.to_dict(), depth=2)
    assert sel == (0, 3) and cfg2.engram_layers == () and cfg2.global_layers == (1,), (sel, cfg2)
    c = SAN(cfg2); load_params(c, flat, sel, cfg.engram_layers)
    assert torch.equal(dict(c.named_parameters())["layers.1.block.self_attn.q_proj.weight"],
                       sa["layers.3.block.self_attn.q_proj.weight"])
    # full checkpoint: shapes/config
    flat, saved, run, dropped = read_checkpoint()
    cfg20, sel20 = build_config(saved)
    print("saved config:", json.dumps(saved))
    print("SANConfig(20L):", json.dumps(cfg20.to_dict()))
    m = SAN(cfg20); used = load_params(m, flat, sel20, tuple(saved["engram_layers"]))
    print(f"full load ok: {len(used)} ckpt tensors used, dropped={sorted(dropped)}, params={m.num_params():,} "
          f"(ex engram tables {m.num_params(True):,}); file dtype float16; run stage={run.get('stage')} "
          f"ladder_depths={run.get('ladder_depths')} tokenizer_hash={run.get('tokenizer_hash')}")
    cfg8, sel8 = build_config(saved, 8)
    print("SANConfig(8L):", sel8, "engram_layers", cfg8.engram_layers, "global_layers", cfg8.global_layers)
    print("SELFTEST PASS")


def cmd_sanity(args):
    device = args.device
    tok = Tok()
    env = load_env()
    assert tok.vocab_size == 8192
    model, cfg, info = load_needle(args.depth, device, args.attn)
    cases = [c for c in env["test_cases"]]
    rows = []
    for c in cases:
        prompt, target = render(env, c["query"], c["calls"])
        nll, acc, n_call, n_tot = call_token_loss(model, tok, prompt, target, device)
        rows.append({"query": c["query"], "category": c["category"], "call_nll_nats": nll,
                     "call_token_argmax_acc": acc, "n_call_tokens": n_call, "n_tokens": n_tot})
        print(f"{nll:7.3f} nats  acc={acc:5.3f}  call_toks={n_call:3d} total={n_tot:4d} [{c['category']:10s}] {c['query']}")
    pos = [r for r in rows if r["category"] in ("positive", "parallel")]
    neg = [r for r in rows if r["category"] not in ("positive", "parallel")]
    summ = {"depth": cfg.num_layers, "device": device, "attn": args.attn,
            "mean_call_nll_positive_parallel": sum(r["call_nll_nats"] for r in pos) / len(pos),
            "mean_call_nll_refusals": sum(r["call_nll_nats"] for r in neg) / len(neg),
            "mean_call_nll_all": sum(r["call_nll_nats"] for r in rows) / len(rows),
            "mean_argmax_acc_all": sum(r["call_token_argmax_acc"] for r in rows) / len(rows),
            "prompt_tokens_example": rows[0]["n_tokens"] - rows[0]["n_call_tokens"]}
    print(json.dumps(summ, indent=1))
    out = os.path.join(HERE, f"sanity_loss_{cfg.num_layers}L.json")
    json.dump({"summary": summ, "rows": rows, "selected_layers": info["selected_layers"]}, open(out, "w"), indent=1)
    log(f"sanity {cfg.num_layers}L: mean call NLL pos={summ['mean_call_nll_positive_parallel']:.3f} "
        f"refusal={summ['mean_call_nll_refusals']:.3f} argmax-acc={summ['mean_argmax_acc_all']:.3f} -> {out}")


def cmd_decode(args):
    device = args.device
    tok = Tok()
    env = load_env()
    model, cfg, info = load_needle(args.depth, device, args.attn)
    official = None
    off_path = os.path.join(HERE, "official_engine.json")
    if os.path.exists(off_path):
        official = {r["query"]: r for r in json.load(open(off_path))["records"]}
    queries = [args.query] if args.query else [c["query"] for c in env["test_cases"]]
    want = {c["query"]: c["calls"] for c in env["test_cases"]}
    results = []
    for q in queries:
        prompt, _ = render(env, q)
        out, text, dt, n_prompt = greedy_decode(model, tok, prompt, device, args.max_new)
        calls = parse_calls(text)
        rec = {"query": q, "decoded": text, "calls": calls, "n_prompt_tokens": n_prompt, "n_new": len(out),
               "wall_s": dt, "match_env_truth": calls_equal(calls, want.get(q, []))}
        if official and q in official:
            oc = official[q]["response"].get("function_calls") or []
            rec["official_calls"] = oc
            rec["match_official"] = calls_equal(calls, oc)
            rec["official_prefill_tps"] = official[q]["response"].get("prefill_tps")
            rec["official_decode_tps"] = official[q]["response"].get("decode_tps")
        results.append(rec)
        print(f"{'OK ' if rec['match_env_truth'] else 'BAD'} truth | "
              f"{'OK ' if rec.get('match_official') else '?? ' if official is None else 'BAD'} official | "
              f"{q!r}\n      ours={text!r}  ({n_prompt} prompt toks, {len(out)} new, {dt:.2f}s full-reforward greedy)"
              + (f"\n      official={json.dumps(rec['official_calls'])}" if official else ""))
    n_truth = sum(r["match_env_truth"] for r in results)
    n_off = sum(bool(r.get("match_official")) for r in results)
    summ = {"depth": cfg.num_layers, "device": device, "n": len(results), "match_env_truth": n_truth,
            "match_official": n_off if official else None}
    print(json.dumps(summ))
    out = os.path.join(HERE, f"decode_{cfg.num_layers}L.json")
    json.dump({"summary": summ, "results": results}, open(out, "w"), indent=1)
    log(f"decode {cfg.num_layers}L greedy: truth {n_truth}/{len(results)}, official {summ['match_official']} -> {out}")


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def time_forward(model, T, device, reps, warm=3):
    x = torch.randint(16, 8000, (1, T), device=device)
    for _ in range(warm):
        model(x); _sync(device)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); model(x); _sync(device); ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def cmd_time(args):
    device = args.device
    if device == "cpu":
        torch.set_num_threads(args.threads)
    depths = [int(d) for d in args.depths.split(",")]
    Ts = [int(t) for t in args.T.split(",")]
    table = []
    for depth in depths:
        model, cfg, _ = load_needle(depth, device, args.attn, verbose=False)
        for T in Ts:
            reps = args.reps if (device == "mps" or T <= 128) else max(3, args.reps // 3)
            med, best = time_forward(model, T, device, reps)
            row = {"device": device, "threads": args.threads if device == "cpu" else None, "depth": depth, "T": T,
                   "median_ms": med * 1e3, "best_ms": best * 1e3, "tok_per_s": T / med, "reps": reps}
            table.append(row)
            print(f"{device:4s} {depth:2d}L T={T:4d}  median {med*1e3:8.2f} ms  best {best*1e3:8.2f} ms  "
                  f"{T/med:9.1f} tok/s/forward  (reps={reps})", flush=True)
        del model
    out = os.path.join(HERE, f"timing_{device}{'_t'+str(args.threads) if device=='cpu' else ''}.json")
    json.dump({"torch": torch.__version__, "attn": args.attn, "rows": table}, open(out, "w"), indent=1)
    log(f"timing {device} done -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "sanity", "decode", "time"])
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--attn", default="explicit", choices=["explicit", "sdpa"])
    ap.add_argument("--query", default=None)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--depths", default="20,8")
    ap.add_argument("--T", default="1,8,32,128,512")
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    {"selftest": cmd_selftest, "sanity": cmd_sanity, "decode": cmd_decode, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
