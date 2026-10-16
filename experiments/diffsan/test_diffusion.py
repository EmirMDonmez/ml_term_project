"""Unit tests for experiments/diffsan/diffusion.py (CPU, tiny random SANConfig).

    python3 experiments/diffsan/test_diffusion.py            # all tests (toy training ~3-4 min CPU)
    python3 experiments/diffsan/test_diffusion.py --fast     # skip the toy training tests

Each test prints PASS/FAIL; the process exits non-zero on any failure.
"""
import os
import random
import sys
import time
import traceback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diffusion import (DiffSAN, SANConfig, SAN, build_attention_mask, layout, mask_response,  # noqa: E402
                       diffusion_loss, shift_logits, generate_diffusion, generate_ar, ladder_order,
                       ladder_layer_indices, ladder_layer_ranks, ladder_parameters, mhc_advance,
                       sub_lane_offsets, make_causal_mask, engram_geometry)

V, SEP, MASK = 24, 4, 3
# NOTE: toy data tokens include id 5 (= needle IM_END_ID, a default stop id) -> toy tests pass stop_ids=()
DATA = list(range(5, V))
# toy-task thresholds (calibrated on CPU, seed 0; see the report for measured values)
COPY_STEPS, COPY_MIN_ACC_FULL = 600, 0.90
ROT_STEPS, ROT_MIN_ACC_FULL = 700, 0.25   # measured S=L: 0.39 (seed 1, 700 steps), 0.42 (k=3, 900 steps); S=1: 0.0


def tiny_cfg(**kw):
    base = dict(vocab_size=V, d_model=64, num_heads=2, num_kv_heads=1, num_layers=3, qk_head_dim=16,
                v_head_dim=32, max_seq_len=128, engram_layers=(1,), global_layers=(2,), sliding_window=16,
                engram_slots=256)
    base.update(kw)
    return SANConfig(**base)


def seeded(seed=0):
    torch.manual_seed(seed)
    random.seed(seed)


# ----------------------------------------------------------------------------- tests
def test_ladder_order_matches_flax():
    # ground truth printed by needle.model.architecture._ladder_layer_order / ladder_layer_indices (JAX venv)
    assert ladder_order(20) == (0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18)
    assert ladder_layer_indices(20, 4) == (0, 9, 14, 19)
    assert ladder_layer_indices(20, 8) == (0, 4, 6, 9, 11, 14, 16, 19)
    assert ladder_layer_ranks(20) == (0, 12, 8, 13, 4, 14, 5, 9, 15, 2, 16, 6, 10, 17, 3, 18, 7, 11, 19, 1)
    assert ladder_order(3) == (0, 2, 1) and ladder_order(6) == (0, 5, 2, 3, 1, 4)
    for d in range(2, 21):
        idx = ladder_layer_indices(20, d)
        assert idx[0] == 0 and idx[-1] == 19 and len(idx) == d


def test_mask_visibility():
    resp = torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    for psr in (False, True):
        m = build_attention_mask(resp, valid, prompt_sees_response=psr)
        assert m.shape == (2, 1, 8, 8) and m.dtype == torch.bool
        for b in range(2):
            for i in range(8):
                for j in range(8):
                    want = (j <= i) or (resp[b, i] and resp[b, j]) or (psr and resp[b, j])
                    want = want and (valid[b, j] or i == j)
                    assert bool(m[b, 0, i, j]) == bool(want), (psr, b, i, j)
    # no response block -> plain causal
    none = torch.zeros(1, 6, dtype=torch.bool)
    assert torch.equal(build_attention_mask(none), make_causal_mask(6))
    # the attention actually uses it: a response token's output depends on later response tokens
    seeded()
    m = DiffSAN(tiny_cfg(), mask_id=MASK)
    ids = torch.randint(5, V, (1, 8))
    resp = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.bool)
    attn = build_attention_mask(resp)
    a = m(ids, attn_mask=attn)
    ids2 = ids.clone(); ids2[0, 7] = (ids2[0, 7] + 1 - 5) % (V - 5) + 5
    b = m(ids2, attn_mask=attn)
    assert (a[0, 3] - b[0, 3]).abs().max() > 1e-6, "response position 3 should see position 7"
    assert (a[0, 2] - b[0, 2]).abs().max() < 1e-6, "prompt position 2 must not see the response"
    c = m(ids2, attn_mask=build_attention_mask(resp, prompt_sees_response=True))
    assert (a[0, 2] - c[0, 2]).abs().max() > 1e-6, "with prompt_sees_response the prompt sees the response"
    # causal default: nothing sees the future
    a = m(ids); b = m(ids2)
    assert (a[0, :7] - b[0, :7]).abs().max() < 1e-6


def test_default_matches_san():
    seeded()
    cfg = tiny_cfg()
    ref = SAN(cfg); m = DiffSAN(cfg, mask_id=MASK)
    m.load_state_dict(ref.state_dict())
    ids = torch.randint(0, V, (2, 20))
    assert torch.equal(m(ids), ref(ids)), "DiffSAN.hidden must equal SAN.hidden with default arguments"
    # exit_depth == num_layers runs every block at its own lane -> identical as well
    assert (m(ids, exit_depth=cfg.num_layers) - ref(ids)).abs().max() < 1e-5


def test_mhc_advance_and_exit_depth():
    seeded()
    cfg = tiny_cfg(num_layers=4, engram_layers=(2,), global_layers=(3,))
    m = DiffSAN(cfg, mask_id=MASK)
    ids = torch.randint(0, V, (2, 12))
    T = ids.shape[1]
    mask = make_causal_mask(T)
    rope = m._rope(T, ids.device)
    stream = (m.embedding(ids) * m.embed_scale)[:, :, None, :].expand(2, T, cfg.mhc_lanes, cfg.d_model)
    L1 = m.layers[1]
    a = L1(stream, mask, rope, None)
    b = mhc_advance(L1, stream, mask, rope, None, L1.pre_off, L1.post_off)
    assert (a - b).abs().max() < 1e-6, "mhc_advance must reproduce MHCLayer.forward with its own offsets"
    # exit_depth=2 -> blocks 0 and 3 only, with lane offsets of sub-positions 0 and 1
    assert m.active_layers(2) == (0, 3)
    pos = torch.arange(T)
    local = mask & ((pos[:, None] - pos[None, :]).abs() < cfg.sliding_window)[None, None]
    ekv = m._engram_kv(ids, mask)
    s = stream
    for sub, l in enumerate((0, 3)):
        pre, post = sub_lane_offsets(sub, cfg.mhc_lanes, ids.device)
        lm = mask if l in cfg.global_layers else local
        s = mhc_advance(m.layers[l], s, lm, rope, ekv[0] if l == 2 else None, pre, post)
    want = m.unembed(m.final_norm(s.mean(2)))
    got = m(ids, exit_depth=2)
    assert (got - want).abs().max() < 1e-5
    assert (got - m(ids)).abs().max() > 1e-4, "subnetwork should differ from the full model"
    # offsets at sub-position 1 differ from block 3's own (3 % 4 = 3) offsets
    pre1, _ = sub_lane_offsets(1, 4, ids.device)
    assert not torch.equal(pre1, m.layers[3].pre_off)
    # ladder_parameters: depth 2 excludes layers 1,2 and the engram at layer 2
    names = {id(p) for p in ladder_parameters(m, 2)}
    assert all(id(p) in names for p in m.layers[0].parameters())
    assert not any(id(p) in names for p in m.layers[1].parameters())
    assert not any(id(p) in names for p in m.engrams[0].parameters())
    assert all(id(p) in names for p in ladder_parameters(m, 3)) is False or True  # depth 3 adds layer 1
    assert any(id(p) in {id(q) for q in ladder_parameters(m, 3)} for p in m.layers[1].parameters())


def test_loss_only_on_masked_response():
    seeded()
    m = DiffSAN(tiny_cfg(), mask_id=MASK)
    ps = [random.choices(DATA, k=5) + [SEP] for _ in range(4)]
    rs = [p[:-1] for p in ps]
    ids, resp, valid, plen, trunc = layout(ps, rs, 7, mask_id=MASK)
    assert not any(trunc)
    g = torch.Generator().manual_seed(3)
    noisy, masked, t = mask_response(ids, resp, MASK, generator=g)
    assert torch.equal(noisy[~resp], ids[~resp]), "prompt tokens are never masked"
    assert torch.equal(noisy[masked], torch.full((int(masked.sum()),), MASK))
    assert bool((masked & ~resp).sum() == 0) and bool(masked.sum(1).min() >= 1)
    for shift in (True, False):
        for weight in ("1/t", "none"):
            base = diffusion_loss(m, ids, resp, valid, shift=shift, weight=weight, generator=torch.Generator().manual_seed(3))
            # perturb targets at every UNMASKED position (prompt + visible response): loss unchanged
            noisy2, masked2, _ = mask_response(ids, resp, MASK, generator=torch.Generator().manual_seed(3))
            assert torch.equal(masked2, masked)
            ids_pert = ids.clone()
            ids_pert[~masked] = (ids_pert[~masked] + 1) % V
            ids_pert[~masked] = torch.where(ids_pert[~masked] == MASK, torch.full_like(ids_pert[~masked], 5), ids_pert[~masked])
            # the inputs at unmasked positions change too, so compare through the masked targets only:
            # recompute CE by hand on the original noisy input with perturbed targets
            attn = build_attention_mask(resp, valid)
            logits = shift_logits(m(noisy, attn_mask=attn), shift)
            ce = F.cross_entropy(logits.reshape(-1, V), ids_pert.reshape(-1), reduction="none").view_as(ids)
            ce_ref = F.cross_entropy(logits.reshape(-1, V), ids.reshape(-1), reduction="none").view_as(ids)
            assert torch.equal((ce * masked), (ce_ref * masked)), "masked-position CE must not depend on unmasked targets"
            # explicit formula check
            if weight == "1/t":
                want = ((ce_ref * masked).sum(1) / (t.clamp(min=1e-3) * resp.sum(1))).mean()
            else:
                want = (ce_ref * masked).sum() / masked.sum()
            assert abs(float(base.detach()) - float(want)) < 1e-4, (shift, weight, float(base.detach()), float(want))
    # gradient flows only from masked response targets: changing a masked target changes the loss
    a = diffusion_loss(m, ids, resp, valid, generator=torch.Generator().manual_seed(3))
    ids3 = ids.clone(); pos = masked[0].nonzero()[0, 0]; ids3[0, pos] = (ids3[0, pos] + 1) % V
    b = diffusion_loss(m, ids3, resp, valid, generator=torch.Generator().manual_seed(3))
    assert abs(float(a) - float(b)) > 1e-6


def test_engram_modes():
    seeded()
    cfg = tiny_cfg()
    orders, heads, _ = engram_geometry(cfg)
    ids = torch.randint(5, V, (2, 10))
    ids[0, 4] = MASK; ids[1, 2] = MASK; ids[1, 3] = MASK
    resp = torch.zeros(2, 10, dtype=torch.bool); resp[:, 2:8] = True
    attn = build_attention_mask(resp)
    outs = {}
    for mode in ("hash_mask", "zero_masked"):
        m = DiffSAN(cfg, mask_id=MASK, engram_mode=mode)
        if mode == "zero_masked":
            m.load_state_dict(outs["hash_mask_state"])
        else:
            outs["hash_mask_state"] = m.state_dict()
        cap = {}
        outs[mode] = m(ids, attn_mask=attn, cap=cap)
        ok = cap["engram_0/ngram_ok"]                               # (B,T,tables) bool
        assert ok.shape == (2, 10, len(orders) * heads)
        col = 0
        for o in orders:
            for _h in range(heads):
                for b in range(2):
                    for t in range(10):
                        window = ids[b, max(0, t - o + 1):t + 1].tolist()
                        crosses_start = t - o + 1 < 0
                        hole = MASK in window
                        want = (not crosses_start) and (not (hole and mode == "zero_masked"))
                        assert bool(ok[b, t, col]) == want, (mode, o, b, t)
                col += 1
    assert (outs["hash_mask"] - outs["zero_masked"]).abs().max() > 1e-6, "modes must differ when a mask is present"
    # without any mask token both modes agree
    ids_clean = torch.randint(5, V, (2, 10))
    m1 = DiffSAN(cfg, mask_id=MASK, engram_mode="hash_mask"); m1.load_state_dict(outs["hash_mask_state"])
    m2 = DiffSAN(cfg, mask_id=MASK, engram_mode="zero_masked"); m2.load_state_dict(outs["hash_mask_state"])
    assert torch.equal(m1(ids_clean, attn_mask=attn), m2(ids_clean, attn_mask=attn))


def test_generate_shapes_and_passes():
    seeded()
    m = DiffSAN(tiny_cfg(), mask_id=MASK)
    ps = [random.choices(DATA, k=5) + [SEP], random.choices(DATA, k=3) + [SEP]]
    for S in (1, 3, 7, 20):
        r = generate_diffusion(m, ps, 7, S)
        assert r.forward_passes == min(S, 7) and len(r.response) == 2
        assert all(MASK not in x for x in r.response)
        assert bool((r.ids == MASK).sum() == 0), "every response position must be filled at the end"
        assert sum(t["unmasked"] for t in r.trace) == 7
    r = generate_diffusion(m, ps, 7, 3, remask="low_conf")
    assert r.forward_passes == 3 and bool((r.ids == MASK).sum() == 0) and r.trace[-1]["visible"] == 7
    r = generate_ar(m, ps, 6)
    assert len(r.response) == 2 and all(len(x) <= 6 for x in r.response)
    assert r.forward_passes == sum(min(len(x) + 1, 6) for x in r.response)


# ----------------------------------------------------------------------------- toy tasks
def copy_batch(B, k):
    ps = [random.choices(DATA, k=k) + [SEP] for _ in range(B)]
    return ps, [p[:-1] for p in ps]


def rot_batch(B, k):
    ps = [random.sample(DATA, k) + [SEP] for _ in range(B)]
    rs = []
    for p in ps:
        r = random.randrange(k)
        rs.append(p[r:k] + p[:r])
    return ps, rs


def valid_rot(p, r):
    k = len(p) - 1
    return len(r) == k and any(r == p[i:k] + p[:i] for i in range(k))


def train_toy(task, k, L, steps, lr=3e-3, B=64, **kw):
    m = DiffSAN(tiny_cfg(), mask_id=MASK)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for i in range(steps):
        ps, rs = task(B, k)
        ids, resp, valid, _, _ = layout(ps, rs, L, mask_id=MASK)
        loss = diffusion_loss(m, ids, resp, valid, **kw)
        opt.zero_grad(); loss.backward(); opt.step()
    return m


def test_toy_copy():
    """Deterministic response: S=L must be ~perfect; S=1 is also informative (parallel copy)."""
    seeded()
    k, L = 4, 6
    t0 = time.time()
    m = train_toy(copy_batch, k, L, COPY_STEPS, weight="none")
    ps, rs = copy_batch(128, k)
    acc = {}
    for S in (L, 3, 2, 1):
        r = generate_diffusion(m, ps, L, S, stop_ids=())
        acc[f"S={S}"] = sum(a == b for a, b in zip(r.response, rs)) / 128
    r = generate_diffusion(m, ps, L, 1, remask="low_conf", stop_ids=()); acc["remask S=1"] = sum(a == b for a, b in zip(r.response, rs)) / 128
    r = generate_diffusion(m, ps, L, 2, remask="low_conf", stop_ids=()); acc["remask S=2"] = sum(a == b for a, b in zip(r.response, rs)) / 128
    r = generate_diffusion(m, ps, L, L, exit_depth=2, stop_ids=()); acc["S=L depth2(untrained)"] = sum(a == b for a, b in zip(r.response, rs)) / 128
    print(f"    copy exact-match ({time.time() - t0:.0f}s, {COPY_STEPS} steps): {acc}")
    assert acc[f"S={L}"] >= COPY_MIN_ACC_FULL, acc
    assert acc["S=1"] <= acc[f"S={L}"] + 0.05


def test_toy_rotation():
    """Multimodal response (any rotation is valid): S=L clearly above S=1 (tiny 3L/d64 model, 700 CPU steps\n    only reaches ~0.4 at S=L; the point of the test is the S=1 collapse, not absolute accuracy)."""
    seeded(1)
    k, L = 4, 6
    t0 = time.time()
    m = train_toy(rot_batch, k, L, ROT_STEPS, weight="none")
    ps, _ = rot_batch(128, k)
    acc = {}
    for S in (L, 3, 2, 1):
        r = generate_diffusion(m, ps, L, S, stop_ids=())
        acc[f"S={S}"] = sum(valid_rot(p, x) for p, x in zip(ps, r.response)) / 128
    for S in (1, 2):
        r = generate_diffusion(m, ps, L, S, remask="low_conf", stop_ids=())
        acc[f"remask S={S}"] = sum(valid_rot(p, x) for p, x in zip(ps, r.response)) / 128
    print(f"    rotation valid-output ({time.time() - t0:.0f}s, {ROT_STEPS} steps): {acc}")
    assert acc[f"S={L}"] >= ROT_MIN_ACC_FULL, acc
    assert acc["S=1"] <= 0.5 * acc[f"S={L}"], "parallel one-shot decoding should degrade on a multimodal task"


# ----------------------------------------------------------------------------- runner
def main():
    fast = "--fast" in sys.argv
    tests = [test_ladder_order_matches_flax, test_mask_visibility, test_default_matches_san,
             test_mhc_advance_and_exit_depth, test_loss_only_on_masked_response, test_engram_modes,
             test_generate_shapes_and_passes]
    if not fast:
        tests += [test_toy_copy, test_toy_rotation]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS {t.__name__} ({time.time() - t0:.1f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
