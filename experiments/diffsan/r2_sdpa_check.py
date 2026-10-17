"""[r2:sdpa] explicit-softmax vs F.scaled_dot_product_attention: logits equality + fwd/bwd time + memory."""
import random, time, torch
from common import load_model, build_examples, collate
from diffusion import build_attention_mask, mask_response, log_progress
dev = torch.device("mps")
m = load_model("zero_masked", dev, None); m.train()
train = build_examples("train"); random.seed(1); ex = random.sample(train, 8)
ids, resp, valid, plen, _ = collate(ex, 56, dev)
noisy, masked, _ = mask_response(ids, resp, m.mask_id, t=torch.full((8,), 0.5, device=dev))
attn = build_attention_mask(resp, valid)
out = {}
for impl in ["explicit", "sdpa"]:
    for l in m.layers: l.block.self_attn.cfg.attn_impl = impl
    m.config.attn_impl = impl
    torch.mps.empty_cache()
    with torch.no_grad():
        out[impl] = m(noisy, attn_mask=attn, exit_depth=8).float()
    ts = []
    for r in range(4):
        torch.mps.synchronize(); t0 = time.time()
        lg = m(noisy, attn_mask=attn, exit_depth=8); lg.float().logsumexp(-1).mean().backward()
        torch.mps.synchronize(); ts.append(time.time() - t0)
    m.zero_grad(set_to_none=True)
    print(log_progress(f"{impl}: fwd+bwd B=8 T={ids.shape[1]} {min(ts[1:])*1000:.0f} ms, driver mem {torch.mps.driver_allocated_memory()/2**30:.1f} GB", tag="r2:sdpa"))
d = (out["explicit"] - out["sdpa"]).abs()
print(log_progress(f"max |logit diff| explicit vs sdpa = {float(d.max()):.2e} (mean {float(d.mean()):.2e}); argmax agreement {float((out['explicit'].argmax(-1)==out['sdpa'].argmax(-1)).float().mean()):.5f}", tag="r2:sdpa"))
