"""[r2:diag2] low-t accuracy: bidirectional vs causal mask, prev-visible vs prev-masked, base vs ckpts."""
import random, sys, torch, torch.nn.functional as F
from common import load_model, build_examples, collate
from diffusion import build_attention_mask, shift_logits, mask_response, PAD_ID, log_progress

def log(m): print(log_progress(m, tag="r2:diag2"), flush=True)
dev = torch.device("mps")
train = build_examples("train"); random.seed(123); ex = random.sample(train, 64)
for ck in [None, "ckpt/ar8.pt", "ckpt/diff8_zero_masked.pt"]:
    model = load_model("zero_masked", dev, ck)
    for tval in [0.1, 0.5, 1.0]:
        for mname in ["bidir", "causal"]:
            g = torch.Generator().manual_seed(0)
            c = {"vis_prev": [0, 0], "mask_prev": [0, 0], "first3": [0, 0]}
            with torch.no_grad():
                for i in range(0, 64, 8):
                    ids, resp, valid, plen, _ = collate(ex[i:i+8], 56, dev)
                    B = ids.shape[0]
                    torch.manual_seed(i)
                    noisy, masked, _ = mask_response(ids, resp, model.mask_id, t=torch.full((B,), tval, device=dev))
                    m = build_attention_mask(resp if mname == "bidir" else torch.zeros_like(resp), valid)
                    pred = shift_logits(model(noisy, attn_mask=m, exit_depth=8).float(), True)
                    ok = pred.argmax(-1) == ids
                    np_ = masked & (ids != PAD_ID)
                    prevmask = torch.zeros_like(masked); prevmask[:, 1:] = noisy[:, :-1] == model.mask_id
                    first = torch.zeros_like(masked)
                    for b in range(B):
                        first[b, int(plen[b]):int(plen[b]) + 3] = True
                    for k, sel in [("vis_prev", np_ & ~prevmask), ("mask_prev", np_ & prevmask), ("first3", np_ & first)]:
                        c[k][0] += int((ok & sel).sum()); c[k][1] += int(sel.sum())
            log(f"ckpt={ck} t={tval} mask={mname}: nonpad acc prev-visible {c['vis_prev'][0]/max(1,c['vis_prev'][1]):.3f} (n={c['vis_prev'][1]}) "
                f"prev-masked {c['mask_prev'][0]/max(1,c['mask_prev'][1]):.3f} (n={c['mask_prev'][1]}) first3 {c['first3'][0]/max(1,c['first3'][1]):.3f}")
