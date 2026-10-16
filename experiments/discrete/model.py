"""Tiny encoder -> hard argmax bottleneck -> tiny decoder.

Encoder: token+position embeddings, n_layer pre-LN transformer blocks (bidirectional unless
causal=True), a linear head to K code logits per position.
Decoder: code embedding (+ query token embeddings appended as extra positions) + position
embeddings, n_layer blocks, linear head to V output tokens. Outputs are read from the LAST T_out
positions of the decoder sequence. The decoder has NO other input path: it only ever receives a
[B, T, d] tensor built from the K code embeddings (hard or relaxed) and the query tokens.
"""
import torch
from torch import nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, n_head, causal):
        super().__init__()
        self.n_head, self.causal = n_head, causal
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, d // self.n_head).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class Encoder(nn.Module):
    """logit_scale > 0 bounds the code logits: logits = scale * cos(h, w_k) in [-scale, scale].

    With an unbounded linear head every estimator saturates within ~100 steps (softmax -> one-hot,
    jitter never flips the argmax) and the encoder freezes with the collisions of its random init.
    A bounded scale keeps sigma / tau meaningful for the whole run; it is applied identically to all arms.
    """

    def __init__(self, V, K, d=64, n_layer=2, n_head=4, max_len=64, causal=False, logit_scale=0.0):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, n_head, causal) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d)
        self.logit_scale = logit_scale
        self.head = nn.Linear(d, K, bias=logit_scale <= 0)

    def forward(self, inp):
        T = inp.shape[1]
        x = self.tok(inp) + self.pos(torch.arange(T, device=inp.device))
        for b in self.blocks:
            x = b(x)
        h = self.ln(x)
        if self.logit_scale > 0:
            return self.logit_scale * F.normalize(h, dim=-1) @ F.normalize(self.head.weight, dim=-1).T
        return self.head(h)  # [B, T, K] code logits


class Decoder(nn.Module):
    def __init__(self, V, K, d=64, n_layer=2, n_head=4, max_len=64):
        super().__init__()
        self.code = nn.Embedding(K, d)   # the ONLY channel from the encoder
        self.query = nn.Embedding(V, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, n_head, causal=False) for _ in range(n_layer))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V)

    def forward(self, code_vec, query, T_out):
        """code_vec [B, T, d] (hard: self.code(codes); relaxed: p @ self.code.weight)."""
        x = torch.cat([code_vec, self.query(query)], 1) if query.shape[1] else code_vec
        x = x + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))[:, -T_out:]  # [B, T_out, V]


class BottleneckModel(nn.Module):
    def __init__(self, V, K, d=64, n_layer=2, n_head=4, max_len=64, causal=False, logit_scale=0.0):
        super().__init__()
        self.V, self.K = V, K
        self.encoder = Encoder(V, K, d, n_layer, n_head, max_len, causal, logit_scale)
        self.decoder = Decoder(V, K, d, n_layer, n_head, max_len)

    def decode_hard(self, codes, query, T_out):
        return self.decoder(self.decoder.code(codes), query, T_out)

    @torch.no_grad()
    def predict(self, inp, query, T_out):
        """Evaluation path for every method: hard argmax codes."""
        codes = self.encoder(inp).argmax(-1)
        return self.decode_hard(codes, query, T_out).argmax(-1), codes


def per_position_loss(out, target):
    """[B, T_out] cross-entropy, no reduction."""
    return F.cross_entropy(out.transpose(1, 2), target, reduction='none')
