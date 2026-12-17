"""K-branch histogram transformer: the paper's Definitions 2-4 plus pre-LayerNorm (README §5).

Branch k (k = 1..K) has its own parameters. Its input is the context with Y replaced by the
bin indicator 1{Y_i in I_k}, plus the query row:

    embedding  row i <= n:  (s_i, 1{y_i in I_k}, 0, ..., 0, 0)  in R^{d_e}
               query rows:  (s_q,     0,          0, ..., 0, 1)    q = n+1, ..., n+m
    L blocks   X = LN1(U);  U <- U + (1/n) X Q (X_ctx K)^T X_ctx V  keys/values: context only
               H = LN2(U);  U <- U + ReLU(H W1 + b1) W2 + b2       FFN, row-wise
    readout    z_k = U[query row, label slot]                      one per query row
               v_k = a0/K + (b0 - a0)/K * sigmoid(z_k)            smooth bounded clip (E2)
    combine    p_k = v_k / sum_j v_j                               (joint across branches)

The pre-LayerNorms (learned gain and bias, per branch and block) follow Ching et al.'s
training code (ICL_locpol.py: x = x + attn(ln_1(x)); x = x + mlp(ln_2(x))). They were added
on 2026-12-16 because without them the cubic linear attention made the activations grow
with depth and training diverged (README §5.13). Everything else is the paper's: the fixed
embedding, ReLU, the 1/n average, reading one entry of the query row. d = 1 here. All K
branches are one module: every parameter has a leading branch axis.

Several query rows (README §5.14): keys and values come from the n context rows only, so each
query row is updated exactly as if it were the single query of the paper's estimator, and the
queries do not affect each other or the context. The paper's Definition 3 also lets the one
query row enter the key/value sum (a 1/n term); here it does not, for any m.
"""
import math

import torch
from torch import nn


class HistTransformer(nn.Module):
    def __init__(self, K=20, d_e=11, d_ffn=270, L=9, a0=0.04, b0=21.0, d=1, eps=1e-5, qkv_std=0.1, v_std=None):
        super().__init__()
        self.qkv_std = qkv_std
        self.v_std = qkv_std if v_std is None else v_std   # V may start smaller (0: no attention output)
        self.K, self.d_e, self.d_ffn, self.L, self.a0, self.b0, self.d = K, d_e, d_ffn, L, a0, b0, d
        self.eps = eps
        P = lambda *shape: nn.Parameter(torch.empty(*shape))
        self.Q, self.Kw, self.V = P(L, K, d_e, d_e), P(L, K, d_e, d_e), P(L, K, d_e, d_e)
        self.W1, self.b1 = P(L, K, d_e, d_ffn), P(L, K, d_ffn)
        self.W2, self.b2 = P(L, K, d_ffn, d_e), P(L, K, d_e)
        self.ln1_g, self.ln1_b = P(L, K, d_e), P(L, K, d_e)
        self.ln2_g, self.ln2_b = P(L, K, d_e), P(L, K, d_e)
        self.reset_parameters()

    def reset_parameters(self):
        """Near-identity start: small attention and FFN output weights, so U changes little
        at first; the readout bias makes every branch start at v_k = 1/K (uniform)."""
        for w in (self.Q, self.Kw):
            nn.init.normal_(w, std=self.qkv_std)
        nn.init.normal_(self.V, std=self.v_std)
        nn.init.normal_(self.W1, std=math.sqrt(2.0 / self.d_e))
        nn.init.normal_(self.W2, std=0.1 / math.sqrt(self.d_ffn))
        for b in (self.b1, self.b2, self.ln1_b, self.ln2_b):
            nn.init.zeros_(b)
        nn.init.ones_(self.ln1_g)
        nn.init.ones_(self.ln2_g)
        z0 = math.log((1 - self.a0) / (self.b0 - 1))          # sigmoid(z0) = (1-a0)/(b0-a0)
        with torch.no_grad():
            self.b2[-1, :, self.d] = z0

    def embed(self, S, Y, n):
        """S, Y: (B, N); rows n.. are queries. Returns U: (K, B, N, d_e)."""
        B, N = S.shape
        K, d = self.K, self.d
        U = S.new_zeros(K, B, N, self.d_e)
        U[..., 0] = S                                          # d = 1: s in slot 0
        lab = torch.clamp((Y * K).long(), max=K - 1)           # bin index, I_K closed at 1
        onehot = torch.nn.functional.one_hot(lab, K).permute(2, 0, 1).to(S.dtype)
        U[..., d] = onehot
        U[:, :, n:, d] = 0                                     # query labels are hidden
        U[:, :, n:, -1] = 1                                    # query flag
        return U

    def _ln(self, U, g, b):
        """LayerNorm over the feature axis with per-branch gain and bias g, b: (K, d_e)."""
        mu = U.mean(-1, keepdim=True)
        var = U.var(-1, unbiased=False, keepdim=True)
        return (U - mu) / torch.sqrt(var + self.eps) * g[:, None, None] + b[:, None, None]

    def forward(self, S, Y, n=None, stats=False):
        """S, Y: (B, n+m), rows n.. are queries (default n = N-1: one query).
        Returns p_hat: (B, K) if m = 1, else (B, m, K) (and max |U| per block if stats)."""
        if n is None:
            n = S.shape[1] - 1
        m = S.shape[1] - n
        U = self.embed(S, Y, n)
        mx = []
        for l in range(self.L):
            X = self._ln(U, self.ln1_g[l], self.ln1_b[l])
            XQ = torch.einsum("kbnd,kde->kbne", X, self.Q[l])
            XK = torch.einsum("kbnd,kde->kbne", X[:, :, :n], self.Kw[l])
            XV = torch.einsum("kbnd,kde->kbne", X[:, :, :n], self.V[l])
            KV = torch.einsum("kbnd,kbne->kbde", XK, XV) / n
            U = U + torch.einsum("kbnd,kbde->kbne", XQ, KV)
            H = self._ln(U, self.ln2_g[l], self.ln2_b[l])
            H = torch.relu(torch.einsum("kbnd,kdf->kbnf", H, self.W1[l]) + self.b1[l][:, None, None])
            U = U + torch.einsum("kbnf,kfd->kbnd", H, self.W2[l]) + self.b2[l][:, None, None]
            if stats:
                mx.append(U.detach().abs().max().item())
        z = U[:, :, n:, self.d]                                # (K, B, m)
        v = self.a0 / self.K + (self.b0 - self.a0) / self.K * torch.sigmoid(z)
        p = (v / v.sum(0, keepdim=True)).permute(1, 2, 0)      # (B, m, K)
        if m == 1:
            p = p[:, 0]
        return (p, mx) if stats else p
