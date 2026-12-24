"""Parameter-matched sequence architectures (~420k params each):
  - TransformerLM: causal multi-head self-attention with RoPE, QK-norm, SwiGLU
  - SelectiveSSMLM: Mamba-style diagonal selective state-space model + SwiGLU
  - MinGRULM: minimal input-gated recurrent network + SwiGLU

All three share identical token embeddings (tied with LM head), RMSNorm,
residual structure, and forward(tokens) -> logits interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.world import VOCAB_SIZE, SEQ_LEN


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def _precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0):
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    t = x.shape[2]
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = SEQ_LEN + 1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        cos, sin = _precompute_rope(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d_model = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(self.q_norm(q), self.rope_cos, self.rope_sin)
        k = _apply_rope(self.k_norm(k), self.rope_cos, self.rope_sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SelectiveSSMMixer(nn.Module):
    """Mamba-2 Structured State-Space Duality (SSD) selective mixer.

    Implements the exact selective recurrence per head h:
        S_t = exp(dt_t * A_h) * S_{t-1} + B_t (dt_t * u_t)^T
        y_t = C_t^T S_t + D_h * u_t
    computed in exact vectorized dual form (verified by unit test against the
    explicit step-by-step recurrence to <1e-5).
    """

    def __init__(
        self,
        d_model: int,
        d_inner: int = 128,
        n_heads: int = 4,
        d_state: int = 16,
    ):
        super().__init__()
        assert d_inner % n_heads == 0
        self.d_inner = d_inner
        self.n_heads = n_heads
        self.head_dim = d_inner // n_heads
        self.d_state = d_state

        # Single fused projection for (x_sig, z_gate, B, C, dt_raw), matching Mamba-2
        bc_dim = n_heads * d_state
        self.in_proj = nn.Linear(d_model, 2 * d_inner + 2 * bc_dim + n_heads, bias=False)
        # Fast exact causal 3-tap depthwise conv parameters
        self.conv_weight = nn.Parameter(torch.randn(3, d_inner) * 0.02)
        self.conv_bias = nn.Parameter(torch.zeros(d_inner))

        # Per-head log-decay A_h < 0 and skip connection D_h
        a_init = torch.linspace(1.0, 4.0, n_heads, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(n_heads))
        # Initialize dt bias so initial softplus(dt) sits in [0.05, 0.25]
        dt = torch.exp(torch.linspace(math.log(0.05), math.log(0.25), n_heads))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def _causal_conv3(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        w0, w1, w2 = self.conv_weight[0], self.conv_weight[1], self.conv_weight[2]
        out = x * w0 + self.conv_bias
        if x.shape[1] > 1:
            out[:, 1:, :] = out[:, 1:, :] + x[:, :-1, :] * w1
        if x.shape[1] > 2:
            out[:, 2:, :] = out[:, 2:, :] + x[:, :-2, :] * w2
        return out

    def _unpack_inputs(self, x: torch.Tensor):
        bc_dim = self.n_heads * self.d_state
        proj = self.in_proj(x)
        x_sig, z_gate, b_flat, c_flat, dt_raw = torch.split(
            proj, [self.d_inner, self.d_inner, bc_dim, bc_dim, self.n_heads], dim=-1
        )
        u = F.silu(self._causal_conv3(x_sig))  # (B, T, d_inner)
        bsz, seqlen, _ = x.shape
        u_h = u.view(bsz, seqlen, self.n_heads, self.head_dim)
        b_h = b_flat.view(bsz, seqlen, self.n_heads, self.d_state)
        c_h = c_flat.view(bsz, seqlen, self.n_heads, self.d_state)
        dt = F.softplus(dt_raw + self.dt_bias)  # (B, T, H)
        a = -torch.exp(self.A_log)  # (H,)
        return u_h, z_gate, b_h, c_h, dt, a

    def forward_recurrent(self, x: torch.Tensor) -> torch.Tensor:
        """Explicit sequential state-space scan (reference implementation for tests)."""
        bsz, seqlen, _ = x.shape
        u_h, z_gate, b_h, c_h, dt, a = self._unpack_inputs(x)
        state = x.new_zeros((bsz, self.n_heads, self.d_state, self.head_dim))
        ys = []
        for t in range(seqlen):
            alpha = torch.exp(dt[:, t] * a).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            du = u_h[:, t] * dt[:, t].unsqueeze(-1)  # (B, H, P)
            state = alpha * state + b_h[:, t].unsqueeze(-1) * du.unsqueeze(-2)
            y_t = (c_h[:, t].unsqueeze(-1) * state).sum(dim=-2) + u_h[:, t] * self.D.view(1, -1, 1)
            ys.append(y_t)
        y = torch.stack(ys, dim=1).reshape(bsz, seqlen, self.d_inner)
        return self.out_proj(y * F.silu(z_gate))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        u_h, z_gate, b_h, c_h, dt, a = self._unpack_inputs(x)

        # Log-decay cumulative sums: L[t, s] = exp(G[t] - G[s]) for t >= s, else 0
        g = dt * a.view(1, 1, self.n_heads)  # (B, T, H) <= 0
        g_cum = torch.cumsum(g, dim=1).transpose(1, 2)  # (B, H, T)
        diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # (B, H, T, T)
        causal = torch.tril(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool))
        decay = torch.where(causal, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))

        # (B, H, T, N) @ (B, H, N, T) -> (B, H, T, T)
        cb = torch.einsum("bthn,bshn->bhts", c_h, b_h)
        weights = cb * decay  # (B, H, T, T)

        du = u_h * dt.unsqueeze(-1)  # (B, T, H, P)
        y_h = torch.einsum("bhts,bshp->bthp", weights, du)
        y_h = y_h + u_h * self.D.view(1, 1, self.n_heads, 1)
        y = y_h.reshape(bsz, seqlen, self.d_inner)
        return self.out_proj(y * F.silu(z_gate))


class SSMBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = SelectiveSSMMixer(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MinGRUMixer(nn.Module):
    """Minimal gated RNN (Feng et al. 2024): h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde_t."""

    def __init__(self, d_model: int, d_hidden: int = 128):
        super().__init__()
        self.d_hidden = d_hidden
        self.to_gate = nn.Linear(d_model, d_hidden, bias=True)
        self.to_cand = nn.Linear(d_model, d_hidden, bias=False)
        self.out_proj = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        z = torch.sigmoid(self.to_gate(x))
        cand = self.to_cand(x)
        h = x.new_zeros((bsz, self.d_hidden))
        hs = []
        for t in range(seqlen):
            zt = z[:, t]
            h = (1.0 - zt) * h + zt * cand[:, t]
            hs.append(h)
        out = torch.stack(hs, dim=1)
        return self.out_proj(out)


class MinGRUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = MinGRUMixer(d_model, d_hidden=128)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class ModelConfig:
    arch: str = "transformer"  # "transformer", "ssm", "gru"
    vocab_size: int = VOCAB_SIZE
    d_model: int = 96
    n_layers: int = 4
    n_heads: int = 4
    d_ff: Optional[int] = None  # auto-matched to ~420k total params if None


class BaseSequenceLM(nn.Module):
    """Unified backbone supporting Transformer, Selective SSM, and minGRU blocks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)

        if cfg.arch == "transformer":
            d_ff = cfg.d_ff if cfg.d_ff is not None else 192
            self.blocks = nn.ModuleList(
                [TransformerBlock(cfg.d_model, cfg.n_heads, d_ff) for _ in range(cfg.n_layers)]
            )
        elif cfg.arch == "ssm":
            d_ff = cfg.d_ff if cfg.d_ff is not None else 148
            self.blocks = nn.ModuleList(
                [SSMBlock(cfg.d_model, d_ff) for _ in range(cfg.n_layers)]
            )
        elif cfg.arch == "gru":
            d_ff = cfg.d_ff if cfg.d_ff is not None else 192
            self.blocks = nn.ModuleList(
                [MinGRUBlock(cfg.d_model, d_ff) for _ in range(cfg.n_layers)]
            )
        else:
            raise ValueError(f"Unknown arch: {cfg.arch}")

        self.final_norm = RMSNorm(cfg.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith(("o_proj", "w_down", "out_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None and not name.endswith("dt_proj"):
                    nn.init.zeros_(mod.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        return F.linear(x, self.tok_emb.weight)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(arch: str = "transformer", **kwargs) -> BaseSequenceLM:
    return BaseSequenceLM(ModelConfig(arch=arch, **kwargs))


def masked_ce_loss(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy evaluated strictly on masked target positions.

    logits[:, t] predicts tokens[:, t + 1], masked by mask[:, t + 1].
    """
    pred_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    targets = tokens[:, 1:].reshape(-1)
    weights = mask[:, 1:].reshape(-1)
    per_tok = F.cross_entropy(pred_logits, targets, reduction="none")
    denom = weights.sum().clamp_min(1.0)
    return (per_tok * weights).sum() / denom
