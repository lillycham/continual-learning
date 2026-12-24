"""Mutable continual-learning research target for the autoresearch loop.

Exp 05 (Track A3 - Pure Weight-Space CL, ZERO Self-Replay / ZERO Teacher Probing):
Combines four pure weight-space mechanisms:
  1. Frozen unit-normalized ETF output prototypes (eliminates softmax repulsion
     on inactive entity rows and fixes target geometry across all 10 episodes).
  2. Wider Sparse Top-k MLP replacing dense SwiGLU at matched parameter count
     (2 * d * d_sparse vs 3 * d * d_ff -> 1.5x more neurons, only top-k active
     per token, reducing cross-fact and sibling interference).
  3. Normalized Memory Aware Synapses (MAS: |d ||h||^2 / d theta|) importance
     on shared backbone parameters — unlike empirical CE Fisher, MAS does NOT
     vanish when cross-entropy converges to zero!
  4. Fresh AdamW per episode, zero weight decay on tok_emb, batch_size=32.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.models import (
    CausalSelfAttention,
    MinGRUMixer,
    ModelConfig,
    RMSNorm,
    SelectiveSSMMixer,
    masked_ce_loss,
)
from cl_bench.harness import BaseLearner, ComputeMeter
from cl_bench.world import SampleBatch
from cl_bench.baselines import _batch_sampler, _cosine_lr


class SparseTopKMLP(nn.Module):
    """Parameter-matched wider sparse Top-k MLP (replaces 3-matrix SwiGLU with 2 matrices)."""

    def __init__(self, d_model: int, d_hidden: int, k: int = 24):
        super().__init__()
        self.k = min(k, d_hidden)
        self.w_in = nn.Linear(d_model, d_hidden, bias=False)
        self.w_out = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_in(x))
        # Keep only top-k activations per token position (exact gradient through selected units)
        vals, idx = torch.topk(h, self.k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(-1, idx, vals)
        return self.w_out(sparse)


class SparseBlock(nn.Module):
    def __init__(self, arch: str, d_model: int, n_heads: int, d_sparse: int, topk: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        if arch == "transformer":
            self.mixer = CausalSelfAttention(d_model, n_heads)
        elif arch == "ssm":
            self.mixer = SelectiveSSMMixer(d_model)
        elif arch == "gru":
            self.mixer = MinGRUMixer(d_model, d_hidden=128)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = SparseTopKMLP(d_model, d_sparse, k=topk)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SparseETFLM(nn.Module):
    """Parameter-matched (~421k) backbone with Sparse Top-k MLPs and frozen ETF readout."""

    def __init__(self, cfg: ModelConfig, topk: int = 24, head_seed: int = 12345):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Match 3*d_ff SwiGLU params with 2*d_sparse: d_sparse = 1.5 * d_ff
        d_sparse = 288 if cfg.arch in ("transformer", "gru") else 222
        self.blocks = nn.ModuleList(
            [SparseBlock(cfg.arch, cfg.d_model, cfg.n_heads, d_sparse, topk) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        gen = torch.Generator().manual_seed(head_seed)
        proto = F.normalize(torch.randn(cfg.vocab_size, cfg.d_model, generator=gen), dim=-1)
        self.register_buffer("out_prototypes", proto, persistent=True)
        self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(cfg.d_model)))
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith(("o_proj", "w_out", "out_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(self.forward_features(tokens), dim=-1)
        return self.logit_scale * F.linear(x_norm, self.out_prototypes)


class SparseMASLearner(BaseLearner):
    """Pure weight-space CL: Sparse Top-k MLP + Frozen ETF Head + Normalized MAS."""

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 4e-3,
        emb_lr: float = 8e-3,
        batch_size: int = 32,
        topk: int = 24,
        mas_lambda: float = 8.0,
        mas_gamma: float = 0.90,
        emb_mas_scale: float = 0.15,
    ):
        model = SparseETFLM(ModelConfig(arch=arch), topk=topk, head_seed=12345 + seed)
        super().__init__(model, device, seed)
        self.lr = lr
        self.emb_lr = emb_lr
        self.batch_size = batch_size
        self.mas_lambda = mas_lambda
        self.mas_gamma = mas_gamma
        self.emb_mas_scale = emb_mas_scale
        self.anchor: Optional[Dict[str, torch.Tensor]] = None
        self.omega: Optional[Dict[str, torch.Tensor]] = None

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        n_train = len(train_batch)
        mas_cost = 3 * n_train
        train_budget = max(0, meter.remaining() - mas_cost)
        step_cost = 3 * self.batch_size
        total_steps = max(1, train_budget // step_cost)
        sampler = _batch_sampler(train_batch, self.batch_size, rng, self.device)

        emb_params = [p for n, p in self.model.named_parameters() if n == "tok_emb.weight"]
        bb_params = [p for n, p in self.model.named_parameters() if n != "tok_emb.weight"]
        opt = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": self.emb_lr, "weight_decay": 0.0},
                {"params": bb_params, "lr": self.lr, "weight_decay": 0.01 if episode_idx == 0 else 0.0},
            ]
        )

        # Normalize omega across shared params so mas_lambda is scale-invariant
        norm_omega: Optional[Dict[str, torch.Tensor]] = None
        if self.omega is not None and self.anchor is not None:
            bb_means = [
                v.mean().item() for k, v in self.omega.items() if k != "tok_emb.weight"
            ]
            bb_scale = max(float(np.mean(bb_means)), 1e-8)
            emb_scale = max(float(self.omega["tok_emb.weight"].mean().item()), 1e-8)
            norm_omega = {}
            for k, v in self.omega.items():
                if k == "tok_emb.weight":
                    norm_omega[k] = (v / emb_scale) * self.emb_mas_scale
                else:
                    norm_omega[k] = v / bb_scale

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost + mas_cost):
                break
            opt.param_groups[0]["lr"] = _cosine_lr(step, total_steps, self.emb_lr)
            opt.param_groups[1]["lr"] = _cosine_lr(step, total_steps, self.lr)

            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)

            if norm_omega is not None and self.anchor is not None:
                reg = torch.zeros((), device=self.device)
                for n, p in self.model.named_parameters():
                    reg = reg + (norm_omega[n] * (p - self.anchor[n]).pow(2)).sum()
                loss = loss + 0.5 * self.mas_lambda * reg

            loss.backward()
            meter.record_train_step(self.batch_size)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        # Estimate MAS importance: E[ |d ||logits_target||_2^2 / d theta| ] (non-vanishing!)
        new_omega = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        toks_all = torch.from_numpy(train_batch.tokens).to(self.device)
        mask_all = torch.from_numpy(train_batch.mask).to(self.device)
        n_chunks = 0
        for start in range(0, n_train, self.batch_size):
            end = min(n_train, start + self.batch_size)
            c_n = end - start
            if not meter.can_afford(3 * c_n):
                break
            self.model.zero_grad(set_to_none=True)
            feats = self.model.forward_features(toks_all[start:end])[:, :-1, :]
            w = mask_all[start:end, 1:]
            # L2-squared norm of pre-head representation at target positions
            obj = (feats.pow(2).sum(dim=-1) * w).sum() / w.sum().clamp_min(1.0)
            obj.backward()
            meter.record_train_step(c_n)
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    new_omega[n].add_(p.grad.detach().abs())
            n_chunks += 1

        if n_chunks > 0:
            for n in new_omega:
                new_omega[n].div_(n_chunks)
        if self.omega is None:
            self.omega = new_omega
        else:
            for n in self.omega:
                self.omega[n] = self.mas_gamma * self.omega[n] + new_omega[n]
        self.anchor = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    def persistent_state(self) -> Any:
        # anchor (1.0x) + omega (1.0x) + out_prototypes (0.12x) = 2.12x <= 2.5x ceiling
        return {
            "anchor": self.anchor,
            "omega": self.omega,
            "out_prototypes": self.model.out_prototypes,
        }


def build_learner(arch: str, device: torch.device, seed: int = 0) -> BaseLearner:
    return SparseMASLearner(arch=arch, device=device, seed=seed)
