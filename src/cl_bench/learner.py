"""Mutable continual-learning research target for the autoresearch loop.

Exp 02 (Track A - Weight-Space): Fixed Normalized Output Prototypes (ETF-style
untied readout) + Representation-Circuit Separation (high-LR plastic entity
embeddings, regularized shared relational backbone frozen after Episode 1).

Hypothesis: Untying the readout head into a frozen unit-normalized prototype
matrix eliminates softmax repulsion gradients on inactive old entity embeddings,
while regularizing the shared backbone in Episodes 0-1 and freezing it afterward
forces entity facts to live in tok_emb[e] with zero drift on untouched entities.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.models import BaseSequenceLM, ModelConfig, masked_ce_loss
from cl_bench.harness import BaseLearner, ComputeMeter
from cl_bench.world import ENT_OFFSET, SampleBatch, VOCAB_SIZE
from cl_bench.baselines import _batch_sampler, _cosine_lr


class FixedHeadSequenceLM(BaseSequenceLM):
    """BaseSequenceLM with a frozen unit-normalized quasi-orthogonal output head."""

    def __init__(self, cfg: ModelConfig, head_seed: int = 12345):
        super().__init__(cfg)
        # Generate deterministic normalized random prototypes (quasi-orthogonal in R^96)
        gen = torch.Generator().manual_seed(head_seed)
        proto = torch.randn(cfg.vocab_size, cfg.d_model, generator=gen)
        proto = F.normalize(proto, dim=-1)
        self.register_buffer("out_prototypes", proto, persistent=True)
        # Learnable temperature/scale (1 param)
        self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(cfg.d_model)))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        x_norm = F.normalize(x, dim=-1)
        return self.logit_scale * F.linear(x_norm, self.out_prototypes)


class RepCircuitSeparationLearner(BaseLearner):
    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        emb_lr_early: float = 2e-2,
        emb_lr_late: float = 3e-2,
        backbone_lr_ep0: float = 3e-3,
        backbone_lr_ep1: float = 1e-3,
        backbone_wd_early: float = 0.05,
        batch_size: int = 64,
    ):
        model = FixedHeadSequenceLM(ModelConfig(arch=arch), head_seed=12345 + seed)
        super().__init__(model, device, seed)
        self.emb_lr_early = emb_lr_early
        self.emb_lr_late = emb_lr_late
        self.backbone_lr_ep0 = backbone_lr_ep0
        self.backbone_lr_ep1 = backbone_lr_ep1
        self.backbone_wd_early = backbone_wd_early
        self.batch_size = batch_size

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        step_cost = 3 * self.batch_size
        total_steps = meter.remaining() // step_cost
        sampler = _batch_sampler(train_batch, self.batch_size, rng, self.device)

        freeze_backbone = episode_idx >= 2
        emb_lr = self.emb_lr_early if episode_idx <= 1 else self.emb_lr_late
        bb_lr = self.backbone_lr_ep0 if episode_idx == 0 else self.backbone_lr_ep1

        emb_params = []
        bb_params = []
        for name, p in self.model.named_parameters():
            if name == "tok_emb.weight":
                p.requires_grad_(True)
                emb_params.append(p)
            else:
                p.requires_grad_(not freeze_backbone)
                if not freeze_backbone:
                    bb_params.append(p)

        param_groups = [{"params": emb_params, "lr": emb_lr, "weight_decay": 0.0}]
        if bb_params:
            param_groups.append(
                {"params": bb_params, "lr": bb_lr, "weight_decay": self.backbone_wd_early}
            )
        opt = torch.optim.AdamW(param_groups)

        # After ep 1, also freeze non-entity token rows (specials + relations) via grad mask
        ent_grad_mask = None
        if freeze_backbone:
            ent_grad_mask = torch.zeros(VOCAB_SIZE, 1, device=self.device)
            ent_grad_mask[ENT_OFFSET:, :] = 1.0

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost):
                break
            opt.param_groups[0]["lr"] = _cosine_lr(step, total_steps, emb_lr)
            if len(opt.param_groups) > 1:
                opt.param_groups[1]["lr"] = _cosine_lr(step, total_steps, bb_lr)

            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            loss.backward()
            meter.record_train_step(self.batch_size)

            if ent_grad_mask is not None and self.model.tok_emb.weight.grad is not None:
                self.model.tok_emb.weight.grad.mul_(ent_grad_mask)

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        # Re-enable requires_grad for clean inspection
        for p in self.model.parameters():
            p.requires_grad_(True)

    def persistent_state(self) -> Any:
        return {"out_prototypes": self.model.out_prototypes}


def build_learner(arch: str, device: torch.device, seed: int = 0) -> BaseLearner:
    return RepCircuitSeparationLearner(arch=arch, device=device, seed=seed)
