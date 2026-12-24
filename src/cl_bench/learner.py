"""Mutable continual-learning research target for the autoresearch loop.

Exp 04 (Track B2 - Stochastic Conflict-Masked Confidence-Gated Pseudorehearsal):
Zero raw-data replay; persistent state between episodes is strictly the frozen
teacher M_{k-1} (1.0x params).

Hypothesis: Amortizing frozen-teacher screening once at the start of episode k
(instead of re-querying M_{k-1} every step) + using batch_size=32 doubles
optimizer steps per FLOP while restricting student backward compute strictly to
high-confidence, non-conflicting pseudo-memories (both global stochastic probes
and episode-context sibling probes).
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.models import build_model, masked_ce_loss
from cl_bench.harness import BaseLearner, ComputeMeter
from cl_bench.world import (
    ALL_QUERY_RELS,
    ARROW,
    CHAIN,
    ENT_OFFSET,
    EOS,
    PAD,
    QUERY,
    SEQ_LEN,
    SampleBatch,
    VOCAB_SIZE,
)
from cl_bench.baselines import _batch_sampler, _cosine_lr


class AmortizedPseudorehearsalLearner(BaseLearner):
    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 4e-3,
        weight_decay: float = 0.01,
        train_batch_size: int = 32,
        pseudo_batch_size: int = 32,
        n_global_probes: int = 2000,
        conf_threshold: float = 0.65,
        pseudo_loss_weight: float = 1.0,
        label_smoothing: float = 0.02,
    ):
        super().__init__(build_model(arch), device, seed)
        self.arch = arch
        self.lr = lr
        self.weight_decay = weight_decay
        self.train_batch_size = train_batch_size
        self.pseudo_batch_size = pseudo_batch_size
        self.n_global_probes = n_global_probes
        self.conf_threshold = conf_threshold
        self.pseudo_loss_weight = pseudo_loss_weight
        self.label_smoothing = label_smoothing
        self.teacher: Optional[nn.Module] = None

    def _extract_episode_context(
        self, train_batch: SampleBatch
    ) -> Tuple[Set[Tuple[int, int]], np.ndarray]:
        conflict_keys: Set[Tuple[int, int]] = set()
        active_ents: Set[int] = set()
        for row in train_batch.tokens:
            kind = int(row[0])
            if kind == QUERY:
                e, r = int(row[1]), int(row[2])
                conflict_keys.add((e, r))
                active_ents.add(e)
            elif kind == CHAIN:
                e1, l1, r2, e2 = int(row[2]), int(row[3]), int(row[1]), int(row[5])
                conflict_keys.add((e1, l1))
                conflict_keys.add((e2, r2))
                active_ents.add(e1)
                active_ents.add(e2)
        return conflict_keys, np.array(sorted(active_ents), dtype=np.int64)

    @torch.no_grad()
    def _build_ephemeral_pseudo_bank(
        self,
        rng: np.random.Generator,
        conflict_keys: Set[Tuple[int, int]],
        active_ents: np.ndarray,
        meter: ComputeMeter,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Query frozen teacher M_{k-1} once (billed to ComputeMeter) to harvest
        confident, non-conflicting pseudo-facts. Discarded at end of episode.
        """
        assert self.teacher is not None
        self.teacher.eval()
        seen_probes: Set[Tuple[int, int]] = set()
        probe_rows = []

        # 1. Targeted sibling probes around entities active in current episode
        for e in active_ents:
            ei = int(e)
            for r in ALL_QUERY_RELS:
                if (ei, r) not in conflict_keys and (ei, r) not in seen_probes:
                    seen_probes.add((ei, r))
                    probe_rows.append([QUERY, ei, r, ARROW, PAD, EOS, PAD, PAD, PAD])

        # 2. Stochastic global probes across the full vocabulary entity range
        cand_e = rng.integers(ENT_OFFSET, VOCAB_SIZE, size=self.n_global_probes)
        cand_r = rng.choice(ALL_QUERY_RELS, size=self.n_global_probes)
        for e, r in zip(cand_e, cand_r):
            ei, ri = int(e), int(r)
            if (ei, ri) not in conflict_keys and (ei, ri) not in seen_probes:
                seen_probes.add((ei, ri))
                probe_rows.append([QUERY, ei, ri, ARROW, PAD, EOS, PAD, PAD, PAD])

        if not probe_rows:
            return None

        # Cap scan so it never exceeds 12% of episode compute budget
        max_scan = min(len(probe_rows), int(meter.remaining() * 0.12))
        if max_scan < 16:
            return None
        probe_np = np.array(probe_rows[:max_scan], dtype=np.int64)

        kept_toks = []
        kept_targets = []
        kept_confs = []
        chunk = 256
        for start in range(0, len(probe_np), chunk):
            end = min(len(probe_np), start + chunk)
            n_c = end - start
            if not meter.can_afford(n_c):
                break
            c_toks = torch.from_numpy(probe_np[start:end, :4]).to(self.device)
            logits = self.teacher(c_toks)[:, 3, :]
            meter.record_forward(n_c)
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)
            keep = conf >= self.conf_threshold
            if keep.any():
                kept_toks.append(c_toks[keep])
                kept_targets.append(pred[keep])
                kept_confs.append(conf[keep])

        if not kept_toks:
            return None
        return (
            torch.cat(kept_toks, dim=0),
            torch.cat(kept_targets, dim=0),
            torch.cat(kept_confs, dim=0),
        )

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        conflict_keys, active_ents = self._extract_episode_context(train_batch)

        pseudo_bank = None
        if self.teacher is not None:
            pseudo_bank = self._build_ephemeral_pseudo_bank(
                rng, conflict_keys, active_ents, meter
            )

        emb_params = [p for n, p in self.model.named_parameters() if n == "tok_emb.weight"]
        other_params = [p for n, p in self.model.named_parameters() if n != "tok_emb.weight"]
        opt = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": self.lr, "weight_decay": 0.0},
                {"params": other_params, "lr": self.lr, "weight_decay": self.weight_decay},
            ]
        )
        sampler = _batch_sampler(train_batch, self.train_batch_size, rng, self.device)

        use_pseudo = pseudo_bank is not None and len(pseudo_bank[0]) > 0
        p_bsz = min(self.pseudo_batch_size, len(pseudo_bank[0])) if use_pseudo else 0
        step_cost = 3 * (self.train_batch_size + p_bsz)
        total_steps = max(1, meter.remaining() // step_cost)

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost):
                break
            cur_lr = _cosine_lr(step, total_steps, self.lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            meter.record_train_step(self.train_batch_size)

            if use_pseudo:
                p_toks_all, p_tgt_all, p_conf_all = pseudo_bank
                p_idx = torch.from_numpy(rng.integers(0, len(p_toks_all), size=p_bsz)).to(self.device)
                s_logits = self.model(p_toks_all[p_idx])[:, 3, :]
                ce = F.cross_entropy(
                    s_logits, p_tgt_all[p_idx], reduction="none", label_smoothing=self.label_smoothing
                )
                w = p_conf_all[p_idx]
                p_loss = (ce * w).sum() / w.sum().clamp_min(1e-6)
                loss = loss + self.pseudo_loss_weight * p_loss
                meter.record_train_step(p_bsz)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        self.teacher = copy.deepcopy(self.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def persistent_state(self) -> Any:
        if self.teacher is None:
            return None
        return {f"t_{i}": p for i, p in enumerate(self.teacher.parameters())}


def build_learner(arch: str, device: torch.device, seed: int = 0) -> BaseLearner:
    return AmortizedPseudorehearsalLearner(arch=arch, device=device, seed=seed)
