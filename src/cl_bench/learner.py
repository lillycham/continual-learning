"""Mutable continual-learning research target for the autoresearch loop.

Exp 07 (Track B3 - Self-Calibrated Epistemic Pseudorehearsal):
Zero raw-data replay; persistent state between episodes is strictly the frozen
teacher M_{k-1} (1.0x params).

Key discovery from calibration diagnostic:
  Standard CE models assign >0.95 confidence to ~33% of completely unseen
  entities (and >0.50 to 79% of unseen relations on seen entities), poisoning
  data-free self-distillation with hallucinated pseudo-facts.

Mechanism ("Know What You Don't Know"):
  1. Inductive Outlier Exposure (uniform-entropy calibration): train the model
     to output near-uniform entropy on unknown (e, r) probes (probes absent from
     current episode k AND low-confidence under M_{k-1}). This drops teacher
     false positives from 74% -> ~0% while retaining ~99% recall on true memories.
  2. Episode-start teacher wake-scan (strictly billed to ComputeMeter): query
     frozen M_{k-1} on stochastic non-conflicting probes; split cleanly into
     confident pseudo-memories (conf >= tau_hi) and verified unknowns (conf <= tau_lo).
  3. Adaptive train/pseudo batch allocation scaling with harvested memory size
     so early episodes prioritize plasticity and late episodes cover all memories.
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


class SelfCalibratedContinualLearner(BaseLearner):
    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 4e-3,
        weight_decay: float = 0.01,
        max_scan_probes: int = 2000,
        conf_hi: float = 0.45,
        conf_lo: float = 0.15,
        ood_batch_size: int = 8,
        ood_weight: float = 0.15,
        pseudo_weight: float = 1.2,
        label_smoothing: float = 0.01,
    ):
        super().__init__(build_model(arch), device, seed)
        self.arch = arch
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_scan_probes = max_scan_probes
        self.conf_hi = conf_hi
        self.conf_lo = conf_lo
        self.ood_batch_size = ood_batch_size
        self.ood_weight = ood_weight
        self.pseudo_weight = pseudo_weight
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
    def _wake_scan(
        self,
        rng: np.random.Generator,
        conflict_keys: Set[Tuple[int, int]],
        active_ents: np.ndarray,
        meter: ComputeMeter,
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        """Query frozen M_{k-1} on non-conflicting probes to separate known memories
        (conf >= conf_hi) from verified unknowns (conf <= conf_lo).
        """
        assert self.teacher is not None
        self.teacher.eval()

        # Build pool of unique non-conflicting candidate probes:
        # prioritize episode-context sibling probes first, then random sample without replacement
        sib_probes = []
        sib_set: Set[Tuple[int, int]] = set()
        for e in active_ents:
            ei = int(e)
            for r in ALL_QUERY_RELS:
                if (ei, r) not in conflict_keys:
                    sib_probes.append((ei, r))
                    sib_set.add((ei, r))

        rest_probes = [
            (e, r)
            for e in range(ENT_OFFSET, VOCAB_SIZE)
            for r in ALL_QUERY_RELS
            if (e, r) not in conflict_keys and (e, r) not in sib_set
        ]
        rng.shuffle(rest_probes)

        budget_cap = min(self.max_scan_probes, int(meter.remaining() * 0.12))
        chosen = sib_probes + rest_probes[: max(0, budget_cap - len(sib_probes))]
        chosen = chosen[:budget_cap]
        if not chosen:
            return None, None

        probe_arr = np.empty((len(chosen), 4), dtype=np.int64)
        probe_arr[:, 0] = QUERY
        probe_arr[:, 1] = [p[0] for p in chosen]
        probe_arr[:, 2] = [p[1] for p in chosen]
        probe_arr[:, 3] = ARROW

        kept_toks, kept_tgts, kept_confs = [], [], []
        unk_toks = []
        chunk = 256
        for start in range(0, len(probe_arr), chunk):
            end = min(len(probe_arr), start + chunk)
            n_c = end - start
            if not meter.can_afford(n_c):
                break
            c_t = torch.from_numpy(probe_arr[start:end]).to(self.device)
            logits = self.teacher(c_t)[:, 3, :]
            meter.record_forward(n_c)
            probs = F.softmax(logits, dim=-1)
            conf, pred = probs.max(dim=-1)

            hi = conf >= self.conf_hi
            if hi.any():
                kept_toks.append(c_t[hi])
                kept_tgts.append(pred[hi])
                kept_confs.append(conf[hi])

            lo = conf <= self.conf_lo
            if lo.any():
                unk_toks.append(c_t[lo])

        pseudo = (
            (torch.cat(kept_toks, dim=0), torch.cat(kept_tgts, dim=0), torch.cat(kept_confs, dim=0))
            if kept_toks
            else None
        )
        unknowns = torch.cat(unk_toks, dim=0) if unk_toks else None
        return pseudo, unknowns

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
        unknown_pool = None
        if self.teacher is not None:
            pseudo_bank, unknown_pool = self._wake_scan(rng, conflict_keys, active_ents, meter)
        else:
            # Episode 0: any non-episode (e, r) is unknown -> build ephemeral OOD calibration pool
            cand = [
                [QUERY, e, r, ARROW]
                for e in range(ENT_OFFSET, VOCAB_SIZE)
                for r in ALL_QUERY_RELS
                if (e, r) not in conflict_keys
            ]
            rng.shuffle(cand)
            unknown_pool = torch.tensor(cand[:1024], dtype=torch.long, device=self.device)

        emb_params = [p for n, p in self.model.named_parameters() if n == "tok_emb.weight"]
        other_params = [p for n, p in self.model.named_parameters() if n != "tok_emb.weight"]
        opt = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": self.lr, "weight_decay": 0.0},
                {"params": other_params, "lr": self.lr, "weight_decay": self.weight_decay},
            ]
        )

        # Adaptive batch split between current episode and harvested pseudo-memories
        n_pseudo = len(pseudo_bank[0]) if pseudo_bank is not None else 0
        if n_pseudo == 0:
            t_bs, p_bs = 32, 0
        else:
            # Scale pseudo batch with ratio of old memories to new examples (total ~64)
            ratio = n_pseudo / max(1, n_pseudo + len(train_batch))
            p_bs = int(np.clip(round(64 * ratio), 16, 44))
            t_bs = int(np.clip(64 - p_bs, 20, 36))
            p_bs = min(p_bs, n_pseudo)

        o_bs = min(self.ood_batch_size, len(unknown_pool)) if unknown_pool is not None else 0
        step_cost = 3 * (t_bs + p_bs + o_bs)
        total_steps = max(1, meter.remaining() // step_cost)
        sampler = _batch_sampler(train_batch, t_bs, rng, self.device)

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
            meter.record_train_step(t_bs)

            if p_bs > 0 and pseudo_bank is not None:
                p_toks_all, p_tgt_all, p_conf_all = pseudo_bank
                p_idx = torch.from_numpy(rng.integers(0, len(p_toks_all), size=p_bs)).to(self.device)
                s_logits = self.model(p_toks_all[p_idx])[:, 3, :]
                ce = F.cross_entropy(
                    s_logits, p_tgt_all[p_idx], reduction="none", label_smoothing=self.label_smoothing
                )
                w = p_conf_all[p_idx]
                p_loss = (ce * w).sum() / w.sum().clamp_min(1e-6)
                loss = loss + self.pseudo_weight * p_loss
                meter.record_train_step(p_bs)

            if o_bs > 0 and unknown_pool is not None:
                o_idx = torch.from_numpy(rng.integers(0, len(unknown_pool), size=o_bs)).to(self.device)
                o_logits = self.model(unknown_pool[o_idx])[:, 3, :]
                # Uniform target cross-entropy = -mean(log_softmax) pushes OOD outputs flat
                ood_loss = -F.log_softmax(o_logits, dim=-1).mean()
                loss = loss + self.ood_weight * ood_loss
                meter.record_train_step(o_bs)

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
    return SelfCalibratedContinualLearner(arch=arch, device=device, seed=seed)
