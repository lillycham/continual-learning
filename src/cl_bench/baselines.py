"""Locked reference oracles and continual-learning baselines.

Oracles:
  - run_offline_joint_oracle: upper capacity ceiling (i.i.d. union of final world state)
  - run_fresh_episode_oracle: plasticity reference (fresh model per episode)

Continual baselines (all obey ComputeMeter & validate_learner_state):
  - VanillaAdamWLearner: sequential AdamW with persistent optimizer moments
  - EWCLearner: online diagonal empirical Fisher consolidation
  - NaiveLwFLearner: unfiltered self-distillation from frozen M_{k-1} on random vocab probes
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.world import (
    ALL_QUERY_RELS,
    ARROW,
    ATTR_BASE,
    CHAIN,
    ContinualWorld,
    ENT_OFFSET,
    EOS,
    LINK_RELS,
    PAD,
    QUERY,
    SEQ_LEN,
    SampleBatch,
    VOCAB_SIZE,
)
from cl_bench.models import build_model, masked_ce_loss
from cl_bench.harness import (
    BaseLearner,
    ComputeMeter,
    DEFAULT_BUDGET_UNITS_PER_EP,
    eval_single_target_batch,
    evaluate_episode,
    harmonic_mean,
)


def _batch_sampler(
    batch: SampleBatch, batch_size: int, rng: np.random.Generator, device: torch.device
):
    n = len(batch)
    toks_all = torch.from_numpy(batch.tokens).to(device)
    mask_all = torch.from_numpy(batch.mask).to(device)
    while True:
        idx = rng.integers(0, n, size=batch_size)
        idx_t = torch.from_numpy(idx).to(device)
        yield toks_all[idx_t], mask_all[idx_t]


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    prog = min(1.0, step / max(1, total_steps - 1))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def run_offline_joint_oracle(
    arch: str,
    world: ContinualWorld,
    device: torch.device,
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
) -> Dict[str, Any]:
    """Upper capacity ceiling: train one model i.i.d. on final world state."""
    t0 = time.perf_counter()
    torch.manual_seed(world.seed)
    rng = np.random.default_rng(world.seed)
    model = build_model(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    sampler = _batch_sampler(world.offline_joint_train, batch_size, rng, device)
    model.train()
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        toks, mask = next(sampler)
        opt.zero_grad(set_to_none=True)
        loss = masked_ce_loss(model(toks), toks, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    ev = evaluate_episode(model, world.final_eval, device)
    ev["S_score"] = harmonic_mean([ev["R_all"], ev["U_all"], ev["P_new"], ev["G_chain"]])
    ev["n_params"] = model.num_parameters()
    ev["wall_seconds"] = time.perf_counter() - t0
    ev["arch"] = arch
    ev["world_seed"] = world.seed
    return ev


def run_fresh_episode_oracle(
    arch: str,
    world: ContinualWorld,
    device: torch.device,
    budget_per_ep: int = DEFAULT_BUDGET_UNITS_PER_EP,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
) -> Dict[str, Any]:
    """Plasticity reference: fresh model trained on each episode alone."""
    t0 = time.perf_counter()
    p_finals: List[float] = []
    p_aucs: List[float] = []

    for ep_data in world.episodes:
        ep = ep_data.episode
        torch.manual_seed(world.seed * 100 + ep)
        rng = np.random.default_rng(world.seed * 100 + ep)
        model = build_model(arch).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        meter = ComputeMeter(budget_per_ep)

        step_cost = 3 * batch_size
        total_steps = budget_per_ep // step_cost
        sampler = _batch_sampler(ep_data.train, batch_size, rng, device)

        ckpts_done = [False, False, False]
        ckpt_accs: List[float] = []
        model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost):
                break
            cur_lr = _cosine_lr(step, total_steps, lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(model(toks), toks, mask)
            loss.backward()
            meter.record_train_step(batch_size)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            frac = meter.fraction_used
            for idx, thr in enumerate((0.25, 0.50, 0.75)):
                if (not ckpts_done[idx]) and frac >= thr:
                    ckpts_done[idx] = True
                    ckpt_accs.append(
                        eval_single_target_batch(model, ep_data.eval_sets.new_facts, device)["acc"]
                    )
                    model.train()

        final_acc = eval_single_target_batch(model, ep_data.eval_sets.new_facts, device)["acc"]
        while len(ckpt_accs) < 3:
            ckpt_accs.append(final_acc)
        ckpt_accs.append(final_acc)
        p_finals.append(final_acc)
        p_aucs.append(float(np.mean(ckpt_accs)))

    return {
        "arch": arch,
        "world_seed": world.seed,
        "P_finals": p_finals,
        "P_aucs": p_aucs,
        "P_mean": float(np.mean(p_finals)),
        "P_auc_mean": float(np.mean(p_aucs)),
        "wall_seconds": time.perf_counter() - t0,
    }


class VanillaAdamWLearner(BaseLearner):
    """Baseline 0: sequential AdamW keeping continuous optimizer moments across episodes."""

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        batch_size: int = 64,
    ):
        super().__init__(build_model(arch), device, seed)
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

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

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost):
                break
            cur_lr = _cosine_lr(step, total_steps, self.lr)
            for pg in self.opt.param_groups:
                pg["lr"] = cur_lr
            toks, mask = next(sampler)
            self.opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            loss.backward()
            meter.record_train_step(self.batch_size)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

    def persistent_state(self) -> Any:
        # AdamW carries exp_avg and exp_avg_sq (2.0x base params)
        aux: Dict[str, torch.Tensor] = {}
        for idx, p in enumerate(self.model.parameters()):
            st = self.opt.state.get(p)
            if st is not None:
                if "exp_avg" in st:
                    aux[f"m_{idx}"] = st["exp_avg"]
                if "exp_avg_sq" in st:
                    aux[f"v_{idx}"] = st["exp_avg_sq"]
        return aux


class EWCLearner(BaseLearner):
    """Baseline 1: Online diagonal EWC (anchor + running Fisher, fresh Adam per episode)."""

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        batch_size: int = 64,
        ewc_lambda: float = 200.0,
        fisher_gamma: float = 0.85,
    ):
        super().__init__(build_model(arch), device, seed)
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.ewc_lambda = ewc_lambda
        self.fisher_gamma = fisher_gamma
        self.anchor: Optional[Dict[str, torch.Tensor]] = None
        self.fisher: Optional[Dict[str, torch.Tensor]] = None

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        # Reserve compute at the end of the episode to estimate empirical Fisher over train_batch
        n_train = len(train_batch)
        fisher_cost = 3 * n_train
        train_budget = max(0, meter.remaining() - fisher_cost)
        step_cost = 3 * self.batch_size
        total_steps = train_budget // step_cost

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sampler = _batch_sampler(train_batch, self.batch_size, rng, self.device)

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost + fisher_cost):
                break
            cur_lr = _cosine_lr(step, total_steps, self.lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            if self.anchor is not None and self.fisher is not None:
                reg = torch.zeros((), device=self.device)
                for name, p in self.model.named_parameters():
                    reg = reg + (self.fisher[name] * (p - self.anchor[name]).pow(2)).sum()
                loss = loss + 0.5 * self.ewc_lambda * reg
            loss.backward()
            meter.record_train_step(self.batch_size)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        # Estimate empirical diagonal Fisher on current episode data (paid from ComputeMeter)
        new_fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        toks_all = torch.from_numpy(train_batch.tokens).to(self.device)
        mask_all = torch.from_numpy(train_batch.mask).to(self.device)
        n_chunks = 0
        for start in range(0, n_train, self.batch_size):
            end = min(n_train, start + self.batch_size)
            chunk_n = end - start
            if not meter.can_afford(3 * chunk_n):
                break
            self.model.zero_grad(set_to_none=True)
            loss_f = masked_ce_loss(
                self.model(toks_all[start:end]), toks_all[start:end], mask_all[start:end]
            )
            loss_f.backward()
            meter.record_train_step(chunk_n)
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    new_fisher[n].add_(p.grad.detach().pow(2))
            n_chunks += 1

        if n_chunks > 0:
            for n in new_fisher:
                new_fisher[n].div_(n_chunks)
        if self.fisher is None:
            self.fisher = new_fisher
        else:
            for n in self.fisher:
                self.fisher[n] = self.fisher_gamma * self.fisher[n] + new_fisher[n]
        self.anchor = {n: p.detach().clone() for n, p in self.model.named_parameters()}

    def persistent_state(self) -> Any:
        # 2.0x base params (anchor + fisher); Adam is freshly created each episode
        return {"anchor": self.anchor, "fisher": self.fisher}


class NaiveLwFLearner(BaseLearner):
    """Baseline 2: Unfiltered Learning-without-Forgetting on uniform random vocab probes.

    Carries only a frozen snapshot of M_{k-1} (1.0x params). Does NOT know which
    entities or facts were previously seen: probes random (entity, rel) and CHAIN
    prompts across the full entity range and distills teacher logits alongside
    current-episode CE loss.
    """

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 3e-3,
        weight_decay: float = 0.01,
        batch_size: int = 64,
        probe_batch: int = 64,
        kd_weight: float = 1.0,
        kd_temp: float = 2.0,
    ):
        super().__init__(build_model(arch), device, seed)
        self.arch = arch
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.probe_batch = probe_batch
        self.kd_weight = kd_weight
        self.kd_temp = kd_temp
        self.teacher: Optional[nn.Module] = None

    def _sample_random_probes(self, n: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample uniform random QUERY (75%) and CHAIN (25%) prompts over full vocab."""
        n_q = (3 * n) // 4
        n_c = n - n_q
        toks = np.full((n, SEQ_LEN), PAD, dtype=np.int64)
        mask = np.zeros((n, SEQ_LEN), dtype=np.float32)

        # Random QUERY prompts: [QUERY, rand_ent, rand_rel, ARROW, PAD, EOS, PAD]
        toks[:n_q, 0] = QUERY
        toks[:n_q, 1] = rng.integers(ENT_OFFSET, VOCAB_SIZE, size=n_q)
        toks[:n_q, 2] = rng.choice(ALL_QUERY_RELS, size=n_q)
        toks[:n_q, 3] = ARROW
        mask[:n_q, 4] = 1.0

        # Random CHAIN prompts: [CHAIN, r2, e1, l1, ARROW, e2, r2, ARROW, PAD]
        if n_c > 0:
            r2s = rng.choice(ATTR_BASE, size=n_c)
            toks[n_q:, 0] = CHAIN
            toks[n_q:, 1] = r2s
            toks[n_q:, 2] = rng.integers(ENT_OFFSET, VOCAB_SIZE, size=n_c)
            toks[n_q:, 3] = rng.choice(LINK_RELS, size=n_c)
            toks[n_q:, 4] = ARROW
            toks[n_q:, 5] = rng.integers(ENT_OFFSET, VOCAB_SIZE, size=n_c)
            toks[n_q:, 6] = r2s
            toks[n_q:, 7] = ARROW
            mask[n_q:, 5] = 1.0
            mask[n_q:, 6] = 1.0
            mask[n_q:, 7] = 1.0
            mask[n_q:, 8] = 1.0

        return torch.from_numpy(toks).to(self.device), torch.from_numpy(mask).to(self.device)

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sampler = _batch_sampler(train_batch, self.batch_size, rng, self.device)

        has_teacher = self.teacher is not None
        # Teacher forward (1*P) + student probe fwd+bwd (3*P) + train fwd+bwd (3*B)
        step_cost = 3 * self.batch_size + (4 * self.probe_batch if has_teacher else 0)
        total_steps = meter.remaining() // step_cost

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

            if has_teacher:
                p_toks, p_mask = self._sample_random_probes(self.probe_batch, rng)
                with torch.no_grad():
                    t_logits = self.teacher(p_toks)[:, :-1, :]
                s_logits = self.model(p_toks)[:, :-1, :]
                T = self.kd_temp
                log_p_s = F.log_softmax(s_logits / T, dim=-1)
                p_t = F.softmax(t_logits / T, dim=-1)
                kl = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (T * T)
                w = p_mask[:, 1:]
                kd_loss = (kl * w).sum() / w.sum().clamp_min(1.0)
                loss = loss + self.kd_weight * kd_loss
                meter.record_forward(self.probe_batch)  # teacher forward
                meter.record_train_step(self.probe_batch)  # student probe fwd+bwd

            loss.backward()
            meter.record_train_step(self.batch_size)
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
