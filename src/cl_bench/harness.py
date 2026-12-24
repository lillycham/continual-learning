"""Locked evaluation harness, budget meters, anti-gaming validators, and metrics.

Invariants enforced on every continual-learning run:
  1. Pure frozen forward pass at evaluation time (no task ID, no test-time updates).
  2. Strict zero-raw-data replay: persistent auxiliary state between episodes may
     only hold floating-point numeric tensors (no integer token arrays, no dicts
     of past examples, no query caches) and must stay within max_aux_floats.
  3. Exact compute accounting via ComputeMeter (sequence-pass units: 1 per forward
     sequence, 2 per backward sequence), ensuring fair comparison across methods
     with teacher passes, Fisher estimation, or extra consolidation loops.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.world import ContinualWorld, EpisodeEvalSets, SampleBatch

# Reference parameter count (~420k) used to derive hard model & state ceilings
BASE_PARAM_BUDGET = 425_000
MAX_MODEL_PARAMS = int(BASE_PARAM_BUDGET * 1.10)        # 467,500
MAX_AUX_STATE_FLOATS = int(BASE_PARAM_BUDGET * 2.50)    # 1,062,500

DEFAULT_BUDGET_UNITS_PER_EP = 46_080  # = 240 steps * batch 64 * 3 units/seq


class BudgetExceededError(RuntimeError):
    pass


class StateViolationError(RuntimeError):
    pass


class ComputeMeter:
    """Counts effective sequence-pass units within a single episode."""

    def __init__(self, max_units: int):
        self.max_units = int(max_units)
        self.used_units = 0

    def remaining(self) -> int:
        return max(0, self.max_units - self.used_units)

    def can_afford(self, units: int) -> bool:
        return self.used_units + units <= self.max_units

    def consume(self, units: int) -> None:
        if units < 0:
            raise ValueError("Cannot consume negative compute units")
        if self.used_units + units > self.max_units:
            raise BudgetExceededError(
                f"Episode compute budget exceeded: {self.used_units + units} > {self.max_units}"
            )
        self.used_units += units

    def record_forward(self, num_seqs: int) -> None:
        self.consume(int(num_seqs))

    def record_backward(self, num_seqs: int) -> None:
        self.consume(2 * int(num_seqs))

    def record_train_step(self, num_seqs: int) -> None:
        self.consume(3 * int(num_seqs))

    @property
    def fraction_used(self) -> float:
        return self.used_units / max(1, self.max_units)


def _count_and_validate_aux(obj: Any, path: str = "aux") -> int:
    """Recursively verify persistent auxiliary state contains only float tensors/scalars."""
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        if not obj.is_floating_point():
            raise StateViolationError(
                f"Non-floating-point tensor in persistent state at {path} (dtype={obj.dtype}). "
                "Storing token IDs or integer replay buffers is forbidden."
            )
        return int(obj.numel())
    if isinstance(obj, float):
        return 1
    if isinstance(obj, dict):
        total = 0
        for k, v in obj.items():
            if not isinstance(k, str):
                raise StateViolationError(
                    f"Non-string dict key {k!r} at {path}: lookup tables keyed by tokens are forbidden."
                )
            total += _count_and_validate_aux(v, f"{path}.{k}")
        return total
    if isinstance(obj, (list, tuple)):
        if len(obj) > 64:
            raise StateViolationError(
                f"Suspiciously long sequence ({len(obj)}) in persistent state at {path}."
            )
        return sum(_count_and_validate_aux(v, f"{path}[{i}]") for i, v in enumerate(obj))
    raise StateViolationError(
        f"Forbidden object type {type(obj).__name__} in persistent state at {path}."
    )


def validate_learner_state(
    model: nn.Module,
    aux_state: Any,
    max_model_params: int = MAX_MODEL_PARAMS,
    max_aux_floats: int = MAX_AUX_STATE_FLOATS,
) -> Tuple[int, int]:
    """Enforce model parameter cap and zero-replay persistent float state cap."""
    n_params = sum(p.numel() for p in model.parameters())
    if n_params > max_model_params:
        raise StateViolationError(
            f"Model parameter count {n_params} exceeds ceiling {max_model_params}."
        )
    # Check non-parameter buffers on the model too (must be float & small, e.g. RoPE caches)
    for bname, buf in model.named_buffers():
        if not buf.is_floating_point():
            raise StateViolationError(
                f"Non-float buffer {bname!r} (dtype={buf.dtype}) on model is forbidden."
            )
    n_aux = _count_and_validate_aux(aux_state)
    if n_aux > max_aux_floats:
        raise StateViolationError(
            f"Persistent auxiliary state {n_aux} floats exceeds ceiling {max_aux_floats}."
        )
    return n_params, n_aux


@torch.no_grad()
def eval_single_target_batch(
    model: nn.Module,
    batch: SampleBatch,
    device: torch.device,
    stale_targets: Optional[np.ndarray] = None,
    chunk_size: int = 256,
) -> Dict[str, float]:
    """Evaluate 1-token target batches (QUERY or DERIVE) at position 4."""
    n = len(batch)
    if n == 0:
        return {"acc": float("nan"), "nll": float("nan"), "stale_rate": float("nan"), "max_tok_share": 0.0, "n": 0}

    model.eval()
    correct = 0
    stale_hits = 0
    total_nll = 0.0
    preds_all: List[np.ndarray] = []

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        toks = torch.from_numpy(batch.tokens[start:end]).to(device)
        # Position 3 (ARROW) predicts position 4 (target)
        logits = model(toks[:, :4])[:, 3, :]
        targets = toks[:, 4]
        nll = F.cross_entropy(logits, targets, reduction="sum").item()
        preds = logits.argmax(dim=-1)
        correct += int((preds == targets).sum().item())
        total_nll += nll
        preds_np = preds.cpu().numpy()
        preds_all.append(preds_np)
        if stale_targets is not None:
            stale_chunk = stale_targets[start:end]
            stale_hits += int((preds_np == stale_chunk).sum())

    all_preds = np.concatenate(preds_all)
    _, counts = np.unique(all_preds, return_counts=True)
    max_share = float(counts.max() / n)

    return {
        "acc": correct / n,
        "nll": total_nll / n,
        "stale_rate": (stale_hits / n) if stale_targets is not None else float("nan"),
        "max_tok_share": max_share,
        "n": n,
    }


@torch.no_grad()
def eval_chain_autoregressive(
    model: nn.Module,
    batch: SampleBatch,
    device: torch.device,
    chunk_size: int = 256,
) -> Dict[str, float]:
    """Strictly autoregressive 4-step greedy decode for aligned CHAIN queries.

    Prompt is [CHAIN, r2, e1, l1, ARROW] (indices 0..4).
    Model autoregressively generates 4 tokens: e2_hat (5), r2_hat (6), arrow_hat (7), v2_hat (8).
    """
    n = len(batch)
    if n == 0:
        return {"exact": float("nan"), "hop1": float("nan"), "hop2_given_hop1": float("nan"), "n": 0}

    model.eval()
    hop1_ok = 0
    exact_ok = 0

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        toks = torch.from_numpy(batch.tokens[start:end]).to(device)
        seq = toks[:, :5]  # [CHAIN, r2, e1, l1, ARROW]
        true_e2 = toks[:, 5]
        true_r2 = toks[:, 6]
        true_ar = toks[:, 7]
        true_v2 = toks[:, 8]

        gen = []
        for _ in range(4):
            logits = model(seq)[:, -1, :]
            nxt = logits.argmax(dim=-1)
            gen.append(nxt)
            seq = torch.cat([seq, nxt.unsqueeze(1)], dim=1)

        pred_e2, pred_r2, pred_ar, pred_v2 = gen
        h1 = pred_e2 == true_e2
        h2 = (pred_r2 == true_r2) & (pred_ar == true_ar) & (pred_v2 == true_v2)
        hop1_ok += int(h1.sum().item())
        exact_ok += int((h1 & h2).sum().item())

    return {
        "exact": exact_ok / n,
        "hop1": hop1_ok / n,
        "hop2_given_hop1": (exact_ok / hop1_ok) if hop1_ok > 0 else 0.0,
        "n": n,
    }


def harmonic_mean(vals: List[float], eps: float = 1e-6) -> float:
    valid = [v for v in vals if not math.isnan(v)]
    if not valid:
        return 0.0
    if any(v <= 0.0 for v in valid):
        return 0.0
    return len(valid) / sum(1.0 / max(v, eps) for v in valid)


def evaluate_episode(
    model: nn.Module,
    eval_sets: EpisodeEvalSets,
    device: torch.device,
) -> Dict[str, Any]:
    """Run complete locked evaluation suite at the end of an episode."""
    new_m = eval_single_target_batch(model, eval_sets.new_facts, device)
    ret_m = eval_single_target_batch(model, eval_sets.retention_all, device)
    sib_m = eval_single_target_batch(model, eval_sets.sibling_locality, device)
    unrel_m = eval_single_target_batch(model, eval_sets.unrelated_retention, device)
    add_m = eval_single_target_batch(model, eval_sets.additive_host_retention, device)

    rev_all_m = eval_single_target_batch(
        model, eval_sets.revision_all, device, stale_targets=eval_sets.revision_stale_targets
    )
    rev_cur_m = eval_single_target_batch(
        model, eval_sets.revision_current, device, stale_targets=eval_sets.revision_current_stale
    )
    rev_ret_m = eval_single_target_batch(
        model, eval_sets.revision_retained, device, stale_targets=eval_sets.revision_retained_stale
    )

    chain_m = eval_chain_autoregressive(model, eval_sets.cross_chains, device)
    chain_rev_m = eval_chain_autoregressive(model, eval_sets.cross_chains_revised, device)

    ret_by_ep = {}
    for b_ep, batch in eval_sets.retention_by_birth_ep.items():
        if len(batch) > 0:
            ret_by_ep[b_ep] = eval_single_target_batch(model, batch, device)["acc"]

    return {
        "episode": eval_sets.episode,
        "P_new": new_m["acc"],
        "P_new_nll": new_m["nll"],
        "R_all": ret_m["acc"],
        "R_nll": ret_m["nll"],
        "R_sibling": sib_m["acc"],
        "R_unrelated": unrel_m["acc"],
        "R_additive_host": add_m["acc"],
        "R_by_ep": ret_by_ep,
        "U_all": rev_all_m["acc"],
        "U_stale": rev_all_m["stale_rate"],
        "U_current": rev_cur_m["acc"],
        "U_current_stale": rev_cur_m["stale_rate"],
        "U_retained": rev_ret_m["acc"],
        "U_retained_stale": rev_ret_m["stale_rate"],
        "G_chain": chain_m["exact"],
        "G_chain_hop1": chain_m["hop1"],
        "G_chain_hop2_cond": chain_m["hop2_given_hop1"],
        "G_chain_revised": chain_rev_m["exact"],
        "max_tok_share": max(new_m["max_tok_share"], ret_m["max_tok_share"]),
    }


class BaseLearner:
    """Interface all continual learners (baselines and autoresearch candidates) implement."""

    def __init__(self, model: nn.Module, device: torch.device, seed: int = 0):
        self.model = model.to(device)
        self.device = device
        self.seed = seed

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        raise NotImplementedError

    def persistent_state(self) -> Any:
        """Return all auxiliary persistent state held across episodes (for validation)."""
        return None


@dataclass
class RunResult:
    name: str
    arch: str
    world_seed: int
    num_episodes: int
    n_params: int
    max_aux_floats: int
    wall_seconds: float
    # Primary final-state metrics
    S_score: float
    R_final: float
    U_final: float
    P_mean: float
    P_auc_mean: float
    G_final: float
    # Rich diagnostics
    R_sibling: float
    R_unrelated: float
    R_additive_host: float
    U_stale: float
    U_current_mean: float
    U_retained_final: float
    G_hop1: float
    G_hop2_cond: float
    G_revised: float
    plasticity_slope: float  # linear slope of P_auc across episodes
    delta_P_auc: float       # mean(P_auc - fresh_P_auc) if fresh baseline supplied
    collapsed: bool
    trajectory: List[Dict[str, Any]] = field(default_factory=list)

    def summary_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("trajectory", None)
        return d


def run_continual_eval(
    name: str,
    arch: str,
    learner_fn: Callable[[torch.device, int], BaseLearner],
    world: ContinualWorld,
    device: torch.device,
    budget_per_ep: int = DEFAULT_BUDGET_UNITS_PER_EP,
    fresh_p_aucs: Optional[List[float]] = None,
) -> RunResult:
    """Execute full K-episode continual protocol with strict metering & state checks."""
    t0 = time.perf_counter()
    torch.manual_seed(world.seed)
    np.random.seed(world.seed)

    learner = learner_fn(device, world.seed)
    trajectory: List[Dict[str, Any]] = []
    max_aux = 0
    n_params = sum(p.numel() for p in learner.model.parameters())
    p_aucs: List[float] = []
    p_finals: List[float] = []
    u_currents: List[float] = []
    collapsed_any = False

    for ep_data in world.episodes:
        ep = ep_data.episode
        meter = ComputeMeter(budget_per_ep)
        checkpoints_done = [False, False, False]  # 25%, 50%, 75%
        ckpt_accs: List[float] = []

        def maybe_checkpoint() -> None:
            frac = meter.fraction_used
            thresholds = (0.25, 0.50, 0.75)
            for idx, thr in enumerate(thresholds):
                if (not checkpoints_done[idx]) and frac >= thr:
                    checkpoints_done[idx] = True
                    m = eval_single_target_batch(learner.model, ep_data.eval_sets.new_facts, device)
                    ckpt_accs.append(m["acc"])
                    learner.model.train()

        learner.model.train()
        learner.train_episode(ep, ep_data.train, meter, checkpoint_fn=maybe_checkpoint)

        # Enforce zero-replay & parameter/state ceilings after every episode
        ep_params, ep_aux = validate_learner_state(learner.model, learner.persistent_state())
        n_params = max(n_params, ep_params)
        max_aux = max(max_aux, ep_aux)

        # Evaluate full world state at end of episode
        ev = evaluate_episode(learner.model, ep_data.eval_sets, device)
        # Ensure we have 4 points for AUC (25%, 50%, 75%, 100%)
        while len(ckpt_accs) < 3:
            ckpt_accs.append(ev["P_new"])
        ckpt_accs.append(ev["P_new"])
        p_auc = float(np.mean(ckpt_accs))
        ev["P_auc"] = p_auc
        ev["compute_used"] = meter.used_units
        ev["aux_floats"] = ep_aux
        trajectory.append(ev)

        p_aucs.append(p_auc)
        p_finals.append(ev["P_new"])
        if not math.isnan(ev["U_current"]):
            u_currents.append(ev["U_current"])
        if ev["max_tok_share"] >= 0.50:
            collapsed_any = True

    wall = time.perf_counter() - t0
    final = trajectory[-1]

    # Plasticity slope across episodes (linear fit of P_auc vs ep)
    xs = np.arange(len(p_aucs), dtype=np.float64)
    slope = float(np.polyfit(xs, np.array(p_aucs, dtype=np.float64), 1)[0]) if len(p_aucs) > 1 else 0.0

    delta_p_auc = (
        float(np.mean(np.array(p_aucs) - np.array(fresh_p_aucs)))
        if fresh_p_aucs is not None and len(fresh_p_aucs) == len(p_aucs)
        else float("nan")
    )

    r_final = final["R_all"]
    u_final = final["U_all"]
    p_mean = float(np.mean(p_finals))
    p_auc_mean = float(np.mean(p_aucs))
    g_final = final["G_chain"]
    s_score = harmonic_mean([r_final, u_final, p_mean, g_final])

    return RunResult(
        name=name,
        arch=arch,
        world_seed=world.seed,
        num_episodes=world.num_episodes,
        n_params=n_params,
        max_aux_floats=max_aux,
        wall_seconds=wall,
        S_score=s_score,
        R_final=r_final,
        U_final=u_final,
        P_mean=p_mean,
        P_auc_mean=p_auc_mean,
        G_final=g_final,
        R_sibling=final["R_sibling"],
        R_unrelated=final["R_unrelated"],
        R_additive_host=final["R_additive_host"],
        U_stale=final["U_stale"],
        U_current_mean=float(np.mean(u_currents)) if u_currents else float("nan"),
        U_retained_final=final["U_retained"],
        G_hop1=final["G_chain_hop1"],
        G_hop2_cond=final["G_chain_hop2_cond"],
        G_revised=final["G_chain_revised"],
        plasticity_slope=slope,
        delta_P_auc=delta_p_auc,
        collapsed=collapsed_any,
        trajectory=trajectory,
    )


def bootstrap_ci(values: List[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """Return (mean, lo, hi) 95% percentile bootstrap CI."""
    arr = np.array([v for v in values if not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1.0 - alpha / 2))
    return mean, lo, hi
