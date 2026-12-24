"""Mutable continual-learning research target for the autoresearch loop.

This is the ONLY source file modified during Phase 2 autonomous research.
It starts as the baseline VanillaAdamWLearner and evolves via hypothesis-driven
iterations logged in results/ledger.tsv.
"""

from __future__ import annotations

import torch
from cl_bench.baselines import VanillaAdamWLearner
from cl_bench.harness import BaseLearner


def build_learner(arch: str, device: torch.device, seed: int = 0) -> BaseLearner:
    """Factory called by the evaluation runner for the current research candidate."""
    return VanillaAdamWLearner(arch=arch, device=device, seed=seed)
