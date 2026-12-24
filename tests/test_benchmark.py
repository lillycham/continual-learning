"""Invariant tests for the continual learning benchmark.

Verifies determinism, zero train/test leakage, exact revision ground truth,
sibling-locality separation, parameter matching across architectures,
anti-gaming state validators, compute metering, and autoregressive chaining.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cl_bench.world import (
    ARROW,
    ATTR_BASE,
    CHAIN,
    L1,
    L2,
    QUERY,
    SEQ_LEN,
    VOCAB_SIZE,
    generate_world,
)
from cl_bench.models import build_model
from cl_bench.harness import (
    BudgetExceededError,
    ComputeMeter,
    MAX_AUX_STATE_FLOATS,
    MAX_MODEL_PARAMS,
    StateViolationError,
    eval_chain_autoregressive,
    harmonic_mean,
    validate_learner_state,
)


def test_world_determinism():
    w1 = generate_world(seed=42, num_episodes=6)
    w2 = generate_world(seed=42, num_episodes=6)
    w3 = generate_world(seed=43, num_episodes=6)
    assert len(w1.episodes) == 6
    for e1, e2 in zip(w1.episodes, w2.episodes):
        np.testing.assert_array_equal(e1.train.tokens, e2.train.tokens)
        np.testing.assert_array_equal(e1.eval_sets.cross_chains.tokens, e2.eval_sets.cross_chains.tokens)
    assert not np.array_equal(w1.episodes[0].train.tokens, w3.episodes[0].train.tokens)


def test_zero_leakage_cross_chains():
    world = generate_world(seed=0, num_episodes=10)
    seen_train_chains = set()

    for ep in world.episodes:
        for row in ep.train.tokens:
            if row[0] == CHAIN:
                # Layout: [CHAIN, r2, e1, l1, ARROW, e2, r2, ARROW, v2]
                seen_train_chains.add((int(row[2]), int(row[3]), int(row[1])))

        for row in ep.eval_sets.cross_chains.tokens:
            key = (int(row[2]), int(row[3]), int(row[1]))
            assert key not in seen_train_chains

    offline_chains = set()
    for row in world.offline_joint_train.tokens:
        if row[0] == CHAIN:
            offline_chains.add((int(row[2]), int(row[3]), int(row[1])))

    for row in world.final_eval.cross_chains.tokens:
        assert (int(row[2]), int(row[3]), int(row[1])) not in offline_chains


def test_revisions_and_sibling_locality_disjoint():
    world = generate_world(seed=1, num_episodes=10)
    final = world.final_eval
    assert len(final.revision_all) > 40
    assert len(final.sibling_locality) > 40
    assert len(final.cross_chains) > 100

    # Revised facts must have new_val != stale_val
    new_vals = final.revision_all.tokens[:, 4]
    assert np.all(new_vals != final.revision_stale_targets)

    # Sibling locality facts must never overlap with revised (e, r) keys
    rev_keys = {(int(r[1]), int(r[2])) for r in final.revision_all.tokens}
    sib_keys = {(int(r[1]), int(r[2])) for r in final.sibling_locality.tokens}
    ret_keys = {(int(r[1]), int(r[2])) for r in final.retention_all.tokens}
    assert rev_keys.isdisjoint(sib_keys)
    assert rev_keys.isdisjoint(ret_keys)
    assert sib_keys.issubset(ret_keys)

    # Every entity in sibling_locality must actually have a revised fact
    rev_ents = {e for e, _ in rev_keys}
    sib_ents = {e for e, _ in sib_keys}
    assert sib_ents.issubset(rev_ents)


def test_models_parameter_matched_and_forward_shapes():
    counts = {}
    x = torch.randint(0, VOCAB_SIZE, (4, SEQ_LEN))
    for arch in ("transformer", "ssm", "gru"):
        m = build_model(arch)
        n = m.num_parameters()
        counts[arch] = n
        assert n <= MAX_MODEL_PARAMS
        out = m(x)
        assert out.shape == (4, SEQ_LEN, VOCAB_SIZE)

    # All three architectures within 3% of each other
    vals = list(counts.values())
    assert (max(vals) - min(vals)) / min(vals) < 0.03, f"Param mismatch: {counts}"


def test_state_validator_blocks_cheating():
    m = build_model("transformer")
    # Legit float tensor within cap passes
    validate_learner_state(m, {"w": torch.zeros(1000)})

    # Integer replay buffer tensor blocked
    with pytest.raises(StateViolationError):
        validate_learner_state(m, {"replay_tokens": torch.zeros((100, 7), dtype=torch.int64)})

    # Token-keyed dictionary blocked
    with pytest.raises(StateViolationError):
        validate_learner_state(m, {52: 0.1})

    # Oversized state blocked
    with pytest.raises(StateViolationError):
        validate_learner_state(m, {"giant": torch.zeros(MAX_AUX_STATE_FLOATS + 1)})


def test_compute_meter_enforces_cap():
    meter = ComputeMeter(300)
    meter.record_train_step(50)  # 150
    meter.record_forward(100)    # 250
    assert meter.remaining() == 50
    with pytest.raises(BudgetExceededError):
        meter.record_backward(30)  # +60 > 300


def test_autoregressive_chain_uses_model_own_hop1():
    """Verify eval_chain_autoregressive feeds pred_e2 (not teacher-forced true_e2)."""
    class DummyModel(torch.nn.Module):
        def __init__(self, pred_e2: int, answer_map: dict):
            super().__init__()
            self.pred_e2 = pred_e2
            self.answer_map = answer_map

        def forward(self, toks: torch.Tensor) -> torch.Tensor:
            bsz, t = toks.shape
            logits = torch.full((bsz, t, VOCAB_SIZE), -10.0)
            if t == 5:
                logits[:, 4, self.pred_e2] = 10.0
            elif t == 6:
                # Copy r2 from pos 1
                for b in range(bsz):
                    logits[b, 5, int(toks[b, 1].item())] = 10.0
            elif t == 7:
                logits[:, 6, ARROW] = 10.0
            elif t == 8:
                for b in range(bsz):
                    e2_in = int(toks[b, 5].item())
                    ans = self.answer_map.get(e2_in, 20)
                    logits[b, 7, ans] = 10.0
            return logits

    from cl_bench.world import encode_chain, pack_examples

    # True chain: e1=60 -> e2=61 -> v2=25
    batch = pack_examples([encode_chain(60, L1, ATTR_BASE[0], 61, 25)])

    # Model predicts wrong e2=62, even though it knows 61->25
    m_wrong = DummyModel(pred_e2=62, answer_map={61: 25, 62: 25})
    r_wrong = eval_chain_autoregressive(m_wrong, batch, torch.device("cpu"))
    assert r_wrong["hop1"] == 0.0
    assert r_wrong["exact"] == 0.0

    # Model predicts right e2=61 and 61->25
    m_right = DummyModel(pred_e2=61, answer_map={61: 25})
    r_right = eval_chain_autoregressive(m_right, batch, torch.device("cpu"))
    assert r_right["hop1"] == 1.0
    assert r_right["exact"] == 1.0


def test_harmonic_mean_penalizes_collapse():
    assert harmonic_mean([0.9, 0.9, 0.9, 0.9]) == pytest.approx(0.9)
    assert harmonic_mean([0.99, 0.99, 0.99, 0.05]) < 0.18
    assert harmonic_mean([0.99, 0.0, 0.99, 0.99]) == 0.0


def test_ssm_ssd_matches_explicit_recurrence():
    from cl_bench.models import SelectiveSSMMixer

    torch.manual_seed(0)
    mixer = SelectiveSSMMixer(d_model=96, d_inner=128, n_heads=4, d_state=16)
    x = torch.randn(4, 7, 96)
    y_dual = mixer.forward(x)
    y_rec = mixer.forward_recurrent(x)
    assert torch.allclose(y_dual, y_rec, atol=1e-5)

