# Continual Learning Autoresearch Protocol

## Objective

Push the Pareto frontier across four simultaneous continual-learning axes on a
parameter-matched (~420k params) sequence model (`transformer`, `ssm`, `gru`)
under a strict zero-raw-replay, fixed-state, fixed-compute budget:

- **Retention (`R`):** end-of-stream accuracy on unchanged facts from episodes `0..K-2`.
- **Selective revision (`U`):** accuracy on updated facts, tracked alongside
  stale-answer rate (`U_stale`) and sibling locality (`R_sibling`, unchanged
  attributes on revised entities).
- **Plasticity (`P`, `P_auc`, `delta_P_auc`):** new-episode acquisition and
  learning-curve AUC compared directly against the Fresh-Init Oracle.
- **Cross-episode integration (`G`):** strictly autoregressive 2-hop chain exact
  match (`CHAIN e1 l r -> e2 v2`) where hop 1 and hop 2 originate in different
  episodes and the 2-hop pair was never trained as a chain.

Primary scalar objective:

    S = HarmonicMean(R_final, U_final, P_mean, G_final)

## Locked Files (Immutable After Phase 0)

- `src/cl_bench/world.py`
- `src/cl_bench/harness.py`
- `src/cl_bench/models.py` (reference baseline architectures)
- `src/cl_bench/baselines.py`
- `tests/test_benchmark.py`

## Mutable Research Target

- `src/cl_bench/learner.py` is the only file modified during Phase 2 iterations.
  It may subclass or wrap the base models (staying within `MAX_MODEL_PARAMS`)
  and define custom continual training, consolidation, architecture tweaks, or
  optimization rules.

## Hard Anti-Gaming Invariants (Enforced by `harness.py`)

1. **No task ID at test time:** evaluation calls `model(tokens)` as a frozen
   forward pass.
2. **Zero raw-data replay:** `persistent_state()` may contain only floating-point
   numeric tensors/scalars (no integer token arrays, no past query lists, no
   lookup dicts) and must not exceed `MAX_AUX_STATE_FLOATS` (2.5x base params).
3. **Model capacity cap:** total trainable parameters <= 1.10x base params.
4. **Fixed compute budget:** every forward pass (+1/seq) and backward pass
   (+2/seq) inside `train_episode` is billed against `ComputeMeter`.
5. **Mode-collapse guardrail:** no single output token may take >= 50% of picks.

## Split Discipline

- **Dev search split:** world seeds `0, 1` (fast hypothesis iteration).
- **Held-out confirmation split:** world seeds `100, 101, 102, 103, 104` (only
  evaluated on baselines and promoted candidates; reported with 95% bootstrap CI).
- **Horizon stress test:** `K = 20` episodes, `revision_rate = 0.30` on seeds `200, 201`.

## Iteration Loop

1. Inspect the previous run's diagnostic breakdown (`R_sibling` vs `R_unrelated`,
   `U_stale`, `R_by_ep`, `G_hop1` vs `G_hop2_cond`, `delta_P_auc`, `plasticity_slope`).
2. Formulate one concrete mechanistic hypothesis targeting the sharpest bottleneck.
3. Implement it cleanly in `src/cl_bench/learner.py`.
4. Run on dev seeds (`0, 1`) on `transformer` (and periodically cross-check `ssm` and `gru`).
5. Append every run — wins AND failures — to `results/ledger.tsv`.
6. Keep (commit with hypothesis + metrics + `Co-Authored-By`) if `S` improves
   without collapsing guardrails; otherwise revert `learner.py` to best commit.
