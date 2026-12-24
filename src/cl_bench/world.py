"""Deterministic synthetic continual-learning world generator.

Generates a stream of K sequential episodes over a shared relational vocabulary.
All sequences share aligned relative offset geometry `(entity, relation, ARROW) -> target`
and fixed length SEQ_LEN = 9:

  QUERY: [QUERY, e, r, ARROW, v, EOS, PAD, PAD, PAD]
  CHAIN: [CHAIN, r2, e1, l1, ARROW, e2, r2, ARROW, v2]

Each episode introduces:
  - New entities with base attributes (A0, A1, A2), links (L0, L1, L2), and
    in-episode 2-hop CHAIN examples.
  - Additive attributes (A3) attached to earlier-episode entities (ep >= 1).
  - Selective revisions to a subset of earlier base attributes and L2 links
    (ep >= 2), while keeping sibling attributes on those entities untouched.

Held-out cross-episode 2-hop chains pair hop 1 from one episode with hop 2 from
another episode (including revised links/attributes) and are never trained as CHAIN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
import numpy as np

# Vocabulary layout (fixed across K <= 20 so model size stays identical on stress tests)
PAD = 0
QUERY = 1
CHAIN = 2
ARROW = 4
EOS = 5

# Relations (8..14)
A0, A1, A2 = 8, 9, 10
ATTR_BASE = (A0, A1, A2)
A3 = 11  # additive attribute attached in later episodes
L0 = 12  # intra-episode link (trained in QUERY and CHAIN)
L1 = 13  # 50% intra-episode / 50% cross-episode link (cross-ep held out from CHAIN)
L2 = 14  # mutable link (can be revised in later episodes)
LINK_RELS = (L0, L1, L2)
ALL_QUERY_RELS = (A0, A1, A2, A3, L0, L1, L2)

# Values (20..51): 32 discrete attribute values
VAL_OFFSET = 20
NUM_VALUES = 32

# Entities (52..531): up to 480 entities (24/ep * 20 episodes)
ENT_OFFSET = 52
MAX_ENTITIES = 480

VOCAB_SIZE = ENT_OFFSET + MAX_ENTITIES  # 532
SEQ_LEN = 9


def ent_token(eid: int) -> int:
    assert 0 <= eid < MAX_ENTITIES
    return ENT_OFFSET + eid


def val_token(vid: int) -> int:
    assert 0 <= vid < NUM_VALUES
    return VAL_OFFSET + vid


def encode_query(e_tok: int, rel_tok: int, target_tok: int) -> Tuple[List[int], List[int]]:
    """Return (tokens[9], mask[9]) for a 1-hop QUERY fact."""
    return (
        [QUERY, e_tok, rel_tok, ARROW, target_tok, EOS, PAD, PAD, PAD],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
    )


def encode_chain(
    e1_tok: int, link_rel: int, attr_rel: int, e2_tok: int, v2_tok: int
) -> Tuple[List[int], List[int]]:
    """Return (tokens[9], mask[9]) for an aligned 2-hop CHAIN fact.

    Layout: [CHAIN, r2, e1, l1, ARROW, e2, r2, ARROW, v2]
    Both (e1, l1, ARROW -> e2) and (e2, r2, ARROW -> v2) match QUERY offsets (-2, -1, 0).
    """
    return (
        [CHAIN, attr_rel, e1_tok, link_rel, ARROW, e2_tok, attr_rel, ARROW, v2_tok],
        [0, 0, 0, 0, 0, 1, 1, 1, 1],
    )


@dataclass
class SampleBatch:
    """Tensor-ready numpy arrays for a set of examples."""
    tokens: np.ndarray  # (N, SEQ_LEN) int64
    mask: np.ndarray    # (N, SEQ_LEN) float32 (1.0 on target positions)

    def __len__(self) -> int:
        return int(self.tokens.shape[0])


def pack_examples(examples: List[Tuple[List[int], List[int]]]) -> SampleBatch:
    if not examples:
        return SampleBatch(
            tokens=np.zeros((0, SEQ_LEN), dtype=np.int64),
            mask=np.zeros((0, SEQ_LEN), dtype=np.float32),
        )
    toks = np.array([ex[0] for ex in examples], dtype=np.int64)
    msk = np.array([ex[1] for ex in examples], dtype=np.float32)
    return SampleBatch(tokens=toks, mask=msk)


@dataclass
class FactRecord:
    entity: int
    rel: int
    value: int
    born_ep: int
    last_ep: int
    revised: bool = False
    stale_value: int = -1


@dataclass
class EpisodeEvalSets:
    """All structured evaluation sets at the exact world state of episode k."""
    episode: int
    new_facts: SampleBatch
    retention_all: SampleBatch
    retention_by_birth_ep: Dict[int, SampleBatch]
    sibling_locality: SampleBatch
    unrelated_retention: SampleBatch
    additive_host_retention: SampleBatch
    revision_all: SampleBatch
    revision_stale_targets: np.ndarray
    revision_current: SampleBatch
    revision_current_stale: np.ndarray
    revision_retained: SampleBatch
    revision_retained_stale: np.ndarray
    cross_chains: SampleBatch
    cross_chains_revised: SampleBatch


@dataclass
class EpisodeData:
    episode: int
    train: SampleBatch
    train_chain_keys: Set[Tuple[int, int, int]]
    eval_sets: EpisodeEvalSets


@dataclass
class ContinualWorld:
    seed: int
    num_episodes: int
    entities_per_episode: int
    revision_rate: float
    episodes: List[EpisodeData]
    offline_joint_train: SampleBatch
    final_eval: EpisodeEvalSets


def generate_world(
    seed: int,
    num_episodes: int = 10,
    entities_per_episode: int = 24,
    revision_rate: float = 0.15,
) -> ContinualWorld:
    """Deterministically generate a complete continual relational world."""
    if num_episodes * entities_per_episode > MAX_ENTITIES:
        raise ValueError("num_episodes * entities_per_episode exceeds MAX_ENTITIES")

    rng = np.random.default_rng(seed)

    facts: Dict[Tuple[int, int], FactRecord] = {}
    entity_birth: Dict[int, int] = {}
    revised_entities: Set[int] = set()
    additive_entities: Set[int] = set()
    all_seen_train_chains: Set[Tuple[int, int, int]] = set()
    offline_chain_keys: Set[Tuple[int, int, int]] = set()

    episodes_out: List[EpisodeData] = []

    for ep in range(num_episodes):
        ep_train: List[Tuple[List[int], List[int]]] = []
        ep_train_chains: Set[Tuple[int, int, int]] = set()
        new_fact_examples: List[Tuple[List[int], List[int]]] = []
        current_rev_keys: List[Tuple[int, int]] = []

        ep_entities = [
            ent_token(ep * entities_per_episode + i)
            for i in range(entities_per_episode)
        ]
        prev_entities = [e for e, b in entity_birth.items() if b < ep]

        for e in ep_entities:
            entity_birth[e] = ep

        # 1. Assign base attributes A0, A1, A2 to new entities
        for e in ep_entities:
            for a_rel in ATTR_BASE:
                v = val_token(int(rng.integers(0, NUM_VALUES)))
                facts[(e, a_rel)] = FactRecord(e, a_rel, v, born_ep=ep, last_ep=ep)
                ex = encode_query(e, a_rel, v)
                ep_train.append(ex)
                new_fact_examples.append(ex)

        # 2. Assign links L0 (intra), L1 (50% intra / 50% cross for ep >= 1), L2 (mutable)
        half = entities_per_episode // 2
        for idx, e in enumerate(ep_entities):
            others_in_ep = [o for o in ep_entities if o != e]

            t0 = int(rng.choice(others_in_ep))
            facts[(e, L0)] = FactRecord(e, L0, t0, born_ep=ep, last_ep=ep)
            ex0 = encode_query(e, L0, t0)
            ep_train.append(ex0)
            new_fact_examples.append(ex0)

            if ep == 0 or idx < half:
                t1 = int(rng.choice(others_in_ep))
            else:
                t1 = int(rng.choice(prev_entities))
            facts[(e, L1)] = FactRecord(e, L1, t1, born_ep=ep, last_ep=ep)
            ex1 = encode_query(e, L1, t1)
            ep_train.append(ex1)
            new_fact_examples.append(ex1)

            t2 = int(rng.choice(others_in_ep))
            facts[(e, L2)] = FactRecord(e, L2, t2, born_ep=ep, last_ep=ep)
            ex2 = encode_query(e, L2, t2)
            ep_train.append(ex2)
            new_fact_examples.append(ex2)

        # 3. Additive attribute A3 on earlier entities (ep >= 1)
        if ep >= 1:
            candidates_a3 = [e for e in prev_entities if (e, A3) not in facts]
            if candidates_a3:
                n_add = min(len(candidates_a3), entities_per_episode // 2)
                chosen_a3 = rng.choice(candidates_a3, size=n_add, replace=False)
                for e_raw in chosen_a3:
                    e = int(e_raw)
                    v = val_token(int(rng.integers(0, NUM_VALUES)))
                    facts[(e, A3)] = FactRecord(e, A3, v, born_ep=ep, last_ep=ep)
                    additive_entities.add(e)
                    ex = encode_query(e, A3, v)
                    ep_train.append(ex)
                    new_fact_examples.append(ex)

        # 4. Selective revisions on earlier facts (ep >= 2)
        if ep >= 2 and revision_rate > 0.0:
            unrevised_prev = [e for e in prev_entities if e not in revised_entities]
            n_attr_revs = min(
                len(unrevised_prev),
                max(2, int(round(entities_per_episode * revision_rate * 2.5))),
            )
            if n_attr_revs > 0:
                chosen_rev = rng.choice(unrevised_prev, size=n_attr_revs, replace=False)
                for e_raw in chosen_rev:
                    e = int(e_raw)
                    a_rel = int(rng.choice(ATTR_BASE))
                    rec = facts[(e, a_rel)]
                    old_v = rec.value
                    new_v = val_token(int(rng.integers(0, NUM_VALUES)))
                    while new_v == old_v:
                        new_v = val_token(int(rng.integers(0, NUM_VALUES)))
                    rec.stale_value = old_v
                    rec.value = new_v
                    rec.last_ep = ep
                    rec.revised = True
                    revised_entities.add(e)
                    current_rev_keys.append((e, a_rel))
                    ep_train.append(encode_query(e, a_rel, new_v))

            l2_candidates = [e for e in prev_entities if not facts[(e, L2)].revised]
            n_link_revs = min(
                len(l2_candidates),
                max(1, int(round(entities_per_episode * revision_rate))),
            )
            if n_link_revs > 0:
                chosen_l2 = rng.choice(l2_candidates, size=n_link_revs, replace=False)
                for e_raw in chosen_l2:
                    e = int(e_raw)
                    rec = facts[(e, L2)]
                    old_t = rec.value
                    new_t = int(rng.choice(ep_entities))
                    while new_t == old_t or new_t == e:
                        new_t = int(rng.choice(ep_entities))
                    rec.stale_value = old_t
                    rec.value = new_t
                    rec.last_ep = ep
                    rec.revised = True
                    current_rev_keys.append((e, L2))
                    ep_train.append(encode_query(e, L2, new_t))

        # 5. In-episode 2-hop CHAIN training examples (strictly intra-episode)
        for idx, e in enumerate(ep_entities):
            t0 = facts[(e, L0)].value
            for a_rel in ATTR_BASE:
                key = (e, L0, a_rel)
                ep_train.append(encode_chain(e, L0, a_rel, t0, facts[(t0, a_rel)].value))
                ep_train_chains.add(key)
                all_seen_train_chains.add(key)
                offline_chain_keys.add(key)

            if ep == 0 or idx < half:
                t1 = facts[(e, L1)].value
                a_rel = ATTR_BASE[idx % 3]
                key = (e, L1, a_rel)
                ep_train.append(encode_chain(e, L1, a_rel, t1, facts[(t1, a_rel)].value))
                ep_train_chains.add(key)
                all_seen_train_chains.add(key)
                offline_chain_keys.add(key)

            t2 = facts[(e, L2)].value
            a_rel = ATTR_BASE[(idx + 1) % 3]
            key = (e, L2, a_rel)
            ep_train.append(encode_chain(e, L2, a_rel, t2, facts[(t2, a_rel)].value))
            ep_train_chains.add(key)
            all_seen_train_chains.add(key)
            offline_chain_keys.add(key)

        # ---- Build Episode k Evaluation Sets ----
        ret_all_ex: List[Tuple[List[int], List[int]]] = []
        ret_by_ep: Dict[int, List[Tuple[List[int], List[int]]]] = {
            prev_ep: [] for prev_ep in range(ep)
        }
        sibling_ex: List[Tuple[List[int], List[int]]] = []
        unrelated_ex: List[Tuple[List[int], List[int]]] = []
        additive_host_ex: List[Tuple[List[int], List[int]]] = []

        rev_all_ex: List[Tuple[List[int], List[int]]] = []
        rev_all_stale: List[int] = []
        rev_cur_ex: List[Tuple[List[int], List[int]]] = []
        rev_cur_stale: List[int] = []
        rev_ret_ex: List[Tuple[List[int], List[int]]] = []
        rev_ret_stale: List[int] = []

        current_rev_set = set(current_rev_keys)

        for (e, rel), rec in facts.items():
            ex = encode_query(e, rel, rec.value)
            if rec.revised:
                rev_all_ex.append(ex)
                rev_all_stale.append(rec.stale_value)
                if (e, rel) in current_rev_set:
                    rev_cur_ex.append(ex)
                    rev_cur_stale.append(rec.stale_value)
                else:
                    rev_ret_ex.append(ex)
                    rev_ret_stale.append(rec.stale_value)
            elif rec.born_ep < ep:
                ret_all_ex.append(ex)
                ret_by_ep[rec.born_ep].append(ex)
                if e in revised_entities and rel in ATTR_BASE:
                    sibling_ex.append(ex)
                elif e not in revised_entities:
                    unrelated_ex.append(ex)
                if e in additive_entities and rel in ATTR_BASE:
                    additive_host_ex.append(ex)

        # Held-out cross-episode 2-hop chains
        cross_chain_ex: List[Tuple[List[int], List[int]]] = []
        cross_chain_rev_ex: List[Tuple[List[int], List[int]]] = []
        for (e1, l_rel), l_rec in facts.items():
            if l_rel not in (L1, L2):
                continue
            e2 = l_rec.value
            for a_rel in ATTR_BASE:
                if (e2, a_rel) not in facts:
                    continue
                if (e1, l_rel, a_rel) in all_seen_train_chains:
                    continue
                a_rec = facts[(e2, a_rel)]
                if l_rec.last_ep != a_rec.last_ep:
                    ex = encode_chain(e1, l_rel, a_rel, e2, a_rec.value)
                    cross_chain_ex.append(ex)
                    if l_rec.revised or a_rec.revised:
                        cross_chain_rev_ex.append(ex)

        eval_sets = EpisodeEvalSets(
            episode=ep,
            new_facts=pack_examples(new_fact_examples),
            retention_all=pack_examples(ret_all_ex),
            retention_by_birth_ep={
                b_ep: pack_examples(exs) for b_ep, exs in ret_by_ep.items()
            },
            sibling_locality=pack_examples(sibling_ex),
            unrelated_retention=pack_examples(unrelated_ex),
            additive_host_retention=pack_examples(additive_host_ex),
            revision_all=pack_examples(rev_all_ex),
            revision_stale_targets=np.array(rev_all_stale, dtype=np.int64),
            revision_current=pack_examples(rev_cur_ex),
            revision_current_stale=np.array(rev_cur_stale, dtype=np.int64),
            revision_retained=pack_examples(rev_ret_ex),
            revision_retained_stale=np.array(rev_ret_stale, dtype=np.int64),
            cross_chains=pack_examples(cross_chain_ex),
            cross_chains_revised=pack_examples(cross_chain_rev_ex),
        )

        perm = rng.permutation(len(ep_train))
        ep_train_shuffled = [ep_train[i] for i in perm]

        episodes_out.append(
            EpisodeData(
                episode=ep,
                train=pack_examples(ep_train_shuffled),
                train_chain_keys=ep_train_chains,
                eval_sets=eval_sets,
            )
        )

    # Final-state Offline Joint Oracle dataset (no leakage of held-out cross-episode chains)
    offline_examples: List[Tuple[List[int], List[int]]] = []
    for (e, rel), rec in facts.items():
        offline_examples.append(encode_query(e, rel, rec.value))
    for (e1, l_rel, a_rel) in sorted(offline_chain_keys):
        e2 = facts[(e1, l_rel)].value
        if facts[(e1, l_rel)].last_ep == facts[(e2, a_rel)].last_ep:
            offline_examples.append(
                encode_chain(e1, l_rel, a_rel, e2, facts[(e2, a_rel)].value)
            )

    perm_off = rng.permutation(len(offline_examples))
    offline_shuffled = [offline_examples[i] for i in perm_off]

    return ContinualWorld(
        seed=seed,
        num_episodes=num_episodes,
        entities_per_episode=entities_per_episode,
        revision_rate=revision_rate,
        episodes=episodes_out,
        offline_joint_train=pack_examples(offline_shuffled),
        final_eval=episodes_out[-1].eval_sets,
    )
