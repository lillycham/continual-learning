"""Phase 3 rigorous verification suite:
  - Part A: Leave-one-out component ablations on dev seeds (0, 1) + SSM conv3 ablation
  - Part B: Epistemic wake-scan coverage curve (0, 500, 1000, 2000, 3360 probes)
  - Part C: Held-out 5-seed confirmation (seeds 100..104) with 95% bootstrap CIs
            across Transformer, Mamba-2 SSD, and minGRU (+ baselines)
  - Part D: Horizon & churn stress test (K=20 episodes, revision_rate=0.30, seeds 200, 201)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.world import (
    ALL_QUERY_RELS,
    ARROW,
    CHAIN,
    ENT_OFFSET,
    QUERY,
    SampleBatch,
    VOCAB_SIZE,
    generate_world,
)
from cl_bench.models import (
    CausalSelfAttention,
    MinGRUMixer,
    ModelConfig,
    RMSNorm,
    SelectiveSSMMixer,
    SwiGLU,
    masked_ce_loss,
)
from cl_bench.harness import (
    BaseLearner,
    ComputeMeter,
    DEFAULT_BUDGET_UNITS_PER_EP,
    RunResult,
    bootstrap_ci,
    run_continual_eval,
)
from cl_bench.baselines import (
    EWCLearner,
    NaiveLwFLearner,
    VanillaAdamWLearner,
    _batch_sampler,
    _cosine_lr,
    run_fresh_episode_oracle,
    run_offline_joint_oracle,
)
from cl_bench.learner import (
    ALiBiCausalSelfAttention,
    HybridSparseSelfCalLearner,
    LocalCausalConv3,
    SparseTopKMLP,
    _EpochCycler,
)

OUT_DIR = Path("results/phase3")
FRESH_CACHE = Path("results/fresh_oracle_cache.json")


def _load_fresh(arch: str, seed: int, K: int, rev: float, device: torch.device) -> List[float]:
    cache = json.loads(FRESH_CACHE.read_text()) if FRESH_CACHE.exists() else {}
    key = f"{arch}|s{seed}|K{K}|r{rev:.2f}|b{DEFAULT_BUDGET_UNITS_PER_EP}"
    if key not in cache:
        w = generate_world(seed=seed, num_episodes=K, revision_rate=rev)
        fo = run_fresh_episode_oracle(arch, w, device, budget_per_ep=DEFAULT_BUDGET_UNITS_PER_EP)
        cache[key] = fo["P_aucs"]
        FRESH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        FRESH_CACHE.write_text(json.dumps(cache, indent=2, sort_keys=True))
    return cache[key]


class AblatableBlock(nn.Module):
    def __init__(
        self,
        arch: str,
        d_model: int,
        n_heads: int,
        use_sparse_mlp: bool = True,
        use_alibi: bool = True,
        use_local_conv: bool = True,
        ablate_ssm_conv: bool = False,
        topk: int = 32,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.local_conv = (
            LocalCausalConv3(d_model) if (use_local_conv and arch in ("transformer", "gru")) else None
        )
        if arch == "transformer":
            self.mixer = ALiBiCausalSelfAttention(d_model, n_heads) if use_alibi else CausalSelfAttention(d_model, n_heads)
        elif arch == "ssm":
            mixer = SelectiveSSMMixer(d_model)
            if ablate_ssm_conv:
                # Zero out taps 1 and 2 and keep them frozen (1-tap pointwise conv only)
                with torch.no_grad():
                    mixer.conv_weight[0].fill_(1.0)
                    mixer.conv_weight[1:].zero_()
                mixer.conv_weight.requires_grad_(False)
            self.mixer = mixer
        elif arch == "gru":
            self.mixer = MinGRUMixer(d_model, d_hidden=128)
        else:
            raise ValueError(arch)
        self.norm2 = RMSNorm(d_model)
        if use_sparse_mlp:
            d_sparse = 288 if arch in ("transformer", "gru") else 222
            self.mlp = SparseTopKMLP(d_model, d_sparse, k=topk)
        else:
            d_ff = 192 if arch in ("transformer", "gru") else 148
            self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.local_conv is not None:
            h = self.local_conv(h)
        x = x + self.mixer(h)
        x = x + self.mlp(self.norm2(x))
        return x


class AblatableLM(nn.Module):
    def __init__(
        self,
        arch: str,
        use_etf_head: bool = True,
        use_sparse_mlp: bool = True,
        use_alibi: bool = True,
        use_local_conv: bool = True,
        ablate_ssm_conv: bool = False,
        topk: int = 32,
        head_seed: int = 12345,
    ):
        super().__init__()
        cfg = ModelConfig(arch=arch)
        self.cfg = cfg
        self.use_etf_head = use_etf_head
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                AblatableBlock(
                    arch=arch,
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    use_sparse_mlp=use_sparse_mlp,
                    use_alibi=use_alibi,
                    use_local_conv=use_local_conv,
                    ablate_ssm_conv=ablate_ssm_conv,
                    topk=topk,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        if use_etf_head:
            gen = torch.Generator().manual_seed(head_seed)
            proto = F.normalize(torch.randn(cfg.vocab_size, cfg.d_model, generator=gen), dim=-1)
            self.register_buffer("out_prototypes", proto, persistent=True)
            self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(cfg.d_model)))
        else:
            self.out_prototypes = None
            self.logit_scale = None
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith(("o_proj", "w_out", "w_down", "out_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        if self.use_etf_head:
            return self.logit_scale * F.linear(F.normalize(x, dim=-1), self.out_prototypes)
        return F.linear(x, self.tok_emb.weight)


class AblatableLearner(HybridSparseSelfCalLearner):
    """Parameterizable version of Exp 16b for exact leave-one-out ablations & scaling."""

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        use_etf_head: bool = True,
        use_sparse_mlp: bool = True,
        use_alibi: bool = True,
        use_local_conv: bool = True,
        ablate_ssm_conv: bool = False,
        use_stratified: bool = True,
        ood_weight: float = 0.08,
        distractor_shift_prob: float = 0.25,
        max_scan_probes: int = 3360,
        conf_hi: float = 0.30,
    ):
        BaseLearner.__init__(
            self,
            AblatableLM(
                arch=arch,
                use_etf_head=use_etf_head,
                use_sparse_mlp=use_sparse_mlp,
                use_alibi=use_alibi,
                use_local_conv=use_local_conv,
                ablate_ssm_conv=ablate_ssm_conv,
                head_seed=12345 + seed,
            ),
            device,
            seed,
        )
        self.arch = arch
        self.lr = 4.5e-3
        self.emb_lr = 1.0e-2
        self.mas_lambda = 0.0
        self.mas_gamma = 0.85
        self.max_scan_probes = max_scan_probes
        self.conf_hi = conf_hi
        self.conf_lo = 0.12
        self.ood_batch_size = 4 if ood_weight > 0.0 else 0
        self.ood_weight = ood_weight
        self.pseudo_weight = 1.3
        self.label_smoothing = 0.0
        self.distractor_shift_prob = distractor_shift_prob
        self.teacher = None
        self.omega = None
        self.use_stratified = use_stratified
        self.use_etf_head = use_etf_head

    def train_episode(
        self,
        episode_idx: int,
        train_batch: SampleBatch,
        meter: ComputeMeter,
        checkpoint_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        if self.use_stratified and self.max_scan_probes > 0:
            super().train_episode(episode_idx, train_batch, meter, checkpoint_fn)
            return

        # Variant when max_scan_probes == 0 (no wake-scan) OR use_stratified == False (with-replacement + conf weight)
        rng = np.random.default_rng(self.seed * 1000 + episode_idx)
        conflict_keys, active_ents = self._extract_episode_context(train_batch)
        pseudo_bank, unknown_pool = None, None
        if self.max_scan_probes > 0:
            if self.teacher is not None:
                pseudo_bank, unknown_pool = self._wake_scan(rng, conflict_keys, active_ents, meter)
            elif self.ood_weight > 0.0:
                cand = [
                    [QUERY, e, r, ARROW]
                    for e in range(ENT_OFFSET, VOCAB_SIZE)
                    for r in ALL_QUERY_RELS
                    if (e, r) not in conflict_keys
                ]
                rng.shuffle(cand)
                unknown_pool = torch.tensor(cand[:1024], dtype=torch.long, device=self.device)

        n_train = len(train_batch)
        emb_params = [p for n, p in self.model.named_parameters() if n == "tok_emb.weight"]
        bb_params = [p for n, p in self.model.named_parameters() if n != "tok_emb.weight"]
        opt = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": self.emb_lr, "weight_decay": 0.0},
                {"params": bb_params, "lr": self.lr, "weight_decay": 0.01 if episode_idx == 0 else 0.0},
            ]
        )

        n_pseudo = len(pseudo_bank[0]) if pseudo_bank is not None else 0
        if n_pseudo == 0:
            t_bs, p_bs = 32, 0
        else:
            ratio = n_pseudo / max(1, n_pseudo + n_train)
            # Without stratified fix: revert to Exp 14's 64-batch + with-replacement + conf weight
            p_bs = int(np.clip(round(64 * ratio), 16, 42))
            t_bs = int(np.clip(64 - p_bs, 22, 36))
            p_bs = min(p_bs, n_pseudo)

        o_bs = (
            min(self.ood_batch_size, len(unknown_pool))
            if (unknown_pool is not None and self.ood_weight > 0.0)
            else 0
        )
        step_cost = 3 * (t_bs + p_bs + o_bs)
        total_steps = max(1, meter.remaining() // step_cost)
        sampler = _batch_sampler(train_batch, t_bs, rng, self.device)

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost):
                break
            opt.param_groups[0]["lr"] = _cosine_lr(step, total_steps, self.emb_lr)
            opt.param_groups[1]["lr"] = _cosine_lr(step, total_steps, self.lr)

            toks, mask = next(sampler)
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            meter.record_train_step(t_bs)

            if p_bs > 0 and pseudo_bank is not None:
                p_toks_all, p_tgt_all, p_conf_all = pseudo_bank
                p_idx = torch.from_numpy(rng.integers(0, len(p_toks_all), size=p_bs)).to(self.device)
                p_in = p_toks_all[p_idx]
                if self.distractor_shift_prob > 0.0 and rng.random() < self.distractor_shift_prob:
                    shift = int(rng.integers(1, 5))
                    prefix = torch.from_numpy(
                        rng.integers(0, VOCAB_SIZE, size=(p_bs, shift), dtype=np.int64)
                    ).to(self.device)
                    s_logits = self.model(torch.cat([prefix, p_in], dim=1))[:, -1, :]
                else:
                    s_logits = self.model(p_in)[:, 3, :]
                ce = F.cross_entropy(s_logits, p_tgt_all[p_idx], reduction="none")
                w = p_conf_all[p_idx]
                p_loss = (ce * w).sum() / w.sum().clamp_min(1e-6)
                loss = loss + self.pseudo_weight * p_loss
                meter.record_train_step(p_bs)

            if o_bs > 0 and unknown_pool is not None:
                o_idx = torch.from_numpy(rng.integers(0, len(unknown_pool), size=o_bs)).to(self.device)
                o_logits = self.model(unknown_pool[o_idx])[:, 3, :]
                ood_loss = -F.log_softmax(o_logits, dim=-1).mean()
                loss = loss + self.ood_weight * ood_loss
                meter.record_train_step(o_bs)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        if self.max_scan_probes > 0:
            self.teacher = copy.deepcopy(self.model).eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

    def persistent_state(self) -> Any:
        t_dict = (
            {f"t_{i}": p for i, p in enumerate(self.teacher.parameters())}
            if self.teacher is not None
            else None
        )
        return {
            "teacher": t_dict,
            "out_prototypes": self.model.out_prototypes if self.use_etf_head else None,
        }


def eval_group(
    label: str,
    arch: str,
    factory: Callable[[torch.device, int], BaseLearner],
    seeds: List[int],
    device: torch.device,
    K: int = 10,
    rev: float = 0.15,
) -> Dict[str, Any]:
    runs: List[RunResult] = []
    for s in seeds:
        w = generate_world(seed=s, num_episodes=K, revision_rate=rev)
        fresh = _load_fresh(arch, s, K, rev, device)
        runs.append(run_continual_eval(label, arch, factory, w, device, fresh_p_aucs=fresh))

    def stat(attr: str) -> Dict[str, float]:
        m, lo, hi = bootstrap_ci([getattr(r, attr) for r in runs])
        return {"mean": m, "lo": lo, "hi": hi}

    summary = {
        "label": label,
        "arch": arch,
        "seeds": seeds,
        "K": K,
        "rev": rev,
        "S": stat("S_score"),
        "R": stat("R_final"),
        "U": stat("U_final"),
        "P": stat("P_mean"),
        "P_auc": stat("P_auc_mean"),
        "dP_auc": stat("delta_P_auc"),
        "G": stat("G_final"),
        "G_h1": stat("G_hop1"),
        "G_h2c": stat("G_hop2_cond"),
        "G_rev": stat("G_revised"),
        "R_sib": stat("R_sibling"),
        "R_unrel": stat("R_unrelated"),
        "U_stale": stat("U_stale"),
        "params": runs[0].n_params,
        "aux": max(r.max_aux_floats for r in runs),
        "wall_s": sum(r.wall_seconds for r in runs),
        "per_seed": [r.summary_dict() for r in runs],
        "trajectories": [r.trajectory for r in runs],
    }
    print(
        f"[{label:28s}] ({arch:11s}) | "
        f"S={summary['S']['mean']:.4f} [{summary['S']['lo']:.3f},{summary['S']['hi']:.3f}] | "
        f"R={summary['R']['mean']:.3f} U={summary['U']['mean']:.3f} P={summary['P']['mean']:.3f} "
        f"G={summary['G']['mean']:.3f} (h1={summary['G_h1']['mean']:.3f} h2|1={summary['G_h2c']['mean']:.3f}) | "
        f"sib={summary['R_sib']['mean']:.3f} st={summary['U_stale']['mean']:.3f} dP={summary['dP_auc']['mean']:+.3f} | "
        f"{summary['wall_s']:.1f}s",
        flush=True,
    )
    return summary


def run_ablations(device: torch.device) -> None:
    print("\n================ PART A: LEAVE-ONE-OUT ABLATIONS (dev seeds 0,1) ================", flush=True)
    dev_seeds = [0, 1]
    ablations = [
        ("abl_tf_full", "transformer", {}),
        ("abl_tf_no_dconv", "transformer", {"use_local_conv": False}),
        ("abl_tf_no_shift", "transformer", {"distractor_shift_prob": 0.0}),
        ("abl_tf_no_alibi", "transformer", {"use_alibi": False}),
        ("abl_tf_no_sparse_mlp", "transformer", {"use_sparse_mlp": False}),
        ("abl_tf_no_etf_head", "transformer", {"use_etf_head": False}),
        ("abl_tf_no_ood_cal", "transformer", {"ood_weight": 0.0}),
        ("abl_tf_no_stratified", "transformer", {"use_stratified": False}),
        # Reverse causal check on SSM: ablate native conv3!
        ("abl_ssm_full", "ssm", {}),
        ("abl_ssm_no_conv3", "ssm", {"ablate_ssm_conv": True}),
    ]
    out = []
    for label, arch, kw in ablations:
        factory = lambda dev, seed, a=arch, k=kw: AblatableLearner(arch=a, device=dev, seed=seed, **k)
        out.append(eval_group(label, arch, factory, dev_seeds, device))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ablations.json").write_text(json.dumps(out, indent=2))


def run_coverage_curve(device: torch.device) -> None:
    print("\n================ PART B: WAKE-SCAN COVERAGE CURVE (dev seeds 0,1) ================", flush=True)
    dev_seeds = [0, 1]
    out = []
    for probes in (0, 500, 1000, 2000, 3360):
        for arch in ("transformer", "ssm", "gru"):
            label = f"cov_p{probes}_{arch}"
            factory = lambda dev, seed, a=arch, p=probes: AblatableLearner(
                arch=a, device=dev, seed=seed, max_scan_probes=p
            )
            out.append(eval_group(label, arch, factory, dev_seeds, device))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "coverage.json").write_text(json.dumps(out, indent=2))


def run_heldout_confirmation(device: torch.device) -> None:
    print("\n================ PART C: 5-SEED HELD-OUT CONFIRMATION (seeds 100..104) ================", flush=True)
    ho_seeds = [100, 101, 102, 103, 104]
    out = []
    # Baselines + Winner across all 3 architectures
    for arch in ("transformer", "ssm", "gru"):
        out.append(eval_group(f"ho_vanilla_{arch}", arch, lambda d, s, a=arch: VanillaAdamWLearner(a, d, s), ho_seeds, device))
        out.append(eval_group(f"ho_lwf_{arch}", arch, lambda d, s, a=arch: NaiveLwFLearner(a, d, s), ho_seeds, device))
        out.append(eval_group(f"ho_winner_{arch}", arch, lambda d, s, a=arch: AblatableLearner(a, d, s), ho_seeds, device))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "heldout_confirm.json").write_text(json.dumps(out, indent=2))


def run_stress_test(device: torch.device) -> None:
    print("\n================ PART D: HORIZON STRESS TEST (K=20, rev=0.30, seeds 200,201) ================", flush=True)
    st_seeds = [200, 201]
    out = []
    for arch in ("transformer", "ssm", "gru"):
        # At K=20, 480 entities * 7 rels = 3,360 exact same total vocab space!
        out.append(
            eval_group(
                f"stress_k20_vanilla_{arch}",
                arch,
                lambda d, s, a=arch: VanillaAdamWLearner(a, d, s),
                st_seeds,
                device,
                K=20,
                rev=0.30,
            )
        )
        out.append(
            eval_group(
                f"stress_k20_winner_{arch}",
                arch,
                lambda d, s, a=arch: AblatableLearner(a, d, s, max_scan_probes=3360),
                st_seeds,
                device,
                K=20,
                rev=0.30,
            )
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "stress_k20.json").write_text(json.dumps(out, indent=2))


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["ablations", "coverage", "heldout", "stress", "all"], required=True)
    args = ap.parse_args()
    dev = torch.device("cpu")
    if args.part in ("ablations", "all"):
        run_ablations(dev)
    if args.part in ("coverage", "all"):
        run_coverage_curve(dev)
    if args.part in ("heldout", "all"):
        run_heldout_confirmation(dev)
    if args.part in ("stress", "all"):
        run_stress_test(dev)


if __name__ == "__main__":
    main()
