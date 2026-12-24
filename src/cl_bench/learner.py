"""Mutable continual-learning research target for the autoresearch loop.

Exp 16b (Track C9 - Primer-style Local Causal Depthwise Conv3 Causal Test):
Hypothesis: Mamba-2 SSD's native 3-tap causal depthwise conv binds the local
3-token window without seeing token -3 (QUERY vs ARROW), explaining why it hit
h2|1=0.845-0.879 while Transformer (0.560->0.787) and minGRU (0.576->0.667)
lagged. Adding a lightweight residual 3-tap causal depthwise conv (~384 params/
layer, <0.4% total params) to Transformer and minGRU directly tests whether
local convolutional binding closes the continual compositional gap.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cl_bench.models import (
    CausalSelfAttention,
    MinGRUMixer,
    ModelConfig,
    RMSNorm,
    SelectiveSSMMixer,
    masked_ce_loss,
)
from cl_bench.harness import BaseLearner, ComputeMeter
from cl_bench.world import (
    ALL_QUERY_RELS,
    ARROW,
    CHAIN,
    ENT_OFFSET,
    QUERY,
    SampleBatch,
    VOCAB_SIZE,
)
from cl_bench.baselines import _batch_sampler, _cosine_lr


class SparseTopKMLP(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, k: int = 32):
        super().__init__()
        self.k = min(k, d_hidden)
        self.w_in = nn.Linear(d_model, d_hidden, bias=False)
        self.w_out = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w_in(x))
        vals, idx = torch.topk(h, self.k, dim=-1)
        sparse = torch.zeros_like(h).scatter_(-1, idx, vals)
        return self.w_out(sparse)


class ALiBiCausalSelfAttention(nn.Module):
    """CausalSelfAttention with multi-scale ALiBi recency decay (0 extra params)."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 10):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len=max_seq_len)
        # Head 0 global (slope 0.0 for long-range copy); heads 1..3 increasing local decay
        slopes = torch.tensor([0.0, 0.25, 0.75, 1.5][:n_heads], dtype=torch.float32)
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0)  # (T, T)
        causal = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        bias = -slopes.view(n_heads, 1, 1) * dist.unsqueeze(0)
        bias = bias.masked_fill(~causal.unsqueeze(0), float("-inf"))
        self.register_buffer("alibi_bias", bias, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from cl_bench.models import _apply_rope
        bsz, seqlen, d_model = x.shape
        a = self.attn
        q = a.q_proj(x).view(bsz, seqlen, a.n_heads, a.head_dim).transpose(1, 2)
        k = a.k_proj(x).view(bsz, seqlen, a.n_heads, a.head_dim).transpose(1, 2)
        v = a.v_proj(x).view(bsz, seqlen, a.n_heads, a.head_dim).transpose(1, 2)
        q = _apply_rope(a.q_norm(q), a.rope_cos, a.rope_sin)
        k = _apply_rope(a.k_norm(k), a.rope_cos, a.rope_sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.alibi_bias[:, :seqlen, :seqlen])
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        return a.o_proj(out)


class LocalCausalConv3(nn.Module):
    """Lightweight residual 3-tap causal depthwise conv (384 params at d=96)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3, d_model))
        with torch.no_grad():
            self.weight[0].fill_(1.0)  # initialize as identity skip
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w0, w1, w2 = self.weight[0], self.weight[1], self.weight[2]
        out = x * w0 + self.bias
        if x.shape[1] > 1:
            out[:, 1:, :] = out[:, 1:, :] + x[:, :-1, :] * w1
        if x.shape[1] > 2:
            out[:, 2:, :] = out[:, 2:, :] + x[:, :-2, :] * w2
        return out


class SparseBlock(nn.Module):
    def __init__(self, arch: str, d_model: int, n_heads: int, d_sparse: int, topk: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        # SSM already has a native 3-tap depthwise conv inside SelectiveSSMMixer
        self.local_conv = LocalCausalConv3(d_model) if arch in ("transformer", "gru") else None
        if arch == "transformer":
            self.mixer = ALiBiCausalSelfAttention(d_model, n_heads)
        elif arch == "ssm":
            self.mixer = SelectiveSSMMixer(d_model)
        elif arch == "gru":
            self.mixer = MinGRUMixer(d_model, d_hidden=128)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.norm2 = RMSNorm(d_model)
        self.mlp = SparseTopKMLP(d_model, d_sparse, k=topk)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        if self.local_conv is not None:
            h = self.local_conv(h)
        x = x + self.mixer(h)
        x = x + self.mlp(self.norm2(x))
        return x


class SparseETFLM(nn.Module):
    def __init__(self, cfg: ModelConfig, topk: int = 32, head_seed: int = 12345):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        d_sparse = 288 if cfg.arch in ("transformer", "gru") else 222
        self.blocks = nn.ModuleList(
            [SparseBlock(cfg.arch, cfg.d_model, cfg.n_heads, d_sparse, topk) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        gen = torch.Generator().manual_seed(head_seed)
        proto = F.normalize(torch.randn(cfg.vocab_size, cfg.d_model, generator=gen), dim=-1)
        self.register_buffer("out_prototypes", proto, persistent=True)
        self.logit_scale = nn.Parameter(torch.tensor(math.sqrt(cfg.d_model)))
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                if name.endswith(("o_proj", "w_out", "out_proj")):
                    nn.init.normal_(mod.weight, mean=0.0, std=resid_std)
                else:
                    nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(self.forward_features(tokens), dim=-1)
        return self.logit_scale * F.linear(x_norm, self.out_prototypes)


class _EpochCycler:
    """Deterministic shuffled without-replacement batch sampler."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n = n
        self.rng = rng
        self.perm = rng.permutation(n)
        self.pos = 0

    def next_indices(self, batch_size: int) -> np.ndarray:
        if batch_size >= self.n:
            return self.rng.permutation(self.n)[:batch_size]
        if self.pos + batch_size <= self.n:
            idx = self.perm[self.pos : self.pos + batch_size]
            self.pos += batch_size
            return idx
        first = self.perm[self.pos :]
        self.perm = self.rng.permutation(self.n)
        need = batch_size - len(first)
        second = self.perm[:need]
        self.pos = need
        return np.concatenate([first, second])


class HybridSparseSelfCalLearner(BaseLearner):
    """Track C7: SparseETFLM + ALiBi + Unbiased Stratified Self-Calibrated Wake-Scan."""

    def __init__(
        self,
        arch: str,
        device: torch.device,
        seed: int = 0,
        lr: float = 4.5e-3,
        emb_lr: float = 1.0e-2,
        topk: int = 32,
        mas_lambda: float = 0.0,
        mas_gamma: float = 0.85,
        max_scan_probes: int = 3360,
        conf_hi: float = 0.30,
        conf_lo: float = 0.12,
        ood_batch_size: int = 4,
        ood_weight: float = 0.08,
        pseudo_weight: float = 1.3,
        label_smoothing: float = 0.0,
        distractor_shift_prob: float = 0.25,
    ):
        model = SparseETFLM(ModelConfig(arch=arch), topk=topk, head_seed=12345 + seed)
        super().__init__(model, device, seed)
        self.arch = arch
        self.lr = lr
        self.emb_lr = emb_lr
        self.mas_lambda = mas_lambda
        self.mas_gamma = mas_gamma
        self.max_scan_probes = max_scan_probes
        self.conf_hi = conf_hi
        self.conf_lo = conf_lo
        self.ood_batch_size = ood_batch_size
        self.ood_weight = ood_weight
        self.pseudo_weight = pseudo_weight
        self.label_smoothing = label_smoothing
        self.distractor_shift_prob = distractor_shift_prob
        self.teacher: Optional[nn.Module] = None
        self.omega: Optional[Dict[str, torch.Tensor]] = None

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
        assert self.teacher is not None
        self.teacher.eval()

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
        chosen = (sib_probes + rest_probes)[:budget_cap]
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
            cand = [
                [QUERY, e, r, ARROW]
                for e in range(ENT_OFFSET, VOCAB_SIZE)
                for r in ALL_QUERY_RELS
                if (e, r) not in conflict_keys
            ]
            rng.shuffle(cand)
            unknown_pool = torch.tensor(cand[:1024], dtype=torch.long, device=self.device)

        # Reserve budget for end-of-episode MAS pass only if mas_lambda > 0
        n_train = len(train_batch)
        mas_cost = (3 * n_train) if self.mas_lambda > 0.0 else 0

        emb_params = [p for n, p in self.model.named_parameters() if n == "tok_emb.weight"]
        bb_params = [p for n, p in self.model.named_parameters() if n != "tok_emb.weight"]
        opt = torch.optim.AdamW(
            [
                {"params": emb_params, "lr": self.emb_lr, "weight_decay": 0.0},
                {"params": bb_params, "lr": self.lr, "weight_decay": 0.01 if episode_idx == 0 else 0.0},
            ]
        )

        # Normalize running backbone omega to mean 1 so mas_lambda stays bounded across episodes
        norm_omega: Optional[Dict[str, torch.Tensor]] = None
        teacher_params: Optional[Dict[str, torch.Tensor]] = None
        if self.omega is not None and self.teacher is not None:
            bb_means = [v.mean().item() for v in self.omega.values()]
            bb_scale = max(float(np.mean(bb_means)), 1e-8)
            norm_omega = {k: v / bb_scale for k, v in self.omega.items()}
            teacher_params = {
                n: p for n, p in self.teacher.named_parameters() if n in norm_omega
            }

        n_pseudo = len(pseudo_bank[0]) if pseudo_bank is not None else 0
        if n_pseudo == 0:
            t_bs, p_bs = 28, 0
        else:
            ratio = n_pseudo / max(1, n_pseudo + n_train)
            p_bs = int(np.clip(round(44 * ratio), 12, 30))
            t_bs = int(np.clip(44 - p_bs, 14, 28))
            p_bs = min(p_bs, n_pseudo)

        o_bs = min(self.ood_batch_size, len(unknown_pool)) if unknown_pool is not None else 0
        step_cost = 3 * (t_bs + p_bs + o_bs)
        train_budget = max(0, meter.remaining() - mas_cost)
        total_steps = max(1, train_budget // step_cost)

        toks_train_all = torch.from_numpy(train_batch.tokens).to(self.device)
        mask_train_all = torch.from_numpy(train_batch.mask).to(self.device)
        train_cycler = _EpochCycler(n_train, rng)
        pseudo_cycler = _EpochCycler(n_pseudo, rng) if p_bs > 0 else None
        ood_cycler = _EpochCycler(len(unknown_pool), rng) if (o_bs > 0 and unknown_pool is not None) else None

        self.model.train()
        for step in range(total_steps):
            if not meter.can_afford(step_cost + mas_cost):
                break
            opt.param_groups[0]["lr"] = _cosine_lr(step, total_steps, self.emb_lr)
            opt.param_groups[1]["lr"] = _cosine_lr(step, total_steps, self.lr)

            t_idx = torch.from_numpy(train_cycler.next_indices(t_bs)).to(self.device)
            toks, mask = toks_train_all[t_idx], mask_train_all[t_idx]
            opt.zero_grad(set_to_none=True)
            loss = masked_ce_loss(self.model(toks), toks, mask)
            meter.record_train_step(t_bs)

            if p_bs > 0 and pseudo_bank is not None and pseudo_cycler is not None:
                p_toks_all, p_tgt_all, _ = pseudo_bank
                p_idx = torch.from_numpy(pseudo_cycler.next_indices(p_bs)).to(self.device)
                p_in = p_toks_all[p_idx]  # [QUERY, e, r, ARROW]
                if self.distractor_shift_prob > 0.0 and rng.random() < self.distractor_shift_prob:
                    # Prepend 1..4 random vocab tokens so consolidated memories ignore arbitrary prefixes
                    shift = int(rng.integers(1, 5))
                    prefix = torch.from_numpy(
                        rng.integers(0, VOCAB_SIZE, size=(p_bs, shift), dtype=np.int64)
                    ).to(self.device)
                    s_logits = self.model(torch.cat([prefix, p_in], dim=1))[:, -1, :]
                else:
                    s_logits = self.model(p_in)[:, 3, :]
                # Unbiased equal weighting across all confident pseudo-memories
                p_loss = F.cross_entropy(
                    s_logits, p_tgt_all[p_idx], label_smoothing=self.label_smoothing
                )
                loss = loss + self.pseudo_weight * p_loss
                meter.record_train_step(p_bs)

            if o_bs > 0 and unknown_pool is not None and ood_cycler is not None:
                o_idx = torch.from_numpy(ood_cycler.next_indices(o_bs)).to(self.device)
                o_logits = self.model(unknown_pool[o_idx])[:, 3, :]
                ood_loss = -F.log_softmax(o_logits, dim=-1).mean()
                loss = loss + self.ood_weight * ood_loss
                meter.record_train_step(o_bs)

            if norm_omega is not None and teacher_params is not None:
                reg = torch.zeros((), device=self.device)
                for n, p in self.model.named_parameters():
                    if n in norm_omega:
                        reg = reg + (norm_omega[n] * (p - teacher_params[n]).pow(2)).sum()
                loss = loss + 0.5 * self.mas_lambda * reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            if checkpoint_fn is not None:
                checkpoint_fn()

        # Estimate MAS importance on backbone weights only when enabled
        if self.mas_lambda > 0.0:
            new_omega = {
                n: torch.zeros_like(p)
                for n, p in self.model.named_parameters()
                if n != "tok_emb.weight"
            }
            toks_all = torch.from_numpy(train_batch.tokens).to(self.device)
            mask_all = torch.from_numpy(train_batch.mask).to(self.device)
            n_chunks = 0
            for start in range(0, n_train, 64):
                end = min(n_train, start + 64)
                c_n = end - start
                if not meter.can_afford(3 * c_n):
                    break
                self.model.zero_grad(set_to_none=True)
                feats = self.model.forward_features(toks_all[start:end])[:, :-1, :]
                w = mask_all[start:end, 1:]
                obj = (feats.pow(2).sum(dim=-1) * w).sum() / w.sum().clamp_min(1.0)
                obj.backward()
                meter.record_train_step(c_n)
                for n, p in self.model.named_parameters():
                    if n in new_omega and p.grad is not None:
                        new_omega[n].add_(p.grad.detach().abs())
                n_chunks += 1

            if n_chunks > 0:
                for n in new_omega:
                    new_omega[n].div_(n_chunks)
            if self.omega is None:
                self.omega = new_omega
            else:
                for n in self.omega:
                    self.omega[n] = self.mas_gamma * self.omega[n] + new_omega[n]

        self.teacher = copy.deepcopy(self.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def persistent_state(self) -> Any:
        # teacher (1.0x) + backbone omega (0.88x) + out_prototypes (0.12x) = 2.0x <= 2.5x ceiling
        t_dict = (
            {f"t_{i}": p for i, p in enumerate(self.teacher.parameters())}
            if self.teacher is not None
            else None
        )
        return {
            "teacher": t_dict,
            "omega": self.omega,
            "out_prototypes": self.model.out_prototypes,
        }


def build_learner(arch: str, device: torch.device, seed: int = 0) -> BaseLearner:
    return HybridSparseSelfCalLearner(arch=arch, device=device, seed=seed)
