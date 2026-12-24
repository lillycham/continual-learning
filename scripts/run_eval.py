"""Unified runner for baselines, autoresearch dev trials, held-out confirmation, and stress tests."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from cl_bench.world import generate_world
from cl_bench.harness import (
    DEFAULT_BUDGET_UNITS_PER_EP,
    RunResult,
    bootstrap_ci,
    run_continual_eval,
)
from cl_bench.baselines import (
    EWCLearner,
    NaiveLwFLearner,
    VanillaAdamWLearner,
    run_fresh_episode_oracle,
    run_offline_joint_oracle,
)
import cl_bench.learner as candidate_mod


LEDGER_PATH = Path("results/ledger.tsv")
FRESH_CACHE_PATH = Path("results/fresh_oracle_cache.json")
LEDGER_COLUMNS = [
    "run_id",
    "commit",
    "mode",
    "arch",
    "seeds",
    "K",
    "rev_rate",
    "S",
    "R",
    "U",
    "P",
    "P_auc",
    "dP_auc",
    "G",
    "G_h1",
    "G_h2c",
    "G_rev",
    "R_sib",
    "R_unrel",
    "U_stale",
    "p_slope",
    "params",
    "aux_floats",
    "wall_s",
    "collapsed",
    "status",
    "hypothesis",
    "takeaway",
]


def _git_short_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "uncommitted"


def _load_fresh_cache() -> Dict[str, Any]:
    if FRESH_CACHE_PATH.exists():
        return json.loads(FRESH_CACHE_PATH.read_text())
    return {}


def _save_fresh_cache(cache: Dict[str, Any]) -> None:
    FRESH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FRESH_CACHE_PATH.write_text(json.dumps(cache, indent=2, sort_keys=True))


def get_fresh_p_aucs(
    arch: str, seed: int, num_episodes: int, revision_rate: float, budget_per_ep: int, device: torch.device
) -> List[float]:
    cache = _load_fresh_cache()
    key = f"{arch}|s{seed}|K{num_episodes}|r{revision_rate:.2f}|b{budget_per_ep}"
    if key not in cache:
        world = generate_world(seed=seed, num_episodes=num_episodes, revision_rate=revision_rate)
        fo = run_fresh_episode_oracle(arch, world, device, budget_per_ep=budget_per_ep)
        cache[key] = fo["P_aucs"]
        _save_fresh_cache(cache)
    return cache[key]


def make_learner_factory(method: str, arch: str):
    if method == "vanilla":
        return lambda dev, seed: VanillaAdamWLearner(arch=arch, device=dev, seed=seed)
    if method == "ewc":
        return lambda dev, seed: EWCLearner(arch=arch, device=dev, seed=seed)
    if method == "lwf":
        return lambda dev, seed: NaiveLwFLearner(arch=arch, device=dev, seed=seed)
    if method == "candidate":
        return lambda dev, seed: candidate_mod.build_learner(arch=arch, device=dev, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def append_ledger(row: Dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = LEDGER_PATH.exists()
    with LEDGER_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in LEDGER_COLUMNS})


def aggregate_and_print(
    run_id: str,
    method: str,
    arch: str,
    results: List[RunResult],
    show_ci: bool = False,
) -> Dict[str, Any]:
    def mean(attr: str) -> float:
        vals = [getattr(r, attr) for r in results]
        return float(np.nanmean(vals))

    agg = {
        "S": mean("S_score"),
        "R": mean("R_final"),
        "U": mean("U_final"),
        "P": mean("P_mean"),
        "P_auc": mean("P_auc_mean"),
        "dP_auc": mean("delta_P_auc"),
        "G": mean("G_final"),
        "G_h1": mean("G_hop1"),
        "G_h2c": mean("G_hop2_cond"),
        "G_rev": mean("G_revised"),
        "R_sib": mean("R_sibling"),
        "R_unrel": mean("R_unrelated"),
        "U_stale": mean("U_stale"),
        "p_slope": mean("plasticity_slope"),
        "params": results[0].n_params,
        "aux_floats": max(r.max_aux_floats for r in results),
        "wall_s": sum(r.wall_seconds for r in results),
        "collapsed": any(r.collapsed for r in results),
    }

    print(
        f"[{run_id}] {method:10s} ({arch:11s}) | "
        f"S={agg['S']:.4f} | R={agg['R']:.3f} U={agg['U']:.3f} P={agg['P']:.3f} G={agg['G']:.3f} | "
        f"P_auc={agg['P_auc']:.3f} (dP={agg['dP_auc']:+.3f}) | "
        f"sib={agg['R_sib']:.3f} unrel={agg['R_unrel']:.3f} stale={agg['U_stale']:.3f} | "
        f"h1={agg['G_h1']:.3f} h2|1={agg['G_h2c']:.3f} grev={agg['G_rev']:.3f} | "
        f"aux={agg['aux_floats']:,} t={agg['wall_s']:.1f}s"
    )
    if show_ci and len(results) >= 3:
        for label, attr in [("S", "S_score"), ("R", "R_final"), ("U", "U_final"), ("P", "P_mean"), ("G", "G_final"), ("dP_auc", "delta_P_auc")]:
            m, lo, hi = bootstrap_ci([getattr(r, attr) for r in results])
            print(f"    95% CI {label:6s}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["vanilla", "ewc", "lwf", "candidate", "offline"], required=True)
    ap.add_argument("--arch", choices=["transformer", "ssm", "gru"], default="transformer")
    ap.add_argument("--seeds", type=str, default="0,1")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--rev-rate", type=float, default=0.15)
    ap.add_argument("--budget", type=int, default=DEFAULT_BUDGET_UNITS_PER_EP)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--run-id", type=str, default="exp")
    ap.add_argument("--status", type=str, default="eval")
    ap.add_argument("--hypothesis", type=str, default="")
    ap.add_argument("--takeaway", type=str, default="")
    ap.add_argument("--log", action="store_true", help="Append summary row to results/ledger.tsv")
    ap.add_argument("--save-json", type=str, default="", help="Optional path to dump full trajectories")
    ap.add_argument("--ci", action="store_true", help="Print 95%% bootstrap CIs")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.method == "offline":
        evs = []
        for s in seeds:
            w = generate_world(seed=s, num_episodes=args.episodes, revision_rate=args.rev_rate)
            ev = run_offline_joint_oracle(args.arch, w, device)
            evs.append(ev)
        print(
            f"[{args.run_id}] offline ({args.arch}) seeds={seeds} | "
            f"S={np.mean([e['S_score'] for e in evs]):.4f} "
            f"R={np.mean([e['R_all'] for e in evs]):.3f} "
            f"U={np.mean([e['U_all'] for e in evs]):.3f} "
            f"P={np.mean([e['P_new'] for e in evs]):.3f} "
            f"G={np.mean([e['G_chain'] for e in evs]):.3f} "
            f"G_rev={np.mean([e['G_chain_revised'] for e in evs]):.3f}"
        )
        return

    results: List[RunResult] = []
    factory = make_learner_factory(args.method, args.arch)
    for s in seeds:
        world = generate_world(seed=s, num_episodes=args.episodes, revision_rate=args.rev_rate)
        fresh_aucs = get_fresh_p_aucs(args.arch, s, args.episodes, args.rev_rate, args.budget, device)
        res = run_continual_eval(
            name=args.run_id,
            arch=args.arch,
            learner_fn=factory,
            world=world,
            device=device,
            budget_per_ep=args.budget,
            fresh_p_aucs=fresh_aucs,
        )
        results.append(res)

    agg = aggregate_and_print(args.run_id, args.method, args.arch, results, show_ci=args.ci)

    if args.save_json:
        p = Path(args.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {"summary": r.summary_dict(), "trajectory": r.trajectory}
            for r in results
        ]
        p.write_text(json.dumps(payload, indent=2))

    if args.log:
        append_ledger(
            {
                "run_id": args.run_id,
                "commit": _git_short_hash(),
                "mode": args.method,
                "arch": args.arch,
                "seeds": args.seeds,
                "K": args.episodes,
                "rev_rate": f"{args.rev_rate:.2f}",
                "S": f"{agg['S']:.4f}",
                "R": f"{agg['R']:.4f}",
                "U": f"{agg['U']:.4f}",
                "P": f"{agg['P']:.4f}",
                "P_auc": f"{agg['P_auc']:.4f}",
                "dP_auc": f"{agg['dP_auc']:+.4f}",
                "G": f"{agg['G']:.4f}",
                "G_h1": f"{agg['G_h1']:.4f}",
                "G_h2c": f"{agg['G_h2c']:.4f}",
                "G_rev": f"{agg['G_rev']:.4f}",
                "R_sib": f"{agg['R_sib']:.4f}",
                "R_unrel": f"{agg['R_unrel']:.4f}",
                "U_stale": f"{agg['U_stale']:.4f}",
                "p_slope": f"{agg['p_slope']:+.4f}",
                "params": agg["params"],
                "aux_floats": agg["aux_floats"],
                "wall_s": f"{agg['wall_s']:.1f}",
                "collapsed": agg["collapsed"],
                "status": args.status,
                "hypothesis": args.hypothesis,
                "takeaway": args.takeaway,
            }
        )


if __name__ == "__main__":
    main()
