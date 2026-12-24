"""Phase 0 calibration: backend speed benchmark + Joint & Fresh oracle sanity checks."""

from __future__ import annotations

import time
import torch
from cl_bench.world import generate_world
from cl_bench.models import build_model, masked_ce_loss
from cl_bench.baselines import run_offline_joint_oracle, run_fresh_episode_oracle


def bench_backend(device_name: str, steps: int = 100, batch_size: int = 64) -> None:
    dev = torch.device(device_name)
    world = generate_world(seed=0, num_episodes=10)
    toks = torch.from_numpy(world.episodes[0].train.tokens[:batch_size]).to(dev)
    mask = torch.from_numpy(world.episodes[0].train.mask[:batch_size]).to(dev)
    print(f"\n--- Speed benchmark on {device_name} ({steps} steps, B={batch_size}) ---")
    for arch in ("transformer", "ssm", "gru"):
        m = build_model(arch).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        # Warmup
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            masked_ce_loss(m(toks), toks, mask).backward()
            opt.step()
        if device_name == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            masked_ce_loss(m(toks), toks, mask).backward()
            opt.step()
        if device_name == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        print(f"  {arch:11s} ({m.num_parameters():,} params): {dt/steps*1000:.2f} ms/step  (4000 steps ~ {dt/steps*4000:.1f}s)")


def main() -> None:
    torch.set_num_threads(1)
    world = generate_world(seed=0, num_episodes=10)
    print(f"World seed=0 summary: K={world.num_episodes}, ep0 train={len(world.episodes[0].train)}, "
          f"ep9 train={len(world.episodes[-1].train)}, offline_joint={len(world.offline_joint_train)}")
    fe = world.final_eval
    print(f"Final eval sizes: new={len(fe.new_facts)}, ret={len(fe.retention_all)}, "
          f"sib={len(fe.sibling_locality)}, unrel={len(fe.unrelated_retention)}, "
          f"rev={len(fe.revision_all)}, cross_chains={len(fe.cross_chains)}, "
          f"cross_chains_rev={len(fe.cross_chains_revised)}")

    bench_backend("cpu")

    dev = torch.device("cpu")
    print("\n--- Joint Offline Oracle (seed=0, 2500 steps, B=128) on CPU ---")
    for arch in ("transformer", "ssm", "gru"):
        ev = run_offline_joint_oracle(arch, world, dev, steps=2500, batch_size=128)
        print(
            f"  {arch:11s} | S={ev['S_score']:.3f} R={ev['R_all']:.3f} U={ev['U_all']:.3f} "
            f"P={ev['P_new']:.3f} G={ev['G_chain']:.3f} (h1={ev['G_chain_hop1']:.3f} h2|1={ev['G_chain_hop2_cond']:.3f} rev={ev['G_chain_revised']:.3f}) "
            f"| {ev['wall_seconds']:.1f}s"
        )

    print("\n--- Fresh Episode Oracle (seed=0, budget=30720 -> 160 steps/ep, B=64) on CPU ---")
    for arch in ("transformer", "ssm", "gru"):
        fo = run_fresh_episode_oracle(arch, world, dev)
        print(
            f"  {arch:11s} | P_mean={fo['P_mean']:.3f} P_auc={fo['P_auc_mean']:.3f} "
            f"ep0..9 P_auc={[round(x, 2) for x in fo['P_aucs']]} | {fo['wall_seconds']:.1f}s"
        )


if __name__ == "__main__":
    main()
