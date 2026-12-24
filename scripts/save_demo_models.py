"""Train and save 6 lightweight (~1.7 MB each) demo checkpoints on held-out seed 100
for interactive inspection in scripts/playground.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import torch

from cl_bench.world import generate_world
from cl_bench.harness import DEFAULT_BUDGET_UNITS_PER_EP, run_continual_eval
from cl_bench.baselines import VanillaAdamWLearner
from cl_bench.learner import HybridSparseSelfCalLearner

DEMO_DIR = Path("results/demo_checkpoints")
DEMO_SEED = 101
DEMO_K = 10


def main() -> None:
    torch.set_num_threads(1)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    world = generate_world(seed=DEMO_SEED, num_episodes=DEMO_K, revision_rate=0.15)

    specs = [
        ("winner_gru", "gru", "winner"),
        ("vanilla_gru", "gru", "vanilla"),
        ("winner_transformer", "transformer", "winner"),
        ("vanilla_transformer", "transformer", "vanilla"),
        ("winner_ssm", "ssm", "winner"),
        ("vanilla_ssm", "ssm", "vanilla"),
    ]

    manifest = {"seed": DEMO_SEED, "K": DEMO_K, "models": {}}

    for name, arch, kind in specs:
        t0 = time.perf_counter()
        saved_holder = {}

        def factory(d, s, a=arch, k=kind):
            if k == "winner":
                lrn = HybridSparseSelfCalLearner(arch=a, device=d, seed=s)
            else:
                lrn = VanillaAdamWLearner(arch=a, device=d, seed=s)
            saved_holder["learner"] = lrn
            return lrn

        res = run_continual_eval(
            name=name,
            arch=arch,
            learner_fn=factory,
            world=world,
            device=dev,
            budget_per_ep=DEFAULT_BUDGET_UNITS_PER_EP,
        )
        model = saved_holder["learner"].model.cpu().eval()
        ckpt_path = DEMO_DIR / f"{name}.pt"
        torch.save(
            {
                "name": name,
                "arch": arch,
                "kind": kind,
                "seed": DEMO_SEED,
                "state_dict": model.state_dict(),
                "summary": res.summary_dict(),
            },
            ckpt_path,
        )
        dt = time.perf_counter() - t0
        manifest["models"][name] = {
            "arch": arch,
            "kind": kind,
            "file": ckpt_path.name,
            "S": round(res.S_score, 4),
            "R": round(res.R_final, 3),
            "U": round(res.U_final, 3),
            "P": round(res.P_mean, 3),
            "G": round(res.G_final, 3),
            "sib": round(res.R_sibling, 3),
            "stale": round(res.U_stale, 3),
        }
        print(
            f"Saved {name:20s} | S={res.S_score:.4f} R={res.R_final:.3f} U={res.U_final:.3f} "
            f"G={res.G_final:.3f} | {dt:.1f}s -> {ckpt_path}",
            flush=True,
        )

    (DEMO_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("All demo checkpoints saved to", DEMO_DIR)


if __name__ == "__main__":
    main()
