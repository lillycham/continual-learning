"""Generate publication-quality matplotlib figures from Phase 1-3 experiment JSONs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path("results/figures")
PHASE3 = Path("results/phase3")
RUNS = Path("results/runs")
LEDGER = Path("results/ledger.tsv")

# Clean muted palette (colorblind-friendly)
C_TF = "#2E6F9E"
C_SSM = "#C85A32"
C_GRU = "#2E8B57"
C_GRAY = "#7A7A7A"
C_LIGHT = "#D3D3D3"


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
    })


def plot_fig1_progression() -> None:
    """Autoresearch iteration progression on dev seeds (0, 1)."""
    rows = {}
    with LEDGER.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["run_id"]] = r

    milestones = [
        ("base_vanilla_transformer", "Vanilla\nAdamW"),
        ("base_ewc_transformer", "EWC"),
        ("exp02_etf_sep_tf", "Exp02\nETF+Freeze"),
        ("exp05_sparse_mas_tf", "Exp05\nSparse+MAS\n(0 probes)"),
        ("exp07a_selfcal_2k_tf", "Exp07a\nOutlier Exp\n(2k probes)"),
        ("exp09_sparse_selfcal_nomas_tf", "Exp09\nSparseETF\n+SelfCal (2k)"),
        ("exp14_fullscan_transformer", "Exp14\nFull Scan\n(3360)"),
        ("exp15_stratified_transformer", "Exp15\nUnbiased\nStratified"),
        ("exp16a_distractor_shift_tf", "Exp16a\n+Distractor\nShift"),
        ("exp16b_dconv_transformer", "Exp16b\n+Local Conv3\n(TF)"),
        ("exp16b_dconv_gru", "Exp16b\n+Local Conv3\n(minGRU)"),
    ]

    xs = np.arange(len(milestones))
    labels = [m[1] for m in milestones]
    S = [float(rows[m[0]]["S"]) for m in milestones]
    R = [float(rows[m[0]]["R"]) for m in milestones]
    U = [float(rows[m[0]]["U"]) for m in milestones]
    G = [float(rows[m[0]]["G"]) for m in milestones]

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.plot(xs, S, "-o", color="#1A1A1A", linewidth=2.5, markersize=7, label="Composite S (HMean)", zorder=5)
    ax.plot(xs, R, "--s", color=C_TF, linewidth=1.6, markersize=5, alpha=0.85, label="Retention (R)")
    ax.plot(xs, U, "--^", color=C_SSM, linewidth=1.6, markersize=5, alpha=0.85, label="Revision (U)")
    ax.plot(xs, G, ":d", color=C_GRU, linewidth=1.8, markersize=5.5, alpha=0.9, label="Cross-Ep Chain (G)")

    for i, s_val in enumerate(S):
        dy = -15 if i >= len(S) - 2 else 8
        ax.annotate(f"{s_val:.3f}", (xs[i], s_val), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=8.5, fontweight="bold")

    ax.axhline(0.988, color=C_TF, linestyle=":", alpha=0.35, label="TF Offline Ceiling (0.988)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylim(-0.03, 1.09)
    ax.set_ylabel("Score")
    ax.set_title("Autoresearch Progression: From Catastrophic Forgetting to Near-Ceiling Continual Learning (dev seeds 0, 1)")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_progression.png")
    plt.close(fig)


def plot_fig2_heldout_and_stress() -> None:
    """5-seed held-out confirmation with 95% CIs + K=20 stress test across architectures."""
    ho = {r["label"]: r for r in json.loads((PHASE3 / "heldout_confirm.json").read_text())}
    st = {r["label"]: r for r in json.loads((PHASE3 / "stress_k20.json").read_text())}

    archs = ["transformer", "ssm", "gru"]
    arch_names = ["Transformer\n(+ALiBi+Conv3)", "Mamba-2 SSD\n(native Conv3)", "minGRU\n(+Conv3)"]
    offline_s = [0.988, 0.978, 0.948]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Composite S comparison with 95% bootstrap CI error bars
    x = np.arange(len(archs))
    w = 0.18
    groups = [
        ("Vanilla (K=10)", [ho[f"ho_vanilla_{a}"]["S"] for a in archs], C_GRAY),
        ("Naive LwF (K=10)", [ho[f"ho_lwf_{a}"]["S"] for a in archs], "#B5838D"),
        ("Winner (K=10, 5 seeds)", [ho[f"ho_winner_{a}"]["S"] for a in archs], C_TF),
        ("Winner Stress (K=20, r=0.30)", [st[f"stress_k20_winner_{a}"]["S"] for a in archs], C_GRU),
    ]
    for idx, (gname, stats, col) in enumerate(groups):
        means = [d["mean"] for d in stats]
        err_lo = [max(0.0, d["mean"] - d["lo"]) for d in stats]
        err_hi = [max(0.0, d["hi"] - d["mean"]) for d in stats]
        pos = x + (idx - 1.5) * w
        bars = ax1.bar(pos, means, width=w, color=col, alpha=0.9, label=gname)
        ax1.errorbar(pos, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#222", capsize=3, lw=1.2)
        if idx >= 2:
            for b, m, hi in zip(bars, means, [d["hi"] for d in stats]):
                ax1.text(b.get_x() + b.get_width() / 2, hi + 0.018, f"{m:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Plot Joint Offline Oracle markers
    for i, off in enumerate(offline_s):
        ax1.plot([i - 0.35, i + 0.35], [off, off], "--", color="#111", lw=1.3,
                 label="Joint Offline Ceiling" if i == 0 else None)

    ax1.set_xticks(x)
    ax1.set_xticklabels(arch_names)
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Composite Score S (HMean)")
    ax1.set_title("Held-Out 5-Seed Confirmation (100..104) & K=20 Stress Test")
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # Right: Four-axis breakdown + h2|1 on 5-seed held-out Winner
    metrics = [("R", "R"), ("U", "U"), ("P", "P"), ("G", "G"), ("G_h2c", "h2|1"), ("R_sib", "Sib")]
    xm = np.arange(len(metrics))
    wm = 0.25
    for idx, (a, col, lbl) in enumerate([
        ("transformer", C_TF, "Transformer"),
        ("ssm", C_SSM, "Mamba-2 SSD"),
        ("gru", C_GRU, "minGRU"),
    ]):
        row = ho[f"ho_winner_{a}"]
        vals = [row[k]["mean"] for k, _ in metrics]
        errs_lo = [max(0.0, row[k]["mean"] - row[k]["lo"]) for k, _ in metrics]
        errs_hi = [max(0.0, row[k]["hi"] - row[k]["mean"]) for k, _ in metrics]
        pos = xm + (idx - 1) * wm
        ax2.bar(pos, vals, width=wm, color=col, alpha=0.88, label=lbl)
        ax2.errorbar(pos, vals, yerr=[errs_lo, errs_hi], fmt="none", ecolor="#222", capsize=2.5, lw=1.0)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[1] for m in metrics])
    ax2.set_ylim(0, 1.10)
    ax2.set_ylabel("Accuracy (5-seed mean & 95% CI)")
    ax2.set_title("Per-Axis Held-Out Performance (Winner, K=10)")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_heldout_archs.png")
    plt.close(fig)


def plot_fig3_ablations() -> None:
    """Leave-one-out ablation drop chart (Transformer 7 parts + SSM reverse conv3 test)."""
    abls = {r["label"]: r for r in json.loads((PHASE3 / "ablations.json").read_text())}
    tf_base = abls["abl_tf_full"]["S"]["mean"]
    ssm_base = abls["abl_ssm_full"]["S"]["mean"]

    items = [
        ("− Unbiased Stratified Cycling", abls["abl_tf_no_stratified"]["S"]["mean"] - tf_base, C_TF),
        ("− Frozen ETF Output Head", abls["abl_tf_no_etf_head"]["S"]["mean"] - tf_base, C_TF),
        ("− Outlier Exposure Calibration", abls["abl_tf_no_ood_cal"]["S"]["mean"] - tf_base, C_TF),
        ("− Sparse Top-k MLP (→ SwiGLU)", abls["abl_tf_no_sparse_mlp"]["S"]["mean"] - tf_base, C_TF),
        ("− Distractor Prefix Shift", abls["abl_tf_no_shift"]["S"]["mean"] - tf_base, C_TF),
        ("− ALiBi Recency Decay", abls["abl_tf_no_alibi"]["S"]["mean"] - tf_base, C_TF),
        ("− Local Causal Conv3 (TF)", abls["abl_tf_no_dconv"]["S"]["mean"] - tf_base, C_TF),
        ("SSM: − Native Causal Conv3", abls["abl_ssm_no_conv3"]["S"]["mean"] - ssm_base, C_SSM),
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(len(items))
    deltas = [it[1] for it in items]
    cols = [it[2] for it in items]
    bars = ax.barh(y, deltas, color=cols, alpha=0.88, height=0.62)
    ax.axvline(0.0, color="#111", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Change in Composite Score ΔS when Component Removed (dev seeds 0, 1)")
    ax.set_title("Leave-One-Out Component Ablations (Transformer Base S=0.938; SSM Base S=0.903)")
    ax.set_xlim(-0.44, 0.04)

    for b, d in zip(bars, deltas):
        ax.text(d - 0.006, b.get_y() + b.get_height() / 2, f"{d:+.3f}",
                va="center", ha="right", fontsize=8.8, fontweight="bold", color="#111")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ablations.png")
    plt.close(fig)


def plot_fig4_coverage_and_k20() -> None:
    """Left: Epistemic wake-scan coverage curve. Right: K=20 episode retention & chaining trajectories."""
    cov_list = json.loads((PHASE3 / "coverage.json").read_text())
    cov = {r["label"]: r for r in cov_list}
    st = {r["label"]: r for r in json.loads((PHASE3 / "stress_k20.json").read_text())}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    probes = [0, 500, 1000, 2000, 3360]
    pct = [p / 3360 * 100 for p in probes]
    for arch, col, mk, lbl in [
        ("transformer", C_TF, "o", "Transformer (+Conv3)"),
        ("ssm", C_SSM, "s", "Mamba-2 SSD"),
        ("gru", C_GRU, "^", "minGRU (+Conv3)"),
    ]:
        ys = [cov[f"cov_p{p}_{arch}"]["S"]["mean"] for p in probes]
        ax1.plot(pct, ys, f"-{mk}", color=col, lw=2.2, markersize=6, label=lbl)
        for xi, yi in zip(pct, ys):
            if xi in (0, 59.523809523809526, 100.0) or abs(xi - 59.5) < 1:
                pass
    ax1.set_xticks(pct)
    ax1.set_xticklabels(["0\n(0%)", "500\n(15%)", "1000\n(30%)", "2000\n(60%)", "3360\n(100%)"])
    ax1.set_xlabel("Epistemic Wake-Scan Probes per Episode (% of Entity×Rel Space)")
    ax1.set_ylabel("Composite Score S (dev seeds 0, 1)")
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_title("Scaling with Wake-Scan Coverage (Zero Raw-Data Replay)")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

    # Right: K=20 trajectories (mean across seeds 200, 201) of Retention R and Chain G
    eps = np.arange(1, 20)
    for arch, col, lbl in [
        ("transformer", C_TF, "Transformer Winner"),
        ("ssm", C_SSM, "Mamba-2 SSD Winner"),
        ("gru", C_GRU, "minGRU Winner"),
    ]:
        trajs = st[f"stress_k20_winner_{arch}"]["trajectories"]
        r_curve = [np.mean([t[e]["R_all"] for t in trajs]) for e in eps]
        g_curve = [np.mean([t[e]["G_chain"] for t in trajs]) for e in eps]
        ax2.plot(eps, r_curve, "-", color=col, lw=2.2, label=f"{lbl} (R)")
        ax2.plot(eps, g_curve, "--", color=col, lw=1.6, alpha=0.8, label=f"{lbl} (G)")

    # Vanilla Transformer retention for scale
    van_trajs = st["stress_k20_vanilla_transformer"]["trajectories"]
    r_van = [np.mean([t[e]["R_all"] for t in van_trajs]) for e in eps]
    ax2.plot(eps, r_van, ":", color=C_GRAY, lw=2.0, label="Vanilla AdamW (R)")

    ax2.set_xlabel("Episode (K=20, 480 entities, 30% revision churn)")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title("K=20 Stress Trajectories: Retention (solid) & Chain (dashed)")
    ax2.legend(loc="center left", bbox_to_anchor=(0.02, 0.34), fontsize=7.5, ncol=2, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_coverage_and_k20.png")
    plt.close(fig)


def main() -> None:
    _style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_progression()
    plot_fig2_heldout_and_stress()
    plot_fig3_ablations()
    plot_fig4_coverage_and_k20()
    print("Saved 4 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
