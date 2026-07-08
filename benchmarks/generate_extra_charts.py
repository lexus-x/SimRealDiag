"""Additional visualizations for SimRealDiag — trajectory plots, gap timelines."""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simrealdag.synthetic import (
    generate_clean_pair, generate_perception_failure,
    generate_dynamics_failure, generate_execution_failure,
)
from simrealdag.diagnostics import Sim2RealDiagnostics


def generate_trajectory_comparison_plots(output_dir: str):
    """Generate side-by-side sim/real trajectory plots for each failure mode."""
    diag = Sim2RealDiagnostics()
    pairs = {
        "Clean Transfer": generate_clean_pair("viz_clean", n_steps=50, seed=42),
        "Perception Failure": generate_perception_failure("viz_perc", n_steps=50, seed=42),
        "Dynamics Failure": generate_dynamics_failure("viz_dyn", n_steps=50, seed=42),
        "Execution Failure": generate_execution_failure("viz_exec", n_steps=50, seed=42),
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("SimRealDiag: Sim vs Real Trajectory Comparison", fontsize=16, fontweight="bold", y=0.98)

    for ax, (name, pair) in zip(axes.flatten(), pairs.items()):
        sim_states = pair.sim_trajectory.state_sequence()
        real_states = pair.real_trajectory.state_sequence()

        # Plot first 3 dimensions
        t = np.arange(len(sim_states))
        colors = ["#3498db", "#e74c3c", "#2ecc71"]

        for dim in range(min(3, sim_states.shape[1])):
            ax.plot(t, sim_states[:, dim], "-", color=colors[dim], alpha=0.7, linewidth=1.5,
                    label=f"Sim dim {dim}" if dim < 3 else None)
            ax.plot(t, real_states[:, dim], "--", color=colors[dim], alpha=0.7, linewidth=1.5,
                    label=f"Real dim {dim}" if dim < 3 else None)

        # Compute diagnosis
        result = diag.diagnose_pair(pair)
        gap_color = "#2ecc71" if result.overall_gap < 0.3 else "#f39c12" if result.overall_gap < 0.5 else "#e74c3c"

        ax.set_title(f"{name}\nGap: {result.overall_gap:.3f} | Mode: {result.failure_mode.value}",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("Step", fontsize=10)
        ax.set_ylabel("State Value", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "trajectory_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ trajectory_comparison.png")


def generate_gap_timeline_plots(output_dir: str):
    """Generate per-step gap timeline for each failure mode."""
    diag = Sim2RealDiagnostics()
    pairs = {
        "Clean": generate_clean_pair("tl_clean", n_steps=50, seed=42),
        "Perception": generate_perception_failure("tl_perc", n_steps=50, seed=42),
        "Dynamics": generate_dynamics_failure("tl_dyn", n_steps=50, seed=42),
        "Execution": generate_execution_failure("tl_exec", n_steps=50, seed=42),
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("SimRealDiag: Per-Step Gap Timeline", fontsize=16, fontweight="bold", y=0.98)

    for ax, (name, pair) in zip(axes.flatten(), pairs.items()):
        result = diag.diagnose_pair(pair)
        timeline = result.gap_timeline

        t = range(len(timeline))
        colors_line = {"Clean": "#2ecc71", "Perception": "#3498db",
                       "Dynamics": "#e74c3c", "Execution": "#f39c12"}

        ax.fill_between(t, timeline, alpha=0.3, color=colors_line.get(name, "#95a5a6"))
        ax.plot(t, timeline, "-", color=colors_line.get(name, "#95a5a6"), linewidth=2)

        # Mark critical step
        if result.critical_step >= 0:
            ax.axvline(x=result.critical_step, color="#e74c3c", linestyle="--", alpha=0.7)
            ax.text(result.critical_step + 0.5, max(timeline) * 0.9,
                    f"Critical\nstep {result.critical_step}", fontsize=8, color="#e74c3c")

        # Threshold lines
        ax.axhline(y=0.3, color="#2ecc71", linestyle=":", alpha=0.4)
        ax.axhline(y=0.5, color="#f39c12", linestyle=":", alpha=0.4)

        ax.set_title(f"{name} Transfer\nFailure: {result.failure_mode.value}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Step", fontsize=10)
        ax.set_ylabel("Gap Magnitude", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "gap_timelines.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ gap_timelines.png")


def generate_metric_heatmap(output_dir: str):
    """Heatmap: metric values per failure mode."""
    diag = Sim2RealDiagnostics()
    generators = {
        "Clean": lambda: generate_clean_pair("hm_clean", n_steps=50, seed=42),
        "Perception": lambda: generate_perception_failure("hm_perc", n_steps=50, seed=42),
        "Dynamics": lambda: generate_dynamics_failure("hm_dyn", n_steps=50, seed=42),
        "Execution": lambda: generate_execution_failure("hm_exec", n_steps=50, seed=42),
    }

    metric_names = ["State Div.", "Action Cons.", "Outcome Align.", "Perception", "Dynamics"]
    mode_names = list(generators.keys())

    data = np.zeros((len(mode_names), len(metric_names)))
    for i, (mode, gen) in enumerate(generators.items()):
        pair = gen()
        result = diag.diagnose_pair(pair)
        for j, metric in enumerate(result.metrics):
            data[i, j] = metric.value

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_yticks(range(len(mode_names)))
    ax.set_yticklabels(mode_names, fontsize=11)

    # Add text annotations
    for i in range(len(mode_names)):
        for j in range(len(metric_names)):
            color = "white" if data[i, j] > 0.5 else "black"
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=color)

    ax.set_title("SimRealDiag: Metric Values by Failure Mode", fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Gap Score (0=good, 1=bad)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metric_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ metric_heatmap.png")


def generate_state_space_plot(output_dir: str):
    """2D state space visualization of sim vs real trajectories."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    fig.suptitle("SimRealDiag: State Space Trajectories (2D Projection)", fontsize=14, fontweight="bold", y=0.98)

    pairs = {
        "Clean Transfer": generate_clean_pair("ss_clean", n_steps=50, seed=42),
        "Perception Failure": generate_perception_failure("ss_perc", n_steps=50, seed=42),
        "Dynamics Failure": generate_dynamics_failure("ss_dyn", n_steps=50, seed=42),
        "Execution Failure": generate_execution_failure("ss_exec", n_steps=50, seed=42),
    }

    for ax, (name, pair) in zip(axes.flatten(), pairs.items()):
        sim = pair.sim_trajectory.state_sequence()
        real = pair.real_trajectory.state_sequence()

        # Plot first 2 dimensions as 2D trajectory
        ax.plot(sim[:, 0], sim[:, 1], "-", color="#3498db", linewidth=2, alpha=0.8, label="Simulation")
        ax.plot(real[:, 0], real[:, 1], "-", color="#e74c3c", linewidth=2, alpha=0.8, label="Real World")

        # Mark start and end
        ax.plot(sim[0, 0], sim[0, 1], "o", color="#3498db", markersize=10, zorder=5)
        ax.plot(sim[-1, 0], sim[-1, 1], "s", color="#3498db", markersize=10, zorder=5)
        ax.plot(real[0, 0], real[0, 1], "o", color="#e74c3c", markersize=10, zorder=5)
        ax.plot(real[-1, 0], real[-1, 1], "s", color="#e74c3c", markersize=10, zorder=5)

        # Connect start points with arrow to show divergence
        ax.annotate("", xy=(real[0, 0], real[0, 1]), xytext=(sim[0, 0], sim[0, 1]),
                    arrowprops=dict(arrowstyle="->", color="#95a5a6", lw=1.5))

        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("State dim 0", fontsize=10)
        ax.set_ylabel("State dim 1", fontsize=10)
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(output_dir, "state_space.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ state_space.png")


def generate_dynamics_transition_plot(output_dir: str):
    """Plot state transitions (Δstate) for sim vs real to visualize dynamics gap."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("SimRealDiag: State Transitions (Δstate) — Dynamics Gap Visualization", fontsize=14, fontweight="bold")

    pair = generate_dynamics_failure("trans", n_steps=50, seed=42)
    sim_states = pair.sim_trajectory.state_sequence()
    real_states = pair.real_trajectory.state_sequence()

    # Compute deltas
    sim_deltas = np.diff(sim_states, axis=0)
    real_deltas = np.diff(real_states, axis=0)

    # Plot 1: Delta magnitudes
    ax = axes[0]
    t = range(len(sim_deltas))
    ax.plot(t, np.linalg.norm(sim_deltas, axis=1), "-", color="#3498db", linewidth=1.5, label="Sim |Δstate|")
    ax.plot(t, np.linalg.norm(real_deltas, axis=1), "-", color="#e74c3c", linewidth=1.5, label="Real |Δstate|")
    ax.set_title("Transition Magnitudes", fontsize=12, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("|Δstate|")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Plot 2: Delta difference
    ax = axes[1]
    delta_diff = np.linalg.norm(sim_deltas - real_deltas, axis=1)
    ax.fill_between(t, delta_diff, alpha=0.3, color="#e74c3c")
    ax.plot(t, delta_diff, "-", color="#e74c3c", linewidth=2, label="|Δsim - Δreal|")
    ax.axhline(y=np.mean(delta_diff), color="#f39c12", linestyle="--", label=f"Mean: {np.mean(delta_diff):.4f}")
    ax.set_title("Transition Difference (Dynamics Gap)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Step")
    ax.set_ylabel("|Δsim - Δreal|")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Plot 3: Scatter of sim vs real deltas (dim 0)
    ax = axes[2]
    ax.scatter(sim_deltas[:, 0], real_deltas[:, 0], alpha=0.5, s=20, c="#9b59b6")
    lim = max(abs(sim_deltas[:, 0]).max(), abs(real_deltas[:, 0]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "--", color="#95a5a6", alpha=0.5, label="Perfect match")
    ax.set_title("Sim vs Real Δstate (dim 0)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Sim Δstate")
    ax.set_ylabel("Real Δstate")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dynamics_transitions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ dynamics_transitions.png")


def generate_action_distribution_plot(output_dir: str):
    """Compare action distributions between sim and real."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("SimRealDiag: Action Distribution Comparison", fontsize=14, fontweight="bold")

    pairs = {
        "Clean": generate_clean_pair("ad_clean", n_steps=100, seed=42),
        "Execution Failure": generate_execution_failure("ad_exec", n_steps=100, seed=42),
    }

    for idx, (name, pair) in enumerate(pairs.items()):
        sim_actions = pair.sim_trajectory.action_sequence()
        real_actions = pair.real_trajectory.action_sequence()

        # Action magnitude distribution
        ax = axes[idx]
        sim_mags = np.linalg.norm(sim_actions, axis=1)
        real_mags = np.linalg.norm(real_actions, axis=1)

        ax.hist(sim_mags, bins=20, alpha=0.5, color="#3498db", label="Sim", density=True)
        ax.hist(real_mags, bins=20, alpha=0.5, color="#e74c3c", label="Real", density=True)
        ax.set_title(f"{name}\nAction Magnitude Distribution", fontsize=11, fontweight="bold")
        ax.set_xlabel("|action|")
        ax.set_ylabel("Density")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Scatter: sim vs real action (dim 0)
    ax = axes[2]
    exec_pair = generate_execution_failure("ad_scatter", n_steps=100, seed=42)
    sim_a = exec_pair.sim_trajectory.action_sequence()
    real_a = exec_pair.real_trajectory.action_sequence()
    ax.scatter(sim_a[:, 0], real_a[:, 0], alpha=0.3, s=10, c="#9b59b6")
    lim = max(abs(sim_a[:, 0]).max(), abs(real_a[:, 0]).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "--", color="#95a5a6", alpha=0.5, label="Perfect match")
    ax.set_title("Execution Failure\nSim vs Real Action (dim 0)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Sim action")
    ax.set_ylabel("Real action")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "action_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ action_distributions.png")


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/images"
    os.makedirs(output_dir, exist_ok=True)

    print("Generating additional SimRealDiag visualizations...")
    generate_trajectory_comparison_plots(output_dir)
    generate_gap_timeline_plots(output_dir)
    generate_metric_heatmap(output_dir)
    generate_state_space_plot(output_dir)
    generate_dynamics_transition_plot(output_dir)
    generate_action_distribution_plot(output_dir)
    print(f"\nAll charts saved to {output_dir}/")


if __name__ == "__main__":
    main()
