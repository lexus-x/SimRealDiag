"""Generate animated visualizations for SimRealDiag."""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from simrealdag.synthetic import (
    generate_clean_pair, generate_perception_failure,
    generate_dynamics_failure, generate_execution_failure,
)


def generate_trajectory_animation(output_dir: str):
    """Generate animated GIF showing sim/real trajectory divergence over time."""
    pairs = {
        "clean": generate_clean_pair("anim_clean", n_steps=50, seed=42),
        "perception": generate_perception_failure("anim_perc", n_steps=50, seed=42),
        "dynamics": generate_dynamics_failure("anim_dyn", n_steps=50, seed=42),
        "execution": generate_execution_failure("anim_exec", n_steps=50, seed=42),
    }

    for name, pair in pairs.items():
        sim = pair.sim_trajectory.state_sequence()
        real = pair.real_trajectory.state_sequence()
        n_steps = len(sim)

        fig, ax = plt.subplots(figsize=(8, 6))

        # Compute global limits
        all_data = np.vstack([sim[:, :2], real[:, :2]])
        margin = 0.1
        x_min, x_max = all_data[:, 0].min() - margin, all_data[:, 0].max() + margin
        y_min, y_max = all_data[:, 1].min() - margin, all_data[:, 1].max() + margin

        sim_line, = ax.plot([], [], "-", color="#3498db", linewidth=2, label="Simulation")
        real_line, = ax.plot([], [], "-", color="#e74c3c", linewidth=2, label="Real World")
        sim_dot, = ax.plot([], [], "o", color="#3498db", markersize=8)
        real_dot, = ax.plot([], [], "o", color="#e74c3c", markersize=8)
        gap_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, fontsize=12,
                           verticalalignment="top", fontweight="bold")

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("State dim 0", fontsize=11)
        ax.set_ylabel("State dim 1", fontsize=11)
        ax.set_title(f"SimRealDiag: {name.title()} Transfer — Trajectory Animation",
                     fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.2)

        def init():
            sim_line.set_data([], [])
            real_line.set_data([], [])
            sim_dot.set_data([], [])
            real_dot.set_data([], [])
            gap_text.set_text("")
            return sim_line, real_line, sim_dot, real_dot, gap_text

        def animate(frame):
            sim_line.set_data(sim[:frame+1, 0], sim[:frame+1, 1])
            real_line.set_data(real[:frame+1, 0], real[:frame+1, 1])
            sim_dot.set_data([sim[frame, 0]], [sim[frame, 1]])
            real_dot.set_data([real[frame, 0]], [real[frame, 1]])

            gap = np.linalg.norm(sim[frame] - real[frame])
            gap_color = "#2ecc71" if gap < 0.1 else "#f39c12" if gap < 0.3 else "#e74c3c"
            gap_text.set_text(f"Step {frame}\nGap: {gap:.3f}")
            gap_text.set_color(gap_color)

            return sim_line, real_line, sim_dot, real_dot, gap_text

        # Create animation with 3x speed (skip every 3 frames)
        frames = list(range(0, n_steps, 3))
        anim = animation.FuncAnimation(fig, animate, init_func=init,
                                       frames=frames, interval=100, blit=True)

        output_path = os.path.join(output_dir, f"anim_{name}.gif")
        anim.save(output_path, writer="pillow", fps=10)
        plt.close(fig)
        print(f"  ✓ anim_{name}.gif")


def generate_gap_growth_animation(output_dir: str):
    """Animated bar chart showing gap metrics growing over time."""
    from simrealdag.diagnostics import Sim2RealDiagnostics

    diag = Sim2RealDiagnostics()
    pair = generate_dynamics_failure("gap_anim", n_steps=50, seed=42)
    result = diag.diagnose_pair(pair)

    timeline = result.gap_timeline
    n_frames = len(timeline)

    fig, ax = plt.subplots(figsize=(10, 5))

    bar_container = ax.bar(["Gap"], [0], color="#3498db", width=0.4)
    threshold_line = ax.axhline(y=0.5, color="#e74c3c", linestyle="--", alpha=0.5, label="Critical threshold")
    step_text = ax.text(0.5, 0.95, "", transform=ax.transAxes, fontsize=14,
                        ha="center", va="top", fontweight="bold")

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Gap Magnitude", fontsize=12)
    ax.set_title("SimRealDiag: Gap Growth Over Time (Dynamics Failure)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    def animate(frame):
        gap = timeline[frame]
        bar_container[0].set_height(gap)
        color = "#2ecc71" if gap < 0.3 else "#f39c12" if gap < 0.5 else "#e74c3c"
        bar_container[0].set_color(color)
        step_text.set_text(f"Step {frame}/{n_frames}  |  Gap: {gap:.3f}")
        return bar_container[0], step_text

    frames = list(range(0, n_frames, 2))
    anim = animation.FuncAnimation(fig, animate, frames=frames, interval=150, blit=True)

    output_path = os.path.join(output_dir, "anim_gap_growth.gif")
    anim.save(output_path, writer="pillow", fps=8)
    plt.close(fig)
    print(f"  ✓ anim_gap_growth.gif")


def main():
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/images"
    os.makedirs(output_dir, exist_ok=True)

    print("Generating animated visualizations...")
    generate_trajectory_animation(output_dir)
    generate_gap_growth_animation(output_dir)
    print(f"\nAll animations saved to {output_dir}/")


if __name__ == "__main__":
    main()
