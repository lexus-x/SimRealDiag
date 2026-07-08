"""Generate benchmark charts for SimRealDiag."""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def generate_gap_metrics_chart(results: dict, output_dir: str):
    """Radar chart: sim2real gap metrics."""
    summary = results["summary"]
    labels = ["State\nDivergence", "Action\nConsistency", "Outcome\nAlignment",
              "Perception\nGap", "Dynamics\nGap"]
    values = [
        summary["mean_state_divergence"],
        summary["mean_action_consistency"],
        summary["mean_outcome_alignment"],
        summary["mean_perception_gap"],
        summary["mean_dynamics_gap"],
    ]

    # Close the radar
    labels += [labels[0]]
    values += [values[0]]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=True)

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.fill(angles, values, color="#e74c3c", alpha=0.2)
    ax.plot(angles, values, "o-", color="#e74c3c", linewidth=2, markersize=8)

    # Add threshold lines
    threshold = [0.3] * len(labels)
    ax.plot(angles, threshold, "--", color="#2ecc71", alpha=0.5, label="Acceptable (0.3)")
    threshold_high = [0.5] * len(labels)
    ax.plot(angles, threshold_high, "--", color="#f39c12", alpha=0.5, label="Concerning (0.5)")

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("SimRealDiag: Sim2Real Gap Metrics", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "gap_radar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ gap_radar.png")


def generate_failure_mode_chart(results: dict, output_dir: str):
    """Pie chart + bar chart: failure mode distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    modes = results["failure_modes"]
    labels = list(modes.keys())
    values = list(modes.values())
    colors = {"perception": "#3498db", "dynamics": "#e74c3c", "execution": "#f39c12",
              "environment": "#9b59b6", "success": "#2ecc71", "unknown": "#95a5a6",
              "timing": "#1abc9c"}

    # Pie chart
    pie_colors = [colors.get(l, "#95a5a6") for l in labels]
    wedges, texts, autotexts = ax1.pie(values, labels=labels, colors=pie_colors,
                                        autopct="%1.0f%%", textprops={"fontsize": 10})
    ax1.set_title("Failure Mode Distribution", fontsize=13, fontweight="bold")

    # Bar chart
    ax2.bar(labels, values, color=pie_colors, width=0.5, edgecolor="white")
    for i, (l, v) in enumerate(zip(labels, values)):
        ax2.text(i, v + 0.5, str(v), ha="center", fontweight="bold", fontsize=11)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Failure Mode Counts", fontsize=13, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "failure_modes.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ failure_modes.png")


def generate_transfer_gap_chart(results: dict, output_dir: str):
    """Bar chart: sim vs real success rate."""
    fig, ax = plt.subplots(figsize=(8, 5))

    summary = results["summary"]
    categories = ["Simulation", "Real World"]
    rates = [summary["sim_success_rate"] * 100, summary["real_success_rate"] * 100]
    colors = ["#3498db", "#e74c3c"]

    bars = ax.bar(categories, rates, color=colors, width=0.4, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}%", ha="center", va="bottom", fontweight="bold", fontsize=14)

    # Gap annotation
    gap = (rates[0] - rates[1])
    ax.annotate(f"Transfer Gap: {gap:.0f}%", xy=(0.5, (rates[0] + rates[1]) / 2),
                fontsize=12, fontweight="bold", color="#e74c3c", ha="center",
                arrowprops=dict(arrowstyle="<->", color="#e74c3c"),
                xytext=(0.5, (rates[0] + rates[1]) / 2 + 8))

    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("SimRealDiag: Simulation vs Real-World Success", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "transfer_gap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ transfer_gap.png")


def generate_recommendations_chart(results: dict, output_dir: str):
    """Horizontal bar chart: metric severity with recommendations."""
    fig, ax = plt.subplots(figsize=(10, 6))

    summary = results["summary"]
    metrics = [
        ("State Divergence", summary["mean_state_divergence"]),
        ("Action Consistency", summary["mean_action_consistency"]),
        ("Outcome Alignment", summary["mean_outcome_alignment"]),
        ("Perception Gap", summary["mean_perception_gap"]),
        ("Dynamics Gap", summary["mean_dynamics_gap"]),
    ]

    names = [m[0] for m in metrics]
    values = [m[1] for m in metrics]
    colors = []
    for v in values:
        if v < 0.3:
            colors.append("#2ecc71")
        elif v < 0.5:
            colors.append("#f39c12")
        else:
            colors.append("#e74c3c")

    bars = ax.barh(range(len(names)), values, color=colors, height=0.5, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontweight="bold", fontsize=11)

    # Threshold lines
    ax.axvline(x=0.3, color="#2ecc71", linestyle="--", alpha=0.5, label="Acceptable")
    ax.axvline(x=0.5, color="#f39c12", linestyle="--", alpha=0.5, label="Concerning")

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel("Gap Score (0=none, 1=maximum)", fontsize=12)
    ax.set_title("SimRealDiag: Metric Severity", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metric_severity.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ metric_severity.png")


def generate_pipeline_svg(results: dict, output_dir: str):
    """SVG: SimRealDiag diagnostic pipeline."""
    svg = '''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 550" font-family="system-ui, sans-serif">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#0d1117"/>
      <stop offset="100%" style="stop-color:#161b22"/>
    </linearGradient>
    <linearGradient id="sim" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" style="stop-color:#58a6ff"/>
      <stop offset="100%" style="stop-color:#1f6feb"/>
    </linearGradient>
    <linearGradient id="real" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" style="stop-color:#f85149"/>
      <stop offset="100%" style="stop-color:#da3633"/>
    </linearGradient>
    <linearGradient id="diag" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" style="stop-color:#3fb950"/>
      <stop offset="100%" style="stop-color:#238636"/>
    </linearGradient>
    <linearGradient id="report" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" style="stop-color:#bc8cff"/>
      <stop offset="100%" style="stop-color:#8957e5"/>
    </linearGradient>
    <filter id="shadow">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#000" flood-opacity="0.4"/>
    </filter>
  </defs>

  <rect width="1000" height="550" fill="url(#bg)" rx="12"/>

  <text x="500" y="40" text-anchor="middle" fill="#e6edf3" font-size="20" font-weight="bold">SimRealDiag — Sim2Real Gap Diagnostic Pipeline</text>
  <text x="500" y="60" text-anchor="middle" fill="#8b949e" font-size="12">Measure WHERE and WHY robot policy transfer from simulation to reality fails</text>

  <!-- Input: Sim trajectories -->
  <rect x="50" y="100" width="180" height="100" rx="10" fill="url(#sim)" filter="url(#shadow)"/>
  <text x="140" y="130" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Simulation</text>
  <text x="140" y="150" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Trajectories</text>
  <text x="140" y="175" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">states, actions, outcomes</text>

  <!-- Input: Real trajectories -->
  <rect x="50" y="230" width="180" height="100" rx="10" fill="url(#real)" filter="url(#shadow)"/>
  <text x="140" y="260" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Real-World</text>
  <text x="140" y="280" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Trajectories</text>
  <text x="140" y="305" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">states, actions, outcomes</text>

  <!-- Arrow: inputs to diagnostic -->
  <path d="M230 150 L320 200" stroke="#8b949e" stroke-width="2" fill="none"/>
  <path d="M230 280 L320 230" stroke="#8b949e" stroke-width="2" fill="none"/>

  <!-- Diagnostic Engine -->
  <rect x="320" y="140" width="200" height="160" rx="10" fill="url(#diag)" filter="url(#shadow)"/>
  <text x="420" y="170" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Diagnostic</text>
  <text x="420" y="190" text-anchor="middle" fill="#fff" font-size="13" font-weight="bold">Engine</text>
  <text x="420" y="220" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">state divergence</text>
  <text x="420" y="238" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">action consistency</text>
  <text x="420" y="256" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">perception gap</text>
  <text x="420" y="274" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="10">dynamics gap</text>

  <!-- Arrow to outputs -->
  <path d="M520 220 L600 150" stroke="#8b949e" stroke-width="2" fill="none"/>
  <path d="M520 220 L600 250" stroke="#8b949e" stroke-width="2" fill="none"/>
  <path d="M520 220 L600 350" stroke="#8b949e" stroke-width="2" fill="none"/>

  <!-- Output: Failure Classification -->
  <rect x="600" y="110" width="170" height="80" rx="10" fill="url(#report)" filter="url(#shadow)"/>
  <text x="685" y="140" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">Failure Mode</text>
  <text x="685" y="160" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">Classification</text>
  <text x="685" y="180" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="9">perception | dynamics | execution</text>

  <!-- Output: Gap Metrics -->
  <rect x="600" y="210" width="170" height="80" rx="10" fill="url(#report)" filter="url(#shadow)"/>
  <text x="685" y="240" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">Gap Metrics</text>
  <text x="685" y="260" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">0-1 Scores</text>
  <text x="685" y="280" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="9">per-step breakdowns</text>

  <!-- Output: Recommendations -->
  <rect x="600" y="310" width="170" height="80" rx="10" fill="url(#report)" filter="url(#shadow)"/>
  <text x="685" y="340" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">Recommendations</text>
  <text x="685" y="360" text-anchor="middle" fill="#fff" font-size="12" font-weight="bold">for Transfer</text>
  <text x="685" y="380" text-anchor="middle" fill="rgba(255,255,255,0.7)" font-size="9">actionable fixes</text>

  <!-- Arrow to final report -->
  <path d="M770 220 L830 220" stroke="#8b949e" stroke-width="2" fill="none" marker-end="url(#arrow)"/>
  <defs><marker id="arrow" markerWidth="10" markerHeight="7" refX="10" refY="3.5" orient="auto"><polygon points="0 0, 10 3.5, 0 7" fill="#8b949e"/></marker></defs>

  <!-- Final Report -->
  <rect x="830" y="140" width="140" height="160" rx="10" fill="#1c2128" stroke="#bc8cff" stroke-width="2"/>
  <text x="900" y="175" text-anchor="middle" fill="#bc8cff" font-size="14" font-weight="bold">Diagnostic</text>
  <text x="900" y="195" text-anchor="middle" fill="#bc8cff" font-size="14" font-weight="bold">Report</text>
  <text x="900" y="225" text-anchor="middle" fill="#e6edf3" font-size="10">Transfer gap rate</text>
  <text x="900" y="245" text-anchor="middle" fill="#e6edf3" font-size="10">Failure mode dist</text>
  <text x="900" y="265" text-anchor="middle" fill="#e6edf3" font-size="10">Per-pair diagnosis</text>
  <text x="900" y="285" text-anchor="middle" fill="#e6edf3" font-size="10">Actionable fixes</text>

  <!-- Bottom: Example metrics -->
  <rect x="50" y="400" width="900" height="130" rx="10" fill="#1c2128" stroke="#30363d" stroke-width="1"/>
  <text x="70" y="430" fill="#8b949e" font-size="11" font-weight="bold" letter-spacing="1">EXAMPLE OUTPUT — 65 Trajectory Pairs</text>

  <!-- Mini metric bars -->
  <text x="70" y="460" fill="#e6edf3" font-size="10">State Divergence</text>
  <rect x="200" y="448" width="200" height="16" rx="3" fill="#30363d"/>
  <rect x="200" y="448" width="80" height="16" rx="3" fill="#f39c12"/>
  <text x="410" y="460" fill="#e6edf3" font-size="10">0.40</text>

  <text x="70" y="485" fill="#e6edf3" font-size="10">Perception Gap</text>
  <rect x="200" y="473" width="200" height="16" rx="3" fill="#30363d"/>
  <rect x="200" y="473" width="120" height="16" rx="3" fill="#e74c3c"/>
  <text x="410" y="485" fill="#e6edf3" font-size="10">0.58</text>

  <text x="70" y="510" fill="#e6edf3" font-size="10">Dynamics Gap</text>
  <rect x="200" y="498" width="200" height="16" rx="3" fill="#30363d"/>
  <rect x="200" y="498" width="110" height="16" rx="3" fill="#e74c3c"/>
  <text x="410" y="510" fill="#e6edf3" font-size="10">0.53</text>

  <!-- Failure modes -->
  <text x="550" y="460" fill="#e6edf3" font-size="10">Failure Modes:</text>
  <rect x="550" y="470" width="80" height="18" rx="4" fill="#3498db"/>
  <text x="590" y="483" text-anchor="middle" fill="#fff" font-size="9">Perception 23%</text>
  <rect x="640" y="470" width="70" height="18" rx="4" fill="#e74c3c"/>
  <text x="675" y="483" text-anchor="middle" fill="#fff" font-size="9">Dynamics 23%</text>
  <rect x="720" y="470" width="70" height="18" rx="4" fill="#f39c12"/>
  <text x="755" y="483" text-anchor="middle" fill="#fff" font-size="9">Execution 23%</text>
  <rect x="800" y="470" width="60" height="18" rx="4" fill="#2ecc71"/>
  <text x="830" y="483" text-anchor="middle" fill="#fff" font-size="9">Success 31%</text>
</svg>'''

    with open(os.path.join(output_dir, "diagnostic_pipeline.svg"), "w") as f:
        f.write(svg)
    print("  ✓ diagnostic_pipeline.svg")


def main():
    results_path = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/results/results.json"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "docs/images"
    os.makedirs(output_dir, exist_ok=True)

    print("Generating SimRealDiag benchmark charts...")
    results = load_results(results_path)

    generate_gap_metrics_chart(results, output_dir)
    generate_failure_mode_chart(results, output_dir)
    generate_transfer_gap_chart(results, output_dir)
    generate_recommendations_chart(results, output_dir)
    generate_pipeline_svg(results, output_dir)
    print(f"\nAll charts saved to {output_dir}/")


if __name__ == "__main__":
    main()
