"""SimRealDiag CLI — diagnose sim2real transfer gaps."""

from __future__ import annotations

import json
import os

import click
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from simrealdag.diagnostics import Sim2RealDiagnostics
from simrealdag.synthetic import generate_benchmark_dataset

console = Console()


@click.group()
def main():
    """SimRealDiag — Sim2Real gap diagnostic framework."""
    pass


@main.command()
@click.option("--n-clean", default=20, help="Clean transfer pairs")
@click.option("--n-perception", default=15, help="Perception failure pairs")
@click.option("--n-dynamics", default=15, help="Dynamics failure pairs")
@click.option("--n-execution", default=15, help="Execution failure pairs")
@click.option("--n-steps", default=50, help="Steps per trajectory")
@click.option("-o", "--output", default="benchmarks/results/results.json")
def diagnose(n_clean: int, n_perception: int, n_dynamics: int, n_execution: int,
             n_steps: int, output: str):
    """Run full sim2real gap diagnosis on synthetic benchmark data."""
    total = n_clean + n_perception + n_dynamics + n_execution
    console.print(Panel.fit(
        "[bold cyan]SimRealDiag — Sim2Real Gap Diagnosis[/bold cyan]\n"
        f"Clean: {n_clean} | Perception: {n_perception} | Dynamics: {n_dynamics} | Execution: {n_execution}",
        title="🔍 Diagnosing Transfer Gap",
    ))

    # Generate dataset
    console.print("\n[bold]Phase 1:[/bold] Generating trajectory pairs...")
    dataset = generate_benchmark_dataset(
        n_clean=n_clean, n_perception=n_perception,
        n_dynamics=n_dynamics, n_execution=n_execution,
        n_steps=n_steps,
    )
    console.print(f"  ✓ {dataset.num_pairs} pairs, {dataset.num_pairs * n_steps * 2:,} total steps")
    console.print(f"  Sim success: {dataset.sim_success_rate:.1%} | Real success: {dataset.real_success_rate:.1%}")
    console.print(f"  Transfer gap: {dataset.transfer_gap_rate:.1%}")

    # Diagnose
    console.print("\n[bold]Phase 2:[/bold] Running diagnostics...")
    diag = Sim2RealDiagnostics()
    report = diag.diagnose_dataset(dataset)

    # Display metrics
    table = Table(title="📊 Sim2Real Gap Metrics", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("Interpretation")

    metrics_interp = {
        "State Divergence": (report.mean_state_divergence, "How much trajectories differ"),
        "Action Consistency": (report.mean_action_consistency, "Same actions → different outcomes"),
        "Outcome Alignment": (report.mean_outcome_alignment, "Both succeed/fail together"),
        "Perception Gap": (report.mean_perception_gap, "Initial observation difference"),
        "Dynamics Gap": (report.mean_dynamics_gap, "Physics simulation accuracy"),
    }
    for name, (val, interp) in metrics_interp.items():
        color = "green" if val < 0.3 else "yellow" if val < 0.5 else "red"
        table.add_row(name, f"[{color}]{val:.3f}[/{color}]", interp)
    console.print(table)

    # Failure mode distribution
    table = Table(title="🎯 Failure Mode Distribution", show_header=True, header_style="bold magenta")
    table.add_column("Mode", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")
    table.add_column("Description")

    mode_descriptions = {
        "perception": "Visual/state estimation differs between sim/real",
        "dynamics": "Physics simulation doesn't match real-world dynamics",
        "execution": "Motor noise/deadzone causes imprecise action execution",
        "environment": "Object geometry, lighting, texture differs",
        "timing": "Latency or synchronization issues",
        "success": "Transfer succeeded — no failure",
        "unknown": "Could not classify the failure mode",
    }

    for mode, count in sorted(report.failure_mode_distribution.items(), key=lambda x: -x[1]):
        pct = count / report.num_pairs * 100
        table.add_row(mode, str(count), f"{pct:.0f}%", mode_descriptions.get(mode, ""))
    console.print(table)

    # Recommendations
    console.print("\n[bold]Phase 3:[/bold] Recommendations")
    for i, rec in enumerate(report.recommendations, 1):
        console.print(f"  {i}. {rec}")

    # Per-pair summary (top 5 worst gaps)
    worst = sorted(report.pair_diagnoses, key=lambda d: -d.overall_gap)[:5]
    table = Table(title="🔥 Worst Transfer Gaps", show_header=True, header_style="bold red")
    table.add_column("Pair", style="cyan")
    table.add_column("Task")
    table.add_column("Gap", justify="right")
    table.add_column("Failure Mode")
    table.add_column("Critical Step", justify="right")

    for d in worst:
        table.add_row(d.pair_id, d.task, f"{d.overall_gap:.3f}",
                      d.failure_mode.value, str(d.critical_step))
    console.print(table)

    # Save results
    results = {
        "config": {
            "n_clean": n_clean, "n_perception": n_perception,
            "n_dynamics": n_dynamics, "n_execution": n_execution,
            "n_steps": n_steps, "total_pairs": total,
        },
        "summary": {
            "sim_success_rate": report.sim_success_rate,
            "real_success_rate": report.real_success_rate,
            "transfer_gap_rate": report.transfer_gap_rate,
            "mean_state_divergence": report.mean_state_divergence,
            "mean_action_consistency": report.mean_action_consistency,
            "mean_outcome_alignment": report.mean_outcome_alignment,
            "mean_perception_gap": report.mean_perception_gap,
            "mean_dynamics_gap": report.mean_dynamics_gap,
        },
        "failure_modes": report.failure_mode_distribution,
        "recommendations": report.recommendations,
        "worst_pairs": [d.to_dict() for d in worst],
    }

    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    console.print(f"\n[dim]Results saved to {output}[/dim]")


@main.command()
def quick():
    """Quick diagnosis with small dataset."""
    dataset = generate_benchmark_dataset(n_clean=5, n_perception=5, n_dynamics=5, n_execution=5)
    diag = Sim2RealDiagnostics()
    report = diag.diagnose_dataset(dataset)
    console.print(report.summary())


if __name__ == "__main__":
    main()
