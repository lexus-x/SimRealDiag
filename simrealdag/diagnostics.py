"""
Sim2Real gap diagnostic engine.

Measures the sim2real gap across multiple dimensions:
1. State Trajectory Divergence — how much do sim/real states differ over time?
2. Action Consistency — do the same actions produce different outcomes?
3. Outcome Alignment — do both succeed/fail on the same tasks?
4. Perception Gap — do observations differ for the same state?
5. Dynamics Gap — does the same action lead to different state transitions?
6. Timing Gap — are there latency or synchronization differences?

Each metric produces an interpretable score (0 = no gap, 1 = maximum gap)
with per-step breakdowns for visualization.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .trajectory import (
    Dataset, FailureMode, Trajectory, TrajectoryPair,
)


@dataclass
class MetricResult:
    """Result of a single diagnostic metric."""
    name: str
    value: float  # 0-1, higher = bigger gap
    per_step: list[float] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": round(self.value, 4),
            "mean_per_step": round(float(np.mean(self.per_step)), 4) if self.per_step else 0,
            "max_per_step": round(float(np.max(self.per_step)), 4) if self.per_step else 0,
            "details": self.details,
        }


@dataclass
class PairDiagnosis:
    """Diagnosis for a single trajectory pair."""
    pair_id: str
    task: str
    sim_success: bool
    real_success: bool
    failure_mode: FailureMode
    metrics: list[MetricResult] = field(default_factory=list)
    gap_timeline: list[float] = field(default_factory=list)  # per-step gap magnitude
    critical_step: int = -1  # step where gap first becomes critical

    @property
    def overall_gap(self) -> float:
        if not self.metrics:
            return 0.0
        return float(np.mean([m.value for m in self.metrics]))

    def to_dict(self) -> dict:
        return {
            "pair_id": self.pair_id,
            "task": self.task,
            "sim_success": self.sim_success,
            "real_success": self.real_success,
            "failure_mode": self.failure_mode.value,
            "overall_gap": round(self.overall_gap, 4),
            "critical_step": self.critical_step,
            "metrics": [m.to_dict() for m in self.metrics],
        }


@dataclass
class DatasetDiagnosis:
    """Diagnosis for an entire dataset."""
    dataset_name: str
    num_pairs: int
    sim_success_rate: float
    real_success_rate: float
    transfer_gap_rate: float

    # Aggregate metrics
    mean_state_divergence: float = 0.0
    mean_action_consistency: float = 0.0
    mean_outcome_alignment: float = 0.0
    mean_perception_gap: float = 0.0
    mean_dynamics_gap: float = 0.0

    # Failure mode distribution
    failure_mode_distribution: dict[str, int] = field(default_factory=dict)

    # Per-pair diagnoses
    pair_diagnoses: list[PairDiagnosis] = field(default_factory=list)

    # Recommendations
    recommendations: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Dataset: {self.dataset_name}",
            f"Sim success: {self.sim_success_rate:.1%} | Real success: {self.real_success_rate:.1%}",
            f"Transfer gap: {self.transfer_gap_rate:.1%}",
            f"",
            f"Diagnostic Metrics:",
            f"  State divergence:   {self.mean_state_divergence:.3f}",
            f"  Action consistency: {self.mean_action_consistency:.3f}",
            f"  Outcome alignment:  {self.mean_outcome_alignment:.3f}",
            f"  Perception gap:     {self.mean_perception_gap:.3f}",
            f"  Dynamics gap:       {self.mean_dynamics_gap:.3f}",
            f"",
            f"Failure modes: {self.failure_mode_distribution}",
        ]
        if self.recommendations:
            lines.append("Recommendations:")
            for r in self.recommendations:
                lines.append(f"  → {r}")
        return "\n".join(lines)


class Sim2RealDiagnostics:
    """
    Core diagnostic engine.

    Compares sim/real trajectory pairs and produces interpretable
    metrics explaining WHERE and WHY transfer fails.
    """

    def __init__(
        self,
        state_weight: float = 0.3,
        action_weight: float = 0.2,
        outcome_weight: float = 0.2,
        perception_weight: float = 0.15,
        dynamics_weight: float = 0.15,
    ):
        self.weights = {
            "state_divergence": state_weight,
            "action_consistency": action_weight,
            "outcome_alignment": outcome_weight,
            "perception_gap": perception_weight,
            "dynamics_gap": dynamics_weight,
        }

    def diagnose_pair(self, pair: TrajectoryPair) -> PairDiagnosis:
        """Diagnose a single sim/real trajectory pair."""
        diag = PairDiagnosis(
            pair_id=f"{pair.sim_trajectory.trajectory_id}↔{pair.real_trajectory.trajectory_id}",
            task=pair.task_description,
            sim_success=pair.sim_trajectory.success,
            real_success=pair.real_trajectory.success,
            failure_mode=FailureMode.UNKNOWN,
        )

        sim = pair.sim_trajectory
        real = pair.real_trajectory

        # 1. State trajectory divergence
        diag.metrics.append(self._state_divergence(sim, real))

        # 2. Action consistency
        diag.metrics.append(self._action_consistency(sim, real))

        # 3. Outcome alignment
        diag.metrics.append(self._outcome_alignment(sim, real))

        # 4. Perception gap (if observations available)
        diag.metrics.append(self._perception_gap(sim, real))

        # 5. Dynamics gap
        diag.metrics.append(self._dynamics_gap(sim, real))

        # 6. Build gap timeline
        state_metric = diag.metrics[0]
        diag.gap_timeline = state_metric.per_step

        # 7. Find critical step (first step where gap > 0.5)
        for i, gap in enumerate(diag.gap_timeline):
            if gap > 0.5:
                diag.critical_step = i
                break

        # 8. Classify failure mode
        diag.failure_mode = self._classify_failure(pair, diag.metrics)

        return diag

    def _state_divergence(self, sim: Trajectory, real: Trajectory) -> MetricResult:
        """Measure how much sim/real state trajectories diverge."""
        sim_states = sim.state_sequence()
        real_states = real.state_sequence()

        if sim_states is None or real_states is None:
            return MetricResult(name="state_divergence", value=0.5, details={"error": "missing states"})

        # Align by length (truncate to shorter)
        min_len = min(len(sim_states), len(real_states))
        sim_states = sim_states[:min_len]
        real_states = real_states[:min_len]

        # Per-step L2 distance
        diffs = np.linalg.norm(sim_states - real_states, axis=1)
        max_diff = np.max(diffs) if len(diffs) > 0 else 0

        # Normalize to [0, 1] — use adaptive normalization
        # If max_diff < 0.01, gap is negligible; if > 1.0, gap is huge
        per_step = np.clip(diffs / max(max_diff, 0.01), 0, 1).tolist()

        # Overall: mean normalized difference
        overall = float(np.clip(np.mean(diffs) / max(max_diff, 0.01), 0, 1))

        return MetricResult(
            name="state_divergence",
            value=overall,
            per_step=per_step,
            details={
                "mean_l2": float(np.mean(diffs)),
                "max_l2": float(max_diff),
                "steps_compared": min_len,
            },
        )

    def _action_consistency(self, sim: Trajectory, real: Trajectory) -> MetricResult:
        """Measure whether the same actions produce different outcomes."""
        sim_actions = sim.action_sequence()
        real_actions = real.action_sequence()

        if sim_actions is None or real_actions is None:
            return MetricResult(name="action_consistency", value=0.5, details={"error": "missing actions"})

        min_len = min(len(sim_actions), len(real_actions))
        sim_actions = sim_actions[:min_len]
        real_actions = real_actions[:min_len]

        # Action similarity (cosine similarity per step)
        similarities = []
        for i in range(min_len):
            sa = sim_actions[i]
            ra = real_actions[i]
            norm_s = np.linalg.norm(sa)
            norm_r = np.linalg.norm(ra)
            if norm_s > 0 and norm_r > 0:
                cos_sim = float(np.dot(sa, ra) / (norm_s * norm_r))
                similarities.append(max(0, cos_sim))
            else:
                similarities.append(1.0 if np.allclose(sa, ra) else 0.0)

        per_step = [float(np.clip(1.0 - s, 0, 1)) for s in similarities]  # Convert to gap
        overall = float(np.clip(np.mean(per_step), 0, 1))

        return MetricResult(
            name="action_consistency",
            value=overall,
            per_step=per_step,
            details={"mean_cosine_similarity": float(np.mean(similarities))},
        )

    def _outcome_alignment(self, sim: Trajectory, real: Trajectory) -> MetricResult:
        """Measure whether both succeed or fail on the same tasks."""
        if sim.success == real.success:
            return MetricResult(name="outcome_alignment", value=0.0, details={
                "both_success": sim.success,
                "aligned": True,
            })
        else:
            return MetricResult(name="outcome_alignment", value=1.0, details={
                "sim_success": sim.success,
                "real_success": real.success,
                "aligned": False,
            })

    def _perception_gap(self, sim: Trajectory, real: Trajectory) -> MetricResult:
        """Measure difference in observations for the same task step."""
        sim_states = sim.state_sequence()
        real_states = real.state_sequence()

        if sim_states is None or real_states is None:
            return MetricResult(name="perception_gap", value=0.5)

        min_len = min(len(sim_states), len(real_states))

        # Perception gap = difference in initial observations
        # (first few steps, before dynamics compound)
        look_back = min(5, min_len)
        initial_diffs = []
        for i in range(look_back):
            diff = np.linalg.norm(sim_states[i] - real_states[i])
            initial_diffs.append(diff)

        if not initial_diffs:
            return MetricResult(name="perception_gap", value=0.5)

        max_diff = max(initial_diffs)
        overall = float(np.clip(np.mean(initial_diffs) / max(max_diff, 0.01), 0, 1))

        return MetricResult(
            name="perception_gap",
            value=overall,
            per_step=[float(np.clip(d / max(max_diff, 0.01), 0, 1)) for d in initial_diffs],
            details={"initial_state_diffs": [float(d) for d in initial_diffs]},
        )

    def _dynamics_gap(self, sim: Trajectory, real: Trajectory) -> MetricResult:
        """Measure whether the same action leads to different state transitions."""
        sim_states = sim.state_sequence()
        real_states = real.state_sequence()
        sim_actions = sim.action_sequence()
        real_actions = real.action_sequence()

        if any(x is None for x in [sim_states, real_states, sim_actions, real_actions]):
            return MetricResult(name="dynamics_gap", value=0.5)

        min_len = min(len(sim_states), len(real_states), len(sim_actions), len(real_actions))
        if min_len < 2:
            return MetricResult(name="dynamics_gap", value=0.5)

        # For each step, compute: |Δstate_sim - Δstate_real| given similar actions
        dynamics_diffs = []
        for i in range(min_len - 1):
            # State transition in sim
            ds_sim = sim_states[i + 1] - sim_states[i]
            # State transition in real
            ds_real = real_states[i + 1] - real_states[i]
            # Difference in transitions
            diff = np.linalg.norm(ds_sim - ds_real)
            dynamics_diffs.append(diff)

        if not dynamics_diffs:
            return MetricResult(name="dynamics_gap", value=0.5)

        max_diff = max(dynamics_diffs)
        per_step = [float(np.clip(d / max(max_diff, 0.01), 0, 1)) for d in dynamics_diffs]
        overall = float(np.mean(per_step))

        return MetricResult(
            name="dynamics_gap",
            value=overall,
            per_step=per_step,
            details={
                "mean_transition_diff": float(np.mean(dynamics_diffs)),
                "max_transition_diff": float(max_diff),
            },
        )

    def _classify_failure(self, pair: TrajectoryPair, metrics: list[MetricResult]) -> FailureMode:
        """Classify the root cause of transfer failure."""
        if pair.both_succeeded:
            return FailureMode.SUCCESS

        if not pair.sim_succeeded_real_failed:
            return FailureMode.UNKNOWN

        metric_map = {m.name: m.value for m in metrics}

        perc = metric_map.get("perception_gap", 0)
        dyn = metric_map.get("dynamics_gap", 0)
        act = metric_map.get("action_consistency", 0)

        # Perception: high initial observation difference
        if perc > 0.4 and perc > dyn:
            return FailureMode.PERCEPTION

        # Execution: high action inconsistency
        if act > 0.4 and act > dyn:
            return FailureMode.EXECUTION

        # Dynamics: high state transition difference
        if dyn > 0.4:
            return FailureMode.DYNAMICS

        # Environment: moderate perception gap
        if perc > 0.3:
            return FailureMode.ENVIRONMENT

        return FailureMode.UNKNOWN

    def diagnose_dataset(self, dataset: Dataset) -> DatasetDiagnosis:
        """Diagnose an entire dataset of trajectory pairs."""
        pair_diagnoses = [self.diagnose_pair(pair) for pair in dataset.pairs]

        # Aggregate metrics
        def mean_metric(name: str) -> float:
            values = []
            for d in pair_diagnoses:
                for m in d.metrics:
                    if m.name == name:
                        values.append(m.value)
            return float(np.mean(values)) if values else 0.0

        # Failure mode distribution
        mode_counts: dict[str, int] = {}
        for d in pair_diagnoses:
            mode = d.failure_mode.value
            mode_counts[mode] = mode_counts.get(mode, 0) + 1

        report = DatasetDiagnosis(
            dataset_name=dataset.name,
            num_pairs=dataset.num_pairs,
            sim_success_rate=dataset.sim_success_rate,
            real_success_rate=dataset.real_success_rate,
            transfer_gap_rate=dataset.transfer_gap_rate,
            mean_state_divergence=mean_metric("state_divergence"),
            mean_action_consistency=mean_metric("action_consistency"),
            mean_outcome_alignment=mean_metric("outcome_alignment"),
            mean_perception_gap=mean_metric("perception_gap"),
            mean_dynamics_gap=mean_metric("dynamics_gap"),
            failure_mode_distribution=mode_counts,
            pair_diagnoses=pair_diagnoses,
        )

        # Generate recommendations
        report.recommendations = self._generate_recommendations(report)

        return report

    def _generate_recommendations(self, report: DatasetDiagnosis) -> list[str]:
        """Generate actionable recommendations based on diagnostic results."""
        recs = []

        if report.transfer_gap_rate > 0.3:
            recs.append(
                f"High transfer gap ({report.transfer_gap_rate:.0%}). "
                "Consider domain randomization or system identification."
            )

        if report.mean_perception_gap > 0.4:
            recs.append(
                "Perception gap is high. The sim/real visual difference is significant. "
                "Consider: (1) texture randomization, (2) vision encoder pre-training on real images, "
                "(3) adding real image augmentation to sim training."
            )

        if report.mean_dynamics_gap > 0.4:
            recs.append(
                "Dynamics gap is high. Physics simulation doesn't match reality. "
                "Consider: (1) system identification for sim parameters, "
                "(2) differentiable simulation for auto-tuning, "
                "(3) domain randomization on physics parameters (friction, damping)."
            )

        if report.mean_action_consistency > 0.4:
            recs.append(
                "Action consistency is low. The same actions produce different outcomes. "
                "Consider: (1) adding motor noise to sim training, "
                "(2) action delay randomization, (3) closed-loop control instead of open-loop."
            )

        dominant_mode = max(report.failure_mode_distribution.items(), key=lambda x: x[1])[0] if report.failure_mode_distribution else "none"
        if dominant_mode == "perception":
            recs.append("Dominant failure mode: PERCEPTION. Focus on visual domain adaptation.")
        elif dominant_mode == "dynamics":
            recs.append("Dominant failure mode: DYNAMICS. Focus on physics simulation fidelity.")
        elif dominant_mode == "execution":
            recs.append("Dominant failure mode: EXECUTION. Focus on action robustness and closed-loop control.")

        if not recs:
            recs.append("Transfer gap is within acceptable range. No major issues detected.")

        return recs
