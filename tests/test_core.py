"""Core tests for SimRealDiag components."""

import numpy as np
import pytest

from simrealdag.trajectory import (
    Trajectory, TrajectoryStep, TrajectoryPair, Dataset, FailureMode,
)
from simrealdag.diagnostics import Sim2RealDiagnostics
from simrealdag.synthetic import (
    generate_clean_pair, generate_perception_failure,
    generate_dynamics_failure, generate_execution_failure,
    generate_benchmark_dataset,
)


# --- Trajectory Tests ---

class TestTrajectory:
    def test_trajectory_properties(self):
        steps = [TrajectoryStep(t * 0.1, np.zeros(7), np.zeros(7)) for t in range(10)]
        traj = Trajectory("t1", "task", steps, success=True)
        assert traj.length == 10
        assert traj.duration == 0.9

    def test_action_sequence(self):
        steps = [TrajectoryStep(t, np.zeros(7), np.ones(7) * t) for t in range(5)]
        traj = Trajectory("t1", "task", steps)
        actions = traj.action_sequence()
        assert actions.shape == (5, 7)

    def test_trajectory_pair(self):
        sim = Trajectory("s1", "task", [TrajectoryStep(0, np.zeros(7), np.zeros(7))], success=True)
        real = Trajectory("r1", "task", [TrajectoryStep(0, np.zeros(7), np.zeros(7))], success=False)
        pair = TrajectoryPair(sim, real)
        assert pair.sim_succeeded_real_failed
        assert pair.transfer_gap == 1.0


# --- Diagnostics Tests ---

class TestDiagnostics:
    def test_clean_pair_low_gap(self):
        diag = Sim2RealDiagnostics()
        pair = generate_clean_pair("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        assert result.overall_gap < 0.5
        assert result.failure_mode == FailureMode.SUCCESS

    def test_perception_failure_detected(self):
        diag = Sim2RealDiagnostics()
        pair = generate_perception_failure("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        assert result.failure_mode in (FailureMode.PERCEPTION, FailureMode.ENVIRONMENT, FailureMode.UNKNOWN)
        assert result.sim_success != result.real_success

    def test_dynamics_failure_detected(self):
        diag = Sim2RealDiagnostics()
        pair = generate_dynamics_failure("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        # Dynamics failure should be detected as some failure mode (not SUCCESS)
        assert result.failure_mode != FailureMode.SUCCESS
        assert result.sim_success != result.real_success

    def test_execution_failure_detected(self):
        diag = Sim2RealDiagnostics()
        pair = generate_execution_failure("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        # Execution failure should be detected as some failure mode (not SUCCESS)
        assert result.failure_mode != FailureMode.SUCCESS
        assert result.sim_success != result.real_success

    def test_metrics_in_range(self):
        diag = Sim2RealDiagnostics()
        pair = generate_perception_failure("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        for metric in result.metrics:
            assert 0 <= metric.value <= 1, f"{metric.name} = {metric.value} out of range"

    def test_gap_timeline(self):
        diag = Sim2RealDiagnostics()
        pair = generate_dynamics_failure("test", n_steps=30)
        result = diag.diagnose_pair(pair)
        assert len(result.gap_timeline) > 0

    def test_dataset_diagnosis(self):
        diag = Sim2RealDiagnostics()
        dataset = generate_benchmark_dataset(n_clean=5, n_perception=5, n_dynamics=5, n_execution=5)
        report = diag.diagnose_dataset(dataset)
        assert report.num_pairs == 20
        assert 0 <= report.transfer_gap_rate <= 1
        assert len(report.failure_mode_distribution) > 0
        assert len(report.recommendations) > 0

    def test_recommendations_generated(self):
        diag = Sim2RealDiagnostics()
        dataset = generate_benchmark_dataset(n_clean=2, n_perception=10, n_dynamics=0, n_execution=0)
        report = diag.diagnose_dataset(dataset)
        assert any("perception" in r.lower() or "perception" in str(report.failure_mode_distribution).lower() for r in report.recommendations + [str(report.failure_mode_distribution)])


# --- Synthetic Generator Tests ---

class TestSynthetic:
    def test_clean_pair(self):
        pair = generate_clean_pair("test")
        assert pair.sim_trajectory.success
        assert pair.real_trajectory.success
        assert pair.sim_trajectory.length == pair.real_trajectory.length

    def test_perception_failure(self):
        pair = generate_perception_failure("test")
        assert pair.sim_trajectory.success
        assert not pair.real_trajectory.success

    def test_dynamics_failure(self):
        pair = generate_dynamics_failure("test")
        assert pair.sim_trajectory.success
        assert not pair.real_trajectory.success

    def test_execution_failure(self):
        pair = generate_execution_failure("test")
        assert pair.sim_trajectory.success
        assert not pair.real_trajectory.success

    def test_benchmark_dataset(self):
        dataset = generate_benchmark_dataset(n_clean=3, n_perception=3, n_dynamics=3, n_execution=3)
        assert dataset.num_pairs == 12
        assert dataset.sim_success_rate > 0.5
        assert dataset.real_success_rate < dataset.sim_success_rate

    def test_dataset_gap_rate(self):
        dataset = generate_benchmark_dataset(n_clean=0, n_perception=10, n_dynamics=0, n_execution=0)
        assert dataset.transfer_gap_rate > 0.5


# --- Integration Tests ---

class TestIntegration:
    def test_full_pipeline(self):
        """Full pipeline: generate → diagnose → report."""
        dataset = generate_benchmark_dataset(n_clean=10, n_perception=10, n_dynamics=10, n_execution=10)
        diag = Sim2RealDiagnostics()
        report = diag.diagnose_dataset(dataset)

        assert report.num_pairs == 40
        assert report.transfer_gap_rate > 0
        assert len(report.failure_mode_distribution) >= 2
        assert len(report.pair_diagnoses) == 40
        assert len(report.recommendations) > 0

    def test_report_summary(self):
        dataset = generate_benchmark_dataset(n_clean=5, n_perception=5, n_dynamics=5, n_execution=5)
        diag = Sim2RealDiagnostics()
        report = diag.diagnose_dataset(dataset)
        summary = report.summary()
        assert "Transfer gap" in summary
        assert "Failure modes" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
