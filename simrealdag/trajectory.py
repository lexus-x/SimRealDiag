"""
Trajectory data structures for sim2real comparison.

A trajectory is a sequence of (observation, action, state) tuples
from a robot executing a task. We compare simulation trajectories
against real-world trajectories to diagnose transfer failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from numpy.typing import NDArray


class FailureMode(Enum):
    """Root cause of sim2real transfer failure."""
    PERCEPTION = "perception"        # Vision/state estimation differs
    DYNAMICS = "dynamics"            # Physics simulation inaccuracy
    EXECUTION = "execution"          # Action execution differs (motor noise, delay)
    ENVIRONMENT = "environment"      # Object geometry, lighting, texture differs
    TIMING = "timing"                # Latency, synchronization issues
    SUCCESS = "success"              # No failure — transfer succeeded
    UNKNOWN = "unknown"


@dataclass
class TrajectoryStep:
    """Single step in a trajectory."""
    timestamp: float
    observation: NDArray[np.float32]   # (obs_dim,) — proprioceptive state
    action: NDArray[np.float32]        # (action_dim,) — commanded action
    achieved_state: NDArray[np.float32] | None = None  # resulting state
    rgb_image: NDArray[np.uint8] | None = None          # optional visual observation
    metadata: dict = field(default_factory=dict)


@dataclass
class Trajectory:
    """Complete trajectory from a single task execution."""
    trajectory_id: str
    task_description: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    success: bool = False
    source: str = ""  # "sim" or "real"
    metadata: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def duration(self) -> float:
        if len(self.steps) < 2:
            return 0.0
        return self.steps[-1].timestamp - self.steps[0].timestamp

    def action_sequence(self) -> NDArray[np.float32] | None:
        if not self.steps:
            return None
        return np.array([s.action for s in self.steps], dtype=np.float32)

    def state_sequence(self) -> NDArray[np.float32] | None:
        if not self.steps:
            return None
        return np.array([s.observation for s in self.steps], dtype=np.float32)

    def achieved_state_sequence(self) -> NDArray[np.float32] | None:
        states = [s.achieved_state for s in self.steps if s.achieved_state is not None]
        if not states:
            return None
        return np.array(states, dtype=np.float32)


@dataclass
class TrajectoryPair:
    """A matched pair of simulation and real-world trajectories for the same task."""
    sim_trajectory: Trajectory
    real_trajectory: Trajectory
    task_description: str = ""

    @property
    def both_succeeded(self) -> bool:
        return self.sim_trajectory.success and self.real_trajectory.success

    @property
    def sim_succeeded_real_failed(self) -> bool:
        return self.sim_trajectory.success and not self.real_trajectory.success

    @property
    def transfer_gap(self) -> float:
        """1 if sim succeeded but real failed, 0 if both succeeded or both failed."""
        return 1.0 if self.sim_succeeded_real_failed else 0.0


@dataclass
class Dataset:
    """Collection of trajectory pairs for sim2real analysis."""
    name: str
    pairs: list[TrajectoryPair] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def num_pairs(self) -> int:
        return len(self.pairs)

    @property
    def sim_success_rate(self) -> float:
        if not self.pairs:
            return 0.0
        return sum(1 for p in self.pairs if p.sim_trajectory.success) / len(self.pairs)

    @property
    def real_success_rate(self) -> float:
        if not self.pairs:
            return 0.0
        return sum(1 for p in self.pairs if p.real_trajectory.success) / len(self.pairs)

    @property
    def transfer_gap_rate(self) -> float:
        """Fraction of sim-success cases that failed in real."""
        sim_successes = [p for p in self.pairs if p.sim_trajectory.success]
        if not sim_successes:
            return 0.0
        return sum(1 for p in sim_successes if not p.real_trajectory.success) / len(sim_successes)
