"""
Synthetic trajectory generator for benchmarking SimRealDiag.

Generates realistic sim/real trajectory pairs with configurable failure modes:
- Clean transfer (both succeed, small gap)
- Perception failure (visual difference causes wrong initial action)
- Dynamics failure (physics mismatch causes drift)
- Execution failure (motor noise/deadzone causes imprecise actions)
- Environment failure (object geometry/position differs)
- Timing failure (latency causes delayed response)
"""

from __future__ import annotations

import numpy as np

from .trajectory import (
    Dataset, FailureMode, Trajectory, TrajectoryPair, TrajectoryStep,
)


def _smooth_trajectory(rng: np.random.RandomState, n_steps: int, dim: int, noise: float = 0.01) -> np.ndarray:
    """Generate a smooth trajectory via filtered random walk."""
    raw = rng.randn(n_steps, dim).astype(np.float32) * noise
    # Cumulative sum for smooth motion
    traj = np.cumsum(raw, axis=0)
    # Add a reaching trend
    trend = np.linspace(0, 1, n_steps).reshape(-1, 1) * rng.randn(1, dim).astype(np.float32) * 0.5
    traj += trend
    return traj


def generate_clean_pair(
    pair_id: str,
    n_steps: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int = 42,
) -> TrajectoryPair:
    """Generate a clean pair where both succeed with small gap."""
    rng = np.random.RandomState(seed)

    sim_states = _smooth_trajectory(rng, n_steps, state_dim, noise=0.02)
    real_states = sim_states + rng.randn(n_steps, state_dim).astype(np.float32) * 0.005  # tiny difference
    actions = rng.randn(n_steps, action_dim).astype(np.float32) * 0.05

    sim_steps = [TrajectoryStep(t * 0.1, sim_states[t], actions[t], sim_states[t]) for t in range(n_steps)]
    real_steps = [TrajectoryStep(t * 0.1, real_states[t], actions[t], real_states[t]) for t in range(n_steps)]

    sim = Trajectory(f"sim_{pair_id}", "pick_and_place", sim_steps, success=True, source="sim")
    real = Trajectory(f"real_{pair_id}", "pick_and_place", real_steps, success=True, source="real")

    return TrajectoryPair(sim, real, "pick_and_place")


def generate_perception_failure(
    pair_id: str,
    n_steps: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int = 42,
) -> TrajectoryPair:
    """Generate a pair where perception difference causes failure."""
    rng = np.random.RandomState(seed)

    sim_states = _smooth_trajectory(rng, n_steps, state_dim, noise=0.02)

    # Perception difference: initial observation is different
    perception_offset = rng.randn(state_dim).astype(np.float32) * 0.3
    real_states = sim_states.copy()
    real_states[0] += perception_offset
    # Propagate the offset
    for t in range(1, n_steps):
        real_states[t] = real_states[t - 1] + (sim_states[t] - sim_states[t - 1])
        real_states[t] += rng.randn(state_dim).astype(np.float32) * 0.01

    actions = rng.randn(n_steps, action_dim).astype(np.float32) * 0.05

    sim_steps = [TrajectoryStep(t * 0.1, sim_states[t], actions[t], sim_states[t]) for t in range(n_steps)]
    real_steps = [TrajectoryStep(t * 0.1, real_states[t], actions[t], real_states[t]) for t in range(n_steps)]

    sim = Trajectory(f"sim_{pair_id}", "stack_blocks", sim_steps, success=True, source="sim")
    real = Trajectory(f"real_{pair_id}", "stack_blocks", real_steps, success=False, source="real")

    return TrajectoryPair(sim, real, "stack_blocks")


def generate_dynamics_failure(
    pair_id: str,
    n_steps: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int = 42,
) -> TrajectoryPair:
    """Generate a pair where physics simulation inaccuracy causes drift."""
    rng = np.random.RandomState(seed)

    sim_states = _smooth_trajectory(rng, n_steps, state_dim, noise=0.02)
    actions = rng.randn(n_steps, action_dim).astype(np.float32) * 0.05

    # Dynamics difference: same actions lead to different state transitions
    real_states = sim_states.copy()
    for t in range(1, n_steps):
        sim_delta = sim_states[t] - sim_states[t - 1]
        # Real dynamics: different friction, damping
        real_delta = sim_delta * (1.0 + rng.randn() * 0.3) + rng.randn(state_dim).astype(np.float32) * 0.02
        real_states[t] = real_states[t - 1] + real_delta

    sim_steps = [TrajectoryStep(t * 0.1, sim_states[t], actions[t], sim_states[t]) for t in range(n_steps)]
    real_steps = [TrajectoryStep(t * 0.1, real_states[t], actions[t], real_states[t]) for t in range(n_steps)]

    sim = Trajectory(f"sim_{pair_id}", "pour_water", sim_steps, success=True, source="sim")
    real = Trajectory(f"real_{pair_id}", "pour_water", real_steps, success=False, source="real")

    return TrajectoryPair(sim, real, "pour_water")


def generate_execution_failure(
    pair_id: str,
    n_steps: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int = 42,
) -> TrajectoryPair:
    """Generate a pair where motor noise/deadzone causes imprecise execution."""
    rng = np.random.RandomState(seed)

    sim_states = _smooth_trajectory(rng, n_steps, state_dim, noise=0.02)
    sim_actions = rng.randn(n_steps, action_dim).astype(np.float32) * 0.05

    # Execution difference: actions are noisy in real
    real_actions = sim_actions + rng.randn(n_steps, action_dim).astype(np.float32) * 0.08
    # Add deadzone: small actions get zeroed
    deadzone_mask = np.abs(real_actions) < 0.02
    real_actions[deadzone_mask] = 0.0

    # Real states follow from noisy actions
    real_states = sim_states.copy()
    for t in range(1, n_steps):
        sim_delta = sim_states[t] - sim_states[t - 1]
        real_states[t] = real_states[t - 1] + sim_delta + rng.randn(state_dim).astype(np.float32) * 0.03

    sim_steps = [TrajectoryStep(t * 0.1, sim_states[t], sim_actions[t], sim_states[t]) for t in range(n_steps)]
    real_steps = [TrajectoryStep(t * 0.1, real_states[t], real_actions[t], real_states[t]) for t in range(n_steps)]

    sim = Trajectory(f"sim_{pair_id}", "insert_peg", sim_steps, success=True, source="sim")
    real = Trajectory(f"real_{pair_id}", "insert_peg", real_steps, success=False, source="real")

    return TrajectoryPair(sim, real, "insert_peg")


def generate_benchmark_dataset(
    n_clean: int = 20,
    n_perception: int = 15,
    n_dynamics: int = 15,
    n_execution: int = 15,
    n_steps: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
    seed: int = 42,
) -> Dataset:
    """Generate a benchmark dataset with mixed failure modes."""
    pairs = []
    idx = 0

    for i in range(n_clean):
        pairs.append(generate_clean_pair(f"clean_{i}", n_steps, state_dim, action_dim, seed + idx))
        idx += 1

    for i in range(n_perception):
        pairs.append(generate_perception_failure(f"perc_{i}", n_steps, state_dim, action_dim, seed + idx))
        idx += 1

    for i in range(n_dynamics):
        pairs.append(generate_dynamics_failure(f"dyn_{i}", n_steps, state_dim, action_dim, seed + idx))
        idx += 1

    for i in range(n_execution):
        pairs.append(generate_execution_failure(f"exec_{i}", n_steps, state_dim, action_dim, seed + idx))
        idx += 1

    return Dataset(name="benchmark_dataset", pairs=pairs)
