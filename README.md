# 🔍 SimRealDiag

**Sim2Real gap diagnostic framework — measure where and why robot policy transfer fails.**

> When a VLA policy gets 97% in simulation and 0% in the real world, why? SimRealDiag answers this by comparing sim/real trajectory pairs across 5 interpretable metrics, classifying failure modes, and generating actionable recommendations.

![Pipeline](docs/images/diagnostic_pipeline.svg)

---

## The Problem

ROBOGATE (2026) showed that **all 7 VLA models achieve 0% success rate** on 68 industrial safety scenarios — despite 97% on LIBERO (MuJoCo). The sim2real gap is the #1 unsolved problem in robot learning.

**But nobody measures WHERE the gap comes from.** Is it perception? Physics simulation? Motor noise? Environment differences? Without diagnostics, teams resort to blind domain randomization.

**SimRealDiag** provides interpretable, per-step metrics that pinpoint exactly where transfer breaks down.

---

## What It Measures

### 5 Diagnostic Metrics

| Metric | What It Measures | Score |
|---|---|---|
| **State Divergence** | How much sim/real trajectories diverge over time | 0=identical, 1=diverged |
| **Action Consistency** | Same actions → different outcomes? | 0=consistent, 1=inconsistent |
| **Outcome Alignment** | Both succeed/fail together? | 0=aligned, 1=misaligned |
| **Perception Gap** | Initial observation difference | 0=same view, 1=different view |
| **Dynamics Gap** | Same action → different state transition? | 0=same physics, 1=different physics |

### Failure Mode Classification

Each trajectory pair is classified into a root cause:

| Mode | Meaning | Fix |
|---|---|---|
| **Perception** | Visual/state estimation differs | Texture randomization, vision pre-training |
| **Dynamics** | Physics simulation inaccuracy | System identification, differentiable sim |
| **Execution** | Motor noise/deadzone | Action noise training, closed-loop control |
| **Environment** | Object geometry/lighting differs | Domain randomization on objects |
| **Timing** | Latency/synchronization | Delay randomization |

---

## Diagnostic Results

### Gap Metrics Radar

![Gap Radar](docs/images/gap_radar.png)

### Failure Mode Distribution

![Failure Modes](docs/images/failure_modes.png)

### Transfer Gap (Sim vs Real)

![Transfer Gap](docs/images/transfer_gap.png)

### Metric Severity

![Metric Severity](docs/images/metric_severity.png)

### Metric Heatmap by Failure Mode

![Metric Heatmap](docs/images/metric_heatmap.png)

### Trajectory Comparison (Sim vs Real)

![Trajectory Comparison](docs/images/trajectory_comparison.png)

### State Space Trajectories

![State Space](docs/images/state_space.png)

### Per-Step Gap Timelines

![Gap Timelines](docs/images/gap_timelines.png)

### Dynamics Transition Analysis

![Dynamics Transitions](docs/images/dynamics_transitions.png)

### Action Distribution Comparison

![Action Distributions](docs/images/action_distributions.png)

### Animated Trajectory Divergence

| Clean Transfer | Perception Failure |
|---|---|
| ![Clean](docs/images/anim_clean.gif) | ![Perception](docs/images/anim_perception.gif) |

| Dynamics Failure | Execution Failure |
|---|---|
| ![Dynamics](docs/images/anim_dynamics.gif) | ![Execution](docs/images/anim_execution.gif) |

### Animated Gap Growth

![Gap Growth](docs/images/anim_gap_growth.gif)

---

## Quick Start

```bash
pip install -e .

# Run full diagnosis (65 trajectory pairs)
python -m benchmarks.cli diagnose --n-clean 20 --n-perception 15 --n-dynamics 15 --n-execution 15

# Quick test
python -m benchmarks.cli quick

# Run tests
python -m pytest tests/ -v

# Generate charts
python benchmarks/generate_charts.py benchmarks/results/results.json docs/images
```

---

## Example Output

```
SimRealDiag — Sim2Real Gap Diagnosis
════════════════════════════════════
Dataset: benchmark_dataset (65 pairs)
Sim success: 100% | Real success: 38%
Transfer gap: 62%

Diagnostic Metrics:
  State divergence:   0.402
  Action consistency: 0.318
  Outcome alignment:  0.615
  Perception gap:     0.583
  Dynamics gap:       0.531

Failure modes:
  perception: 15 (23%)
  dynamics:   15 (23%)
  execution:  15 (23%)
  success:    20 (31%)

Recommendations:
  1. High transfer gap (62%). Consider domain randomization.
  2. Perception gap is high. Consider texture randomization.
  3. Dynamics gap is high. Consider system identification.
```

---

## Project Structure

```
simrealdag/
├── simrealdag/
│   ├── __init__.py
│   ├── trajectory.py      # Trajectory data structures
│   ├── diagnostics.py     # 5-metric diagnostic engine
│   └── synthetic.py       # Synthetic trajectory generator
├── benchmarks/
│   ├── cli.py
│   ├── generate_charts.py  # 5 visualization outputs
│   └── results/
├── tests/
│   └── test_core.py       # 20 tests
├── docs/images/
│   ├── diagnostic_pipeline.svg
│   ├── gap_radar.png
│   ├── failure_modes.png
│   ├── transfer_gap.png
│   └── metric_severity.png
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Interview Talking Points

### "I built a diagnostic framework for the sim2real gap"
The sim2real gap is THE open problem in robotics. This shows you understand the problem deeply and have built tools to measure it.

### "5 interpretable metrics with per-step breakdowns"
Not just "it failed" — you can say "the perception gap was 0.58, concentrated in the first 5 steps, which means the initial observation differs significantly."

### "Classified failure modes: perception vs dynamics vs execution"
Shows you understand the different root causes and can distinguish between them. Engineers respect diagnostic precision.

### "ROBOGATE showed 0% success on industrial scenarios despite 97% on benchmarks"
You're aware of cutting-edge research and your tool addresses the exact problem it exposed.

### "Actionable recommendations based on failure mode"
Not just measurement — your tool tells teams what to fix. Domain randomization for perception, system identification for dynamics, etc.

---

## Why This Project Stands Out

| Typical Portfolio | SimRealDiag |
|---|---|
| "I trained a VLA model" | "I diagnose WHY VLA models fail in the real world" |
| "I got 95% on LIBERO" | "Your 95% on LIBERO means nothing — here's what to measure instead" |
| "I used domain randomization" | "I tell you WHICH domain to randomize based on data" |
| Model builder | **Diagnostic engineer** |

This is **robotics systems engineering** — the kind of work that gets you hired at Tesla Optimus, Figure, 1X, or any team deploying robot policies in the real world.

---

## Definition of Done

- [x] Trajectory data structures (sim/real pairs)
- [x] 5 diagnostic metrics (state, action, outcome, perception, dynamics)
- [x] Failure mode classification (perception, dynamics, execution, environment, timing)
- [x] Actionable recommendations generator
- [x] Synthetic trajectory generator (4 failure modes)
- [x] 20 passing tests
- [x] 5 visualization outputs (4 PNG + 1 SVG)
- [x] Comprehensive README with embedded images

---

## License

MIT
