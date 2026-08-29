# Bot Natured Machine Learning

Reinforcement learning algorithms implemented from scratch in [Apple MLX](https://github.com/ml-explore/mlx) for on-device training on Apple Silicon.

## Algorithms

| Algorithm | Environment | Action Space | Type |
|-----------|-------------|-------------|------|
| PPO | CartPole | Discrete | On-policy |
| SAC | Pendulum | Continuous | Off-policy |
| TD3 | Pendulum | Continuous | Off-policy |

## Features

- **Pure MLX** — all network forward/backward passes, gradient clipping, and optimizer steps use MLX native ops. No PyTorch or TensorFlow dependency.
- **Pure-MLX environments** — CartPole and Pendulum implemented from scratch in MLX, no Gymnasium dependency.
- **YAML-driven config** — all hyperparameters configurable via `configs/rl.yaml` or overridden per-run.
- **Rich metrics** — 12+ diagnostic metrics per algorithm (policy loss, value loss, entropy, KL, clip fraction, explained variance, grad norms, SPS, Q-losses, alpha, twin-Q diff, etc.) logged to JSONL.
- **Early stopping** — target-based (env solved) and plateau-based early stopping, configurable per algorithm.
- **Benchmark runner** — unified CLI that runs all three algorithms, writes timestamped JSONL logs, and prints a summary table.

## Installation

```bash
# Requires Python 3.11+ and Apple Silicon (M1/M2/M3/M4)
pip install -e .
```

Dependencies: `mlx>=0.32`, `pyyaml>=6.0`

## Quick Start

### Run the benchmark suite

```bash
# Default config (200 PPO epochs, 10k SAC/TD3 steps)
python -m bot_natured_ml.reinforcement.benchmark

# Custom config
python -m bot_natured_ml.reinforcement.benchmark -c configs/rl_solve.yaml

# Logs auto-written to logs/run_<timestamp>/
```

### Train a single algorithm

```python
from bot_natured_ml.reinforcement import train_ppo, train_sac, train_td3

# PPO on CartPole
model, metrics = train_ppo(epochs=200, learning_rate=0.003, seed=42)

# SAC on Pendulum
actor, metrics = train_sac(total_steps=10000, seed=42)

# TD3 on Pendulum
actor, metrics = train_td3(total_steps=10000, seed=42)
```

### Use the config system

```python
from bot_natured_ml.reinforcement import RLConfig

# Load from YAML
cfg = RLConfig.from_yaml("configs/rl.yaml")

# Override specific fields
cfg.ppo.epochs = 500
cfg.sac.total_steps = 20000

# Train with config
model, metrics = train_ppo(cfg.ppo)
```

## Project Structure

```
bot_natured_ml/
├── configs/
│   ├── rl.yaml            # Default hyperparameters
│   └── rl_solve.yaml      # Tuned config for solving each env
├── src/bot_natured_ml/
│   └── reinforcement/
│       ├── algos/
│       │   ├── ppo.py     # Proximal Policy Optimization
│       │   ├── sac.py     # Soft Actor-Critic
│       │   └── td3.py     # Twin Delayed DDPG
│       ├── envs/
│       │   ├── cartpole.py
│       │   └── pendulum.py
│       ├── benchmark.py   # Unified benchmark runner
│       ├── common.py      # Replay buffer, soft update, FPS, metrics, grad utils
│       └── config.py      # Type-safe dataclass configs
├── tests/
│   └── test_reinforcement.py
└── pyproject.toml
```

## Metrics

Each algorithm logs diagnostic metrics to JSONL. Example PPO metrics per epoch:

| Metric | Description |
|--------|-------------|
| `eval_mean_return` | Mean return over eval episodes (greedy policy) |
| `eval_mean_length` | Mean episode length over eval episodes |
| `policy_loss` | PPO clipped surrogate loss |
| `value_loss` | MSE between predicted and actual returns |
| `policy_entropy` | Policy distribution entropy |
| `approx_kl` | Approximate KL divergence between old and new policy |
| `clip_fraction` | Fraction of ratios outside clip range |
| `explained_variance` | 1 - Var(y-V)/Var(y) for value function |
| `actor_grad_norm` | L2 norm of actor gradients (pre-clip) |
| `critic_grad_norm` | L2 norm of critic gradients (pre-clip) |
| `learning_rate` | Current learning rate (after schedule) |
| `sps_total` | Total steps per second (rollout + update) |

SAC additionally logs: `q1_loss`, `q2_loss`, `alpha_loss`, `alpha_value`, `mean_q_value`, `target_q_value`, `action_log_likelihood`.

TD3 additionally logs: `q1_loss`, `q2_loss`, `twin_q_diff`, `mean_q1_value`, `target_q_mean`, `clipped_target_noise_norm`, `exploration_noise_std`.

## Configuration

All hyperparameters are defined in YAML. See `configs/rl.yaml` for the full schema with comments.

Key fields per algorithm:

```yaml
ppo:
  epochs: 200
  steps_per_epoch: 512
  learning_rate: 0.003
  lr_schedule: constant    # constant | linear | cosine
  max_grad_norm: 0.5
  eval_interval: 10
  target_return: null      # set to enable early stopping
  patience: 3

sac:
  total_steps: 10000
  batch_size: 64
  learnable_alpha: true
  alpha_lr: 0.0003
  target_entropy: null     # defaults to -act_dim
  max_grad_norm_actor: 1.0
  max_grad_norm_critic: 1.0

td3:
  total_steps: 10000
  policy_delay: 2
  policy_noise: 0.2
  noise_clip: 0.5
  exploration_noise: 0.1
```

## Testing

```bash
pytest tests/ -v
```

Tests cover: environments (shapes, termination, truncation, horizon), replay buffer, soft update, config loading/roundtrip, FPS tracker, metrics logger, gradient helpers, early stopper, network outputs, and training smoke tests for all three algorithms.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.11+
- MLX (installed automatically with `pip install -e .`)
