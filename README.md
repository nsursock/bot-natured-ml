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
- **Vectorized environments** — native MLX vectorized envs with per-env auto-reset, independent RNG, and no Python-loop overhead. PPO uses 64 parallel envs; SAC/TD3 use 64 parallel envs with replay buffer.
- **Configurable update-to-data ratio** — SAC/TD3 `gradient_steps` field decouples gradient updates from `n_envs`. Default (`null`) maintains 1:1 UTD (fastest wall-clock at n_envs=64). Set to `1` for standard vectorized off-policy (1:N UTD) — SPS scales linearly with n_envs instead of flatlining.
- **mx.compile acceleration** — SAC and TD3 update paths compiled with `mx.compile` for 1.7-2.0x speedup. PPO rollout-bound, so compile is disabled by default.
- **YAML-driven config** — all hyperparameters configurable via `configs/rl.yaml` or overridden per-run.
- **Rich metrics** — 12+ diagnostic metrics per algorithm (policy loss, value loss, entropy, KL, clip fraction, explained variance, grad norms, SPS, Q-losses, alpha, twin-Q diff, etc.) logged to JSONL.
- **Early stopping** — target-based (env solved) and plateau-based early stopping, configurable per algorithm.
- **Multi-seed benchmarking** — `--seeds` CLI option runs all algorithms across multiple seeds with aggregate statistics.
- **Solve sweep** — `benches/solve.py` sweeps `n_envs` and reports steps-to-solve (sample efficiency) and time-to-solve (wall clock) at each scale, answering "does it still learn as I scale parallelism, and does it get faster or slower?"
- **PPO stability** — orthogonal weight initialization, minibatching, value loss clipping, and per-minibatch advantage normalization, matching CleanRL/PureJaxRL reference implementations.

## Installation

```bash
# Requires Python 3.11+ and Apple Silicon (M1/M2/M3/M4)
pip install -e .
```

Dependencies: `mlx>=0.32`, `pyyaml>=6.0`

## Quick Start

### Run the benchmark suite

```bash
# Solve benchmark — verifies PPO/SAC/TD3 solve their canonical envs
python -m benches.solve -c configs/rl_solve.yaml -n 64

# Sweep n_envs — does it still solve as parallelism scales?
# Reports steps-to-solve (sample efficiency) and time-to-solve (wall clock).
python -m benches.solve -c configs/rl_solve.yaml -n 1 8 64 256 1024

# Doubling sweep with multi-seed for statistical reliability
python -m benches.solve -c configs/rl_solve.yaml --min-envs 1 --max-envs 1024 -s 42 123 7

# Sweep with gradient_steps=1 and compiled updates (SAC/TD3)
python -m benches.solve -c configs/rl_solve.yaml -n 64 256 --gradient-steps 1 --compile

# Smoke run — tiny budgets for fast CI (no target stopping)
python -m benches.solve --smoke

# Logs auto-written to logs/solve_<timestamp>/
```

### Run the scale benchmark

Sweeps `n_envs` (doubling each step) and measures env throughput, training
throughput, peak memory (MLX + RSS), and CPU/GPU die temperature (`smctemp`).

```bash
# Sweep 1 → 512 envs, all algorithms
python -m benches.scale --min-envs 1 --max-envs 512

# Limit to 7 doublings from min, specific algorithms
python -m benches.scale --min-envs 1 --doublings 7 --algos ppo sac

# Custom env-step count for env-only throughput
python -m benches.scale --min-envs 1 --max-envs 256 --env-steps 20000

# SAC/TD3 with gradient_steps=1 (scales with n_envs) and compiled updates
python -m benches.scale --min-envs 64 --max-envs 4096 --algos sac td3 --gradient-steps 1 --compile

# Logs auto-written to logs/scale_<timestamp>/
```

### Train a single algorithm

```python
from bot_natured_ml.reinforcement import train_ppo_vectorized, train_sac_vectorized, train_td3_vectorized

# PPO on CartPole (vectorized, 64 envs)
model, metrics = train_ppo_vectorized(
    epochs=800, steps_per_epoch=8192, n_envs=64, learning_rate=0.0002, seed=42
)

# SAC on Pendulum (vectorized, 64 envs, compiled updates)
actor, metrics = train_sac_vectorized(
    total_steps=30000, n_envs=64, compile_updates=True, seed=42
)

# TD3 on Pendulum (vectorized, 64 envs, compiled updates)
actor, metrics = train_td3_vectorized(
    total_steps=30000, n_envs=64, compile_updates=True, seed=42
)
```

### Use the config system

```python
from bot_natured_ml.reinforcement import RLConfig

# Load from YAML
cfg = RLConfig.from_yaml("configs/rl_solve.yaml")

# Override specific fields
cfg.ppo.epochs = 500
cfg.sac.total_steps = 20000

# Train with config (vectorized)
from bot_natured_ml.reinforcement import train_ppo_vectorized
model, metrics = train_ppo_vectorized(cfg.ppo)
```

## Benchmark Results

3 seeds (42, 123, 7) with `configs/rl_solve.yaml`:

| Algorithm | Environment | Solved | Best Eval (mean) | Time (mean) |
|-----------|-------------|--------|------------------|-------------|
| PPO | CartPole | 3/3 | 500.0 | ~68s |
| SAC | Pendulum | 3/3 | -125.5 | ~21s |
| TD3 | Pendulum | 3/3 | -137.1 | ~16s |

All algorithms solve their canonical environments reliably across seeds. PPO uses 64 parallel envs with 128 steps/env (8192 steps/epoch) for GAE quality. SAC/TD3 use 64 parallel envs with `mx.compile` for 1.7-2.0x update speedup.

## Project Structure

```
bot_natured_ml/
├── benches/
│   ├── solve.py           # Correctness benchmark — verifies algos solve their envs
│   └── scale.py           # Scale benchmark — n_envs sweep, throughput/memory/temp
├── configs/
│   ├── rl.yaml            # Default hyperparameters
│   └── rl_solve.yaml      # Tuned config for solving each env
├── src/bot_natured_ml/
│   └── reinforcement/
│       ├── algos/
│       │   ├── ppo.py     # Proximal Policy Optimization (vectorized)
│       │   ├── sac.py     # Soft Actor-Critic (vectorized)
│       │   └── td3.py     # Twin Delayed DDPG (vectorized)
│       ├── envs/
│       │   ├── cartpole_vector.py
│       │   └── pendulum_vector.py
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
| `value_loss` | Clipped value loss (max of clipped/unclipped MSE) |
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
  epochs: 800
  steps_per_epoch: 8192      # total across all envs
  n_envs: 64                 # parallel envs (steps_per_env = steps_per_epoch / n_envs)
  sgd_epochs: 4
  num_minibatches: 4         # 16 gradient steps per rollout
  learning_rate: 0.0002
  lr_schedule: linear
  max_grad_norm: 0.5
  compile_updates: false     # rollout-bound, no benefit
  eval_interval: 20
  target_return: 475

sac:
  total_steps: 30000
  batch_size: 64
  n_envs: 64
  compile_updates: true      # 2.0x update speedup
  gradient_steps: null       # null=1:1 UTD (default); 1=scales SPS with n_envs
  learnable_alpha: true
  alpha_lr: 0.0003
  target_entropy: null       # defaults to -act_dim
  max_grad_norm_actor: 1.0
  max_grad_norm_critic: 1.0

td3:
  total_steps: 30000
  batch_size: 64
  n_envs: 64
  compile_updates: true      # 1.7x update speedup
  gradient_steps: null       # null=1:1 UTD (default); 1=scales SPS with n_envs
  policy_delay: 2
  policy_noise: 0.2
  noise_clip: 0.5
  exploration_noise: 0.1
```

## Testing

```bash
pytest tests/ -v
```

Tests cover: environments (shapes, termination, truncation, horizon), replay buffer, soft update, config loading/roundtrip, FPS tracker, metrics logger, gradient helpers, early stopper, network outputs, vectorized training smoke tests across n_envs ∈ {1, 2, 8, 64}, compiled update paths, and training smoke tests for all three algorithms.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.11+
- MLX (installed automatically with `pip install -e .`)
