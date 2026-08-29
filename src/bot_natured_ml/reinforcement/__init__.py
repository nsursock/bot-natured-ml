"""Reinforcement learning on Apple MLX.

Subpackages:
    envs:  Pure-MLX environments (CartPole, Pendulum).
    algos: RL algorithms (PPO, SAC, TD3).

Shared utilities (replay buffer, target-network soft updates, FPS tracking,
metrics logging, gradient helpers, YAML config) live in
``bot_natured_ml.reinforcement.common`` and ``...config``.
"""

from .common import (
    EarlyStopper,
    FPSTracker,
    MetricsLogger,
    ReplayBuffer,
    clip_grad_norm,
    explained_variance,
    grad_norm,
    soft_update,
    sub_grad_norm,
)
from .config import PPOConfig, RLConfig, SACConfig, TD3Config
from .envs import CartPoleEnv, PendulumEnv
from .algos import (
    ActorCritic,
    SACActor,
    SACCritic,
    TD3Actor,
    TD3Critic,
    train_ppo,
    train_sac,
    train_td3,
)
from .benchmark import run_benchmarks

__all__ = [
    # Common
    "ReplayBuffer",
    "soft_update",
    "FPSTracker",
    "MetricsLogger",
    "EarlyStopper",
    "clip_grad_norm",
    "explained_variance",
    "grad_norm",
    "sub_grad_norm",
    # Config
    "PPOConfig",
    "SACConfig",
    "TD3Config",
    "RLConfig",
    # Envs
    "CartPoleEnv",
    "PendulumEnv",
    # Algos
    "ActorCritic",
    "SACActor",
    "SACCritic",
    "TD3Actor",
    "TD3Critic",
    "train_ppo",
    "train_sac",
    "train_td3",
    "run_benchmarks",
]
