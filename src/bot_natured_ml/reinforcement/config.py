"""YAML-driven configuration for the RL suite.

Each algorithm has a dataclass capturing every hyperparameter, including
evaluation, gradient clipping, LR scheduling, and metrics logging settings.
Configs can be constructed in code, loaded from a YAML file, or merged from
a partial dict (e.g. to override just one field on top of the defaults).

Example::

    from bot_natured_ml.reinforcement.config import RLConfig
    cfg = RLConfig.from_yaml("configs/rl.yaml")
    cfg.ppo.epochs = 500          # override a single field
    train_ppo(cfg.ppo)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional

import yaml


# ------------------------------------------------------------------------------
# Per-algorithm configs
# ------------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Hyperparameters for PPO (discrete control, CartPole)."""

    # Training
    epochs: int = 200
    steps_per_epoch: int = 512  # total across all envs (divided by n_envs per env)
    sgd_epochs: int = 4
    num_minibatches: int = 4  # rollout batch split into this many minibatches per SGD epoch
    learning_rate: float = 3e-3
    clip_eps: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    obs_dim: int = 4
    num_actions: int = 2
    hidden_dim: int = 64
    seed: Optional[int] = None
    n_envs: int = 1  # 1 = scalar env (backward compat); >1 = vectorized

    # LR schedule: "constant", "linear", or "cosine"
    lr_schedule: str = "constant"

    # JIT compile loss/gradient functions for faster updates
    compile_updates: bool = False

    # Gradient clipping (0 = no clipping)
    max_grad_norm: float = 0.5

    # Entropy bonus coefficient (0 = no entropy bonus)
    ent_coef: float = 0.01

    # Evaluation
    eval_interval: int = 10       # eval every N epochs
    eval_episodes: int = 5
    max_steps: int = 500          # CartPole episode horizon

    # Early stopping (target OR plateau)
    target_return: Optional[float] = None  # None = plateau only
    target_patience: int = 3      # consecutive evals meeting target
    plateau_patience: int = 10    # consecutive evals without improvement
    min_delta: float = 5.0        # min improvement to reset plateau (CartPole scale)

    # Logging
    log_path: Optional[str] = None  # JSONL metrics log path


@dataclass
class SACConfig:
    """Hyperparameters for SAC (continuous control, Pendulum)."""

    # Training
    total_steps: int = 10_000
    batch_size: int = 64
    alpha: float = 0.2            # initial alpha (used if learnable_alpha=False)
    learning_rate: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    capacity: int = 50_000
    obs_dim: int = 3
    act_dim: int = 1
    hidden_dim: int = 64
    max_action: float = 2.0
    warmup_steps: int = 1000
    log_interval: int = 2000
    seed: Optional[int] = None
    n_envs: int = 1  # 1 = scalar env (backward compat); >1 = vectorized

    # Gradient updates per iteration. None = n_envs (1:1 UTD ratio, original
    # behavior). Set to 1 for standard vectorized off-policy (1 update per
    # N env steps collected) — this decouples update count from n_envs so
    # total SPS scales with parallelism instead of being update-bound.
    gradient_steps: Optional[int] = None

    # JIT compile loss/gradient functions for faster updates
    compile_updates: bool = False

    # Learnable entropy temperature
    learnable_alpha: bool = True
    alpha_lr: float = 3e-4
    target_entropy: Optional[float] = None  # defaults to -act_dim

    # Gradient clipping (0 = no clipping)
    max_grad_norm_actor: float = 1.0
    max_grad_norm_critic: float = 1.0

    # Evaluation
    eval_interval: int = 1000     # eval every N env steps
    eval_episodes: int = 5
    max_steps: int = 200          # Pendulum episode horizon

    # Early stopping (target OR plateau)
    target_return: Optional[float] = None
    target_patience: int = 3
    plateau_patience: int = 10
    min_delta: float = 10.0       # min improvement (Pendulum scale: -1500 to 0)

    # Logging
    log_path: Optional[str] = None


@dataclass
class TD3Config:
    """Hyperparameters for TD3 (continuous control, Pendulum)."""

    # Training
    total_steps: int = 10_000
    batch_size: int = 64
    policy_delay: int = 2
    learning_rate: float = 1e-3
    gamma: float = 0.99
    tau: float = 0.005
    capacity: int = 50_000
    obs_dim: int = 3
    act_dim: int = 1
    hidden_dim: int = 64
    max_action: float = 2.0
    warmup_steps: int = 1000
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    log_interval: int = 2000
    seed: Optional[int] = None
    n_envs: int = 1  # 1 = scalar env (backward compat); >1 = vectorized

    # Gradient updates per iteration. None = n_envs (1:1 UTD ratio, original
    # behavior). Set to 1 for standard vectorized off-policy (1 update per
    # N env steps collected) — this decouples update count from n_envs so
    # total SPS scales with parallelism instead of being update-bound.
    gradient_steps: Optional[int] = None

    # JIT compile loss/gradient functions for faster updates
    compile_updates: bool = False

    # Gradient clipping (0 = no clipping)
    max_grad_norm_actor: float = 1.0
    max_grad_norm_critic: float = 1.0

    # Evaluation
    eval_interval: int = 1000     # eval every N env steps
    eval_episodes: int = 5
    max_steps: int = 200          # Pendulum episode horizon

    # Early stopping (target OR plateau)
    target_return: Optional[float] = None
    target_patience: int = 3
    plateau_patience: int = 10
    min_delta: float = 10.0       # min improvement (Pendulum scale: -1500 to 0)

    # Logging
    log_path: Optional[str] = None


@dataclass
class RLConfig:
    """Top-level config aggregating all algorithms."""

    ppo: PPOConfig = field(default_factory=PPOConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    td3: TD3Config = field(default_factory=TD3Config)

    # --- Construction helpers ---

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RLConfig":
        """Build an RLConfig from a (possibly partial) nested dict.

        Missing keys fall back to dataclass defaults, so a partial override like
        ``{"ppo": {"epochs": 500}}`` works correctly.
        """
        return cls(
            ppo=PPOConfig(**data.get("ppo", {})),
            sac=SACConfig(**data.get("sac", {})),
            td3=TD3Config(**data.get("td3", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RLConfig":
        """Load an RLConfig from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the config to a nested dict (suitable for YAML dump)."""
        return {
            "ppo": _dataclass_to_dict(self.ppo),
            "sac": _dataclass_to_dict(self.sac),
            "td3": _dataclass_to_dict(self.td3),
        }

    def to_yaml(self, path: str | Path) -> None:
        """Write the config to a YAML file."""
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def override(self, **kwargs: Any) -> "RLConfig":
        """Return a copy with top-level fields overridden (e.g. ``ppo=...``)."""
        return replace(self, **kwargs)


# ------------------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------------------

def _dataclass_to_dict(obj: Any) -> dict[str, Any]:
    """Recursively convert a dataclass instance to a plain dict."""
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _dataclass_to_dict(getattr(obj, f.name)) for f in fields(obj)}
    return obj


# ------------------------------------------------------------------------------
# Default config path
# ------------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent.parent.parent / "configs" / "rl.yaml"
