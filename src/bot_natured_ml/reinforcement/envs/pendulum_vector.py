"""Native batched Pendulum environment for vectorized RL.

State shape: ``(n_envs, 2)`` (theta, theta_dot). Obs shape: ``(n_envs, 3)``
(cos, sin, theta_dot). All physics computed in parallel via MLX batched
ops. Per-env truncation and auto-reset via ``mx.where`` masking.

Pendulum never terminates — only truncates at ``max_steps``.

Semantics match :class:`PendulumEnv` at ``n_envs=1``.
"""

from typing import Tuple

import mlx.core as mx


class PendulumVectorEnv:
    """Native batched Pendulum with ``(n_envs, 2)`` state tensors.

    Parameters
    ----------
    n_envs : int
        Number of parallel environments.
    max_steps : int
        Episode horizon (truncation). 0 = no horizon.
    """

    def __init__(self, n_envs: int, max_steps: int = 200):
        self.n_envs = n_envs
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.max_steps = max_steps
        self._step_counts = mx.zeros((n_envs,), dtype=mx.int32)

    def _get_obs(self, state: mx.array) -> mx.array:
        """State ``(n_envs, 2)`` -> obs ``(n_envs, 3)``."""
        return mx.stack(
            [mx.cos(state[:, 0]), mx.sin(state[:, 0]), state[:, 1]], axis=-1
        )

    def reset(self) -> Tuple[mx.array, mx.array]:
        """Reset all envs.

        Returns
        -------
        obs : ``(n_envs, 3)``
        state : ``(n_envs, 2)``
        """
        self._step_counts = mx.zeros((self.n_envs,), dtype=mx.int32)
        th = mx.random.uniform(
            low=-3.14159265, high=3.14159265, shape=(self.n_envs, 1)
        )
        thdot = mx.random.uniform(
            low=-1.0, high=1.0, shape=(self.n_envs, 1)
        )
        state = mx.concatenate([th, thdot], axis=-1)
        return self._get_obs(state), state

    def step(
        self, state: mx.array, action: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Batched step.

        Parameters
        ----------
        state : ``(n_envs, 2)``
        action : ``(n_envs, 1)`` float (torque)

        Returns
        -------
        next_obs : ``(n_envs, 3)``
        next_state : ``(n_envs, 2)`` — auto-reset for truncated envs
        reward : ``(n_envs,)`` float
        terminated : ``(n_envs,)`` bool (always False for Pendulum)
        truncated : ``(n_envs,)`` bool
        pre_reset_state : ``(n_envs, 2)`` — state before auto-reset
            (same as next_state for non-done envs; the truncated state for
            done envs). Callers use this to compute V(s_truncated).
        """
        th = state[:, 0]
        thdot = state[:, 1]
        u = mx.clip(action[:, 0], -self.max_torque, self.max_torque)

        # Cost: theta_norm^2 + 0.1 * thdot^2 + 0.001 * u^2
        th_norm = mx.remainder(th + 3.14159265, 2 * 3.14159265) - 3.14159265
        costs = th_norm ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)
        reward = -costs

        # Dynamics
        newthdot = thdot + (
            3 * self.g / (2 * self.l) * mx.sin(th)
            + 3.0 / (self.m * self.l ** 2) * u
        ) * self.dt
        newthdot = mx.clip(newthdot, -self.max_speed, self.max_speed)
        newth = th + newthdot * self.dt

        next_state = mx.stack([newth, newthdot], axis=-1)

        # Pendulum never terminates
        terminated = mx.zeros((self.n_envs,), dtype=mx.bool_)

        # Truncation: per-env step count >= max_steps
        self._step_counts = self._step_counts + 1
        if self.max_steps > 0:
            truncated = self._step_counts >= self.max_steps
        else:
            truncated = mx.zeros((self.n_envs,), dtype=mx.bool_)

        done = terminated | truncated  # = truncated for Pendulum

        # Save pre-reset state for V(s_truncated) computation
        pre_reset_state = next_state

        # Auto-reset done envs
        reset_th = mx.random.uniform(
            low=-3.14159265, high=3.14159265, shape=(self.n_envs, 1)
        )
        reset_thdot = mx.random.uniform(
            low=-1.0, high=1.0, shape=(self.n_envs, 1)
        )
        reset_state = mx.concatenate([reset_th, reset_thdot], axis=-1)
        next_state = mx.where(done[:, None], reset_state, next_state)
        self._step_counts = mx.where(done, 0, self._step_counts)

        next_obs = self._get_obs(next_state)
        return next_obs, next_state, reward, terminated, truncated, pre_reset_state
