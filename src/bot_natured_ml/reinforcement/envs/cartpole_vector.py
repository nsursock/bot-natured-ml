"""Native batched CartPole environment for vectorized RL.

State shape: ``(n_envs, 4)``. All physics computed in parallel via MLX
batched ops. Per-env termination, truncation, and auto-reset via
``mx.where`` masking — no Python control flow in the hot path.

Semantics match :class:`CartPoleEnv` at ``n_envs=1``.
"""

from typing import Tuple

import mlx.core as mx


class CartPoleVectorEnv:
    """Native batched CartPole with ``(n_envs, 4)`` state tensors.

    Parameters
    ----------
    n_envs : int
        Number of parallel environments.
    max_steps : int
        Episode horizon (truncation). 0 = no horizon.
    """

    def __init__(self, n_envs: int, max_steps: int = 500):
        self.n_envs = n_envs
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = 1.1
        self.length = 0.5
        self.polemass_length = 0.05
        self.force_mag = 10.0
        self.tau = 0.02
        self.x_threshold = 2.4
        self.theta_threshold_radians = 12 * 2 * 3.141592653589793 / 360
        self.max_steps = max_steps
        self._step_counts = mx.zeros((n_envs,), dtype=mx.int32)

    def reset(self) -> mx.array:
        """Reset all envs. Returns ``(n_envs, 4)`` state."""
        self._step_counts = mx.zeros((self.n_envs,), dtype=mx.int32)
        return mx.random.uniform(
            low=-0.05, high=0.05, shape=(self.n_envs, 4)
        )

    def step(
        self, state: mx.array, action: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Batched step.

        Parameters
        ----------
        state : ``(n_envs, 4)``
        action : ``(n_envs,)`` int array (0 or 1)

        Returns
        -------
        next_state : ``(n_envs, 4)`` — auto-reset for done envs
        reward : ``(n_envs,)`` float
        terminated : ``(n_envs,)`` bool
        truncated : ``(n_envs,)`` bool
        pre_reset_state : ``(n_envs, 4)`` — state before auto-reset
            (same as next_state for non-done envs; the truncated/terminated
            state for done envs). Callers use this to compute V(s_truncated)
            for correct GAE bootstrapping.
        """
        x = state[:, 0]
        x_dot = state[:, 1]
        theta = state[:, 2]
        theta_dot = state[:, 3]

        force = mx.where(
            action == 1, self.force_mag, -self.force_mag
        )

        costheta = mx.cos(theta)
        sintheta = mx.sin(theta)

        temp = (
            force + self.polemass_length * (theta_dot ** 2) * sintheta
        ) / self.total_mass
        thetaacc = (
            self.gravity * sintheta - costheta * temp
        ) / (
            self.length * (
                4.0 / 3.0 - self.masspole * (costheta ** 2) / self.total_mass
            )
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        next_state = mx.stack([x, x_dot, theta, theta_dot], axis=-1)

        terminated = (
            (x < -self.x_threshold)
            | (x > self.x_threshold)
            | (theta < -self.theta_threshold_radians)
            | (theta > self.theta_threshold_radians)
        )
        # Truncation: per-env step count >= max_steps
        self._step_counts = self._step_counts + 1
        if self.max_steps > 0:
            truncated = self._step_counts >= self.max_steps
        else:
            truncated = mx.zeros((self.n_envs,), dtype=mx.bool_)

        done = terminated | truncated
        # Reward: 1.0 for alive, 0.0 for terminated
        reward = mx.where(terminated, 0.0, 1.0)

        # Save pre-reset state for V(s_truncated) computation
        pre_reset_state = next_state

        # Auto-reset done envs: generate fresh reset states and mask
        reset_states = mx.random.uniform(
            low=-0.05, high=0.05, shape=(self.n_envs, 4)
        )
        next_state = mx.where(done[:, None], reset_states, next_state)
        # Reset step counts for done envs
        self._step_counts = mx.where(done, 0, self._step_counts)

        return next_state, reward, terminated, truncated, pre_reset_state
