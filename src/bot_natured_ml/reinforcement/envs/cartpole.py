"""Pure MLX CartPole environment for discrete control."""

from typing import Tuple

import mlx.core as mx


class CartPoleEnv:
    """Pure MLX CartPole environment for discrete control.

    CartPole can both terminate (pole falls / cart out of bounds) and truncate
    (at ``max_steps``). The ``step`` method returns
    ``(next_state, reward, terminated, truncated)`` so callers can distinguish
    the two for correct bootstrapping: only ``terminated`` should zero the
    bootstrap term in TD targets / GAE.

    Parameters
    ----------
    max_steps : int
        Episode horizon (truncation). Set to 0 for no horizon.
    """

    def __init__(self, max_steps: int = 500):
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
        self._step_count = 0

    def reset(self) -> mx.array:
        self._step_count = 0
        return mx.random.uniform(low=-0.05, high=0.05, shape=(4,))

    def step(self, state: mx.array, action: int) -> Tuple[mx.array, float, bool, bool]:
        """Returns (next_state, reward, terminated, truncated)."""
        self._step_count += 1
        x, x_dot, theta, theta_dot = state[0], state[1], state[2], state[3]
        force = mx.where(action == 1, self.force_mag, -self.force_mag)

        costheta = mx.cos(theta)
        sintheta = mx.sin(theta)

        temp = (force + self.polemass_length * (theta_dot ** 2) * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * (costheta ** 2) / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc

        next_state = mx.stack([x, x_dot, theta, theta_dot])

        terminated = bool(
            (
                (x < -self.x_threshold)
                | (x > self.x_threshold)
                | (theta < -self.theta_threshold_radians)
                | (theta > self.theta_threshold_radians)
            ).item()
        )
        truncated = (self.max_steps > 0) and (self._step_count >= self.max_steps)
        reward = 0.0 if terminated else 1.0
        return next_state, reward, terminated, truncated
