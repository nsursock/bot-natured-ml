"""Pure MLX continuous inverted pendulum environment."""

from typing import Tuple

import mlx.core as mx


class PendulumEnv:
    """Pure MLX continuous inverted pendulum environment.

    Pendulum never truly terminates — it only truncates at ``max_steps``.
    The ``step`` method returns ``(obs, next_state, reward, terminated, truncated)``
    so callers can distinguish the two for correct bootstrapping: only
    ``terminated`` should zero the bootstrap term in TD targets.

    Parameters
    ----------
    max_steps : int
        Episode horizon (truncation). Set to 0 for no horizon.
    """

    def __init__(self, max_steps: int = 200):
        self.max_speed = 8.0
        self.max_torque = 2.0
        self.dt = 0.05
        self.g = 10.0
        self.m = 1.0
        self.l = 1.0
        self.max_steps = max_steps
        self._step_count = 0

    def reset(self) -> Tuple[mx.array, mx.array]:
        self._step_count = 0
        th = mx.random.uniform(low=-3.14159265, high=3.14159265, shape=(1,))
        thdot = mx.random.uniform(low=-1.0, high=1.0, shape=(1,))
        state = mx.concatenate([th, thdot])
        return self._get_obs(state), state

    def step(self, state: mx.array, action: mx.array) -> Tuple[mx.array, mx.array, float, bool, bool]:
        """Returns (obs, next_state, reward, terminated, truncated)."""
        self._step_count += 1
        th, thdot = state[0], state[1]
        u = mx.clip(action, -self.max_torque, self.max_torque)[0]

        # Cost function computation
        th_norm = mx.remainder(th + 3.14159265, 2 * 3.14159265) - 3.14159265
        costs = th_norm ** 2 + 0.1 * (thdot ** 2) + 0.001 * (u ** 2)

        newthdot = thdot + (3 * self.g / (2 * self.l) * mx.sin(th) + 3.0 / (self.m * self.l ** 2) * u) * self.dt
        newthdot = mx.clip(newthdot, -self.max_speed, self.max_speed)
        newth = th + newthdot * self.dt

        next_state = mx.stack([newth, newthdot])
        terminated = False  # Pendulum never terminates naturally
        truncated = (self.max_steps > 0) and (self._step_count >= self.max_steps)
        return self._get_obs(next_state), next_state, float(-costs.item()), terminated, truncated

    def _get_obs(self, state: mx.array) -> mx.array:
        return mx.array([mx.cos(state[0]), mx.sin(state[0]), state[1]])
