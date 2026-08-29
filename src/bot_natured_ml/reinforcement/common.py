"""Shared MLX infrastructure: replay buffer, target-network utilities,
performance tracking, metrics logging, gradient helpers, and early stopping.
"""

import json
import time
from pathlib import Path
from typing import Any, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


# ==============================================================================
# Replay Buffer
# ==============================================================================

class ReplayBuffer:
    """Replay buffer backed by Python lists of MLX arrays.

    MLX arrays are immutable, so we store transitions in plain Python lists and
    only materialize batched MLX arrays on ``sample``. This keeps the hot loop
    allocation-light while remaining fully MLX-native on the GPU side.
    """

    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 100_000):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.obs: list = [None] * capacity
        self.next_obs: list = [None] * capacity
        self.actions: list = [None] * capacity
        self.rewards: list = [None] * capacity
        self.dones: list = [None] * capacity

    def add(self, obs: mx.array, action: mx.array, reward: float, next_obs: mx.array, done: bool):
        idx = self.ptr
        self.obs[idx] = obs
        self.actions[idx] = action
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = next_obs
        self.dones[idx] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_batch(
        self,
        obs: mx.array,
        action: mx.array,
        reward: mx.array,
        next_obs: mx.array,
        done: mx.array,
    ):
        """Insert N transitions in a single batched write.

        Parameters
        ----------
        obs : ``(N, obs_dim)``
        action : ``(N, act_dim)``
        reward : ``(N,)`` float
        next_obs : ``(N, obs_dim)`` — pre-reset state for truncated envs
        done : ``(N,)`` bool/float — terminated only (not truncated)

        Handles ring-buffer wraparound: if ``ptr + N > capacity``, the write
        splits across the end and beginning of the buffer.
        """
        n = obs.shape[0]
        reward_list = reward.tolist() if isinstance(reward, mx.array) else list(reward)
        done_list = done.tolist() if isinstance(done, mx.array) else list(done)

        for i in range(n):
            idx = (self.ptr + i) % self.capacity
            self.obs[idx] = obs[i]
            self.actions[idx] = action[i]
            self.rewards[idx] = float(reward_list[i])
            self.next_obs[idx] = next_obs[i]
            self.dones[idx] = float(done_list[i])

        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        indices = mx.random.randint(0, self.size, shape=(batch_size,))
        idx_list = indices.tolist()

        obs = mx.stack([self.obs[i] for i in idx_list])
        actions = mx.stack([self.actions[i] for i in idx_list])
        rewards = mx.array([[self.rewards[i]] for i in idx_list])
        next_obs = mx.stack([self.next_obs[i] for i in idx_list])
        dones = mx.array([[self.dones[i]] for i in idx_list])
        return obs, actions, rewards, next_obs, dones


# ==============================================================================
# Target Network Updates
# ==============================================================================

def soft_update(target_model: nn.Module, source_model: nn.Module, tau: float):
    """Polyak soft update: target = tau * source + (1 - tau) * target."""

    def _update_nested(t_params, s_params):
        if isinstance(t_params, dict):
            return {k: _update_nested(t_params[k], s_params[k]) for k in t_params}
        return tau * s_params + (1.0 - tau) * t_params

    updated_params = _update_nested(target_model.parameters(), source_model.parameters())
    target_model.update(updated_params)


# ==============================================================================
# FPS / SPS Tracker
# ==============================================================================

class FPSTracker:
    """Tracks steps-per-second for rollout, update, and total phases.

    Because MLX uses lazy evaluation, ``mx.eval`` is called at section
    boundaries to force graph execution before measuring wall-clock time,
    ensuring accurate timings.
    """

    def __init__(self):
        self._start = time.perf_counter()
        self._rollout_env_steps = 0
        self._rollout_time = 0.0
        self._update_grad_steps = 0
        self._update_time = 0.0
        self._section_start: Optional[float] = None
        self._section_type: Optional[str] = None

    def begin(self, section: str, *tensors_to_eval):
        """Begin timing a section. Forces eval of prior work."""
        if tensors_to_eval:
            mx.eval(*tensors_to_eval)
        self._section_start = time.perf_counter()
        self._section_type = section

    def end(self, section: str, n_steps: int, *tensors_to_eval):
        """End timing a section and accumulate steps + time."""
        if tensors_to_eval:
            mx.eval(*tensors_to_eval)
        if self._section_start is None:
            return
        elapsed = time.perf_counter() - self._section_start
        if section == "rollout":
            self._rollout_env_steps += n_steps
            self._rollout_time += elapsed
        elif section == "update":
            self._update_grad_steps += n_steps
            self._update_time += elapsed
        self._section_start = None
        self._section_type = None

    @property
    def sps_total(self) -> float:
        """Total env steps / total wall-clock time (rollouts + updates + overhead)."""
        total_time = time.perf_counter() - self._start
        return self._rollout_env_steps / total_time if total_time > 0 else 0.0

    @property
    def sps_rollout(self) -> float:
        """Env steps collected per second during rollout phases."""
        return self._rollout_env_steps / self._rollout_time if self._rollout_time > 0 else 0.0

    @property
    def sps_update(self) -> float:
        """Gradient update steps processed per second during update phases."""
        return self._update_grad_steps / self._update_time if self._update_time > 0 else 0.0

    def metrics(self) -> dict:
        """Return a dict with all three SPS values."""
        return {
            "sps_total": self.sps_total,
            "sps_rollout": self.sps_rollout,
            "sps_update": self.sps_update,
        }


# ==============================================================================
# Metrics Logger
# ==============================================================================

class MetricsLogger:
    """Accumulates metric records and optionally writes them to a JSONL file.

    Each call to ``log(metrics_dict)`` appends to an in-memory history list
    and, if a path was provided, writes one JSON line per record.
    """

    def __init__(self, jsonl_path: str | Path | None = None):
        self.history: list[dict] = []
        self._jsonl_path = Path(jsonl_path) if jsonl_path else None
        self._file = None
        if self._jsonl_path:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._jsonl_path, "a")

    def log(self, metrics: dict):
        """Record a metrics dict."""
        self.history.append(metrics)
        if self._file:
            self._file.write(json.dumps(metrics, default=str) + "\n")
            self._file.flush()

    def close(self):
        if self._file:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


# ==============================================================================
# Gradient Helpers
# ==============================================================================

def _flatten_leaves(tree: Any) -> list:
    """Flatten a nested dict of arrays into a flat list."""
    arrays = []
    if isinstance(tree, dict):
        for v in tree.values():
            arrays.extend(_flatten_leaves(v))
    else:
        arrays.append(tree)
    return arrays


def _tree_map(fn, tree: Any) -> Any:
    """Apply ``fn`` to each leaf in a nested dict."""
    if isinstance(tree, dict):
        return {k: _tree_map(fn, v) for k, v in tree.items()}
    return fn(tree)


def grad_norm(params: Any) -> mx.array:
    """Compute the L2 norm of all arrays in a nested parameter dict."""
    arrays = _flatten_leaves(params)
    if not arrays:
        return mx.array(0.0)
    return mx.sqrt(sum(mx.sum(a ** 2) for a in arrays))


def sub_grad_norm(grads: dict, key: str) -> mx.array:
    """Compute grad norm for a subtree (e.g. ``"actor"`` or ``"critic"``)."""
    if key in grads:
        return grad_norm(grads[key])
    return mx.array(0.0)


def clip_grad_norm(grads: Any, max_norm: float) -> Tuple[Any, mx.array]:
    """Clip gradient norm to ``max_norm``.

    Returns ``(clipped_grads, original_norm)``. If ``max_norm`` is 0 or
    negative, no clipping is applied.
    """
    if max_norm <= 0:
        return grads, grad_norm(grads)
    norm = grad_norm(grads)
    scale = mx.minimum(1.0, max_norm / (norm + 1e-6))
    clipped = _tree_map(lambda g: g * scale, grads)
    return clipped, norm


def explained_variance(y_true: mx.array, y_pred: mx.array) -> mx.array:
    """1 - Var(y_true - y_pred) / Var(y_true).

    Values close to 1.0 indicate good predictions; values < 0 mean the
    predictor is worse than the mean of the targets.
    """
    var_diff = mx.var(y_true - y_pred)
    var_y = mx.var(y_true)
    return 1.0 - var_diff / (var_y + 1e-8)


# ==============================================================================
# Early Stopping
# ==============================================================================

class EarlyStopper:
    """Target-or-plateau early stopping for RL training.

    Stops training if either:
    - ``eval_return >= target_return`` for ``target_patience`` consecutive
      evals, OR
    - ``eval_return`` hasn't improved by at least ``min_delta`` over the best
      seen value for ``plateau_patience`` consecutive evals (plateau).

    The two patience counters are independent so that disabling plateau
    detection (setting ``plateau_patience`` very high) does not also disable
    target-based stopping.

    Parameters
    ----------
    target_return : float | None
        Eval return threshold that indicates "solved". ``None`` disables
        target-based stopping (plateau only).
    target_patience : int
        Number of consecutive evals meeting the target before stopping.
    plateau_patience : int
        Number of consecutive evals without sufficient improvement before
        stopping (plateau).
    min_delta : float
        Minimum improvement in eval return to reset the plateau counter.
    """

    def __init__(
        self,
        target_return: Optional[float] = None,
        target_patience: int = 3,
        plateau_patience: int = 10,
        min_delta: float = 1.0,
    ):
        self.target_return = target_return
        self.target_patience = target_patience
        self.plateau_patience = plateau_patience
        self.min_delta = min_delta
        self._best_return: float = -float("inf")
        self._target_hits: int = 0
        self._plateau_count: int = 0
        self.stopped_early: bool = False
        self.stop_reason: Optional[str] = None

    def update(self, eval_return: float) -> bool:
        """Record an eval return. Returns ``True`` if training should stop."""
        # --- Target check ---
        if self.target_return is not None and eval_return >= self.target_return:
            self._target_hits += 1
            # Hitting the target is a "good" result — reset plateau.
            if eval_return > self._best_return + self.min_delta:
                self._best_return = eval_return
            self._plateau_count = 0
            if self._target_hits >= self.target_patience:
                self.stopped_early = True
                self.stop_reason = "target"
                return True
        else:
            self._target_hits = 0

            # --- Plateau check (only when target not met) ---
            if eval_return > self._best_return + self.min_delta:
                self._best_return = eval_return
                self._plateau_count = 0
            else:
                self._plateau_count += 1
                if self._plateau_count >= self.plateau_patience:
                    self.stopped_early = True
                    self.stop_reason = "plateau"
                    return True

        return False
