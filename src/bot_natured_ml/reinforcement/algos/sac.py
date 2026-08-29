"""Soft Actor-Critic (SAC) in MLX for continuous control (Pendulum).

Tracks 12 diagnostic metrics per log interval:
  eval_mean_return, eval_mean_length, q1_loss, q2_loss, actor_loss,
  alpha_loss, alpha_value, action_log_likelihood, mean_q_value,
  target_q_value, actor_grad_norm, critic_grad_norm,
  sps_total, sps_rollout, sps_update.

Supports automatic entropy temperature tuning (learnable alpha).
"""

from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from dataclasses import replace
from functools import partial

from ..common import (
    EarlyStopper,
    FPSTracker,
    MetricsLogger,
    ReplayBuffer,
    clip_grad_norm,
    grad_norm,
    soft_update,
    sub_grad_norm,
)
from ..config import SACConfig
from ..envs import PendulumEnv, PendulumVectorEnv


class SACActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64, max_action: float = 2.0):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)
        self.max_action = max_action

    def __call__(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        h = nn.relu(self.fc1(x))
        h = nn.relu(self.fc2(h))
        mean = self.mu(h)
        log_std = mx.clip(self.log_std(h), -20.0, 2.0)
        return mean, log_std

    def sample(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        mean, log_std = self(x)
        std = mx.exp(log_std)
        eps = mx.random.normal(mean.shape)
        x_t = mean + std * eps
        action = mx.tanh(x_t)

        log_prob = -0.5 * (((x_t - mean) / std) ** 2 + 2 * log_std + mx.log(2 * 3.14159265))
        log_prob = log_prob.sum(axis=-1, keepdims=True)
        # Stable tanh Jacobian correction. The naive form log(1 - tanh²(x))
        # underflows to log(0) when x is large (tanh → ±1). Using the
        # identity log(1 - tanh²(x)) = 2*(log(2) - x - softplus(-2x))
        # avoids the cancellation entirely.
        # See: https://arxiv.org/abs/1801.00690 (Appendix C, Eq. 21)
        correction = 2.0 * (mx.log(mx.array(2.0)) - x_t - nn.softplus(-2.0 * x_t))
        log_prob -= correction.sum(axis=-1, keepdims=True)
        return action * self.max_action, log_prob


class SACCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.q1_1 = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.q1_2 = nn.Linear(hidden_dim, hidden_dim)
        self.q1_out = nn.Linear(hidden_dim, 1)

        self.q2_1 = nn.Linear(obs_dim + act_dim, hidden_dim)
        self.q2_2 = nn.Linear(hidden_dim, hidden_dim)
        self.q2_out = nn.Linear(hidden_dim, 1)

    def __call__(self, obs: mx.array, act: mx.array) -> Tuple[mx.array, mx.array]:
        xu = mx.concatenate([obs, act], axis=-1)

        h1 = nn.relu(self.q1_1(xu))
        h1 = nn.relu(self.q1_2(h1))
        q1 = self.q1_out(h1)

        h2 = nn.relu(self.q2_1(xu))
        h2 = nn.relu(self.q2_2(h2))
        q2 = self.q2_out(h2)
        return q1, q2


def critic_loss(critic, target_critic, actor, obs, act, rew, next_obs, done, alpha, gamma=0.99):
    next_action, next_log_prob = actor.sample(next_obs)
    q1_target, q2_target = target_critic(next_obs, next_action)
    min_q_target = mx.minimum(q1_target, q2_target) - alpha * next_log_prob
    target_q = rew + gamma * (1.0 - done) * min_q_target

    q1, q2 = critic(obs, act)
    return 0.5 * (((q1 - target_q) ** 2) + ((q2 - target_q) ** 2)).mean()


def actor_loss(actor, critic, obs, alpha):
    pi, log_pi = actor.sample(obs)
    q1, q2 = critic(obs, pi)
    min_q = mx.minimum(q1, q2)
    return (alpha * log_pi - min_q).mean()


def _sac_critic_metrics(critic, target_critic, actor, obs, act, rew, next_obs, done, alpha, gamma):
    """Extra forward pass for Q-loss breakdown and Q-value statistics."""
    next_action, next_log_prob = actor.sample(next_obs)
    q1_t, q2_t = target_critic(next_obs, next_action)
    min_q_t = mx.minimum(q1_t, q2_t) - alpha * next_log_prob
    target_q = rew + gamma * (1.0 - done) * min_q_t

    q1, q2 = critic(obs, act)
    q1_loss = ((q1 - target_q) ** 2).mean()
    q2_loss = ((q2 - target_q) ** 2).mean()
    return {
        "q1_loss": float(q1_loss.item()),
        "q2_loss": float(q2_loss.item()),
        "mean_q_value": float(mx.minimum(q1, q2).mean().item()),
        "target_q_value": float(target_q.mean().item()),
    }


def _sac_actor_metrics(actor, critic, obs, alpha):
    """Extra forward pass for actor loss and log-likelihood."""
    pi, log_pi = actor.sample(obs)
    q1, q2 = critic(obs, pi)
    min_q = mx.minimum(q1, q2)
    loss = (alpha * log_pi - min_q).mean()
    return {
        "actor_loss": float(loss.item()),
        "action_log_likelihood": float((-log_pi).mean().item()),
    }


def _eval_sac(actor, env, n_episodes: int) -> tuple[float, float]:
    """Deterministic eval: use mean action (no sampling)."""
    returns, lengths = [], []
    for _ in range(n_episodes):
        obs, state = env.reset()
        ep_return, ep_length = 0.0, 0
        done = False
        while not done:
            mean, _ = actor(obs[None, :])
            action = mean[0]
            obs, state, reward, terminated, truncated = env.step(state, action)
            done = terminated or truncated
            ep_return += reward
            ep_length += 1
        returns.append(ep_return)
        lengths.append(ep_length)
    return sum(returns) / len(returns), sum(lengths) / len(lengths)


def train_sac(config: SACConfig | None = None, **overrides) -> tuple:
    """Train a SAC agent on Pendulum.

    Returns
    -------
    (actor, metrics_history)
        ``metrics_history`` is a list of per-log-interval metric dicts.
    """
    if config is None:
        config = SACConfig()
    if overrides:
        config = replace(config, **overrides)

    if config.seed is not None:
        mx.random.seed(config.seed)

    env = PendulumEnv(max_steps=config.max_steps)
    eval_env = PendulumEnv(max_steps=config.max_steps)
    buffer = ReplayBuffer(obs_dim=config.obs_dim, act_dim=config.act_dim, capacity=config.capacity)

    actor = SACActor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    critic = SACCritic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic = SACCritic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic.update(critic.parameters())

    actor_opt = optim.Adam(learning_rate=config.learning_rate)
    critic_opt = optim.Adam(learning_rate=config.learning_rate)

    c_grad_fn = nn.value_and_grad(critic, critic_loss)
    a_grad_fn = nn.value_and_grad(actor, actor_loss)

    # Learnable alpha
    target_entropy = config.target_entropy if config.target_entropy is not None else -config.act_dim
    log_alpha = mx.array(mx.log(mx.array(config.alpha)).item())
    alpha_lr = config.alpha_lr

    if config.compile_updates:
        _state = [actor.state, critic.state, target_critic.state,
                  actor_opt.state, critic_opt.state, log_alpha]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_step(o, a, r, no, d, current_alpha, log_alpha_in):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)

            a_loss, a_grads = a_grad_fn(actor, critic, o, current_alpha)
            a_norm = grad_norm(a_grads)
            a_grads, _ = clip_grad_norm(a_grads, config.max_grad_norm_actor)
            actor_opt.update(actor, a_grads)

            new_log_alpha = log_alpha_in
            if config.learnable_alpha:
                _, log_pi_for_alpha = actor.sample(o)
                alpha_grad = -(log_pi_for_alpha + target_entropy).mean() * mx.exp(log_alpha_in)
                new_log_alpha = log_alpha_in - alpha_lr * alpha_grad

            soft_update(target_critic, critic, tau=config.tau)
            return c_loss, a_loss, c_norm, a_norm, new_log_alpha

    fps = FPSTracker()
    logger = MetricsLogger(config.log_path)
    stopper = EarlyStopper(
        config.target_return, config.target_patience, config.plateau_patience, config.min_delta
    )

    obs, state = env.reset()
    ep_reward = 0.0
    last_c_grad_norm = 0.0
    last_a_grad_norm = 0.0

    for step in range(1, config.total_steps + 1):
        # --- Rollout ---
        fps.begin("rollout")
        if step < config.warmup_steps:
            action = mx.random.uniform(low=-config.max_action, high=config.max_action, shape=(config.act_dim,))
        else:
            action, _ = actor.sample(obs[None, :])
            action = action[0]

        next_obs, next_state, reward, terminated, truncated = env.step(state, action)
        # Force env-step compute to prevent MLX lazy-graph buildup across the
        # entire training run (env outputs use mx.sin/mx.cos/mx.stack/mx.clip).
        # Without this, the replay buffer accumulates un-evaluated arrays whose
        # graph depth grows with total step count, and sps_rollout only measures
        # sub-millisecond graph construction rather than real env compute.
        mx.eval(next_obs, next_state)
        # Store terminated (not truncated) for correct bootstrapping.
        # Reset env on either, but keep last obs/state for buffer if truncated.
        buffer.add(obs, action, reward, next_obs, terminated)
        if terminated or truncated:
            obs, state = env.reset()
        else:
            obs, state = next_obs, next_state
        ep_reward += reward
        fps.end("rollout", 1, next_obs, next_state)

        # --- Update ---
        if buffer.size >= config.batch_size:
            fps.begin("update")
            o, a, r, no, d = buffer.sample(config.batch_size)

            current_alpha = mx.exp(log_alpha) if config.learnable_alpha else mx.array(config.alpha)

            if config.compile_updates:
                c_loss, a_loss, c_norm, a_norm, log_alpha = _compiled_step(
                    o, a, r, no, d, current_alpha, log_alpha
                )
                mx.eval(c_loss, a_loss, c_norm, a_norm, _state)
                last_c_grad_norm = float(c_norm.item())
                last_a_grad_norm = float(a_norm.item())
            else:
                # Critic update
                c_loss, c_grads = c_grad_fn(
                    critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
                )
                c_grads, c_pre_clip_norm = clip_grad_norm(c_grads, config.max_grad_norm_critic)
                last_c_grad_norm = float(c_pre_clip_norm.item())
                critic_opt.update(critic, c_grads)

                # Actor update
                a_loss, a_grads = a_grad_fn(actor, critic, o, current_alpha)
                a_grads, a_pre_clip_norm = clip_grad_norm(a_grads, config.max_grad_norm_actor)
                last_a_grad_norm = float(a_pre_clip_norm.item())
                actor_opt.update(actor, a_grads)

                # Alpha update (manual SGD on log_alpha)
                if config.learnable_alpha:
                    _, log_pi_for_alpha = actor.sample(o)
                    alpha_grad = -(log_pi_for_alpha + target_entropy).mean() * mx.exp(log_alpha)
                    log_alpha = log_alpha - alpha_lr * alpha_grad

                # Target soft update
                soft_update(target_critic, critic, tau=config.tau)
                mx.eval(actor.parameters(), critic.parameters(), target_critic.parameters(), log_alpha)
            fps.end("update", 1)

        # --- Logging ---
        if step % config.log_interval == 0 or step == 1:
            metrics = {"step": step}

            if buffer.size >= config.batch_size:
                cm = _sac_critic_metrics(
                    critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
                )
                am = _sac_actor_metrics(actor, critic, o, current_alpha)
                metrics.update(cm)
                metrics.update(am)

                # Grad norms captured inline during the update (pre-clip,
                # on the pre-update weights — the actual gradient applied).
                metrics["critic_grad_norm"] = last_c_grad_norm
                metrics["actor_grad_norm"] = last_a_grad_norm

            # Alpha metrics
            alpha_val = float(mx.exp(log_alpha).item()) if config.learnable_alpha else config.alpha
            metrics["alpha_value"] = alpha_val
            if config.learnable_alpha:
                _, log_pi_sample = actor.sample(o) if buffer.size >= config.batch_size else (None, mx.array(0.0))
                alpha_loss_val = -(log_alpha * (log_pi_sample + target_entropy)).mean()
                metrics["alpha_loss"] = float(alpha_loss_val.item())

            # Eval
            do_eval = step % config.eval_interval == 0 or step == 1
            if do_eval:
                eval_ret, eval_len = _eval_sac(actor, eval_env, config.eval_episodes)
                metrics["eval_mean_return"] = eval_ret
                metrics["eval_mean_length"] = eval_len

            # SPS
            metrics.update(fps.metrics())

            # Early stopping
            if do_eval and "eval_mean_return" in metrics:
                should_stop = stopper.update(metrics["eval_mean_return"])
                if should_stop:
                    metrics["stopped_early"] = True
                    metrics["stop_reason"] = stopper.stop_reason
                    logger.log(metrics)
                    print(f"[SAC Step {step:05d}] Early stopping: {stopper.stop_reason}"
                          f" (eval_return={metrics['eval_mean_return']:.1f})")
                    break

            logger.log(metrics)
            print(f"[SAC Step {step:05d}] Last Episode Reward: {ep_reward:.2f}"
                  f" Eval: {metrics.get('eval_mean_return', 0):.1f}"
                  f" Alpha: {alpha_val:.3f}")
            ep_reward = 0.0
    else:
        # Loop completed without early stop
        pass

    logger.close()
    return actor, logger.history


def train_sac_vectorized(config: SACConfig | None = None, **overrides) -> tuple:
    """Train SAC with vectorized environments.

    Uses :class:`PendulumVectorEnv` with ``config.n_envs`` parallel envs.
    Each iteration steps all N envs and inserts N transitions via
    ``add_batch()``. The number of gradient updates per iteration is
    controlled by ``config.gradient_steps`` (default: ``n_envs`` for 1:1
    UTD ratio; set to 1 for standard vectorized off-policy where total
    SPS scales with n_envs instead of being update-bound).

    Preserves all SAC correctness behavior:
    - terminated-only done flag for Q-target bootstrapping
    - pre-reset next_obs for truncated envs (V(s_truncated) not V(s_0_new))
    - learnable alpha with stable tanh log-prob (P1 #7)
    - mx.eval at rollout boundary (P0 #4)
    - pre-clip grad norms

    Returns
    -------
    (actor, metrics_history)
    """
    if config is None:
        config = SACConfig()
    if overrides:
        config = replace(config, **overrides)

    assert config.n_envs > 0, "n_envs must be > 0"
    n_envs = config.n_envs
    grad_steps = config.gradient_steps if config.gradient_steps is not None else n_envs

    if config.seed is not None:
        mx.random.seed(config.seed)

    env = PendulumVectorEnv(n_envs=n_envs, max_steps=config.max_steps)
    eval_env = PendulumEnv(max_steps=config.max_steps)  # eval stays scalar
    buffer = ReplayBuffer(obs_dim=config.obs_dim, act_dim=config.act_dim, capacity=config.capacity)

    actor = SACActor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    critic = SACCritic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic = SACCritic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic.update(critic.parameters())

    actor_opt = optim.Adam(learning_rate=config.learning_rate)
    critic_opt = optim.Adam(learning_rate=config.learning_rate)

    c_grad_fn = nn.value_and_grad(critic, critic_loss)
    a_grad_fn = nn.value_and_grad(actor, actor_loss)

    target_entropy = config.target_entropy if config.target_entropy is not None else -config.act_dim
    log_alpha = mx.array(mx.log(mx.array(config.alpha)).item())
    alpha_lr = config.alpha_lr

    if config.compile_updates:
        _state = [actor.state, critic.state, target_critic.state,
                  actor_opt.state, critic_opt.state, log_alpha]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_step(o, a, r, no, d, current_alpha, log_alpha_in):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)

            a_loss, a_grads = a_grad_fn(actor, critic, o, current_alpha)
            a_norm = grad_norm(a_grads)
            a_grads, _ = clip_grad_norm(a_grads, config.max_grad_norm_actor)
            actor_opt.update(actor, a_grads)

            new_log_alpha = log_alpha_in
            if config.learnable_alpha:
                _, log_pi_for_alpha = actor.sample(o)
                alpha_grad = -(log_pi_for_alpha + target_entropy).mean() * mx.exp(log_alpha_in)
                new_log_alpha = log_alpha_in - alpha_lr * alpha_grad

            soft_update(target_critic, critic, tau=config.tau)
            return c_loss, a_loss, c_norm, a_norm, new_log_alpha

    fps = FPSTracker()
    logger = MetricsLogger(config.log_path)
    stopper = EarlyStopper(
        config.target_return, config.target_patience, config.plateau_patience, config.min_delta
    )

    obs, state = env.reset()  # obs: (N, 3), state: (N, 2)
    last_c_grad_norm = 0.0
    last_a_grad_norm = 0.0

    total_env_steps = 0
    iteration = 0

    while total_env_steps < config.total_steps:
        iteration += 1
        # --- Rollout (vectorized) ---
        fps.begin("rollout")
        if total_env_steps < config.warmup_steps:
            actions = mx.random.uniform(
                low=-config.max_action, high=config.max_action, shape=(n_envs, config.act_dim)
            )
        else:
            actions, _ = actor.sample(obs)  # (N, act_dim), (N, 1)

        # Env step — returns pre_reset_state for Q-target bootstrapping
        next_obs, next_state, reward, terminated, truncated, pre_reset_state = env.step(state, actions)
        mx.eval(next_obs, next_state, reward, terminated, truncated, pre_reset_state)

        # Store transitions: use pre_reset_state's obs as next_obs for truncated envs
        # so Q-target bootstraps with V(s_truncated), not V(s_0_new).
        # For non-truncated envs, pre_reset_state == next_state, so next_obs is correct.
        # For truncated envs, we need obs from pre_reset_state.
        pre_reset_obs = mx.stack(
            [mx.cos(pre_reset_state[:, 0]), mx.sin(pre_reset_state[:, 0]), pre_reset_state[:, 1]],
            axis=-1,
        )
        # Use pre_reset_obs for truncated envs, next_obs for non-truncated
        done = terminated | truncated
        store_next_obs = mx.where(done[:, None], pre_reset_obs, next_obs)

        buffer.add_batch(obs, actions, reward, store_next_obs, terminated.astype(mx.float32))

        obs, state = next_obs, next_state
        total_env_steps += n_envs
        fps.end("rollout", n_envs, next_obs, next_state)

        # --- Update (grad_steps updates per iteration) ---
        if buffer.size >= config.batch_size:
            fps.begin("update")
            for _ in range(grad_steps):
                o, a, r, no, d = buffer.sample(config.batch_size)

                current_alpha = mx.exp(log_alpha) if config.learnable_alpha else mx.array(config.alpha)

                if config.compile_updates:
                    c_loss, a_loss, c_norm, a_norm, log_alpha = _compiled_step(
                        o, a, r, no, d, current_alpha, log_alpha
                    )
                    mx.eval(c_loss, a_loss, c_norm, a_norm, _state)
                    last_c_grad_norm = float(c_norm.item())
                    last_a_grad_norm = float(a_norm.item())
                else:
                    # Critic update
                    c_loss, c_grads = c_grad_fn(
                        critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
                    )
                    c_grads, c_pre_clip_norm = clip_grad_norm(c_grads, config.max_grad_norm_critic)
                    last_c_grad_norm = float(c_pre_clip_norm.item())
                    critic_opt.update(critic, c_grads)

                    # Actor update
                    a_loss, a_grads = a_grad_fn(actor, critic, o, current_alpha)
                    a_grads, a_pre_clip_norm = clip_grad_norm(a_grads, config.max_grad_norm_actor)
                    last_a_grad_norm = float(a_pre_clip_norm.item())
                    actor_opt.update(actor, a_grads)

                    # Alpha update
                    if config.learnable_alpha:
                        _, log_pi_for_alpha = actor.sample(o)
                        alpha_grad = -(log_pi_for_alpha + target_entropy).mean() * mx.exp(log_alpha)
                        log_alpha = log_alpha - alpha_lr * alpha_grad

                    # Target soft update
                    soft_update(target_critic, critic, tau=config.tau)
                    mx.eval(actor.parameters(), critic.parameters(), target_critic.parameters(), log_alpha)

            fps.end("update", grad_steps)

        # --- Logging ---
        if total_env_steps % config.log_interval < n_envs or total_env_steps >= config.total_steps:
            metrics = {"step": total_env_steps}

            if buffer.size >= config.batch_size:
                cm = _sac_critic_metrics(
                    critic, target_critic, actor, o, a, r, no, d, current_alpha, config.gamma
                )
                am = _sac_actor_metrics(actor, critic, o, current_alpha)
                metrics.update(cm)
                metrics.update(am)
                metrics["critic_grad_norm"] = last_c_grad_norm
                metrics["actor_grad_norm"] = last_a_grad_norm

            alpha_val = float(mx.exp(log_alpha).item()) if config.learnable_alpha else config.alpha
            metrics["alpha_value"] = alpha_val
            if config.learnable_alpha:
                _, log_pi_sample = actor.sample(o) if buffer.size >= config.batch_size else (None, mx.array(0.0))
                alpha_loss_val = -(log_alpha * (log_pi_sample + target_entropy)).mean()
                metrics["alpha_loss"] = float(alpha_loss_val.item())

            do_eval = total_env_steps % config.eval_interval < n_envs or total_env_steps >= config.total_steps
            if do_eval:
                eval_ret, eval_len = _eval_sac(actor, eval_env, config.eval_episodes)
                metrics["eval_mean_return"] = eval_ret
                metrics["eval_mean_length"] = eval_len

            metrics.update(fps.metrics())

            if do_eval and "eval_mean_return" in metrics:
                should_stop = stopper.update(metrics["eval_mean_return"])
                if should_stop:
                    metrics["stopped_early"] = True
                    metrics["stop_reason"] = stopper.stop_reason
                    logger.log(metrics)
                    print(f"[SAC Step {total_env_steps:05d}] Early stopping: {stopper.stop_reason}"
                          f" (eval_return={metrics['eval_mean_return']:.1f})")
                    break

            logger.log(metrics)
            print(f"[SAC Step {total_env_steps:05d}]"
                  f" Eval: {metrics.get('eval_mean_return', 0):.1f}"
                  f" Alpha: {alpha_val:.3f}")

    logger.close()
    return actor, logger.history
