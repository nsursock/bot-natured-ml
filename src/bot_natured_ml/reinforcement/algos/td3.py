"""Twin Delayed Deep Deterministic Policy Gradient (TD3) in MLX.

Tracks 12 diagnostic metrics per log interval:
  eval_mean_return, eval_mean_length, q1_loss, q2_loss, actor_loss,
  twin_q_diff, mean_q1_value, target_q_mean, exploration_noise_std,
  clipped_target_noise_norm, actor_grad_norm, critic_grad_norm,
  sps_total, sps_rollout, sps_update.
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
)
from ..config import TD3Config
from ..envs import PendulumEnv, PendulumVectorEnv


class TD3Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64, max_action: float = 2.0):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, act_dim)
        self.max_action = max_action

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.fc1(x))
        h = nn.relu(self.fc2(h))
        return self.max_action * mx.tanh(self.out(h))


class TD3Critic(nn.Module):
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


def td3_critic_loss(
    critic, target_critic, target_actor, o, a, r, no, d,
    gamma=0.99, policy_noise=0.2, noise_clip=0.5, max_action=2.0,
):
    noise = mx.clip(mx.random.normal(a.shape) * policy_noise, -noise_clip, noise_clip)
    next_action = mx.clip(target_actor(no) + noise, -max_action, max_action)

    q1_target, q2_target = target_critic(no, next_action)
    min_q_target = mx.minimum(q1_target, q2_target)
    target_q = r + gamma * (1.0 - d) * min_q_target

    q1, q2 = critic(o, a)
    return 0.5 * (((q1 - target_q) ** 2) + ((q2 - target_q) ** 2)).mean()


def td3_actor_loss(actor, critic, o):
    q1, _ = critic(o, actor(o))
    return -q1.mean()


def _td3_critic_metrics(
    critic, target_critic, target_actor, o, a, r, no, d,
    gamma, policy_noise, noise_clip, max_action,
):
    """Forward pass for Q-loss breakdown, twin Q diff, Q-value stats, noise norm."""
    noise = mx.clip(mx.random.normal(a.shape) * policy_noise, -noise_clip, noise_clip)
    next_action = mx.clip(target_actor(no) + noise, -max_action, max_action)

    q1_t, q2_t = target_critic(no, next_action)
    min_q_t = mx.minimum(q1_t, q2_t)
    target_q = r + gamma * (1.0 - d) * min_q_t

    q1, q2 = critic(o, a)
    q1_loss = ((q1 - target_q) ** 2).mean()
    q2_loss = ((q2 - target_q) ** 2).mean()
    twin_diff = mx.abs(q1 - q2).mean()
    noise_norm = mx.abs(noise).mean()

    return {
        "q1_loss": float(q1_loss.item()),
        "q2_loss": float(q2_loss.item()),
        "twin_q_diff": float(twin_diff.item()),
        "mean_q1_value": float(q1.mean().item()),
        "target_q_mean": float(target_q.mean().item()),
        "clipped_target_noise_norm": float(noise_norm.item()),
    }


def _td3_actor_metrics(actor, critic, o):
    """Forward pass for actor loss."""
    q1, _ = critic(o, actor(o))
    loss = -q1.mean()
    return {"actor_loss": float(loss.item())}


def _eval_td3(actor, env, n_episodes: int) -> tuple[float, float]:
    """Deterministic eval: raw actor output, no exploration noise."""
    returns, lengths = [], []
    for _ in range(n_episodes):
        obs, state = env.reset()
        ep_return, ep_length = 0.0, 0
        done = False
        while not done:
            action = actor(obs[None, :])[0]
            obs, state, reward, terminated, truncated = env.step(state, action)
            done = terminated or truncated
            ep_return += reward
            ep_length += 1
        returns.append(ep_return)
        lengths.append(ep_length)
    return sum(returns) / len(returns), sum(lengths) / len(lengths)


def train_td3(config: TD3Config | None = None, **overrides) -> tuple:
    """Train a TD3 agent on Pendulum.

    Returns
    -------
    (actor, metrics_history)
        ``metrics_history`` is a list of per-log-interval metric dicts.
    """
    if config is None:
        config = TD3Config()
    if overrides:
        config = replace(config, **overrides)

    if config.seed is not None:
        mx.random.seed(config.seed)

    env = PendulumEnv(max_steps=config.max_steps)
    eval_env = PendulumEnv(max_steps=config.max_steps)
    buffer = ReplayBuffer(obs_dim=config.obs_dim, act_dim=config.act_dim, capacity=config.capacity)

    actor = TD3Actor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    target_actor = TD3Actor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    target_actor.update(actor.parameters())

    critic = TD3Critic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic = TD3Critic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic.update(critic.parameters())

    actor_opt = optim.Adam(learning_rate=config.learning_rate)
    critic_opt = optim.Adam(learning_rate=config.learning_rate)

    c_grad_fn = nn.value_and_grad(critic, td3_critic_loss)
    a_grad_fn = nn.value_and_grad(actor, td3_actor_loss)

    if config.compile_updates:
        _state = [actor.state, critic.state, target_actor.state, target_critic.state,
                  actor_opt.state, critic_opt.state]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_critic_only(o, a, r, no, d):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, target_actor, o, a, r, no, d,
                config.gamma, config.policy_noise, config.noise_clip, config.max_action,
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)
            return c_loss, c_norm

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_critic_actor(o, a, r, no, d):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, target_actor, o, a, r, no, d,
                config.gamma, config.policy_noise, config.noise_clip, config.max_action,
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)

            a_loss, a_grads = a_grad_fn(actor, critic, o)
            a_norm = grad_norm(a_grads)
            a_grads, _ = clip_grad_norm(a_grads, config.max_grad_norm_actor)
            actor_opt.update(actor, a_grads)
            soft_update(target_critic, critic, tau=config.tau)
            soft_update(target_actor, actor, tau=config.tau)
            return c_loss, c_norm, a_norm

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
            action = mx.clip(
                actor(obs[None, :])[0] + mx.random.normal((config.act_dim,)) * config.exploration_noise,
                -config.max_action, config.max_action,
            )

        next_obs, next_state, reward, terminated, truncated = env.step(state, action)
        # Force env-step compute to prevent MLX lazy-graph buildup across the
        # entire training run (env outputs use mx.sin/mx.cos/mx.stack/mx.clip).
        # Without this, the replay buffer accumulates un-evaluated arrays whose
        # graph depth grows with total step count, and sps_rollout only measures
        # sub-millisecond graph construction rather than real env compute.
        mx.eval(next_obs, next_state)
        # Store terminated (not truncated) for correct bootstrapping.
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

            if config.compile_updates:
                do_actor = (step % config.policy_delay == 0)
                if do_actor:
                    c_loss, c_norm, a_norm = _compiled_critic_actor(o, a, r, no, d)
                    mx.eval(c_loss, c_norm, a_norm, _state)
                    last_a_grad_norm = float(a_norm.item())
                else:
                    c_loss, c_norm = _compiled_critic_only(o, a, r, no, d)
                    mx.eval(c_loss, c_norm, _state)
                last_c_grad_norm = float(c_norm.item())
            else:
                # 1. Critic update
                c_loss, c_grads = c_grad_fn(
                    critic, target_critic, target_actor, o, a, r, no, d,
                    config.gamma, config.policy_noise, config.noise_clip, config.max_action,
                )
                c_grads, c_pre_clip_norm = clip_grad_norm(c_grads, config.max_grad_norm_critic)
                last_c_grad_norm = float(c_pre_clip_norm.item())
                critic_opt.update(critic, c_grads)

                # 2. Delayed actor + target update
                if step % config.policy_delay == 0:
                    a_loss, a_grads = a_grad_fn(actor, critic, o)
                    a_grads, a_pre_clip_norm = clip_grad_norm(a_grads, config.max_grad_norm_actor)
                    last_a_grad_norm = float(a_pre_clip_norm.item())
                    actor_opt.update(actor, a_grads)

                    soft_update(target_critic, critic, tau=config.tau)
                    soft_update(target_actor, actor, tau=config.tau)

                mx.eval(actor.parameters(), critic.parameters(), target_critic.parameters())
            fps.end("update", 1)

        # --- Logging ---
        if step % config.log_interval == 0 or step == 1:
            metrics = {"step": step}

            if buffer.size >= config.batch_size:
                cm = _td3_critic_metrics(
                    critic, target_critic, target_actor, o, a, r, no, d,
                    config.gamma, config.policy_noise, config.noise_clip, config.max_action,
                )
                am = _td3_actor_metrics(actor, critic, o)
                metrics.update(cm)
                metrics.update(am)

                # Grad norms captured inline during the update (pre-clip,
                # on the pre-update weights — the actual gradient applied).
                metrics["critic_grad_norm"] = last_c_grad_norm

                if step % config.policy_delay == 0:
                    metrics["actor_grad_norm"] = last_a_grad_norm

            metrics["exploration_noise_std"] = config.exploration_noise

            # Eval
            do_eval = step % config.eval_interval == 0 or step == 1
            if do_eval:
                eval_ret, eval_len = _eval_td3(actor, eval_env, config.eval_episodes)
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
                    print(f"[TD3 Step {step:05d}] Early stopping: {stopper.stop_reason}"
                          f" (eval_return={metrics['eval_mean_return']:.1f})")
                    break

            logger.log(metrics)
            print(f"[TD3 Step {step:05d}] Last Episode Reward: {ep_reward:.2f}"
                  f" Eval: {metrics.get('eval_mean_return', 0):.1f}")
            ep_reward = 0.0
    else:
        # Loop completed without early stop
        pass

    logger.close()
    return actor, logger.history


def train_td3_vectorized(config: TD3Config | None = None, **overrides) -> tuple:
    """Train TD3 with vectorized environments.

    Uses :class:`PendulumVectorEnv` with ``config.n_envs`` parallel envs.
    Each iteration steps all N envs and inserts N transitions via
    ``add_batch()``. The number of gradient updates per iteration is
    controlled by ``config.gradient_steps`` (default: ``n_envs`` for 1:1
    UTD ratio; set to 1 for standard vectorized off-policy where total
    SPS scales with n_envs instead of being update-bound). Delayed actor
    updates and target network soft updates follow the same
    ``policy_delay`` schedule.

    Preserves all TD3 correctness behavior:
    - terminated-only done flag for Q-target bootstrapping
    - pre-reset next_obs for truncated envs
    - clipped target policy noise
    - delayed actor + target updates
    - mx.eval at rollout boundary (P0 #4)
    - pre-clip grad norms

    Returns
    -------
    (actor, metrics_history)
    """
    if config is None:
        config = TD3Config()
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

    actor = TD3Actor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    target_actor = TD3Actor(
        obs_dim=config.obs_dim, act_dim=config.act_dim,
        hidden_dim=config.hidden_dim, max_action=config.max_action,
    )
    target_actor.update(actor.parameters())

    critic = TD3Critic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic = TD3Critic(obs_dim=config.obs_dim, act_dim=config.act_dim, hidden_dim=config.hidden_dim)
    target_critic.update(critic.parameters())

    actor_opt = optim.Adam(learning_rate=config.learning_rate)
    critic_opt = optim.Adam(learning_rate=config.learning_rate)

    c_grad_fn = nn.value_and_grad(critic, td3_critic_loss)
    a_grad_fn = nn.value_and_grad(actor, td3_actor_loss)

    if config.compile_updates:
        _state = [actor.state, critic.state, target_actor.state, target_critic.state,
                  actor_opt.state, critic_opt.state]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_critic_only(o, a, r, no, d):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, target_actor, o, a, r, no, d,
                config.gamma, config.policy_noise, config.noise_clip, config.max_action,
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)
            return c_loss, c_norm

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_critic_actor(o, a, r, no, d):
            c_loss, c_grads = c_grad_fn(
                critic, target_critic, target_actor, o, a, r, no, d,
                config.gamma, config.policy_noise, config.noise_clip, config.max_action,
            )
            c_norm = grad_norm(c_grads)
            c_grads, _ = clip_grad_norm(c_grads, config.max_grad_norm_critic)
            critic_opt.update(critic, c_grads)

            a_loss, a_grads = a_grad_fn(actor, critic, o)
            a_norm = grad_norm(a_grads)
            a_grads, _ = clip_grad_norm(a_grads, config.max_grad_norm_actor)
            actor_opt.update(actor, a_grads)
            soft_update(target_critic, critic, tau=config.tau)
            soft_update(target_actor, actor, tau=config.tau)
            return c_loss, c_norm, a_norm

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
    update_count = 0  # tracks gradient updates for policy_delay scheduling

    while total_env_steps < config.total_steps:
        iteration += 1
        # --- Rollout (vectorized) ---
        fps.begin("rollout")
        if total_env_steps < config.warmup_steps:
            actions = mx.random.uniform(
                low=-config.max_action, high=config.max_action, shape=(n_envs, config.act_dim)
            )
        else:
            raw_actions = actor(obs)  # (N, act_dim)
            noise = mx.random.normal(raw_actions.shape) * config.exploration_noise
            actions = mx.clip(raw_actions + noise, -config.max_action, config.max_action)

        # Env step — returns pre_reset_state for Q-target bootstrapping
        next_obs, next_state, reward, terminated, truncated, pre_reset_state = env.step(state, actions)
        mx.eval(next_obs, next_state, reward, terminated, truncated, pre_reset_state)

        # Store transitions: use pre_reset_obs for truncated envs
        pre_reset_obs = mx.stack(
            [mx.cos(pre_reset_state[:, 0]), mx.sin(pre_reset_state[:, 0]), pre_reset_state[:, 1]],
            axis=-1,
        )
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
                update_count += 1
                o, a, r, no, d = buffer.sample(config.batch_size)

                if config.compile_updates:
                    do_actor = (update_count % config.policy_delay == 0)
                    if do_actor:
                        c_loss, c_norm, a_norm = _compiled_critic_actor(o, a, r, no, d)
                        mx.eval(c_loss, c_norm, a_norm, _state)
                        last_a_grad_norm = float(a_norm.item())
                    else:
                        c_loss, c_norm = _compiled_critic_only(o, a, r, no, d)
                        mx.eval(c_loss, c_norm, _state)
                    last_c_grad_norm = float(c_norm.item())
                else:
                    # 1. Critic update
                    c_loss, c_grads = c_grad_fn(
                        critic, target_critic, target_actor, o, a, r, no, d,
                        config.gamma, config.policy_noise, config.noise_clip, config.max_action,
                    )
                    c_grads, c_pre_clip_norm = clip_grad_norm(c_grads, config.max_grad_norm_critic)
                    last_c_grad_norm = float(c_pre_clip_norm.item())
                    critic_opt.update(critic, c_grads)

                    # 2. Delayed actor + target update
                    if update_count % config.policy_delay == 0:
                        a_loss, a_grads = a_grad_fn(actor, critic, o)
                        a_grads, a_pre_clip_norm = clip_grad_norm(a_grads, config.max_grad_norm_actor)
                        last_a_grad_norm = float(a_pre_clip_norm.item())
                        actor_opt.update(actor, a_grads)

                        soft_update(target_critic, critic, tau=config.tau)
                        soft_update(target_actor, actor, tau=config.tau)

                    mx.eval(actor.parameters(), critic.parameters(), target_critic.parameters())

            fps.end("update", grad_steps)

        # --- Logging ---
        if total_env_steps % config.log_interval < n_envs or total_env_steps >= config.total_steps:
            metrics = {"step": total_env_steps}

            if buffer.size >= config.batch_size:
                cm = _td3_critic_metrics(
                    critic, target_critic, target_actor, o, a, r, no, d,
                    config.gamma, config.policy_noise, config.noise_clip, config.max_action,
                )
                am = _td3_actor_metrics(actor, critic, o)
                metrics.update(cm)
                metrics.update(am)
                metrics["critic_grad_norm"] = last_c_grad_norm

                if update_count % config.policy_delay == 0:
                    metrics["actor_grad_norm"] = last_a_grad_norm

            metrics["exploration_noise_std"] = config.exploration_noise

            do_eval = total_env_steps % config.eval_interval < n_envs or total_env_steps >= config.total_steps
            if do_eval:
                eval_ret, eval_len = _eval_td3(actor, eval_env, config.eval_episodes)
                metrics["eval_mean_return"] = eval_ret
                metrics["eval_mean_length"] = eval_len

            metrics.update(fps.metrics())

            if do_eval and "eval_mean_return" in metrics:
                should_stop = stopper.update(metrics["eval_mean_return"])
                if should_stop:
                    metrics["stopped_early"] = True
                    metrics["stop_reason"] = stopper.stop_reason
                    logger.log(metrics)
                    print(f"[TD3 Step {total_env_steps:05d}] Early stopping: {stopper.stop_reason}"
                          f" (eval_return={metrics['eval_mean_return']:.1f})")
                    break

            logger.log(metrics)
            print(f"[TD3 Step {total_env_steps:05d}]"
                  f" Eval: {metrics.get('eval_mean_return', 0):.1f}")

    logger.close()
    return actor, logger.history
