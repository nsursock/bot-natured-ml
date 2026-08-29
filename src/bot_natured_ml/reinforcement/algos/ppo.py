"""Proximal Policy Optimization (PPO) in MLX for discrete control (CartPole).

Tracks 12 diagnostic metrics per epoch:
  eval_mean_return, eval_mean_length, policy_loss, value_loss,
  policy_entropy, approx_kl, clip_fraction, explained_variance,
  advantage_mean, advantage_std, actor_grad_norm, critic_grad_norm,
  learning_rate, sps_total, sps_rollout, sps_update.
"""

import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from dataclasses import replace
from functools import partial

from ..common import (
    EarlyStopper,
    FPSTracker,
    MetricsLogger,
    clip_grad_norm,
    explained_variance,
    sub_grad_norm,
)
from ..config import PPOConfig
from ..envs import CartPoleEnv, CartPoleVectorEnv


class ActorCritic(nn.Module):
    """Actor-Critic with orthogonal initialization (matching PureJaxRL/CleanRL).

    Hidden layers: orthogonal(sqrt(2)) — standard for ReLU networks.
    Actor head: orthogonal(0.01) — small gain keeps initial policy near-uniform.
    Critic head: orthogonal(1.0) — standard scale for value output.
    """

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 64):
        super().__init__()
        # Shared trunk
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # Actor head: small gain for near-uniform initial policy
        self.actor = nn.Linear(hidden_dim, num_actions)
        # Critic head: standard scale
        self.critic = nn.Linear(hidden_dim, 1)

        # Apply orthogonal initialization
        self.fc1.weight = nn.init.orthogonal(math.sqrt(2))(self.fc1.weight)
        self.fc2.weight = nn.init.orthogonal(math.sqrt(2))(self.fc2.weight)
        self.actor.weight = nn.init.orthogonal(0.01)(self.actor.weight)
        self.critic.weight = nn.init.orthogonal(1.0)(self.critic.weight)

    def __call__(self, x: mx.array):
        h = nn.relu(self.fc1(x))
        h = nn.relu(self.fc2(h))
        logits = self.actor(h)
        value = self.critic(h)
        return logits, value.squeeze(-1)


def compute_gae(rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95):
    advantages = []
    gae = 0.0
    for t in reversed(range(len(rewards))):
        if not dones[t] and trunc_values[t] is not None:
            # Truncated (not terminated): bootstrap with V(s_truncated),
            # not V(s_{t+1}) which may be V(s_0 of the next episode) after
            # the env resets on truncation.
            next_value = trunc_values[t]
        else:
            next_value = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value * (1.0 - float(dones[t])) - values[t]
        gae = delta + gamma * gae_lambda * (1.0 - float(dones[t])) * gae
        advantages.insert(0, gae)

    adv_array = mx.array(advantages)
    returns = adv_array + mx.array(values[:-1])
    adv_mean = float(adv_array.mean().item())
    adv_std = float(adv_array.std().item())
    adv_array = (adv_array - adv_array.mean()) / (adv_array.std() + 1e-8)
    return returns, adv_array, adv_mean, adv_std


def compute_gae_vectorized(
    rewards, values, dones, truncated, trunc_values,
    gamma=0.99, gae_lambda=0.95,
):
    """Vectorized GAE for ``(T, N)`` rollout tensors.

    Parameters
    ----------
    rewards : ``(T, N)`` float
    values : ``(T+1, N)`` float — last row is the bootstrap value per env
    dones : ``(T, N)`` bool — terminated mask (zeros bootstrap)
    truncated : ``(T, N)`` bool — truncation mask (use trunc_values, not values[t+1])
    trunc_values : ``(T, N)`` float — V(s_truncated) per env per step

    Returns
    -------
    returns : ``(T, N)`` float — raw returns (advantage + value)
    advantages : ``(T, N)`` float — normalized advantages
    adv_mean : float
    adv_std : float
    """
    T, N = rewards.shape
    gae = mx.zeros((N,))
    advantages = []
    for t in reversed(range(T)):
        # Per-env next_value: use trunc_values if truncated (not terminated),
        # else values[t+1]. The truncation bootstrap fix (P0 #3) preserved:
        # truncated envs bootstrap with V(s_truncated), not V(s_0 of next ep).
        not_terminated = 1.0 - dones[t]
        use_trunc = (truncated[t] > 0.5) & (dones[t] < 0.5)
        next_value = mx.where(use_trunc, trunc_values[t], values[t + 1])
        delta = rewards[t] + gamma * next_value * not_terminated - values[t]
        gae = delta + gamma * gae_lambda * not_terminated * gae
        advantages.insert(0, gae)

    adv_array = mx.stack(advantages)  # (T, N)
    returns = adv_array + values[:-1]
    adv_mean = float(adv_array.mean().item())
    adv_std = float(adv_array.std().item())
    adv_array = (adv_array - adv_array.mean()) / (adv_array.std() + 1e-8)
    return returns, adv_array, adv_mean, adv_std


def ppo_loss(model, obs, actions, old_log_probs, old_values, returns, advantages, clip_eps=0.2, ent_coef=0.01):
    logits, values = model(obs)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    action_log_probs = log_probs[mx.arange(actions.shape[0]), actions]

    ratios = mx.exp(action_log_probs - old_log_probs)
    surr1 = ratios * advantages
    surr2 = mx.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

    actor_loss = -mx.minimum(surr1, surr2).mean()
    # Value loss clipping (as in PureJaxRL/CleanRL): clip the value prediction
    # change from the old value, then take the worse of clipped/unclipped MSE.
    values_clipped = old_values + mx.clip(values - old_values, -clip_eps, clip_eps)
    value_losses = (values - returns) ** 2
    value_losses_clipped = (values_clipped - returns) ** 2
    critic_loss = 0.5 * mx.maximum(value_losses, value_losses_clipped).mean()
    entropy = -(mx.softmax(logits, axis=-1) * log_probs).sum(axis=-1).mean()
    return actor_loss + 0.5 * critic_loss - ent_coef * entropy


def _compute_ppo_metrics(model, obs, actions, old_log_probs, old_values, returns, advantages, clip_eps):
    """Extra forward pass to compute diagnostic metrics (cheap inference)."""
    logits, values = model(obs)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    action_log_probs = log_probs[mx.arange(actions.shape[0]), actions]

    ratios = mx.exp(action_log_probs - old_log_probs)
    approx_kl = (old_log_probs - action_log_probs).mean()
    clip_frac = (mx.abs(ratios - 1.0) > clip_eps).astype(mx.float32).mean()

    probs = mx.softmax(logits, axis=-1)
    entropy = -(probs * log_probs).sum(axis=-1).mean()

    actor_loss = -mx.minimum(
        ratios * advantages,
        mx.clip(ratios, 1.0 - clip_eps, 1.0 + clip_eps) * advantages,
    ).mean()
    values_clipped = old_values + mx.clip(values - old_values, -clip_eps, clip_eps)
    value_losses = (values - returns) ** 2
    value_losses_clipped = (values_clipped - returns) ** 2
    critic_loss = 0.5 * mx.maximum(value_losses, value_losses_clipped).mean()
    ev = explained_variance(returns, values)

    return {
        "policy_loss": float(actor_loss.item()),
        "value_loss": float(critic_loss.item()),
        "policy_entropy": float(entropy.item()),
        "approx_kl": float(approx_kl.item()),
        "clip_fraction": float(clip_frac.item()),
        "explained_variance": float(ev.item()),
    }


def _eval_ppo(model, env, n_episodes: int) -> tuple[float, float]:
    """Run deterministic (greedy) eval episodes. Returns (mean_return, mean_length)."""
    returns, lengths = [], []
    for _ in range(n_episodes):
        obs = env.reset()
        ep_return, ep_length = 0.0, 0
        done = False
        while not done:
            logits, _ = model(obs[None, :])
            action = int(mx.argmax(logits[0]).item())
            obs, reward, terminated, truncated = env.step(obs, action)
            done = terminated or truncated
            ep_return += reward
            ep_length += 1
        returns.append(ep_return)
        lengths.append(ep_length)
    return sum(returns) / len(returns), sum(lengths) / len(lengths)


def _lr_schedule(current_lr: float, epoch: int, total_epochs: int, schedule: str) -> float:
    """Compute LR for the current epoch given the schedule type."""
    if schedule == "constant" or total_epochs <= 0:
        return current_lr
    progress = epoch / total_epochs
    if schedule == "linear":
        return current_lr * (1.0 - progress)
    if schedule == "cosine":
        return current_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    return current_lr


def train_ppo(config: PPOConfig | None = None, **overrides) -> tuple[ActorCritic, list[dict]]:
    """Train a PPO agent on CartPole.

    Parameters
    ----------
    config : PPOConfig
        Full hyperparameter config. If ``None``, defaults are used.
    **overrides
        Convenience kwargs that override fields on ``config``.

    Returns
    -------
    (model, metrics_history)
        ``metrics_history`` is a list of per-epoch metric dicts.
    """
    if config is None:
        config = PPOConfig()
    if overrides:
        config = replace(config, **overrides)

    if config.seed is not None:
        mx.random.seed(config.seed)

    env = CartPoleEnv(max_steps=config.max_steps)
    eval_env = CartPoleEnv(max_steps=config.max_steps)
    model = ActorCritic(
        obs_dim=config.obs_dim, num_actions=config.num_actions, hidden_dim=config.hidden_dim
    )
    optimizer = optim.Adam(learning_rate=config.learning_rate, eps=1e-5)

    loss_and_grad_fn = nn.value_and_grad(model, ppo_loss)
    if config.compile_updates:
        _state = [model.state, optimizer.state]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_step(obs, actions, old_log_probs, old_values, returns, advantages,
                           clip_eps, ent_coef):
            loss, grads = loss_and_grad_fn(
                model, obs, actions, old_log_probs, old_values, returns, advantages,
                clip_eps, ent_coef,
            )
            actor_norm = sub_grad_norm(grads, "actor")
            critic_norm = sub_grad_norm(grads, "critic")
            clipped_grads, _ = clip_grad_norm(grads, config.max_grad_norm)
            optimizer.update(model, clipped_grads)
            return loss, actor_norm, critic_norm
    fps = FPSTracker()
    logger = MetricsLogger(config.log_path)
    stopper = EarlyStopper(
        config.target_return, config.target_patience, config.plateau_patience, config.min_delta
    )

    for epoch in range(config.epochs):
        # --- LR schedule ---
        current_lr = _lr_schedule(
            config.learning_rate, epoch, config.epochs, config.lr_schedule
        )
        optimizer.learning_rate = current_lr

        # --- Rollout ---
        obs_buf, act_buf, rew_buf, val_buf, done_buf, logp_buf, trunc_val_buf = (
            [], [], [], [], [], [], []
        )
        obs = env.reset()
        ep_returns, current_ep_return = [], 0.0

        fps.begin("rollout")
        for _ in range(config.steps_per_epoch):
            logits, value = model(obs[None, :])
            logits, value = logits[0], value[0]

            action = int(mx.random.categorical(logits).item())
            log_prob = (logits - mx.logsumexp(logits))[action]

            next_obs, reward, terminated, truncated = env.step(obs, action)
            # Force env-step compute to prevent MLX lazy-graph buildup across
            # the rollout (env outputs use mx.sin/mx.cos/mx.stack/mx.clip).
            mx.eval(next_obs)
            # Reset on either termination or truncation, but only terminated
            # should zero the GAE bootstrap (truncation is artificial).
            done = terminated or truncated

            obs_buf.append(obs)
            act_buf.append(action)
            rew_buf.append(reward)
            val_buf.append(float(value.item()))
            done_buf.append(terminated)  # bootstrap zeroing: terminated only
            logp_buf.append(log_prob)

            # When truncated (not terminated), bootstrap GAE with V(s_truncated)
            # — the state the episode was actually in when cut off — not
            # V(s_0 of the next episode) which would land in val_buf[t+1].
            if truncated and not terminated:
                _, trunc_val = model(next_obs[None, :])
                trunc_val_buf.append(float(trunc_val[0].item()))
            else:
                trunc_val_buf.append(None)

            current_ep_return += reward
            obs = env.reset() if done else next_obs

            if done:
                ep_returns.append(current_ep_return)
                current_ep_return = 0.0
        fps.end("rollout", config.steps_per_epoch, model.parameters())

        # Bootstrapping last value
        _, last_val = model(obs[None, :])
        val_buf.append(float(last_val[0].item()))

        returns, advantages, adv_mean, adv_std = compute_gae(
            rew_buf, val_buf, done_buf, trunc_val_buf, config.gamma, config.gae_lambda
        )

        obs_tensor = mx.stack(obs_buf)
        act_tensor = mx.array(act_buf)
        logp_tensor = mx.stack(logp_buf)
        old_values_tensor = mx.array(val_buf[:-1])  # rollout values (excl. bootstrap)

        # --- Metrics (pre-update) ---
        # Compute diagnostics on the model that generated the rollout, before
        # any SGD step. Computing them post-update (as before) described the
        # updated model's behavior on the old batch — a different policy.
        metrics = _compute_ppo_metrics(
            model, obs_tensor, act_tensor, logp_tensor, old_values_tensor,
            returns, advantages, config.clip_eps
        )

        # --- SGD updates (with minibatching) ---
        batch_size = obs_tensor.shape[0]
        mb_size = batch_size // config.num_minibatches
        # Shuffle indices for minibatching
        perm = mx.random.permutation(batch_size)

        fps.begin("update")
        actor_grad_norm = 0.0
        critic_grad_norm = 0.0
        first_mb_done = False
        for sgd_epoch in range(config.sgd_epochs):
            for mb_idx in range(config.num_minibatches):
                start = mb_idx * mb_size
                end = start + mb_size
                mb_perm = perm[start:end]
                mb_obs = obs_tensor[mb_perm]
                mb_act = act_tensor[mb_perm]
                mb_logp = logp_tensor[mb_perm]
                mb_old_val = old_values_tensor[mb_perm]
                mb_ret = returns[mb_perm]
                mb_adv = advantages[mb_perm]
                # Per-minibatch advantage normalization
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                if config.compile_updates:
                    loss, a_norm, c_norm = _compiled_step(
                        mb_obs, mb_act, mb_logp, mb_old_val, mb_ret, mb_adv,
                        config.clip_eps, config.ent_coef,
                    )
                    mx.eval(loss, a_norm, c_norm, _state)
                    if not first_mb_done:
                        actor_grad_norm = float(a_norm.item())
                        critic_grad_norm = float(c_norm.item())
                else:
                    loss, grads = loss_and_grad_fn(
                        model, mb_obs, mb_act, mb_logp, mb_old_val, mb_ret, mb_adv,
                        config.clip_eps, config.ent_coef,
                    )
                    # Capture pre-clip grad norms from the first minibatch of the
                    # first SGD epoch — gradients w.r.t. the rollout-generating
                    # model, before any in-epoch update.
                    if not first_mb_done:
                        actor_grad_norm = float(sub_grad_norm(grads, "actor").item())
                        critic_grad_norm = float(sub_grad_norm(grads, "critic").item())
                    grads, _ = clip_grad_norm(grads, config.max_grad_norm)
                    optimizer.update(model, grads)
                    mx.eval(model.parameters(), optimizer.state)
                first_mb_done = True
        fps.end("update", config.sgd_epochs * config.num_minibatches)

        metrics["actor_grad_norm"] = actor_grad_norm
        metrics["critic_grad_norm"] = critic_grad_norm
        metrics["advantage_mean"] = adv_mean
        metrics["advantage_std"] = adv_std
        metrics["learning_rate"] = current_lr

        # --- Eval ---
        do_eval = (epoch + 1) % config.eval_interval == 0 or epoch == 0
        if do_eval:
            eval_return, eval_length = _eval_ppo(model, eval_env, config.eval_episodes)
            metrics["eval_mean_return"] = eval_return
            metrics["eval_mean_length"] = eval_length

        # --- SPS ---
        metrics.update(fps.metrics())
        metrics["epoch"] = epoch + 1

        # --- Early stopping ---
        if do_eval and "eval_mean_return" in metrics:
            should_stop = stopper.update(metrics["eval_mean_return"])
            if should_stop:
                metrics["stopped_early"] = True
                metrics["stop_reason"] = stopper.stop_reason
                logger.log(metrics)
                print(f"[PPO Epoch {epoch + 1:03d}] Early stopping: {stopper.stop_reason}"
                      f" (eval_return={metrics['eval_mean_return']:.1f})")
                break

        logger.log(metrics)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            avg_ret = sum(ep_returns) / max(len(ep_returns), 1)
            ev_str = f" Eval: {metrics.get('eval_mean_return', 0):.1f}"
            print(f"[PPO Epoch {epoch + 1:03d}] Avg Return: {avg_ret:.2f}{ev_str}")
    else:
        # Loop completed without early stop
        pass

    logger.close()
    return model, logger.history


def train_ppo_vectorized(config: PPOConfig | None = None, **overrides) -> tuple[ActorCritic, list[dict]]:
    """Train PPO with vectorized environments.

    Uses :class:`CartPoleVectorEnv` with ``config.n_envs`` parallel envs.
    Collects ``steps_per_epoch`` total steps per epoch (not per env), so
    the rollout loop runs ``steps_per_epoch // n_envs`` iterations.

    .. warning::
        ``steps_per_epoch`` is the **total** number of env steps collected
        per epoch across all environments, not per-env. With ``n_envs=64``
        and ``steps_per_epoch=512``, each env runs ``512 // 64 = 8`` steps.
        If the per-env rollout length is too short relative to the episode
        horizon (``max_steps``), GAE advantage estimates degrade because
        they rely heavily on value-function bootstrapping rather than
        realized returns. Empirically, ``steps_per_epoch // n_envs``
        should be at least ``max_steps // 4`` for stable learning.

    Preserves all P0/P1 fixes:
    - GAE truncation bootstrap with V(s_truncated) (P0 #3)
    - Pre-clip grad norms from first SGD epoch (P0 #1)
    - Pre-update diagnostic metrics (P1 #6)
    - mx.eval at rollout boundary (P0 #4)
    - Entropy bonus with correct softmax axis (P1 #5)

    Returns
    -------
    (model, metrics_history)
    """
    if config is None:
        config = PPOConfig()
    if overrides:
        config = replace(config, **overrides)

    assert config.n_envs > 0, "n_envs must be > 0"
    n_envs = config.n_envs
    n_steps = config.steps_per_epoch // n_envs  # env iterations per epoch
    assert n_steps > 0, f"steps_per_epoch ({config.steps_per_epoch}) must be >= n_envs ({n_envs})"

    # Guardrail: warn if per-env rollout is too short for GAE quality.
    # Empirical sweep on CartPole showed degradation below max_steps // 4.
    min_rollout = config.max_steps // 4
    if n_steps < min_rollout:
        import warnings
        warnings.warn(
            f"Per-env rollout length is {n_steps} steps (steps_per_epoch="
            f"{config.steps_per_epoch} // n_envs={n_envs}), which is less "
            f"than max_steps//4 = {min_rollout}. GAE advantage estimates "
            f"may degrade — consider reducing n_envs or increasing "
            f"steps_per_epoch.",
            stacklevel=2,
        )

    if config.seed is not None:
        mx.random.seed(config.seed)

    env = CartPoleVectorEnv(n_envs=n_envs, max_steps=config.max_steps)
    eval_env = CartPoleEnv(max_steps=config.max_steps)  # eval stays scalar for simplicity
    model = ActorCritic(
        obs_dim=config.obs_dim, num_actions=config.num_actions, hidden_dim=config.hidden_dim
    )
    optimizer = optim.Adam(learning_rate=config.learning_rate, eps=1e-5)

    loss_and_grad_fn = nn.value_and_grad(model, ppo_loss)
    if config.compile_updates:
        _state = [model.state, optimizer.state]

        @partial(mx.compile, inputs=_state, outputs=_state)
        def _compiled_step(obs, actions, old_log_probs, old_values, returns, advantages,
                           clip_eps, ent_coef):
            loss, grads = loss_and_grad_fn(
                model, obs, actions, old_log_probs, old_values, returns, advantages,
                clip_eps, ent_coef,
            )
            actor_norm = sub_grad_norm(grads, "actor")
            critic_norm = sub_grad_norm(grads, "critic")
            clipped_grads, _ = clip_grad_norm(grads, config.max_grad_norm)
            optimizer.update(model, clipped_grads)
            return loss, actor_norm, critic_norm
    fps = FPSTracker()
    logger = MetricsLogger(config.log_path)
    stopper = EarlyStopper(
        config.target_return, config.target_patience, config.plateau_patience, config.min_delta
    )

    for epoch in range(config.epochs):
        # --- LR schedule ---
        current_lr = _lr_schedule(
            config.learning_rate, epoch, config.epochs, config.lr_schedule
        )
        optimizer.learning_rate = current_lr

        # --- Rollout (vectorized) ---
        # Collect (n_steps, n_envs, ...) tensors
        obs_buf = mx.zeros((n_steps, n_envs, config.obs_dim))
        act_buf = mx.zeros((n_steps, n_envs), dtype=mx.int32)
        rew_buf = mx.zeros((n_steps, n_envs))
        val_buf = mx.zeros((n_steps, n_envs))
        done_buf = mx.zeros((n_steps, n_envs))  # terminated only
        logp_buf = mx.zeros((n_steps, n_envs))
        trunc_buf = mx.zeros((n_steps, n_envs))  # truncated only
        trunc_val_buf = mx.zeros((n_steps, n_envs))

        obs = env.reset()  # (n_envs, obs_dim)
        ep_returns = []

        fps.begin("rollout")
        for t in range(n_steps):
            # Policy inference on all envs at once: (n_envs, obs_dim) -> (n_envs,)
            logits, value = model(obs)  # logits: (n_envs, num_actions), value: (n_envs,)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

            # Sample actions per env
            actions = mx.random.categorical(logits)  # (n_envs,)
            action_log_probs = log_probs[mx.arange(n_envs), actions]

            # Env step (vectorized) — returns pre_reset_state for V(s_truncated)
            next_obs, reward, terminated, truncated, pre_reset_state = env.step(obs, actions)
            # P0 #4: force eval at rollout boundary
            mx.eval(next_obs, reward, terminated, truncated, pre_reset_state)

            done = terminated | truncated

            # Store transitions
            obs_buf[t] = obs
            act_buf[t] = actions
            rew_buf[t] = reward
            val_buf[t] = value
            done_buf[t] = terminated.astype(mx.float32)  # terminated only for GAE
            logp_buf[t] = action_log_probs
            trunc_buf[t] = (truncated & ~terminated).astype(mx.float32)

            # P0 #3: For truncated (not terminated) envs, bootstrap GAE with
            # V(s_truncated). The env returns pre_reset_state = s_truncated
            # for truncated envs (before auto-reset). Compute V on it.
            _, pre_reset_val = model(pre_reset_state)
            trunc_val_buf[t] = pre_reset_val

            obs = next_obs

        fps.end("rollout", config.steps_per_epoch, model.parameters(), obs)

        # Bootstrap last value: V(obs) for envs that didn't terminate
        _, last_val = model(obs[None, :]) if n_envs == 1 else model(obs)
        if n_envs == 1:
            last_val = last_val.squeeze(0)

        # Build values tensor: (n_steps, n_envs) + last_val -> (n_steps+1, n_envs)
        val_buf_full = mx.concatenate([val_buf, last_val[None, :]], axis=0)

        # Compute GAE (vectorized)
        returns, advantages, adv_mean, adv_std = compute_gae_vectorized(
            rew_buf, val_buf_full, done_buf, trunc_buf, trunc_val_buf,
            config.gamma, config.gae_lambda,
        )

        # Flatten (n_steps, n_envs, ...) -> (n_steps * n_envs, ...)
        obs_flat = obs_buf.reshape(-1, config.obs_dim)
        act_flat = act_buf.reshape(-1)
        logp_flat = logp_buf.reshape(-1)
        old_values_flat = val_buf.reshape(-1)  # rollout values (excl. bootstrap)
        returns_flat = returns.reshape(-1)
        adv_flat = advantages.reshape(-1)

        # --- Metrics (pre-update) --- (P1 #6)
        metrics = _compute_ppo_metrics(
            model, obs_flat, act_flat, logp_flat, old_values_flat,
            returns_flat, adv_flat, config.clip_eps
        )

        # --- SGD updates (with minibatching) ---
        batch_size = obs_flat.shape[0]
        mb_size = batch_size // config.num_minibatches
        perm = mx.random.permutation(batch_size)

        fps.begin("update")
        actor_grad_norm = 0.0
        critic_grad_norm = 0.0
        first_mb_done = False
        for sgd_epoch in range(config.sgd_epochs):
            for mb_idx in range(config.num_minibatches):
                start = mb_idx * mb_size
                end = start + mb_size
                mb_perm = perm[start:end]
                mb_obs = obs_flat[mb_perm]
                mb_act = act_flat[mb_perm]
                mb_logp = logp_flat[mb_perm]
                mb_old_val = old_values_flat[mb_perm]
                mb_ret = returns_flat[mb_perm]
                mb_adv = adv_flat[mb_perm]
                # Per-minibatch advantage normalization
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                if config.compile_updates:
                    loss, a_norm, c_norm = _compiled_step(
                        mb_obs, mb_act, mb_logp, mb_old_val, mb_ret, mb_adv,
                        config.clip_eps, config.ent_coef,
                    )
                    mx.eval(loss, a_norm, c_norm, _state)
                    if not first_mb_done:
                        actor_grad_norm = float(a_norm.item())
                        critic_grad_norm = float(c_norm.item())
                else:
                    loss, grads = loss_and_grad_fn(
                        model, mb_obs, mb_act, mb_logp, mb_old_val, mb_ret, mb_adv,
                        config.clip_eps, config.ent_coef,
                    )
                    # P0 #1: capture pre-clip grad norms from first minibatch
                    if not first_mb_done:
                        actor_grad_norm = float(sub_grad_norm(grads, "actor").item())
                        critic_grad_norm = float(sub_grad_norm(grads, "critic").item())
                    grads, _ = clip_grad_norm(grads, config.max_grad_norm)
                    optimizer.update(model, grads)
                    mx.eval(model.parameters(), optimizer.state)
                first_mb_done = True
        fps.end("update", config.sgd_epochs * config.num_minibatches)

        metrics["actor_grad_norm"] = actor_grad_norm
        metrics["critic_grad_norm"] = critic_grad_norm
        metrics["advantage_mean"] = adv_mean
        metrics["advantage_std"] = adv_std
        metrics["learning_rate"] = current_lr

        # --- Eval ---
        do_eval = (epoch + 1) % config.eval_interval == 0 or epoch == 0
        if do_eval:
            eval_return, eval_length = _eval_ppo(model, eval_env, config.eval_episodes)
            metrics["eval_mean_return"] = eval_return
            metrics["eval_mean_length"] = eval_length

        # --- SPS ---
        metrics.update(fps.metrics())
        metrics["epoch"] = epoch + 1

        # --- Early stopping ---
        if do_eval and "eval_mean_return" in metrics:
            should_stop = stopper.update(metrics["eval_mean_return"])
            if should_stop:
                metrics["stopped_early"] = True
                metrics["stop_reason"] = stopper.stop_reason
                logger.log(metrics)
                print(f"[PPO Epoch {epoch + 1:03d}] Early stopping: {stopper.stop_reason}"
                      f" (eval_return={metrics['eval_mean_return']:.1f})")
                break

        logger.log(metrics)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            ev_str = f" Eval: {metrics.get('eval_mean_return', 0):.1f}"
            print(f"[PPO Epoch {epoch + 1:03d}]{ev_str}")
    else:
        pass

    logger.close()
    return model, logger.history
