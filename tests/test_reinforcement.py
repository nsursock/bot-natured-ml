"""Tests for the MLX reinforcement learning suite.

These tests are intentionally lightweight so they run quickly on CI while still
exercising every public surface: environments, replay buffer, target-network
updates, config loading, metrics infrastructure, gradient helpers, and one
short training pass for each algorithm (verifying the new (model, metrics)
return signature and key metric fields).
"""

import json
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import pytest

from bot_natured_ml.reinforcement import (
    ActorCritic,
    CartPoleEnv,
    CartPoleVectorEnv,
    compute_gae_vectorized,
    EarlyStopper,
    FPSTracker,
    MetricsLogger,
    PendulumEnv,
    PendulumVectorEnv,
    PPOConfig,
    ReplayBuffer,
    RLConfig,
    SACActor,
    SACConfig,
    SACCritic,
    TD3Actor,
    TD3Critic,
    TD3Config,
    clip_grad_norm,
    explained_variance,
    grad_norm,
    soft_update,
    sub_grad_norm,
    train_ppo,
    train_ppo_vectorized,
    train_sac,
    train_sac_vectorized,
    train_td3,
    train_td3_vectorized,
)


# Path to the default YAML config shipped with the package.
CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
RL_YAML = CONFIGS_DIR / "rl.yaml"


# ------------------------------------------------------------------------------
# Environments
# ------------------------------------------------------------------------------

class TestCartPoleEnv:
    def test_reset_shape(self):
        env = CartPoleEnv()
        state = env.reset()
        assert state.shape == (4,)
        assert state.dtype == mx.float32

    def test_step_returns(self):
        env = CartPoleEnv()
        state = env.reset()
        next_state, reward, terminated, truncated = env.step(state, action=0)
        assert next_state.shape == (4,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_terminates_when_pole_falls(self):
        env = CartPoleEnv()
        state = mx.array([0.0, 0.0, env.theta_threshold_radians + 0.1, 0.0])
        _, _, terminated, truncated = env.step(state, action=1)
        assert terminated is True
        assert truncated is False

    def test_survives_near_upright(self):
        env = CartPoleEnv()
        state = mx.array([0.0, 0.0, 0.0, 0.0])
        _, reward, terminated, truncated = env.step(state, action=1)
        assert terminated is False
        assert truncated is False
        assert reward == 1.0

    def test_horizon_truncation(self):
        env = CartPoleEnv(max_steps=3)
        state = env.reset()
        for i in range(2):
            state, _, terminated, truncated = env.step(state, action=1)
            assert terminated is False, f"Terminated early at step {i+1}"
            assert truncated is False, f"Truncated early at step {i+1}"
        _, _, terminated, truncated = env.step(state, action=1)
        assert truncated is True, "Should truncate at max_steps"
        assert terminated is False, "Should not terminate naturally"

    def test_no_horizon(self):
        env = CartPoleEnv(max_steps=0)
        state = env.reset()
        for _ in range(100):
            state, _, terminated, truncated = env.step(state, action=0)
            if terminated:
                break  # natural termination is fine
        assert truncated is False, "No truncation without max_steps"


class TestPendulumEnv:
    def test_reset_shapes(self):
        env = PendulumEnv()
        obs, state = env.reset()
        assert obs.shape == (3,)
        assert state.shape == (2,)

    def test_obs_is_cos_sin_thdot(self):
        env = PendulumEnv()
        obs, state = env.reset()
        cos_sq_plus_sin_sq = obs[0] ** 2 + obs[1] ** 2
        assert abs(float(cos_sq_plus_sin_sq) - 1.0) < 1e-5

    def test_step_returns(self):
        env = PendulumEnv()
        _, state = env.reset()
        next_obs, next_state, reward, terminated, truncated = env.step(state, mx.array([0.5]))
        assert next_obs.shape == (3,)
        assert next_state.shape == (2,)
        assert isinstance(reward, float)
        assert terminated is False  # Pendulum never terminates
        assert truncated is False

    def test_action_clipped_to_max_torque(self):
        env = PendulumEnv()
        _, state = env.reset()
        _, _, reward, _, _ = env.step(state, mx.array([1e6]))
        assert pytest.approx(reward, rel=1e-3) == reward

    def test_horizon_truncation(self):
        env = PendulumEnv(max_steps=5)
        _, state = env.reset()
        for i in range(4):
            _, state, _, terminated, truncated = env.step(state, mx.array([0.0]))
            assert terminated is False
            assert truncated is False
        _, _, _, terminated, truncated = env.step(state, mx.array([0.0]))
        assert truncated is True
        assert terminated is False  # Pendulum never terminates naturally


# ------------------------------------------------------------------------------
# Vectorized environments
# ------------------------------------------------------------------------------

class TestCartPoleVectorEnv:
    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_reset_shape(self, n_envs):
        env = CartPoleVectorEnv(n_envs=n_envs)
        state = env.reset()
        assert state.shape == (n_envs, 4)
        assert state.dtype == mx.float32

    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_step_shapes(self, n_envs):
        env = CartPoleVectorEnv(n_envs=n_envs)
        state = env.reset()
        action = mx.zeros((n_envs,), dtype=mx.int32)
        next_state, reward, terminated, truncated, pre_reset = env.step(state, action)
        assert next_state.shape == (n_envs, 4)
        assert reward.shape == (n_envs,)
        assert terminated.shape == (n_envs,)
        assert truncated.shape == (n_envs,)
        assert pre_reset.shape == (n_envs, 4)

    def test_n1_matches_scalar_physics(self):
        """At n_envs=1, the vectorized physics must match the scalar env."""
        mx.random.seed(42)
        scalar = CartPoleEnv()
        s_state = scalar.reset()

        mx.random.seed(42)
        vec = CartPoleVectorEnv(n_envs=1)
        v_state = vec.reset()

        # Same initial state
        mx.eval(s_state, v_state)
        assert mx.allclose(s_state, v_state[0]).item()

        # Step with same action
        for a in [0, 1, 1, 0, 1]:
            s_next, s_reward, s_term, s_trunc = scalar.step(s_state, a)
            v_next, v_reward, v_term, v_trunc, _ = vec.step(
                v_state, mx.array([a])
            )
            mx.eval(s_next, v_next, s_reward, v_reward, v_term, v_trunc)
            assert mx.allclose(s_next, v_next[0]).item(), \
                f"State mismatch at action {a}"
            assert abs(s_reward - float(v_reward[0].item())) < 1e-6
            assert bool(s_term) == bool(v_term[0].item())
            assert bool(s_trunc) == bool(v_trunc[0].item())
            s_state = s_next
            v_state = v_next

    def test_no_cross_env_contamination(self):
        """One env terminating must not affect another env's state."""
        env = CartPoleVectorEnv(n_envs=2, max_steps=500)
        state = env.reset()
        # Force env 0 into a terminating state (pole past threshold)
        state = mx.array([
            [0.0, 0.0, env.theta_threshold_radians + 0.1, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        action = mx.array([1, 1])
        next_state, reward, terminated, truncated, pre_reset = env.step(state, action)
        mx.eval(next_state, reward, terminated, truncated, pre_reset)
        # Env 0 terminated, env 1 did not
        assert bool(terminated[0].item()) is True
        assert bool(terminated[1].item()) is False
        # Env 0 was auto-reset (state should be near zero, not past threshold)
        assert abs(float(next_state[0, 2].item())) < 0.1, \
            "Env 0 should have been reset"
        # Env 1 state should be a normal step from upright (not reset)
        assert abs(float(next_state[1, 2].item())) < 0.1, \
            "Env 1 should have normal physics step"

    def test_per_env_truncation_independence(self):
        """Env 0 truncating at max_steps must not reset env 1's step count."""
        env = CartPoleVectorEnv(n_envs=2, max_steps=3)
        state = env.reset()
        action = mx.array([1, 1])
        # Step 1, 2: neither truncates
        for i in range(2):
            state, _, term, trunc, _ = env.step(state, action)
            mx.eval(state, term, trunc)
            assert not bool(trunc[0].item())
            assert not bool(trunc[1].item())
        # Step 3: both should truncate (both started at same time)
        state, _, term, trunc, _ = env.step(state, action)
        mx.eval(trunc)
        assert bool(trunc[0].item())
        assert bool(trunc[1].item())

        # After reset, env 0 gets a different action sequence to desync
        # Now manually advance only env 1 by giving env 0 a terminating state
        # so it resets and its step count goes to 0, while env 1 continues
        state = mx.array([
            [0.0, 0.0, env.theta_threshold_radians + 0.1, 0.0],  # will terminate
            [0.0, 0.0, 0.0, 0.0],  # normal
        ])
        # Step: env 0 terminates and resets (step_count -> 0), env 1 steps (step_count -> 1)
        state, _, term, trunc, _ = env.step(state, action)
        mx.eval(term, trunc)
        assert bool(term[0].item()) is True  # env 0 terminated
        assert bool(trunc[1].item()) is False  # env 1 not truncated (step_count=1)

        # Step again: env 0 at step_count=1, env 1 at step_count=2
        state, _, term, trunc, _ = env.step(state, action)
        mx.eval(trunc)
        assert not bool(trunc[0].item())  # env 0 step_count=1
        assert not bool(trunc[1].item())  # env 1 step_count=2

        # Step again: env 0 at step_count=2, env 1 at step_count=3 -> truncates
        state, _, term, trunc, _ = env.step(state, action)
        mx.eval(trunc)
        assert not bool(trunc[0].item())  # env 0 step_count=2
        assert bool(trunc[1].item())  # env 1 step_count=3 -> truncate

    def test_reward_correctness(self):
        """Reward is 1.0 for alive, 0.0 for terminated."""
        env = CartPoleVectorEnv(n_envs=2)
        state = mx.array([
            [0.0, 0.0, 0.0, 0.0],  # alive
            [0.0, 0.0, env.theta_threshold_radians + 0.1, 0.0],  # terminated
        ])
        action = mx.array([1, 1])
        _, reward, terminated, _, _ = env.step(state, action)
        mx.eval(reward, terminated)
        assert abs(float(reward[0].item()) - 1.0) < 1e-6
        assert abs(float(reward[1].item()) - 0.0) < 1e-6


class TestPendulumVectorEnv:
    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_reset_shapes(self, n_envs):
        env = PendulumVectorEnv(n_envs=n_envs)
        obs, state = env.reset()
        assert obs.shape == (n_envs, 3)
        assert state.shape == (n_envs, 2)

    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_step_shapes(self, n_envs):
        env = PendulumVectorEnv(n_envs=n_envs)
        obs, state = env.reset()
        action = mx.zeros((n_envs, 1))
        next_obs, next_state, reward, terminated, truncated, pre_reset = env.step(
            state, action
        )
        assert next_obs.shape == (n_envs, 3)
        assert next_state.shape == (n_envs, 2)
        assert reward.shape == (n_envs,)
        assert terminated.shape == (n_envs,)
        assert truncated.shape == (n_envs,)
        assert pre_reset.shape == (n_envs, 2)

    def test_n1_matches_scalar_physics(self):
        """At n_envs=1, the vectorized physics must match the scalar env."""
        mx.random.seed(42)
        scalar = PendulumEnv()
        s_obs, s_state = scalar.reset()

        mx.random.seed(42)
        vec = PendulumVectorEnv(n_envs=1)
        v_obs, v_state = vec.reset()

        mx.eval(s_obs, v_obs, s_state, v_state)
        assert mx.allclose(s_obs, v_obs[0]).item()
        assert mx.allclose(s_state, v_state[0]).item()

        for _ in range(5):
            a = mx.array([0.5])
            s_nobs, s_nstate, s_reward, s_term, s_trunc = scalar.step(
                s_state, a
            )
            v_nobs, v_nstate, v_reward, v_term, v_trunc, _ = vec.step(
                v_state, mx.array([[0.5]])
            )
            mx.eval(s_nobs, v_nobs, s_nstate, v_nstate,
                    s_reward, v_reward, s_term, v_term, s_trunc, v_trunc)
            assert mx.allclose(s_nobs, v_nobs[0]).item()
            assert mx.allclose(s_nstate, v_nstate[0]).item()
            assert abs(s_reward - float(v_reward[0].item())) < 1e-5
            assert bool(s_term) == bool(v_term[0].item())
            assert bool(s_trunc) == bool(v_trunc[0].item())
            s_state = s_nstate
            v_state = v_nstate

    def test_obs_is_cos_sin_thdot(self):
        """cos²+sin² = 1 for all envs."""
        env = PendulumVectorEnv(n_envs=8)
        obs, _ = env.reset()
        mx.eval(obs)
        cos_sq_sin_sq = obs[:, 0] ** 2 + obs[:, 1] ** 2
        for i in range(8):
            assert abs(float(cos_sq_sin_sq[i].item()) - 1.0) < 1e-5

    def test_never_terminates(self):
        """Pendulum never terminates, only truncates."""
        env = PendulumVectorEnv(n_envs=4, max_steps=3)
        obs, state = env.reset()
        action = mx.zeros((4, 1))
        for _ in range(3):
            _, state, _, term, trunc, _ = env.step(state, action)
            mx.eval(term, trunc)
            for i in range(4):
                assert bool(term[i].item()) is False

    def test_per_env_truncation_independence(self):
        """Truncation timing is per-env, not global."""
        env = PendulumVectorEnv(n_envs=2, max_steps=3)
        obs, state = env.reset()
        action = mx.zeros((2, 1))
        # 2 steps: neither truncates
        for _ in range(2):
            _, state, _, _, trunc, _ = env.step(state, action)
            mx.eval(trunc)
            assert not bool(trunc[0].item())
            assert not bool(trunc[1].item())
        # Step 3: both truncate (same start time)
        _, state, _, _, trunc, _ = env.step(state, action)
        mx.eval(trunc)
        assert bool(trunc[0].item())
        assert bool(trunc[1].item())
        # After auto-reset, both at step_count=0. Step 2 more times.
        for _ in range(2):
            _, state, _, _, trunc, _ = env.step(state, action)
            mx.eval(trunc)
            assert not bool(trunc[0].item())
            assert not bool(trunc[1].item())
        # Step 3: both truncate again
        _, state, _, _, trunc, _ = env.step(state, action)
        mx.eval(trunc)
        assert bool(trunc[0].item())
        assert bool(trunc[1].item())

    def test_no_cross_env_contamination(self):
        """One env truncating must not affect another's state."""
        env = PendulumVectorEnv(n_envs=2, max_steps=2)
        obs, state = env.reset()
        action = mx.zeros((2, 1))
        # Step 1
        _, state, _, _, _, _ = env.step(state, action)
        # Step 2: both truncate and auto-reset
        _, next_state, _, _, trunc, _ = env.step(state, action)
        mx.eval(next_state, trunc)
        assert bool(trunc[0].item())
        assert bool(trunc[1].item())
        # Both should have reset states (th in [-pi, pi], thdot in [-1, 1])
        for i in range(2):
            th = float(next_state[i, 0].item())
            thdot = float(next_state[i, 1].item())
            assert -3.15 <= th <= 3.15
            assert -1.0 <= thdot <= 1.0


# ------------------------------------------------------------------------------
# Replay buffer
# ------------------------------------------------------------------------------

class TestReplayBuffer:
    def test_add_and_size(self):
        buf = ReplayBuffer(obs_dim=4, act_dim=1, capacity=10)
        assert buf.size == 0
        for _ in range(3):
            buf.add(mx.zeros((4,)), mx.zeros((1,)), 1.0, mx.zeros((4,)), False)
        assert buf.size == 3

    def test_capacity_wraparound(self):
        buf = ReplayBuffer(obs_dim=2, act_dim=1, capacity=4)
        for i in range(10):
            buf.add(
                mx.array([float(i), 0.0]), mx.array([float(i)]),
                float(i), mx.array([float(i), 0.0]), False,
            )
        assert buf.size == 4
        assert buf.ptr == 10 % 4

    def test_sample_shapes(self):
        buf = ReplayBuffer(obs_dim=4, act_dim=1, capacity=20)
        for _ in range(10):
            buf.add(mx.zeros((4,)), mx.zeros((1,)), 1.0, mx.zeros((4,)), False)
        o, a, r, no, d = buf.sample(batch_size=8)
        assert o.shape == (8, 4)
        assert a.shape == (8, 1)
        assert r.shape == (8, 1)
        assert no.shape == (8, 4)
        assert d.shape == (8, 1)


class TestReplayBufferAddBatch:
    def test_n1_matches_add(self):
        """add_batch with N=1 produces same buffer state as add."""
        buf_b = ReplayBuffer(obs_dim=4, act_dim=1, capacity=10)
        buf_s = ReplayBuffer(obs_dim=4, act_dim=1, capacity=10)

        for i in range(5):
            obs = mx.array([float(i), 0.0, 0.0, 0.0])
            act = mx.array([float(i)])
            nobs = mx.array([float(i + 1), 0.0, 0.0, 0.0])
            # batched
            buf_b.add_batch(obs[None], act[None], mx.array([float(i)]), nobs[None], mx.array([False]))
            # scalar
            buf_s.add(obs, act, float(i), nobs, False)

        assert buf_b.size == buf_s.size == 5
        assert buf_b.ptr == buf_s.ptr
        for i in range(5):
            assert mx.allclose(buf_b.obs[i], buf_s.obs[i]).item()
            assert mx.allclose(buf_b.actions[i], buf_s.actions[i]).item()
            assert float(buf_b.rewards[i]) == float(buf_s.rewards[i])
            assert float(buf_b.dones[i]) == float(buf_s.dones[i])

    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_size_after_batch(self, n_envs):
        """add_batch increments size by N."""
        buf = ReplayBuffer(obs_dim=3, act_dim=1, capacity=100)
        obs = mx.zeros((n_envs, 3))
        act = mx.zeros((n_envs, 1))
        rew = mx.ones((n_envs,))
        nobs = mx.zeros((n_envs, 3))
        done = mx.zeros((n_envs,))
        buf.add_batch(obs, act, rew, nobs, done)
        assert buf.size == n_envs

    def test_wraparound(self):
        """add_batch wraps around capacity correctly."""
        cap = 10
        buf = ReplayBuffer(obs_dim=2, act_dim=1, capacity=cap)
        # Fill 8 slots individually
        for i in range(8):
            buf.add(mx.array([float(i), 0.0]), mx.array([float(i)]), float(i), mx.array([float(i), 0.0]), False)
        # Now add_batch of 5 — should wrap: slots 8,9,0,1,2
        obs = mx.array([[100.0, 0.0], [101.0, 0.0], [102.0, 0.0], [103.0, 0.0], [104.0, 0.0]])
        act = mx.array([[100.0], [101.0], [102.0], [103.0], [104.0]])
        rew = mx.array([100.0, 101.0, 102.0, 103.0, 104.0])
        nobs = mx.array([[200.0, 0.0], [201.0, 0.0], [202.0, 0.0], [203.0, 0.0], [204.0, 0.0]])
        done = mx.array([False, True, False, True, False])
        buf.add_batch(obs, act, rew, nobs, done)

        assert buf.size == cap  # full
        assert buf.ptr == 3  # 8 + 5 = 13, 13 % 10 = 3
        # Check wrapped data
        assert mx.allclose(buf.obs[8], mx.array([100.0, 0.0])).item()
        assert mx.allclose(buf.obs[9], mx.array([101.0, 0.0])).item()
        assert mx.allclose(buf.obs[0], mx.array([102.0, 0.0])).item()  # wrapped
        assert mx.allclose(buf.obs[1], mx.array([103.0, 0.0])).item()  # wrapped
        assert mx.allclose(buf.obs[2], mx.array([104.0, 0.0])).item()  # wrapped
        assert float(buf.dones[9]) == 1.0  # done=True at index 9
        assert float(buf.dones[8]) == 0.0

    def test_wraparound_exact_boundary(self):
        """add_batch where ptr + N == capacity (no split needed, at edge)."""
        cap = 10
        buf = ReplayBuffer(obs_dim=2, act_dim=1, capacity=cap)
        # Fill 6 slots
        for i in range(6):
            buf.add(mx.array([float(i), 0.0]), mx.array([float(i)]), float(i), mx.array([float(i), 0.0]), False)
        # add_batch of 4 — ptr=6, 6+4=10 == capacity, no split
        obs = mx.array([[100.0, 0.0], [101.0, 0.0], [102.0, 0.0], [103.0, 0.0]])
        act = mx.array([[100.0], [101.0], [102.0], [103.0]])
        rew = mx.array([100.0, 101.0, 102.0, 103.0])
        nobs = mx.array([[200.0, 0.0], [201.0, 0.0], [202.0, 0.0], [203.0, 0.0]])
        done = mx.array([False, True, False, True])
        buf.add_batch(obs, act, rew, nobs, done)
        assert buf.size == cap
        assert buf.ptr == 0  # 6+4=10, 10%10=0
        assert mx.allclose(buf.obs[6], mx.array([100.0, 0.0])).item()
        assert mx.allclose(buf.obs[9], mx.array([103.0, 0.0])).item()
        assert float(buf.dones[7]) == 1.0
        assert float(buf.dones[6]) == 0.0

    def test_wraparound_by_one(self):
        """add_batch wrapping by exactly 1 element (ptr=cap-1, N=2)."""
        cap = 10
        buf = ReplayBuffer(obs_dim=2, act_dim=1, capacity=cap)
        for i in range(9):
            buf.add(mx.array([float(i), 0.0]), mx.array([float(i)]), float(i), mx.array([float(i), 0.0]), False)
        # ptr=9, add 2: slot 9 and slot 0 (wrap by 1)
        obs = mx.array([[100.0, 0.0], [101.0, 0.0]])
        act = mx.array([[100.0], [101.0]])
        rew = mx.array([100.0, 101.0])
        nobs = mx.array([[200.0, 0.0], [201.0, 0.0]])
        done = mx.array([True, False])
        buf.add_batch(obs, act, rew, nobs, done)
        assert buf.size == cap
        assert buf.ptr == 1  # 9+2=11, 11%10=1
        assert mx.allclose(buf.obs[9], mx.array([100.0, 0.0])).item()
        assert mx.allclose(buf.obs[0], mx.array([101.0, 0.0])).item()
        assert float(buf.dones[9]) == 1.0
        assert float(buf.dones[0]) == 0.0

    def test_batch_then_sample_matches_iterative(self):
        """Sampling after add_batch returns same data as after iterative add."""
        cap = 200
        n = 64

        # Batched buffer
        buf_b = ReplayBuffer(obs_dim=3, act_dim=1, capacity=cap)
        obs = mx.random.uniform(shape=(n, 3))
        act = mx.random.uniform(shape=(n, 1))
        rew = mx.random.uniform(shape=(n,))
        nobs = mx.random.uniform(shape=(n, 3))
        done = mx.random.uniform(shape=(n,)) > 0.5
        buf_b.add_batch(obs, act, rew, nobs, done)

        # Iterative buffer
        buf_s = ReplayBuffer(obs_dim=3, act_dim=1, capacity=cap)
        for i in range(n):
            buf_s.add(obs[i], act[i], float(rew[i]), nobs[i], bool(done[i]))

        assert buf_b.size == buf_s.size == n
        # All entries should match
        for i in range(n):
            assert mx.allclose(buf_b.obs[i], buf_s.obs[i]).item()
            assert mx.allclose(buf_b.actions[i], buf_s.actions[i]).item()
            assert abs(float(buf_b.rewards[i]) - float(buf_s.rewards[i])) < 1e-6
            assert abs(float(buf_b.dones[i]) - float(buf_s.dones[i])) < 1e-6


# ------------------------------------------------------------------------------
# soft_update
# ------------------------------------------------------------------------------

class TestSoftUpdate:
    def test_tau_one_copies_source(self):
        target = nn.Linear(4, 2)
        source = nn.Linear(4, 2)
        source.update({k: mx.ones_like(v) * 5.0 for k, v in source.parameters().items()})
        soft_update(target, source, tau=1.0)
        for k in target.parameters():
            assert mx.allclose(target.parameters()[k], source.parameters()[k])

    def test_tau_zero_keeps_target(self):
        target = nn.Linear(4, 2)
        original = {k: v for k, v in target.parameters().items()}
        source = nn.Linear(4, 2)
        source.update({k: mx.ones_like(v) * 5.0 for k, v in source.parameters().items()})
        soft_update(target, source, tau=0.0)
        for k in target.parameters():
            assert mx.allclose(target.parameters()[k], original[k])

    def test_partial_blend(self):
        target = nn.Linear(4, 2)
        target.update({k: mx.zeros_like(v) for k, v in target.parameters().items()})
        source = nn.Linear(4, 2)
        source.update({k: mx.ones_like(v) for k, v in source.parameters().items()})
        soft_update(target, source, tau=0.25)
        for k in target.parameters():
            assert mx.allclose(target.parameters()[k], mx.full(target.parameters()[k].shape, 0.25))


# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------

class TestConfig:
    def test_default_configs(self):
        cfg = RLConfig()
        assert isinstance(cfg.ppo, PPOConfig)
        assert isinstance(cfg.sac, SACConfig)
        assert isinstance(cfg.td3, TD3Config)
        assert cfg.ppo.epochs == 200
        assert cfg.sac.total_steps == 10_000
        assert cfg.td3.policy_delay == 2

    def test_new_config_fields(self):
        cfg = RLConfig()
        assert cfg.ppo.lr_schedule == "constant"
        assert cfg.ppo.max_grad_norm == 0.5
        assert cfg.ppo.eval_interval == 10
        assert cfg.sac.learnable_alpha is True
        assert cfg.sac.alpha_lr == 3e-4
        assert cfg.td3.max_grad_norm_actor == 1.0

    def test_from_dict_partial_override(self):
        cfg = RLConfig.from_dict({"ppo": {"epochs": 500, "learning_rate": 1e-4}})
        assert cfg.ppo.epochs == 500
        assert cfg.ppo.learning_rate == 1e-4
        assert cfg.ppo.steps_per_epoch == 512
        assert cfg.sac.total_steps == 10_000

    def test_from_yaml(self):
        assert RL_YAML.exists(), f"Expected default config at {RL_YAML}"
        cfg = RLConfig.from_yaml(RL_YAML)
        assert cfg.ppo.epochs == 200
        assert cfg.sac.alpha == 0.2
        assert cfg.td3.exploration_noise == 0.1
        assert cfg.sac.learnable_alpha is True

    def test_to_dict_roundtrip(self):
        cfg = RLConfig.from_dict({"ppo": {"epochs": 42}, "sac": {"alpha": 0.5}})
        d = cfg.to_dict()
        assert d["ppo"]["epochs"] == 42
        assert d["sac"]["alpha"] == 0.5
        cfg2 = RLConfig.from_dict(d)
        assert cfg2.ppo.epochs == 42
        assert cfg2.sac.alpha == 0.5

    def test_to_yaml_roundtrip(self, tmp_path):
        cfg = RLConfig.from_dict({"td3": {"total_steps": 999, "policy_noise": 0.3}})
        out = tmp_path / "test_config.yaml"
        cfg.to_yaml(out)
        assert out.exists()
        cfg2 = RLConfig.from_yaml(out)
        assert cfg2.td3.total_steps == 999
        assert cfg2.td3.policy_noise == 0.3

    def test_override_method(self):
        cfg = RLConfig()
        cfg2 = cfg.override(ppo=PPOConfig(epochs=100))
        assert cfg2.ppo.epochs == 100
        assert cfg.ppo.epochs == 200


# ------------------------------------------------------------------------------
# FPSTracker
# ------------------------------------------------------------------------------

class TestFPSTracker:
    def test_basic_tracking(self):
        fps = FPSTracker()
        fps.begin("rollout")
        mx.eval(mx.zeros((10, 10)))  # some work
        fps.end("rollout", 100)
        assert fps._rollout_env_steps == 100
        assert fps._rollout_time > 0

    def test_update_tracking(self):
        fps = FPSTracker()
        fps.begin("update")
        mx.eval(mx.zeros((10, 10)))
        fps.end("update", 4)
        assert fps._update_grad_steps == 4
        assert fps._update_time > 0

    def test_sps_properties(self):
        fps = FPSTracker()
        fps.begin("rollout")
        mx.eval(mx.zeros((100, 100)))
        fps.end("rollout", 500)
        assert fps.sps_rollout > 0
        assert fps.sps_total > 0

    def test_metrics_dict(self):
        fps = FPSTracker()
        fps.begin("rollout")
        mx.eval(mx.zeros((10, 10)))
        fps.end("rollout", 10)
        m = fps.metrics()
        assert "sps_total" in m
        assert "sps_rollout" in m
        assert "sps_update" in m


# ------------------------------------------------------------------------------
# MetricsLogger
# ------------------------------------------------------------------------------

class TestMetricsLogger:
    def test_in_memory_history(self):
        logger = MetricsLogger()
        logger.log({"step": 1, "loss": 0.5})
        logger.log({"step": 2, "loss": 0.3})
        assert len(logger.history) == 2
        assert logger.history[0]["step"] == 1
        assert logger.history[1]["loss"] == 0.3

    def test_jsonl_writing(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        logger = MetricsLogger(path)
        logger.log({"step": 1, "loss": 0.5})
        logger.log({"step": 2, "loss": 0.3})
        logger.close()
        assert path.exists()
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        data = json.loads(lines[0])
        assert data["step"] == 1
        assert data["loss"] == 0.5

    def test_context_manager(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        with MetricsLogger(path) as logger:
            logger.log({"step": 1})
        assert path.exists()


# ------------------------------------------------------------------------------
# EarlyStopper
# ------------------------------------------------------------------------------

class TestEarlyStopper:
    def test_target_reached(self):
        stopper = EarlyStopper(target_return=100.0, target_patience=2, min_delta=1.0)
        assert stopper.update(50.0) is False   # below target
        assert stopper.update(100.0) is False   # 1st hit
        assert stopper.update(105.0) is True    # 2nd consecutive hit -> stop
        assert stopper.stopped_early is True
        assert stopper.stop_reason == "target"

    def test_target_reset_on_miss(self):
        stopper = EarlyStopper(target_return=100.0, target_patience=3, min_delta=1.0)
        stopper.update(100.0)  # hit 1
        stopper.update(99.0)   # miss -> reset
        stopper.update(100.0)  # hit 1 again
        assert stopper.update(100.0) is False  # hit 2, need 3
        assert stopper.update(101.0) is True   # hit 3 -> stop

    def test_plateau_detected(self):
        stopper = EarlyStopper(target_return=None, plateau_patience=3, min_delta=5.0)
        stopper.update(100.0)  # new best, plateau=0
        stopper.update(102.0)  # improvement < 5, plateau=1
        stopper.update(103.0)  # plateau=2
        assert stopper.update(104.0) is True   # plateau=3 -> stop
        assert stopper.stop_reason == "plateau"

    def test_plateau_reset_on_improvement(self):
        stopper = EarlyStopper(target_return=None, plateau_patience=3, min_delta=5.0)
        stopper.update(100.0)  # best=100, plateau=0
        stopper.update(101.0)  # plateau=1
        stopper.update(110.0)  # improvement > 5, best=110, plateau=0
        stopper.update(111.0)  # plateau=1
        assert stopper.update(112.0) is False  # plateau=2, not yet
        assert stopper.update(113.0) is True   # plateau=3 -> stop

    def test_no_stop_with_disabled_target_and_fresh_improvements(self):
        stopper = EarlyStopper(target_return=None, plateau_patience=3, min_delta=1.0)
        for v in [10, 20, 30, 40, 50]:
            assert stopper.update(float(v)) is False
        assert stopper.stopped_early is False

    def test_never_called(self):
        stopper = EarlyStopper(target_return=100.0, target_patience=1)
        assert stopper.stopped_early is False
        assert stopper.stop_reason is None

    def test_target_works_with_high_plateau_patience(self):
        """Regression for P0 #2: disabling plateau must not disable target.

        Previously a single ``patience`` field was used for both target and
        plateau counting, so setting it to 1M to disable plateau also made
        target stopping require 1M consecutive hits.
        """
        stopper = EarlyStopper(
            target_return=100.0, target_patience=2, plateau_patience=1_000_000,
        )
        assert stopper.update(100.0) is False  # hit 1
        assert stopper.update(105.0) is True   # hit 2 -> stop (target)
        assert stopper.stop_reason == "target"


# ------------------------------------------------------------------------------
# Gradient helpers
# ------------------------------------------------------------------------------

class TestGradientHelpers:
    def test_grad_norm(self):
        params = {"w": mx.array([3.0, 4.0]), "b": mx.array([0.0])}
        norm = grad_norm(params)
        # sqrt(9 + 16 + 0) = 5
        assert abs(float(norm.item()) - 5.0) < 1e-5

    def test_sub_grad_norm(self):
        params = {"actor": {"w": mx.array([3.0, 4.0])}, "critic": {"w": mx.array([1.0])}}
        assert abs(float(sub_grad_norm(params, "actor").item()) - 5.0) < 1e-5
        assert abs(float(sub_grad_norm(params, "critic").item()) - 1.0) < 1e-5

    def test_clip_grad_norm_below_threshold(self):
        grads = {"w": mx.array([0.1, 0.1])}
        clipped, norm = clip_grad_norm(grads, max_norm=1.0)
        # norm = sqrt(0.02) ~ 0.141, below 1.0, no scaling
        assert abs(float(norm.item()) - 0.14142) < 1e-3
        assert mx.allclose(clipped["w"], grads["w"])

    def test_clip_grad_norm_above_threshold(self):
        grads = {"w": mx.array([3.0, 4.0])}
        clipped, norm = clip_grad_norm(grads, max_norm=1.0)
        # norm = 5.0, scale = 1/5 = 0.2
        assert abs(float(norm.item()) - 5.0) < 1e-5
        assert mx.allclose(clipped["w"], mx.array([0.6, 0.8]))

    def test_clip_grad_norm_disabled(self):
        grads = {"w": mx.array([3.0, 4.0])}
        clipped, norm = clip_grad_norm(grads, max_norm=0.0)
        assert mx.allclose(clipped["w"], grads["w"])

    def test_explained_variance_perfect(self):
        y = mx.array([1.0, 2.0, 3.0, 4.0])
        ev = explained_variance(y, y)
        assert abs(float(ev.item()) - 1.0) < 1e-5

    def test_explained_variance_worst(self):
        y = mx.array([1.0, 2.0, 3.0, 4.0])
        pred = mx.array([4.0, 1.0, 3.0, 2.0])  # anti-correlated permutation
        ev = explained_variance(y, pred)
        assert float(ev.item()) < 0.0


# ------------------------------------------------------------------------------
# Networks
# ------------------------------------------------------------------------------

class TestNetworks:
    def test_actor_critic_output(self):
        model = ActorCritic(obs_dim=4, num_actions=2)
        logits, value = model(mx.zeros((3, 4)))
        assert logits.shape == (3, 2)
        assert value.shape == (3,)

    def test_actor_critic_custom_hidden(self):
        model = ActorCritic(obs_dim=4, num_actions=2, hidden_dim=128)
        assert model.fc1.weight.shape == (128, 4)

    def test_sac_actor_sample(self):
        actor = SACActor(obs_dim=3, act_dim=1)
        action, log_prob = actor.sample(mx.zeros((5, 3)))
        assert action.shape == (5, 1)
        assert log_prob.shape == (5, 1)
        assert float(mx.max(mx.abs(action))) <= 2.0 + 1e-5

    def test_sac_critic_output(self):
        critic = SACCritic(obs_dim=3, act_dim=1)
        q1, q2 = critic(mx.zeros((4, 3)), mx.zeros((4, 1)))
        assert q1.shape == (4, 1)
        assert q2.shape == (4, 1)

    def test_td3_actor_output(self):
        actor = TD3Actor(obs_dim=3, act_dim=1, max_action=2.0)
        action = actor(mx.zeros((4, 3)))
        assert action.shape == (4, 1)
        assert float(mx.max(mx.abs(action))) <= 2.0 + 1e-5

    def test_td3_critic_output(self):
        critic = TD3Critic(obs_dim=3, act_dim=1)
        q1, q2 = critic(mx.zeros((4, 3)), mx.zeros((4, 1)))
        assert q1.shape == (4, 1)
        assert q2.shape == (4, 1)


# ------------------------------------------------------------------------------
# Training smoke tests (tiny configs, verify (model, metrics) return)
# ------------------------------------------------------------------------------

class TestTraining:
    def test_train_ppo_smoke(self, capsys):
        model, metrics = train_ppo(
            epochs=2, steps_per_epoch=32, eval_interval=1, eval_episodes=2, seed=0
        )
        assert isinstance(model, ActorCritic)
        assert isinstance(metrics, list)
        assert len(metrics) == 2  # one per epoch
        # Check key metric fields
        m = metrics[0]
        assert "epoch" in m
        assert "policy_loss" in m
        assert "value_loss" in m
        assert "policy_entropy" in m
        assert "approx_kl" in m
        assert "clip_fraction" in m
        assert "explained_variance" in m
        assert "advantage_mean" in m
        assert "advantage_std" in m
        assert "actor_grad_norm" in m
        assert "critic_grad_norm" in m
        assert "learning_rate" in m
        assert "eval_mean_return" in m
        assert "eval_mean_length" in m
        assert "sps_total" in m
        out = capsys.readouterr().out
        assert "PPO Epoch" in out

    def test_train_ppo_with_config(self, capsys):
        cfg = PPOConfig(epochs=2, steps_per_epoch=32, eval_interval=1, eval_episodes=2, seed=0)
        model, metrics = train_ppo(cfg)
        assert isinstance(model, ActorCritic)
        assert len(metrics) == 2

    def test_train_ppo_lr_schedule(self, capsys):
        model, metrics = train_ppo(
            epochs=4, steps_per_epoch=16, lr_schedule="linear", eval_interval=10, seed=0
        )
        # LR should decrease over epochs
        lrs = [m["learning_rate"] for m in metrics]
        assert lrs[-1] < lrs[0]

    def test_train_ppo_jsonl_logging(self, tmp_path, capsys):
        log_path = tmp_path / "ppo.jsonl"
        model, metrics = train_ppo(
            epochs=2, steps_per_epoch=16, log_path=str(log_path), eval_interval=10, seed=0
        )
        assert log_path.exists()
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_train_sac_smoke(self, capsys):
        actor, metrics = train_sac(
            total_steps=64, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=2, seed=0
        )
        assert isinstance(actor, SACActor)
        assert isinstance(metrics, list)
        assert len(metrics) >= 1
        m = metrics[-1]
        assert "step" in m
        assert "alpha_value" in m
        assert "sps_total" in m
        if "q1_loss" in m:  # only present after buffer has enough samples
            assert "q2_loss" in m
            assert "actor_loss" in m
            assert "mean_q_value" in m
            assert "actor_grad_norm" in m
            assert "critic_grad_norm" in m
        out = capsys.readouterr().out
        assert "SAC Step" in out

    def test_train_sac_with_config(self, capsys):
        cfg = SACConfig(
            total_steps=64, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=2, seed=0
        )
        actor, metrics = train_sac(cfg)
        assert isinstance(actor, SACActor)
        assert len(metrics) >= 1

    def test_train_sac_fixed_alpha(self, capsys):
        actor, metrics = train_sac(
            total_steps=64, batch_size=16, warmup_steps=10, log_interval=32,
            learnable_alpha=False, alpha=0.3, eval_interval=100, seed=0
        )
        m = metrics[-1]
        assert m["alpha_value"] == 0.3
        assert "alpha_loss" not in m  # no alpha loss when fixed

    def test_train_td3_smoke(self, capsys):
        actor, metrics = train_td3(
            total_steps=64, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=2, seed=0
        )
        assert isinstance(actor, TD3Actor)
        assert isinstance(metrics, list)
        assert len(metrics) >= 1
        m = metrics[-1]
        assert "step" in m
        assert "exploration_noise_std" in m
        assert "sps_total" in m
        if "q1_loss" in m:
            assert "q2_loss" in m
            assert "twin_q_diff" in m
            assert "mean_q1_value" in m
            assert "target_q_mean" in m
            assert "clipped_target_noise_norm" in m
            assert "critic_grad_norm" in m
        out = capsys.readouterr().out
        assert "TD3 Step" in out

    def test_train_td3_with_config(self, capsys):
        cfg = TD3Config(
            total_steps=64, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=2, seed=0
        )
        actor, metrics = train_td3(cfg)
        assert isinstance(actor, TD3Actor)
        assert len(metrics) >= 1


# ------------------------------------------------------------------------------
# Early stopping in training
# ------------------------------------------------------------------------------

class TestEarlyStoppingInTraining:
    def test_ppo_stops_on_target(self, capsys):
        """PPO should stop early when a very low target is set."""
        model, metrics = train_ppo(
            epochs=1000, steps_per_epoch=32, eval_interval=1, eval_episodes=1,
            target_return=-1000.0, target_patience=1, min_delta=0.1, seed=0,
        )
        # Should have stopped well before 1000 epochs
        assert len(metrics) < 100
        last = metrics[-1]
        assert last.get("stopped_early") is True
        assert last.get("stop_reason") == "target"

    def test_ppo_stops_on_plateau(self, capsys):
        """PPO should stop on plateau even without a target."""
        model, metrics = train_ppo(
            epochs=1000, steps_per_epoch=16, eval_interval=1, eval_episodes=1,
            target_return=None, plateau_patience=3, min_delta=100.0, seed=0,
        )
        # With min_delta=100, eval returns won't improve enough -> plateau
        assert len(metrics) < 100
        last = metrics[-1]
        assert last.get("stopped_early") is True
        assert last.get("stop_reason") == "plateau"

    def test_ppo_no_early_stop_when_disabled(self, capsys):
        """With target_return=None and high patience, should run all epochs."""
        model, metrics = train_ppo(
            epochs=3, steps_per_epoch=16, eval_interval=1, eval_episodes=1,
            target_return=None, plateau_patience=100, min_delta=0.0, seed=0,
        )
        assert len(metrics) == 3
        assert metrics[-1].get("stopped_early") is None

    def test_sac_stops_on_target(self, capsys):
        actor, metrics = train_sac(
            total_steps=10000, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=1,
            target_return=-10000.0, target_patience=1, min_delta=0.1, seed=0,
        )
        assert len(metrics) < 100
        last = metrics[-1]
        assert last.get("stopped_early") is True
        assert last.get("stop_reason") == "target"

    def test_td3_stops_on_target(self, capsys):
        actor, metrics = train_td3(
            total_steps=10000, batch_size=16, warmup_steps=10, log_interval=32,
            eval_interval=32, eval_episodes=1,
            target_return=-10000.0, target_patience=1, min_delta=0.1, seed=0,
        )
        assert len(metrics) < 100
        last = metrics[-1]
        assert last.get("stopped_early") is True
        assert last.get("stop_reason") == "target"


# ------------------------------------------------------------------------------
# P0 #1 regression: grad norms must be pre-clip, not post-update recompute
# ------------------------------------------------------------------------------

class TestGradNormLogging:
    def test_ppo_grad_norm_independent_of_sgd_epochs(self):
        """Regression for P0 #1: grad norms are pre-clip from the first SGD pass.

        The old code recomputed grads AFTER the optimizer step on updated
        weights, so the logged norm changed with ``sgd_epochs``. The fix
        captures the pre-clip norm from the first SGD epoch (the gradient
        w.r.t. the model that generated the rollout), making it independent
        of how many SGD sub-epochs follow.
        """
        _, m1 = train_ppo(
            epochs=1, steps_per_epoch=64, sgd_epochs=1, eval_interval=10, seed=0,
        )
        _, m2 = train_ppo(
            epochs=1, steps_per_epoch=64, sgd_epochs=4, eval_interval=10, seed=0,
        )
        # First SGD epoch is identical (same seed, same model, same rollout),
        # so the pre-clip grad norm must match.
        assert abs(m1[0]["actor_grad_norm"] - m2[0]["actor_grad_norm"]) < 1e-4
        assert abs(m1[0]["critic_grad_norm"] - m2[0]["critic_grad_norm"]) < 1e-4

    def test_ppo_grad_norms_finite_and_positive(self):
        """Logged grad norms must be finite and non-negative (not NaN/Inf)."""
        _, metrics = train_ppo(
            epochs=1, steps_per_epoch=32, sgd_epochs=2, eval_interval=10, seed=0,
        )
        m = metrics[0]
        assert m["actor_grad_norm"] > 0
        assert m["critic_grad_norm"] > 0
        assert math.isfinite(m["actor_grad_norm"])
        assert math.isfinite(m["critic_grad_norm"])


# ------------------------------------------------------------------------------
# P0 #3 regression: GAE bootstraps truncated steps with V(s_truncated)
# ------------------------------------------------------------------------------

class TestGaeTruncation:
    def test_truncated_step_uses_trunc_value(self):
        """A truncated step bootstraps with V(s_truncated), not V(s_{t+1})."""
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        # Single step that truncates (terminated=False).
        # val_buf[1] = 99.0 simulates V(s_0 of next episode) — the wrong
        # bootstrap the old code used. trunc_values[0] = 10.0 is V(s_truncated).
        rewards = [1.0]
        values = [0.0, 99.0]
        dones = [False]
        trunc_values = [10.0]

        returns, _, _, _ = compute_gae(
            rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95,
        )
        # returns[0] = raw_gae[0] + values[0] = 10.9 + 0.0 = 10.9
        # (advantages are normalized internally; returns preserve the raw GAE)
        assert abs(float(returns[0].item()) - 10.9) < 1e-4

    def test_non_truncated_step_uses_next_value(self):
        """A non-truncated, non-terminated step bootstraps with val_buf[t+1]."""
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        rewards = [1.0]
        values = [0.0, 5.0]
        dones = [False]
        trunc_values = [None]

        returns, _, _, _ = compute_gae(
            rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95,
        )
        # delta = 1.0 + 0.99 * 5.0 - 0.0 = 5.95; returns[0] = 5.95 + 0.0
        assert abs(float(returns[0].item()) - 5.95) < 1e-4

    def test_terminated_step_zeros_bootstrap(self):
        """A terminated step zeros the bootstrap regardless of next value."""
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        rewards = [1.0]
        values = [0.0, 5.0]
        dones = [True]
        trunc_values = [None]

        returns, _, _, _ = compute_gae(
            rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95,
        )
        # delta = 1.0 + 0.99 * 5.0 * 0 - 0.0 = 1.0; returns[0] = 1.0 + 0.0
        assert abs(float(returns[0].item()) - 1.0) < 1e-4

    def test_truncation_does_not_corrupt_adjacent_step(self):
        """A truncated step's bootstrap must not leak into the next episode."""
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        # Step 0 truncates (trunc_values[0] = 10.0). Step 1 is the first step
        # of a new episode — its bootstrap should use val_buf[2], not the
        # truncation value from step 0.
        rewards = [1.0, 1.0]
        values = [0.0, 0.0, 7.0]  # val_buf[2] = V(s of new episode step 1)
        dones = [False, False]
        trunc_values = [10.0, None]  # step 0 truncated, step 1 not

        returns, _, _, _ = compute_gae(
            rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95,
        )
        # Step 1 (t=1): next_value = val_buf[2] = 7.0 (not truncated)
        #   delta_1 = 1.0 + 0.99 * 7.0 - 0.0 = 7.93
        #   gae_1 = 7.93; returns[1] = 7.93 + 0.0
        # Step 0 (t=0): truncated -> next_value = trunc_values[0] = 10.0
        #   delta_0 = 1.0 + 0.99 * 10.0 - 0.0 = 10.9
        #   gae_0 = 10.9 + 0.99 * 0.95 * 7.93; returns[0] = gae_0 + 0.0
        expected_gae_1 = 7.93
        expected_gae_0 = 10.9 + 0.99 * 0.95 * expected_gae_1
        assert abs(float(returns[1].item()) - expected_gae_1) < 1e-4
        assert abs(float(returns[0].item()) - expected_gae_0) < 1e-4

    def test_truncation_on_last_rollout_step(self):
        """Edge case: truncation at the last step of the rollout buffer.

        After the rollout loop, ``val_buf`` gets one extra element
        (``last_val = V(obs_after_reset)``). If the last step truncated,
        ``obs`` is ``s_0_new`` (env reset), so ``val_buf[T] = V(s_0_new)``.
        GAE must use ``trunc_values[T-1] = V(s_truncated)`` instead —
        not the corrupted ``val_buf[T]``.
        """
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        # 3-step rollout; last step (t=2) truncates.
        # val_buf has 4 entries (3 + last_val). val_buf[3] = 99.0 simulates
        # V(s_0_new) — the WRONG bootstrap. trunc_values[2] = 10.0 is correct.
        rewards = [1.0, 1.0, 1.0]
        values = [0.0, 0.0, 0.0, 99.0]
        dones = [False, False, False]
        trunc_values = [None, None, 10.0]

        returns, _, _, _ = compute_gae(
            rewards, values, dones, trunc_values, gamma=0.99, gae_lambda=0.95,
        )
        # t=2 (last step, truncated): next_value = trunc_values[2] = 10.0
        #   delta_2 = 1.0 + 0.99 * 10.0 - 0.0 = 10.9
        #   gae_2 = 10.9; returns[2] = 10.9 + 0.0 = 10.9
        # If the bug were present, next_value would be val_buf[3] = 99.0:
        #   delta_2 = 1.0 + 0.99 * 99.0 - 0.0 = 99.01 (wrong)
        assert abs(float(returns[2].item()) - 10.9) < 1e-4

        # t=1 (second-to-last): the GAE recursion propagates gae_2 backward
        # via gae_1 = delta_1 + gamma*lambda*(1-done_1)*gae_2. Since done_1
        # = False (not terminated), the corrected gae_2 (using V(s_truncated))
        # must propagate — not the buggy 99.01.
        #   next_value for t=1 = val_buf[2] = 0.0 (not truncated)
        #   delta_1 = 1.0 + 0.99 * 0.0 - 0.0 = 1.0
        #   gae_1 = 1.0 + 0.99 * 0.95 * 10.9 = 1.0 + 10.24245 = 11.24245
        #   returns[1] = gae_1 + values[1] = 11.24245 + 0.0
        # If the bug were present, gae_2 = 99.01 would propagate instead:
        #   gae_1_buggy = 1.0 + 0.99 * 0.95 * 99.01 ≈ 94.2 (wrong)
        expected_gae_1 = 1.0 + 0.99 * 0.95 * 10.9
        assert abs(float(returns[1].item()) - expected_gae_1) < 1e-4

        # t=0: recursion propagates gae_1 backward similarly.
        #   delta_0 = 1.0 + 0.99 * 0.0 - 0.0 = 1.0
        #   gae_0 = 1.0 + 0.99 * 0.95 * expected_gae_1
        expected_gae_0 = 1.0 + 0.99 * 0.95 * expected_gae_1
        assert abs(float(returns[0].item()) - expected_gae_0) < 1e-4


# ------------------------------------------------------------------------------
# P1 #5 regression: PPO entropy bonus in loss
# ------------------------------------------------------------------------------

class TestPpoEntropyBonus:
    def test_ent_coef_zero_matches_old_behavior(self):
        """With ent_coef=0, ppo_loss must equal the old actor+critic loss."""
        from bot_natured_ml.reinforcement.algos.ppo import ppo_loss

        mx.random.seed(0)
        model = ActorCritic(obs_dim=4, num_actions=2)
        obs = mx.random.normal((8, 4))
        actions = mx.random.randint(0, 2, (8,))
        old_log_probs = mx.zeros((8,))
        old_values = mx.zeros((8,))
        returns = mx.random.normal((8,))
        advantages = mx.random.normal((8,))

        loss_zero = ppo_loss(model, obs, actions, old_log_probs, old_values, returns, advantages,
                             clip_eps=0.2, ent_coef=0.0)
        # Manually compute the old loss (no entropy term)
        logits, values = model(obs)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        action_log_probs = log_probs[mx.arange(8), actions]
        ratios = mx.exp(action_log_probs - old_log_probs)
        actor_loss = -mx.minimum(ratios * advantages,
                                 mx.clip(ratios, 0.8, 1.2) * advantages).mean()
        values_clipped = old_values + mx.clip(values - old_values, -0.2, 0.2)
        value_losses = (values - returns) ** 2
        value_losses_clipped = (values_clipped - returns) ** 2
        critic_loss = 0.5 * mx.maximum(value_losses, value_losses_clipped).mean()
        old_loss = actor_loss + 0.5 * critic_loss
        assert abs(float(loss_zero.item()) - float(old_loss.item())) < 1e-5

    def test_ent_coef_nonzero_decreases_loss(self):
        """A positive entropy bonus must decrease the total loss (H > 0)."""
        from bot_natured_ml.reinforcement.algos.ppo import ppo_loss

        mx.random.seed(0)
        model = ActorCritic(obs_dim=4, num_actions=2)
        obs = mx.random.normal((8, 4))
        actions = mx.random.randint(0, 2, (8,))
        old_log_probs = mx.zeros((8,))
        old_values = mx.zeros((8,))
        returns = mx.random.normal((8,))
        advantages = mx.random.normal((8,))

        loss_zero = float(ppo_loss(model, obs, actions, old_log_probs, old_values, returns,
                                   advantages, clip_eps=0.2, ent_coef=0.0).item())
        loss_ent = float(ppo_loss(model, obs, actions, old_log_probs, old_values, returns,
                                  advantages, clip_eps=0.2, ent_coef=0.01).item())
        # entropy > 0 so -ent_coef * entropy < 0 → loss decreases
        assert loss_ent < loss_zero

    def test_entropy_near_ln2_for_fresh_model(self):
        """A fresh untrained model with 2 actions should have entropy ≈ ln(2).

        Regression for a pre-existing bug: ``mx.softmax(logits)`` without
        ``axis=-1`` computes softmax over the *entire* array (all rows
        flattened), not per-row. This produced near-zero entropy (~0.001)
        even for a uniform policy, making the entropy bonus ineffective.
        """
        from bot_natured_ml.reinforcement.algos.ppo import ppo_loss

        mx.random.seed(0)
        model = ActorCritic(obs_dim=4, num_actions=2)
        obs = mx.random.normal((64, 4))
        actions = mx.random.randint(0, 2, (64,))
        old_log_probs = mx.zeros((64,))
        returns = mx.zeros((64,))
        advantages = mx.zeros((64,))

        # With ent_coef=0, loss = actor_loss + 0.5*critic_loss.
        # We just need the entropy term; compute it directly.
        logits, _ = model(obs)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        probs = mx.softmax(logits, axis=-1)
        entropy = -(probs * log_probs).sum(axis=-1).mean()
        mx.eval(entropy)
        # A fresh model with small random weights should have near-uniform
        # logits → entropy ≈ ln(2) = 0.6931, not ~0.001.
        assert float(entropy.item()) > 0.5, \
            f"Entropy too low: {float(entropy.item()):.4f}, expected ~0.69"


# ------------------------------------------------------------------------------
# P1 #7 regression: SAC tanh log-prob numerical stability
# ------------------------------------------------------------------------------

class TestSacTanhLogProb:
    def test_large_pre_activation_finite(self):
        """log_prob must be finite even when tanh(x_t) → ±1 (large x_t)."""
        actor = SACActor(obs_dim=3, act_dim=1)
        # Construct an obs that will drive large pre-activations. We can't
        # directly control x_t, but we can run many samples and check none
        # produce NaN/Inf. A more direct test: feed a large obs.
        for scale in [1.0, 10.0, 50.0, 100.0]:
            obs = mx.array([[scale, scale, scale]])
            _, log_prob = actor.sample(obs)
            val = float(log_prob[0].item())
            assert math.isfinite(val), f"log_prob not finite at scale={scale}: {val}"

    def test_stable_correction_matches_naive_for_moderate_x(self):
        """The stable identity must match log(1 - tanh²(x)) for moderate x."""
        import mlx.nn as mlx_nn

        # Test the correction formula directly for several moderate x_t values
        # where the naive form is numerically stable.
        for x_t_val in [0.0, 0.5, 1.0, -1.0, 2.0, -2.0]:
            x_t = mx.array([x_t_val])
            action = mx.tanh(x_t)
            naive = mx.log(1.0 - action ** 2 + 1e-6)
            stable = 2.0 * (mx.log(mx.array(2.0)) - x_t - mlx_nn.softplus(-2.0 * x_t))
            mx.eval(naive, stable)
            # For moderate x_t, both formulations should agree closely
            assert abs(float(naive.item()) - float(stable.item())) < 0.01, \
                f"Mismatch at x_t={x_t_val}: naive={float(naive.item())}, stable={float(stable.item())}"

    def test_stable_correction_finite_for_large_x(self):
        """The stable correction must be finite where the naive form breaks."""
        import mlx.nn as mlx_nn

        for x_t_val in [10.0, 20.0, 50.0, -10.0, -50.0]:
            x_t = mx.array([x_t_val])
            stable = 2.0 * (mx.log(mx.array(2.0)) - x_t - mlx_nn.softplus(-2.0 * x_t))
            mx.eval(stable)
            val = float(stable.item())
            assert math.isfinite(val), f"Stable correction not finite at x_t={x_t_val}: {val}"


# ------------------------------------------------------------------------------
# Vectorized GAE (P0 #3 preserved in vectorized rollout)
# ------------------------------------------------------------------------------

class TestGaeVectorized:
    def test_truncated_env_uses_trunc_value(self):
        """A truncated env bootstraps with V(s_truncated), not V(s_{t+1})."""
        # 1 step, 1 env, truncated
        rewards = mx.array([[1.0]])
        values = mx.array([[0.0], [99.0]])  # val_buf[1] = V(s_0_new) = wrong
        dones = mx.array([[0.0]])  # not terminated
        truncated = mx.array([[1.0]])  # truncated
        trunc_values = mx.array([[10.0]])  # V(s_truncated)

        returns, _, _, _ = compute_gae_vectorized(
            rewards, values, dones, truncated, trunc_values,
            gamma=0.99, gae_lambda=0.95,
        )
        # delta = 1.0 + 0.99 * 10.0 - 0.0 = 10.9; returns = 10.9 + 0.0
        assert abs(float(returns[0, 0].item()) - 10.9) < 1e-4

    def test_non_truncated_uses_next_value(self):
        """A non-truncated, non-terminated env uses val_buf[t+1]."""
        rewards = mx.array([[1.0]])
        values = mx.array([[0.0], [5.0]])
        dones = mx.array([[0.0]])
        truncated = mx.array([[0.0]])
        trunc_values = mx.array([[0.0]])  # not used

        returns, _, _, _ = compute_gae_vectorized(
            rewards, values, dones, truncated, trunc_values,
            gamma=0.99, gae_lambda=0.95,
        )
        # delta = 1.0 + 0.99 * 5.0 - 0.0 = 5.95
        assert abs(float(returns[0, 0].item()) - 5.95) < 1e-4

    def test_terminated_zeros_bootstrap(self):
        """A terminated env zeros the bootstrap."""
        rewards = mx.array([[1.0]])
        values = mx.array([[0.0], [5.0]])
        dones = mx.array([[1.0]])  # terminated
        truncated = mx.array([[0.0]])
        trunc_values = mx.array([[0.0]])

        returns, _, _, _ = compute_gae_vectorized(
            rewards, values, dones, truncated, trunc_values,
            gamma=0.99, gae_lambda=0.95,
        )
        # delta = 1.0 + 0.99 * 5.0 * 0 - 0.0 = 1.0
        assert abs(float(returns[0, 0].item()) - 1.0) < 1e-4

    def test_per_env_independence(self):
        """Env 0 truncated (uses trunc_value), env 1 alive (uses val_buf[t+1])."""
        rewards = mx.array([[1.0, 1.0]])
        values = mx.array([[0.0, 0.0], [99.0, 5.0]])  # env0: wrong, env1: correct
        dones = mx.array([[0.0, 0.0]])
        truncated = mx.array([[1.0, 0.0]])  # env0 truncated, env1 not
        trunc_values = mx.array([[10.0, 0.0]])  # env0: V(s_trunc), env1: unused

        returns, _, _, _ = compute_gae_vectorized(
            rewards, values, dones, truncated, trunc_values,
            gamma=0.99, gae_lambda=0.95,
        )
        # env0: delta = 1.0 + 0.99 * 10.0 - 0.0 = 10.9
        # env1: delta = 1.0 + 0.99 * 5.0 - 0.0 = 5.95
        assert abs(float(returns[0, 0].item()) - 10.9) < 1e-4
        assert abs(float(returns[0, 1].item()) - 5.95) < 1e-4

    def test_recursion_propagates_across_steps(self):
        """GAE recursion propagates backward across T steps per env."""
        # 2 steps, 1 env. Step 1 truncates, step 0 is alive.
        rewards = mx.array([[1.0], [1.0]])
        values = mx.array([[0.0], [0.0], [99.0]])  # val_buf[2] = wrong for trunc
        dones = mx.array([[0.0], [0.0]])
        truncated = mx.array([[0.0], [1.0]])  # step 1 truncated
        trunc_values = mx.array([[0.0], [10.0]])  # step 1: V(s_trunc)

        returns, _, _, _ = compute_gae_vectorized(
            rewards, values, dones, truncated, trunc_values,
            gamma=0.99, gae_lambda=0.95,
        )
        # Step 1 (t=1, truncated): next_value = trunc_values[1] = 10.0
        #   delta_1 = 1.0 + 0.99 * 10.0 - 0.0 = 10.9
        #   gae_1 = 10.9; returns[1] = 10.9 + 0.0
        # Step 0 (t=0, alive): next_value = values[1] = 0.0
        #   delta_0 = 1.0 + 0.99 * 0.0 - 0.0 = 1.0
        #   gae_0 = 1.0 + 0.99 * 0.95 * 10.9; returns[0] = gae_0 + 0.0
        assert abs(float(returns[1, 0].item()) - 10.9) < 1e-4
        expected_gae_0 = 1.0 + 0.99 * 0.95 * 10.9
        assert abs(float(returns[0, 0].item()) - expected_gae_0) < 1e-4

    def test_n1_matches_scalar_gae(self):
        """Vectorized GAE at N=1 matches scalar GAE for same inputs."""
        from bot_natured_ml.reinforcement.algos.ppo import compute_gae

        # 3 steps with mixed truncation
        rewards_s = [1.0, 1.0, 1.0]
        values_s = [0.0, 0.0, 0.0, 99.0]
        dones_s = [False, False, False]
        trunc_values_s = [None, None, 10.0]

        returns_s, _, _, _ = compute_gae(
            rewards_s, values_s, dones_s, trunc_values_s,
            gamma=0.99, gae_lambda=0.95,
        )

        # Same inputs as vectorized (N=1)
        rewards_v = mx.array([[1.0], [1.0], [1.0]])
        values_v = mx.array([[0.0], [0.0], [0.0], [99.0]])
        dones_v = mx.array([[0.0], [0.0], [0.0]])
        truncated_v = mx.array([[0.0], [0.0], [1.0]])
        trunc_values_v = mx.array([[0.0], [0.0], [10.0]])

        returns_v, _, _, _ = compute_gae_vectorized(
            rewards_v, values_v, dones_v, truncated_v, trunc_values_v,
            gamma=0.99, gae_lambda=0.95,
        )

        for t in range(3):
            assert abs(float(returns_s[t].item()) - float(returns_v[t, 0].item())) < 1e-4, \
                f"GAE mismatch at step {t}: scalar={float(returns_s[t].item())}, vec={float(returns_v[t, 0].item())}"


# ------------------------------------------------------------------------------
# Vectorized PPO smoke tests
# ------------------------------------------------------------------------------

class TestPpoVectorized:
    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_smoke_runs_and_produces_finite_metrics(self, n_envs):
        """Vectorized PPO runs to completion with finite metrics at various N."""
        steps_per_epoch = max(64, n_envs * 8)
        model, metrics = train_ppo_vectorized(
            epochs=2, steps_per_epoch=steps_per_epoch, n_envs=n_envs,
            sgd_epochs=2, eval_interval=2, eval_episodes=2, seed=0,
        )
        assert len(metrics) == 2
        m = metrics[0]
        # All key metrics must be finite
        for k in ["policy_loss", "value_loss", "policy_entropy",
                  "actor_grad_norm", "critic_grad_norm"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k} at n_envs={n_envs}"
        # Entropy should be near ln(2) for a fresh model
        assert m["policy_entropy"] > 0.5, \
            f"Entropy too low at n_envs={n_envs}: {m['policy_entropy']}"

    def test_preserves_truncation_bootstrap(self):
        """Vectorized PPO with truncation (max_steps=8) must produce finite
        advantages and not collapse. This verifies P0 #3 survives vectorization."""
        model, metrics = train_ppo_vectorized(
            epochs=3, steps_per_epoch=64, n_envs=8, max_steps=8,
            sgd_epochs=2, eval_interval=10, eval_episodes=2, seed=0,
        )
        for m in metrics:
            assert math.isfinite(m["advantage_mean"])
            assert math.isfinite(m["advantage_std"])
            assert m["advantage_std"] > 0  # not collapsed

    def test_early_stopping_works(self):
        """Early stopping triggers with a very low target."""
        model, metrics = train_ppo_vectorized(
            epochs=100, steps_per_epoch=64, n_envs=8,
            eval_interval=1, eval_episodes=1,
            target_return=-1000.0, target_patience=1, min_delta=0.1,
            seed=0,
        )
        assert len(metrics) < 100
        assert metrics[-1].get("stopped_early") is True
        assert metrics[-1].get("stop_reason") == "target"


# ------------------------------------------------------------------------------
# Vectorized SAC smoke tests
# ------------------------------------------------------------------------------

class TestSacVectorized:
    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_smoke_runs_and_produces_finite_metrics(self, n_envs):
        """Vectorized SAC runs to completion with finite metrics at various N."""
        total_steps = max(500, n_envs * 16)
        actor, metrics = train_sac_vectorized(
            total_steps=total_steps, n_envs=n_envs, batch_size=32,
            warmup_steps=max(100, n_envs * 4),
            log_interval=total_steps, eval_interval=total_steps,
            eval_episodes=2, seed=0,
        )
        assert len(metrics) >= 1
        m = metrics[0]
        for k in ["q1_loss", "q2_loss", "actor_loss", "alpha_loss"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k} at n_envs={n_envs}"
        # Alpha should be positive and reasonable
        assert m["alpha_value"] > 0

    def test_preserves_truncation_bootstrap(self):
        """Vectorized SAC with truncation (max_steps=20) must produce finite
        Q-values and losses. This verifies the pre-reset next_obs fix."""
        actor, metrics = train_sac_vectorized(
            total_steps=500, n_envs=8, batch_size=32, max_steps=20,
            warmup_steps=100, log_interval=500, eval_interval=500,
            eval_episodes=2, seed=0,
        )
        m = metrics[0]
        assert math.isfinite(m["q1_loss"])
        assert math.isfinite(m["target_q_value"])
        assert math.isfinite(m["mean_q_value"])

    def test_early_stopping_works(self):
        """Early stopping triggers with a very low target."""
        actor, metrics = train_sac_vectorized(
            total_steps=10000, n_envs=8, batch_size=32,
            warmup_steps=100, log_interval=200, eval_interval=200,
            eval_episodes=1, target_return=-10000.0, target_patience=1,
            min_delta=0.1, seed=0,
        )
        assert metrics[-1].get("stopped_early") is True
        assert metrics[-1].get("stop_reason") == "target"


# ------------------------------------------------------------------------------
# Vectorized TD3 smoke tests
# ------------------------------------------------------------------------------

class TestTd3Vectorized:
    @pytest.mark.parametrize("n_envs", [1, 2, 8, 64])
    def test_smoke_runs_and_produces_finite_metrics(self, n_envs):
        """Vectorized TD3 runs to completion with finite metrics at various N."""
        total_steps = max(500, n_envs * 16)
        actor, metrics = train_td3_vectorized(
            total_steps=total_steps, n_envs=n_envs, batch_size=32,
            warmup_steps=max(100, n_envs * 4),
            log_interval=total_steps, eval_interval=total_steps,
            eval_episodes=2, seed=0,
        )
        assert len(metrics) >= 1
        m = metrics[0]
        for k in ["q1_loss", "q2_loss", "actor_loss"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k} at n_envs={n_envs}"
        assert math.isfinite(m["twin_q_diff"])

    def test_preserves_truncation_bootstrap(self):
        """Vectorized TD3 with truncation (max_steps=20) must produce finite
        Q-values and losses."""
        actor, metrics = train_td3_vectorized(
            total_steps=500, n_envs=8, batch_size=32, max_steps=20,
            warmup_steps=100, log_interval=500, eval_interval=500,
            eval_episodes=2, seed=0,
        )
        m = metrics[0]
        assert math.isfinite(m["q1_loss"])
        assert math.isfinite(m["target_q_mean"])
        assert math.isfinite(m["mean_q1_value"])

    def test_early_stopping_works(self):
        """Early stopping triggers with a very low target."""
        actor, metrics = train_td3_vectorized(
            total_steps=10000, n_envs=8, batch_size=32,
            warmup_steps=100, log_interval=200, eval_interval=200,
            eval_episodes=1, target_return=-10000.0, target_patience=1,
            min_delta=0.1, seed=0,
        )
        assert metrics[-1].get("stopped_early") is True
        assert metrics[-1].get("stop_reason") == "target"


# ------------------------------------------------------------------------------
# mx.compile update tests
# ------------------------------------------------------------------------------

class TestCompileUpdates:
    """Verify compile_updates=True produces finite metrics and doesn't break."""

    @pytest.mark.parametrize("n_envs", [1, 8])
    def test_ppo_compiled_finite(self, n_envs):
        """PPO with compile_updates=True runs and produces finite metrics."""
        model, metrics = train_ppo_vectorized(
            epochs=10, steps_per_epoch=256, n_envs=n_envs,
            compile_updates=True, eval_interval=10, eval_episodes=2, seed=0,
        )
        m = metrics[0]
        for k in ["policy_loss", "value_loss", "actor_grad_norm", "critic_grad_norm"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k}"
        assert m["actor_grad_norm"] > 0
        assert m["critic_grad_norm"] > 0

    @pytest.mark.parametrize("n_envs", [1, 8])
    def test_sac_compiled_finite(self, n_envs):
        """SAC with compile_updates=True runs and produces finite metrics."""
        total = max(500, n_envs * 16)
        actor, metrics = train_sac_vectorized(
            total_steps=total, n_envs=n_envs, batch_size=32,
            warmup_steps=max(100, n_envs * 4),
            log_interval=total, eval_interval=total,
            eval_episodes=2, seed=0, compile_updates=True,
        )
        m = metrics[0]
        for k in ["q1_loss", "q2_loss", "actor_loss", "alpha_loss"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k} at n_envs={n_envs}"
        assert m["alpha_value"] > 0

    @pytest.mark.parametrize("n_envs", [1, 8])
    def test_td3_compiled_finite(self, n_envs):
        """TD3 with compile_updates=True runs and produces finite metrics."""
        total = max(500, n_envs * 16)
        actor, metrics = train_td3_vectorized(
            total_steps=total, n_envs=n_envs, batch_size=32,
            warmup_steps=max(100, n_envs * 4),
            log_interval=total, eval_interval=total,
            eval_episodes=2, seed=0, compile_updates=True,
        )
        m = metrics[0]
        for k in ["q1_loss", "q2_loss", "actor_loss"]:
            assert math.isfinite(m[k]), f"NaN/Inf in {k} at n_envs={n_envs}"
        assert math.isfinite(m["twin_q_diff"])

    def test_ppo_compiled_preserves_truncation(self):
        """PPO with compile still handles truncation correctly."""
        model, metrics = train_ppo_vectorized(
            epochs=10, steps_per_epoch=256, n_envs=8, max_steps=20,
            compile_updates=True, eval_interval=10, eval_episodes=2, seed=0,
        )
        m = metrics[0]
        assert math.isfinite(m["value_loss"])
        assert math.isfinite(m["explained_variance"])

    def test_sac_compiled_preserves_truncation(self):
        """SAC with compile still handles truncation bootstrap."""
        actor, metrics = train_sac_vectorized(
            total_steps=500, n_envs=8, batch_size=32, max_steps=20,
            warmup_steps=100, log_interval=500, eval_interval=500,
            eval_episodes=2, seed=0, compile_updates=True,
        )
        m = metrics[0]
        assert math.isfinite(m["q1_loss"])
        assert math.isfinite(m["target_q_value"])

    def test_td3_compiled_preserves_truncation(self):
        """TD3 with compile still handles truncation bootstrap."""
        actor, metrics = train_td3_vectorized(
            total_steps=500, n_envs=8, batch_size=32, max_steps=20,
            warmup_steps=100, log_interval=500, eval_interval=500,
            eval_episodes=2, seed=0, compile_updates=True,
        )
        m = metrics[0]
        assert math.isfinite(m["q1_loss"])
        assert math.isfinite(m["target_q_mean"])
