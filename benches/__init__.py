"""Benchmark scripts for the MLX RL suite.

- ``solve``: correctness benchmark — sweeps ``n_envs`` and reports whether
  PPO/SAC/TD3 still solve their canonical envs at each scale, with
  steps-to-solve (sample efficiency) and time-to-solve (wall clock).
  Supports ``--smoke`` for fast CI runs.
- ``scale``: performance benchmark — sweeps ``n_envs`` (doubling each step)
  and measures env throughput, training throughput, peak memory, and CPU/GPU
  temperature. Does not check learning — pure stress test.

Run from the repo root (``bot_natured_ml/``)::

    python -m benches.solve -c configs/rl_solve.yaml -n 1 8 64 256
    python -m benches.scale --min-envs 1 --max-envs 64
"""
