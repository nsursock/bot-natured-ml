"""Benchmark scripts for the MLX RL suite.

- ``solve``: correctness benchmark — verifies PPO/SAC/TD3 solve their
  canonical environments. Supports a ``--smoke`` flag for fast CI runs.
- ``scale``: performance benchmark — sweeps ``n_envs`` (doubling each step)
  and measures env throughput, training throughput, peak memory, and CPU/GPU
  temperature.

Run from the repo root (``bot_natured_ml/``)::

    python -m benches.solve -c configs/rl_solve.yaml
    python -m benches.scale --min-envs 1 --max-envs 64
"""
