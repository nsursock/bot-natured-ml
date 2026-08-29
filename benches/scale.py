"""Scale benchmark — sweeps ``n_envs`` (doubling each step) and measures env
throughput, training throughput, peak memory, and CPU/GPU temperature.

For each ``n_envs`` value, measures:
- **Env SPS** — pure ``env.step`` throughput (no training), with ``mx.eval``
  forced at the end for accurate lazy-eval timing.
- **Training SPS** — total/rollout/update throughput from a short training pass
  (PPO, SAC, TD3), using the built-in ``FPSTracker`` metrics.
- **Peak memory** — MLX peak (``mx.get_peak_memory``) and process RSS
  (``resource.getrusage``), reset before each run.
- **Temperature** — CPU and GPU die temp via ``smctemp`` (passwordless),
  sampled before and after each ``n_envs`` config.

Usage::

    python -m benches.scale --min-envs 1 --max-envs 64
    python -m benches.scale --min-envs 1 --max-envs 256 --algos ppo sac
    python -m benches.scale --min-envs 1 --doublings 7 --env-steps 20000
"""

import datetime
import json
import resource
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

from bot_natured_ml.reinforcement.config import RLConfig
from bot_natured_ml.reinforcement.algos.ppo import train_ppo_vectorized
from bot_natured_ml.reinforcement.algos.sac import train_sac_vectorized
from bot_natured_ml.reinforcement.algos.td3 import train_td3_vectorized
from bot_natured_ml.reinforcement.envs.cartpole_vector import CartPoleVectorEnv
from bot_natured_ml.reinforcement.envs.pendulum_vector import PendulumVectorEnv

_REPO_ROOT = Path(__file__).resolve().parents[1]

_ALGO_ENVS = {"ppo": "cartpole", "sac": "pendulum", "td3": "pendulum"}
_TRAIN_FNS = {"ppo": train_ppo_vectorized, "sac": train_sac_vectorized, "td3": train_td3_vectorized}


# ------------------------------------------------------------------------------
# Temperature & memory helpers
# ------------------------------------------------------------------------------

def _sample_temp() -> tuple[float | None, float | None]:
    """Sample CPU and GPU die temp via ``smctemp`` (passwordless)."""
    def _read(flag):
        try:
            return float(subprocess.check_output(["smctemp", flag], text=True).strip())
        except (FileNotFoundError, ValueError, subprocess.CalledProcessError):
            return None
    return _read("-c"), _read("-g")


def _peak_memory_mb() -> tuple[float, float]:
    """Return ``(mlx_peak_mb, rss_mb)``. MLX peak is reset-aware."""
    return float(mx.get_peak_memory() / 1e6), float(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


# ------------------------------------------------------------------------------
# Env-only throughput
# ------------------------------------------------------------------------------

def _env_step_loop(env_name: str, n_envs: int, n_steps: int):
    """Run n_steps of env.step with random actions, return final state."""
    if env_name == "cartpole":
        env = CartPoleVectorEnv(n_envs=n_envs)
        state = env.reset()
        for _ in range(n_steps):
            state, _, _, _, _ = env.step(state, mx.random.randint(0, 2, shape=(n_envs,)))
        mx.eval(state)
    else:
        env = PendulumVectorEnv(n_envs=n_envs)
        _, state = env.reset()
        for _ in range(n_steps):
            _, state, _, _, _, _ = env.step(state, mx.random.uniform(-2.0, 2.0, shape=(n_envs, 1)))
        mx.eval(state)


def _bench_env_throughput(env_name: str, n_envs: int, n_steps: int) -> float:
    """Measure pure env.step throughput (steps/sec). Warmup then timed."""
    _env_step_loop(env_name, n_envs, n_steps)  # warmup (compile/allocate)
    start = time.perf_counter()
    _env_step_loop(env_name, n_envs, n_steps)
    elapsed = time.perf_counter() - start
    return (n_steps * n_envs) / elapsed if elapsed > 0 else 0.0


# ------------------------------------------------------------------------------
# Training throughput (short pass)
# ------------------------------------------------------------------------------

def _make_train_config(algo: str, base: RLConfig, n_envs: int,
                       compile_updates: bool = False, gradient_steps: int | None = None):
    """Build a short-budget config for the given algo at n_envs."""
    no_stop = dict(target_return=None, plateau_patience=1_000_000, log_path=None)
    if algo == "ppo":
        return replace(base.ppo, n_envs=n_envs, epochs=2,
                       steps_per_epoch=max(512, n_envs * 8), eval_interval=999,
                       compile_updates=compile_updates, **no_stop)
    steps = max(500, n_envs * 8)
    overrides = dict(n_envs=n_envs, total_steps=steps, eval_interval=99999,
                     warmup_steps=min(50, n_envs), compile_updates=compile_updates, **no_stop)
    if gradient_steps is not None:
        overrides["gradient_steps"] = gradient_steps
    return replace(getattr(base, algo), **overrides)


def _bench_training(algo: str, config: RLConfig, n_envs: int,
                    compile_updates: bool = False, gradient_steps: int | None = None) -> dict:
    """Run a short training pass, return throughput + memory metrics."""
    mx.reset_peak_memory()
    mx.clear_cache()
    cfg = _make_train_config(algo, config, n_envs, compile_updates, gradient_steps)
    start = time.perf_counter()
    _, metrics = _TRAIN_FNS[algo](cfg)
    elapsed = time.perf_counter() - start
    if algo == "ppo":
        steps = len(metrics) * cfg.steps_per_epoch
    else:
        steps = metrics[-1].get("step", cfg.total_steps) if metrics else 0
    result = {"sps_total": steps / elapsed if elapsed > 0 else 0,
              "sps_rollout": metrics[-1].get("sps_rollout", 0) if metrics else 0,
              "sps_update": metrics[-1].get("sps_update", 0) if metrics else 0,
              "time_s": elapsed, "steps": steps}
    mlx_peak, rss = _peak_memory_mb()
    result["mlx_peak_mb"] = mlx_peak
    result["rss_mb"] = rss
    return result


# ------------------------------------------------------------------------------
# n_envs sweep
# ------------------------------------------------------------------------------

def _generate_n_envs_sweep(min_envs: int, max_envs: int, doublings: int | None) -> list[int]:
    """Generate [min, min*2, min*4, ...] up to max_envs or doublings."""
    sweep, val = [], min_envs
    for _ in range(64):
        sweep.append(val)
        if doublings is not None and len(sweep) - 1 >= doublings:
            break
        val *= 2
        if val > max_envs:
            break
    return sweep


def run_scale_benchmark(
    config: RLConfig | str | Path | None = None,
    min_envs: int = 1, max_envs: int = 512, doublings: int | None = None,
    algos: list[str] | None = None, env_steps: int = 10_000,
    log_dir: str | Path | None = None,
    compile_updates: bool = False, gradient_steps: int | None = None,
) -> dict:
    """Run the scale benchmark across a doubling ``n_envs`` sweep."""
    if config is None:
        config = RLConfig()
    elif isinstance(config, (str, Path)):
        config = RLConfig.from_yaml(config)
    if algos is None:
        algos = ["ppo", "sac", "td3"]
    sweep = _generate_n_envs_sweep(min_envs, max_envs, doublings)

    if log_dir is None:
        log_dir = _REPO_ROOT / "logs" / f"scale_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    results_path = log_dir / "scale_results.jsonl"

    print("=" * 80)
    print("  MLX RL Scale Benchmark")
    print(f"  n_envs sweep: {sweep}")
    print(f"  Algorithms: {algos}  |  Env steps: {env_steps}  |  Logs: {log_dir}")
    print(f"  compile={compile_updates}  |  gradient_steps={gradient_steps}")
    print("=" * 80)

    all_results = []
    for n_envs in sweep:
        print(f"\n{'─' * 80}\n  n_envs = {n_envs}\n{'─' * 80}")
        cpu_before, gpu_before = _sample_temp()
        row = {"n_envs": n_envs, "timestamp": datetime.datetime.now().isoformat()}

        # Env-only throughput (one per unique env)
        envs_tested = set()
        for algo in algos:
            env_name = _ALGO_ENVS[algo]
            if env_name in envs_tested:
                continue
            envs_tested.add(env_name)
            steps = min(env_steps, max(1000, n_envs * 100))
            sps = _bench_env_throughput(env_name, n_envs, steps)
            print(f"  Env [{env_name:>10}] SPS: {sps:>12,.0f}")
            row[f"env_{env_name}_sps"] = sps

        # Training throughput per algo
        for algo in algos:
            r = _bench_training(algo, config, n_envs, compile_updates, gradient_steps)
            print(f"  {algo.upper():>15}  train SPS: {r['sps_total']:>10,.0f}"
                  f"  | rollout: {r['sps_rollout']:>10,.0f}  | update: {r['sps_update']:>10,.0f}"
                  f"  | MLX peak: {r['mlx_peak_mb']:>7.1f} MB  | RSS: {r['rss_mb']:>7.1f} MB"
                  f"  | {r['time_s']:.2f}s")
            row.update({f"{algo}_{k}": v for k, v in r.items()})

        cpu_after, gpu_after = _sample_temp()
        row.update(cpu_temp_before=cpu_before, cpu_temp_after=cpu_after,
                   gpu_temp_before=gpu_before, gpu_temp_after=gpu_after)
        cpu_d = (cpu_after - cpu_before) if (cpu_before and cpu_after) else None
        gpu_d = (gpu_after - gpu_before) if (gpu_before and gpu_after) else None
        print(f"  Temp  CPU: {cpu_before}°C → {cpu_after}°C (Δ={cpu_d})"
              f"  | GPU: {gpu_before}°C → {gpu_after}°C (Δ={gpu_d})")

        all_results.append(row)
        with open(results_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # Summary table
    print("\n" + "=" * 110)
    print("  SCALE BENCHMARK SUMMARY")
    print("=" * 110)
    print(f"{'n_envs':>7} |", end="")
    for algo in algos:
        print(f" {algo.upper():>12} SPS | {algo.upper():>6} MB |", end="")
    for env_name in sorted({_ALGO_ENVS[a] for a in algos}):
        print(f" {env_name:>10} env |", end="")
    print(" CPU Δ°C | GPU Δ°C\n" + "-" * 110)
    for row in all_results:
        print(f"{row['n_envs']:>7} |", end="")
        for algo in algos:
            print(f" {row.get(f'{algo}_sps_total', 0):>13,.0f} |"
                  f" {row.get(f'{algo}_mlx_peak_mb', 0):>7.1f} |", end="")
        for env_name in sorted({_ALGO_ENVS[a] for a in algos}):
            print(f" {row.get(f'env_{env_name}_sps', 0):>11,.0f} |", end="")
        cpu_d = (row.get("cpu_temp_after") or 0) - (row.get("cpu_temp_before") or 0)
        gpu_d = (row.get("gpu_temp_after") or 0) - (row.get("gpu_temp_before") or 0)
        print(f" {cpu_d:>+6.1f} | {gpu_d:>+6.1f}")
    print("=" * 110)
    return {"results": all_results, "run_dir": str(log_dir)}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the MLX RL scale benchmark (n_envs sweep).")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Path to a YAML config file (default: built-in defaults).")
    parser.add_argument("--log-dir", "-l", type=str, default=None,
                        help="Directory to write JSONL results. Auto-created if omitted.")
    parser.add_argument("--min-envs", type=int, default=1, help="Starting n_envs (default: 1).")
    parser.add_argument("--max-envs", type=int, default=512,
                        help="Maximum n_envs (sweep stops after exceeding, default: 512).")
    parser.add_argument("--doublings", type=int, default=None,
                        help="Max doublings from min-envs (default: sweep to max-envs).")
    parser.add_argument("--algos", type=str, nargs="+", default=None, choices=["ppo", "sac", "td3"],
                        help="Algorithms to benchmark (default: all three).")
    parser.add_argument("--env-steps", type=int, default=10_000,
                        help="Env steps for env-only throughput (default: 10000).")
    parser.add_argument("--compile", action="store_true", default=False,
                        help="Enable mx.compile for SAC/TD3 update paths.")
    parser.add_argument("--gradient-steps", type=int, default=None,
                        help="Gradient updates per iteration for SAC/TD3 (default: n_envs = 1:1 UTD)."
                             " Set to 1 for standard vectorized off-policy (scales with n_envs).")
    args = parser.parse_args()

    run_scale_benchmark(
        config=args.config, log_dir=args.log_dir, min_envs=args.min_envs,
        max_envs=args.max_envs, doublings=args.doublings, algos=args.algos,
        env_steps=args.env_steps, compile_updates=args.compile,
        gradient_steps=args.gradient_steps,
    )


if __name__ == "__main__":
    main()
