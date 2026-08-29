"""Solve benchmark — sweeps n_envs and measures time-to-solve and steps-to-solve.

For each n_envs value, trains PPO/SAC/TD3 until target_return is met (or
total_steps budget is exhausted), then reports:

- **Solved** (YES/no, with solve rate across seeds)
- **Steps to solve** (env steps when target first reached — sample efficiency)
- **Time to solve** (wall-clock seconds — computational efficiency)
- **Best eval return**
- **SPS**

This answers: "does the algorithm still learn when I scale parallelism, and
what's the time-to-solve?" — as opposed to ``scale.py``, which only measures
raw throughput without checking correctness.

Usage::

    # Single n_envs (backward compat)
    python -m benches.solve -c configs/rl_solve.yaml -n 64

    # Sweep n_envs (explicit list)
    python -m benches.solve -c configs/rl_solve.yaml -n 1 8 64 256 1024

    # Doubling sweep
    python -m benches.solve -c configs/rl_solve.yaml --min-envs 1 --max-envs 1024

    # Multi-seed with gradient_steps and compile
    python -m benches.solve -c configs/rl_solve.yaml -n 64 256 --seeds 42 123 7 \\
        --gradient-steps 1 --compile

    # Smoke (CI — tiny budgets, no target stopping)
    python -m benches.solve --smoke
"""

import datetime
import json
import time
from dataclasses import replace
from pathlib import Path

from bot_natured_ml.reinforcement.config import RLConfig
from bot_natured_ml.reinforcement.algos.ppo import train_ppo_vectorized
from bot_natured_ml.reinforcement.algos.sac import train_sac_vectorized
from bot_natured_ml.reinforcement.algos.td3 import train_td3_vectorized

_REPO_ROOT = Path(__file__).resolve().parents[1]

_ALGO_ENV = [("ppo", "CartPole"), ("sac", "Pendulum"), ("td3", "Pendulum")]
_TRAIN_FNS = {"ppo": train_ppo_vectorized, "sac": train_sac_vectorized, "td3": train_td3_vectorized}


# ------------------------------------------------------------------------------
# Helpers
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


def _default_log_dir() -> Path:
    """Auto-create a timestamped run dir under <repo_root>/logs/."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _REPO_ROOT / "logs" / f"solve_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _apply_smoke_overrides(config: RLConfig) -> RLConfig:
    """Shrink training budgets for fast CI smoke runs (no target stopping)."""
    return replace(
        config,
        ppo=replace(config.ppo, epochs=2, steps_per_epoch=512, eval_interval=1,
                     target_return=None, plateau_patience=1_000_000),
        sac=replace(config.sac, total_steps=500, eval_interval=200, warmup_steps=50,
                     target_return=None, plateau_patience=1_000_000),
        td3=replace(config.td3, total_steps=500, eval_interval=200, warmup_steps=50,
                     target_return=None, plateau_patience=1_000_000),
    )


def _apply_overrides(config: RLConfig, n_envs: int | None,
                     compile_updates: bool | None,
                     gradient_steps: int | None) -> RLConfig:
    """Apply n_envs, compile_updates, and gradient_steps overrides to config."""
    common = {}
    if n_envs is not None:
        common["n_envs"] = n_envs
    if compile_updates is not None:
        common["compile_updates"] = compile_updates

    ppo_overrides = dict(common)
    sac_overrides = dict(common)
    td3_overrides = dict(common)
    if gradient_steps is not None:
        sac_overrides["gradient_steps"] = gradient_steps
        td3_overrides["gradient_steps"] = gradient_steps

    return replace(
        config,
        ppo=replace(config.ppo, **ppo_overrides),
        sac=replace(config.sac, **sac_overrides),
        td3=replace(config.td3, **td3_overrides),
    )


def _find_first_solve_step(metrics: list[dict], target: float | None,
                           steps_per_epoch: int | None = None) -> int | None:
    """Find the env step count when eval first reached target.

    For PPO: each metric entry is one epoch, step = (index+1) * steps_per_epoch.
    For SAC/TD3: each entry has a 'step' field.

    Returns None if target is None or never reached.
    """
    if target is None:
        return None
    for i, m in enumerate(metrics):
        eval_ret = m.get("eval_mean_return")
        if eval_ret is not None and eval_ret >= target:
            if steps_per_epoch is not None:
                return (i + 1) * steps_per_epoch
            return m.get("step", 0)
    return None


# ------------------------------------------------------------------------------
# Single-seed runner
# ------------------------------------------------------------------------------

def _run_single_seed(config: RLConfig, seed: int) -> dict:
    """Run PPO, SAC, TD3 for a single seed. Returns per-algo results dict."""
    config = replace(
        config,
        ppo=replace(config.ppo, seed=seed, plateau_patience=1_000_000),
        sac=replace(config.sac, seed=seed, plateau_patience=1_000_000),
        td3=replace(config.td3, seed=seed, plateau_patience=1_000_000),
    )

    results = {}
    for algo, env_name in _ALGO_ENV:
        cfg = getattr(config, algo)
        print(f"\n--- {algo.upper()} on {env_name} (seed={seed}, n_envs={cfg.n_envs}"
              f"{f', grad_steps={cfg.gradient_steps}' if hasattr(cfg, 'gradient_steps') and cfg.gradient_steps else ''}) ---")
        start = time.perf_counter()
        _, metrics = _TRAIN_FNS[algo](cfg)
        elapsed = time.perf_counter() - start

        if algo == "ppo":
            steps = len(metrics) * cfg.steps_per_epoch
            solve_step = _find_first_solve_step(metrics, cfg.target_return, cfg.steps_per_epoch)
        else:
            steps = metrics[-1].get("step", cfg.total_steps) if metrics else 0
            solve_step = _find_first_solve_step(metrics, cfg.target_return)

        solved = metrics[-1].get("stopped_early", False) if metrics else False
        reason = metrics[-1].get("stop_reason", "") if metrics else ""
        best_eval = max((m.get("eval_mean_return", -1e9) for m in metrics), default=-1e9)
        sps = steps / elapsed if elapsed > 0 else 0
        status = f" SOLVED ({reason})" if solved else ""
        print(f"{algo.upper()} Complete in {elapsed:.2f}s | {steps:,} steps"
              f" | Best eval: {best_eval:.1f}{status} | {sps:,.0f} SPS")
        if solve_step is not None:
            print(f"  -> First hit target at step {solve_step:,}")

        results[algo] = {
            "time": elapsed, "sps": sps, "steps": steps,
            "solved": solved, "best_eval": best_eval,
            "solve_step": solve_step, "reason": reason,
            "metrics_history": metrics,
        }
    return results


# ------------------------------------------------------------------------------
# Sweep runner
# ------------------------------------------------------------------------------

def run_solve_sweep(
    config: RLConfig | str | Path | None = None,
    n_envs_values: list[int] | None = None,
    seeds: list[int] | None = None,
    log_dir: str | Path | None = None,
    compile_updates: bool | None = None,
    gradient_steps: int | None = None,
    smoke: bool = False,
) -> dict:
    """Sweep n_envs and check whether PPO/SAC/TD3 still solve their envs at
    each scale — reporting steps-to-solve and time-to-solve.

    For each n_envs, runs all seeds via :func:`_run_single_seed`, then
    aggregates solved/steps/time per (n_envs, algo) into a summary table
    and JSONL log.
    """
    if config is None:
        config = RLConfig()
    elif isinstance(config, (str, Path)):
        config = RLConfig.from_yaml(config)

    if smoke:
        config = _apply_smoke_overrides(config)

    if n_envs_values is None:
        n_envs_values = [config.ppo.n_envs]
    if seeds is None:
        seeds = [config.ppo.seed if config.ppo.seed is not None else 42]

    if log_dir is None:
        log_dir = _default_log_dir()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    results_path = log_dir / "sweep_results.jsonl"

    mode = "SMOKE" if smoke else "SOLVE"
    print("=" * 90)
    print(f"  MLX RL Solve Sweep ({mode})")
    print(f"  n_envs: {n_envs_values}")
    print(f"  Seeds: {seeds}  |  compile={compile_updates}  |  gradient_steps={gradient_steps}")
    print(f"  Logs: {log_dir}")
    print("=" * 90)

    rows = []  # one per (n_envs, seed, algo)
    for n_envs in n_envs_values:
        print(f"\n{'#' * 90}\n  n_envs = {n_envs}\n{'#' * 90}")
        cfg = _apply_overrides(config, n_envs, compile_updates, gradient_steps)
        sub_dir = log_dir / f"n_envs_{n_envs}"
        sub_dir.mkdir(exist_ok=True)
        cfg.ppo.log_path = str(sub_dir / "ppo_metrics.jsonl")
        cfg.sac.log_path = str(sub_dir / "sac_metrics.jsonl")
        cfg.td3.log_path = str(sub_dir / "td3_metrics.jsonl")
        cfg.to_yaml(sub_dir / "config_snapshot.yaml")

        for seed in seeds:
            print(f"\n  SEED {seed}")
            seed_results = _run_single_seed(cfg, seed)
            for algo, _env in _ALGO_ENV:
                r = seed_results[algo]
                row = {
                    "n_envs": n_envs, "seed": seed, "algo": algo,
                    "solved": r["solved"], "steps": r["steps"],
                    "solve_step": r["solve_step"], "time_s": r["time"],
                    "time_min": r["time"] / 60.0, "best_eval": r["best_eval"],
                    "sps": r["sps"], "reason": r["reason"],
                }
                rows.append(row)
                with open(results_path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")

    # Summary table
    print("\n" + "=" * 105)
    print("  SOLVE SWEEP SUMMARY  (does it still solve, at what step, how long?)")
    print("=" * 105)
    print(f"{'Algo':<5} | {'Env':<9} | {'n_envs':>7} | {'Solved':>8} | "
          f"{'Steps to solve':>15} | {'Time to solve':>14} | {'Best Eval':>10} | {'SPS':>8}")
    print("-" * 105)
    for n_envs in n_envs_values:
        for algo, env_name in _ALGO_ENV:
            matching = [r for r in rows if r["n_envs"] == n_envs and r["algo"] == algo]
            n = len(matching)
            if n == 0:
                continue
            solved_count = sum(1 for r in matching if r["solved"])
            # Steps to solve: use solve_step if available, else total steps
            solve_steps = [r["solve_step"] for r in matching if r["solve_step"] is not None]
            steps_mean = sum(solve_steps) / len(solve_steps) if solve_steps else 0
            time_mean = sum(r["time_s"] for r in matching) / n
            best_mean = sum(r["best_eval"] for r in matching) / n
            sps_mean = sum(r["sps"] for r in matching) / n
            solved_str = f"{solved_count}/{n}"
            steps_str = f"{steps_mean:>13,.0f}" if solve_steps else f"{'—':>13}"
            time_str = f"{time_mean:>11.1f}s ({time_mean / 60:.1f}m)"
            print(f"{algo.upper():<5} | {env_name:<9} | {n_envs:>7} | {solved_str:>8} | "
                  f"{steps_str} | {time_str} | {best_mean:>10.1f} | {sps_mean:>8,.0f}")
        print("-" * 105)
    print("=" * 105)

    return {"rows": rows, "n_envs_values": n_envs_values, "run_dir": str(log_dir)}


def run_benchmarks(
    config: RLConfig | str | Path | None = None,
    log_dir: str | Path | None = None,
    seeds: list[int] | None = None,
    n_envs: int | None = None,
    compile_updates: bool | None = None,
    smoke: bool = False,
) -> dict:
    """Backward-compat wrapper — runs a single n_envs solve via run_solve_sweep."""
    n_envs_values = [n_envs] if n_envs is not None else None
    return run_solve_sweep(
        config=config, n_envs_values=n_envs_values, seeds=seeds,
        log_dir=log_dir, compile_updates=compile_updates,
        gradient_steps=None, smoke=smoke,
    )


# ------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Sweep n_envs and measure time-to-solve and steps-to-solve.")
    parser.add_argument("--config", "-c", type=str, default=None,
                        help="Path to a YAML config file (default: built-in defaults).")
    parser.add_argument("--log-dir", "-l", type=str, default=None,
                        help="Directory to write JSONL metrics. Auto-created if omitted.")
    parser.add_argument("--seeds", "-s", type=int, nargs="+", default=None,
                        help="Seeds to run (default: single run with config seed).")
    parser.add_argument("--n-envs", "-n", type=int, nargs="+", default=None,
                        help="n_envs values to sweep (e.g. -n 1 8 64 256). "
                             "Single value = single run (backward compat).")
    parser.add_argument("--min-envs", type=int, default=None,
                        help="Starting n_envs for doubling sweep (use with --max-envs).")
    parser.add_argument("--max-envs", type=int, default=None,
                        help="Max n_envs for doubling sweep (use with --min-envs).")
    parser.add_argument("--doublings", type=int, default=None,
                        help="Max doublings from --min-envs (default: sweep to --max-envs).")
    parser.add_argument("--compile", action="store_true", default=None,
                        help="Enable mx.compile for update paths.")
    parser.add_argument("--gradient-steps", type=int, default=None,
                        help="Gradient updates per iteration for SAC/TD3 "
                             "(default: config value, typically n_envs for 1:1 UTD).")
    parser.add_argument("--smoke", action="store_true", default=False,
                        help="Shrink training budgets for fast CI runs (no target stopping).")
    args = parser.parse_args()

    # Resolve n_envs_values from --n-envs or --min-envs/--max-envs
    n_envs_values = None
    if args.n_envs is not None:
        n_envs_values = args.n_envs
    elif args.min_envs is not None:
        max_envs = args.max_envs or 512
        n_envs_values = _generate_n_envs_sweep(args.min_envs, max_envs, args.doublings)

    run_solve_sweep(
        config=args.config, n_envs_values=n_envs_values, seeds=args.seeds,
        log_dir=args.log_dir, compile_updates=args.compile,
        gradient_steps=args.gradient_steps, smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
