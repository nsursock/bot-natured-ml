"""Unified benchmark runner for the MLX RL suite.

Driven by a YAML config file (default: ``configs/rl.yaml``). Each algorithm's
hyperparameters are read from the config, so the benchmark always reflects the
configured settings rather than hardcoded defaults.

Each algorithm now returns ``(model, metrics_history)`` where ``metrics_history``
is a list of per-interval diagnostic dicts. The benchmark collects these and
writes them to a timestamped run directory under ``<repo_root>/logs/``.
"""

import datetime
import time
from pathlib import Path

from .config import RLConfig
from .algos.ppo import train_ppo
from .algos.sac import train_sac
from .algos.td3 import train_td3


# repo_root is the directory containing pyproject.toml / configs / src / tests.
# This file lives at repo_root/src/bot_natured_ml/reinforcement/benchmark.py.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_log_dir() -> Path:
    """Auto-create a timestamped run dir under <repo_root>/logs/."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _REPO_ROOT / "logs" / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_benchmarks(
    config: RLConfig | str | Path | None = None,
    log_dir: str | Path | None = None,
) -> dict:
    """Run PPO, SAC, and TD3 benchmarks and print a summary table.

    Parameters
    ----------
    config : RLConfig | str | Path | None
        Either an ``RLConfig`` instance, a path to a YAML file, or ``None``
        (uses defaults).
    log_dir : str | Path | None
        Where to write JSONL metrics. If ``None``, a timestamped directory
        under ``<repo_root>/logs/`` is created automatically.

    Returns
    -------
    dict
        ``{"ppo": {...}, "sac": {...}, "td3": {...}}`` with time, SPS, steps,
        solved flag, best eval, and ``metrics_history`` per algo. Also
        includes ``"run_dir"`` with the log directory path.
    """
    if config is None:
        config = RLConfig()
    elif isinstance(config, (str, Path)):
        config = RLConfig.from_yaml(config)

    # Always log — auto-create timestamped dir if none provided.
    if log_dir is None:
        log_dir = _default_log_dir()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    config.ppo.log_path = str(log_dir / "ppo_metrics.jsonl")
    config.sac.log_path = str(log_dir / "sac_metrics.jsonl")
    config.td3.log_path = str(log_dir / "td3_metrics.jsonl")

    # Snapshot the resolved config into the run dir for reproducibility.
    config.to_yaml(log_dir / "config_snapshot.yaml")

    # For benchmarks: disable plateau-based early stopping unconditionally.
    # We only want to stop early when the env is actually solved (target
    # reached), not when learning plateaus — a plateau might just be a
    # temporary stall. Setting plateau_patience very high makes plateau
    # unreachable while leaving target_patience at its configured value so
    # the benchmark can still stop early when the env is solved.
    for algo_cfg in (config.ppo, config.sac, config.td3):
        algo_cfg.plateau_patience = 1_000_000

    print("=" * 60)
    print("  Apple MLX Reinforcement Learning Suite (macOS Optimized)")
    print(f"  Logs: {log_dir}")
    print("=" * 60)

    results = {}

    # 1. PPO Benchmark
    print("\n--- Running PPO on CartPole ---")
    start = time.perf_counter()
    _, ppo_metrics = train_ppo(config.ppo)
    ppo_time = time.perf_counter() - start
    ppo_epochs_run = len(ppo_metrics)
    ppo_steps = ppo_epochs_run * config.ppo.steps_per_epoch
    ppo_sps = ppo_steps / ppo_time
    ppo_stopped = ppo_metrics[-1].get("stopped_early", False)
    ppo_reason = ppo_metrics[-1].get("stop_reason", "")
    ppo_best_eval = max((m.get("eval_mean_return", -1e9) for m in ppo_metrics), default=-1e9)
    status = f" SOLVED ({ppo_reason})" if ppo_stopped else ""
    print(f"PPO Complete in {ppo_time:.2f}s | {ppo_epochs_run}/{config.ppo.epochs} epochs"
          f" | Best eval: {ppo_best_eval:.1f}{status} | {ppo_sps:.0f} SPS")
    results["ppo"] = {
        "time": ppo_time, "sps": ppo_sps, "steps": ppo_steps,
        "epochs_run": ppo_epochs_run, "solved": ppo_stopped,
        "best_eval": ppo_best_eval, "metrics_history": ppo_metrics,
    }

    # 2. SAC Benchmark
    print("\n--- Running SAC on Pendulum ---")
    start = time.perf_counter()
    _, sac_metrics = train_sac(config.sac)
    sac_time = time.perf_counter() - start
    sac_steps_run = sac_metrics[-1].get("step", config.sac.total_steps) if sac_metrics else 0
    sac_sps = sac_steps_run / sac_time if sac_time > 0 else 0
    sac_stopped = sac_metrics[-1].get("stopped_early", False) if sac_metrics else False
    sac_reason = sac_metrics[-1].get("stop_reason", "") if sac_metrics else ""
    sac_best_eval = max((m.get("eval_mean_return", -1e9) for m in sac_metrics), default=-1e9)
    status = f" SOLVED ({sac_reason})" if sac_stopped else ""
    print(f"SAC Complete in {sac_time:.2f}s | {sac_steps_run}/{config.sac.total_steps} steps"
          f" | Best eval: {sac_best_eval:.1f}{status} | {sac_sps:.0f} SPS")
    results["sac"] = {
        "time": sac_time, "sps": sac_sps, "steps": sac_steps_run,
        "solved": sac_stopped, "best_eval": sac_best_eval,
        "metrics_history": sac_metrics,
    }

    # 3. TD3 Benchmark
    print("\n--- Running TD3 on Pendulum ---")
    start = time.perf_counter()
    _, td3_metrics = train_td3(config.td3)
    td3_time = time.perf_counter() - start
    td3_steps_run = td3_metrics[-1].get("step", config.td3.total_steps) if td3_metrics else 0
    td3_sps = td3_steps_run / td3_time if td3_time > 0 else 0
    td3_stopped = td3_metrics[-1].get("stopped_early", False) if td3_metrics else False
    td3_reason = td3_metrics[-1].get("stop_reason", "") if td3_metrics else ""
    td3_best_eval = max((m.get("eval_mean_return", -1e9) for m in td3_metrics), default=-1e9)
    status = f" SOLVED ({td3_reason})" if td3_stopped else ""
    print(f"TD3 Complete in {td3_time:.2f}s | {td3_steps_run}/{config.td3.total_steps} steps"
          f" | Best eval: {td3_best_eval:.1f}{status} | {td3_sps:.0f} SPS")
    results["td3"] = {
        "time": td3_time, "sps": td3_sps, "steps": td3_steps_run,
        "solved": td3_stopped, "best_eval": td3_best_eval,
        "metrics_history": td3_metrics,
    }

    # Final summary table
    print("\n" + "=" * 80)
    print("  PERFORMANCE SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Algorithm':<8} | {'Environment':<10} | {'Time':>8} | {'Steps':>8} | {'Best Eval':>10} | {'Solved':>8} | {'SPS':>8}")
    print("-" * 80)
    for name, env_name, r in [("PPO", "CartPole", "ppo"), ("SAC", "Pendulum", "sac"), ("TD3", "Pendulum", "td3")]:
        res = results[r]
        solved_str = "YES" if res["solved"] else "no"
        print(f"{name:<8} | {env_name:<10} | {res['time']:>7.2f}s | {res['steps']:>8} | {res['best_eval']:>10.1f} | {solved_str:>8} | {res['sps']:>8.0f}")
    print("=" * 80)

    results["run_dir"] = str(log_dir)
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the MLX RL benchmark suite.")
    parser.add_argument(
        "--config", "-c", type=str, default=None,
        help="Path to a YAML config file (default: built-in defaults).",
    )
    parser.add_argument(
        "--log-dir", "-l", type=str, default=None,
        help="Directory to write JSONL metrics. If omitted, auto-creates "
             "<repo_root>/logs/run_<timestamp>/.",
    )
    args = parser.parse_args()

    run_benchmarks(config=args.config, log_dir=args.log_dir)


if __name__ == "__main__":
    main()
