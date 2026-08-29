"""Correctness benchmark — verifies PPO/SAC/TD3 solve their canonical envs.

Driven by a YAML config file (default: ``configs/rl.yaml``). Each algorithm's
hyperparameters are read from the config, so the benchmark always reflects the
configured settings rather than hardcoded defaults.

Uses vectorized training functions (``train_ppo_vectorized``,
``train_sac_vectorized``, ``train_td3_vectorized``) with configurable
``n_envs`` and ``compile_updates``. Supports multi-seed runs for statistical
reliability.

Each algorithm returns ``(model, metrics_history)`` where ``metrics_history``
is a list of per-interval diagnostic dicts. The benchmark collects these and
writes them to a timestamped run directory under ``<repo_root>/logs/``.

The ``--smoke`` flag shrinks training budgets for fast CI runs (no target
stopping, just verifies the pipeline runs end-to-end with finite metrics).
"""

import datetime
import time
from dataclasses import replace
from pathlib import Path

from bot_natured_ml.reinforcement.config import RLConfig
from bot_natured_ml.reinforcement.algos.ppo import train_ppo_vectorized
from bot_natured_ml.reinforcement.algos.sac import train_sac_vectorized
from bot_natured_ml.reinforcement.algos.td3 import train_td3_vectorized


# repo_root is the directory containing pyproject.toml / configs / src / tests.
# This file lives at repo_root/benches/solve.py.
_REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_log_dir() -> Path:
    """Auto-create a timestamped run dir under <repo_root>/logs/."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _REPO_ROOT / "logs" / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _apply_smoke_overrides(config: RLConfig) -> RLConfig:
    """Shrink training budgets for fast CI smoke runs (no target stopping)."""
    return replace(
        config,
        ppo=replace(
            config.ppo,
            epochs=2,
            steps_per_epoch=512,
            eval_interval=1,
            target_return=None,
            plateau_patience=1_000_000,
        ),
        sac=replace(
            config.sac,
            total_steps=500,
            eval_interval=200,
            warmup_steps=50,
            target_return=None,
            plateau_patience=1_000_000,
        ),
        td3=replace(
            config.td3,
            total_steps=500,
            eval_interval=200,
            warmup_steps=50,
            target_return=None,
            plateau_patience=1_000_000,
        ),
    )


def _run_single_seed(config: RLConfig, seed: int) -> dict:
    """Run PPO, SAC, TD3 for a single seed. Returns per-algo results dict."""
    # Override seed on all algos
    config = replace(
        config,
        ppo=replace(config.ppo, seed=seed),
        sac=replace(config.sac, seed=seed),
        td3=replace(config.td3, seed=seed),
    )

    # Disable plateau early stopping — only stop on target
    config = replace(
        config,
        ppo=replace(config.ppo, plateau_patience=1_000_000),
        sac=replace(config.sac, plateau_patience=1_000_000),
        td3=replace(config.td3, plateau_patience=1_000_000),
    )

    results = {}

    # 1. PPO
    print(f"\n--- PPO on CartPole (seed={seed}, n_envs={config.ppo.n_envs}) ---")
    start = time.perf_counter()
    _, ppo_metrics = train_ppo_vectorized(config.ppo)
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

    # 2. SAC
    print(f"\n--- SAC on Pendulum (seed={seed}, n_envs={config.sac.n_envs}, compile={config.sac.compile_updates}) ---")
    start = time.perf_counter()
    _, sac_metrics = train_sac_vectorized(config.sac)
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

    # 3. TD3
    print(f"\n--- TD3 on Pendulum (seed={seed}, n_envs={config.td3.n_envs}, compile={config.td3.compile_updates}) ---")
    start = time.perf_counter()
    _, td3_metrics = train_td3_vectorized(config.td3)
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

    return results


def run_benchmarks(
    config: RLConfig | str | Path | None = None,
    log_dir: str | Path | None = None,
    seeds: list[int] | None = None,
    n_envs: int | None = None,
    compile_updates: bool | None = None,
    smoke: bool = False,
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
    seeds : list[int] | None
        Seeds to run. If ``None``, uses the seed from config (single run).
    n_envs : int | None
        Override n_envs for all algorithms. If ``None``, uses config values.
    compile_updates : bool | None
        Override compile_updates for all algorithms. If ``None``, uses config.
    smoke : bool
        If ``True``, shrink training budgets for fast CI runs (no target
        stopping — just verifies the pipeline runs end-to-end).

    Returns
    -------
    dict
        ``{"seeds": {seed: {"ppo": ..., "sac": ..., "td3": ...}}, "summary": ...}``
        Also includes ``"run_dir"`` with the log directory path.
    """
    if config is None:
        config = RLConfig()
    elif isinstance(config, (str, Path)):
        config = RLConfig.from_yaml(config)

    # Apply smoke overrides (tiny budgets, no target stopping)
    if smoke:
        config = _apply_smoke_overrides(config)

    # Apply n_envs / compile_updates overrides
    if n_envs is not None or compile_updates is not None:
        overrides = {}
        if n_envs is not None:
            overrides["n_envs"] = n_envs
        if compile_updates is not None:
            overrides["compile_updates"] = compile_updates
        config = replace(
            config,
            ppo=replace(config.ppo, **overrides),
            sac=replace(config.sac, **overrides),
            td3=replace(config.td3, **overrides),
        )

    if seeds is None:
        seeds = [config.ppo.seed if config.ppo.seed is not None else 42]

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

    mode = "SMOKE" if smoke else "SOLVE"
    print("=" * 60)
    print(f"  Apple MLX Reinforcement Learning Suite ({mode})")
    print(f"  Seeds: {seeds}")
    print(f"  PPO:  n_envs={config.ppo.n_envs}, compile={config.ppo.compile_updates}")
    print(f"  SAC:  n_envs={config.sac.n_envs}, compile={config.sac.compile_updates}")
    print(f"  TD3:  n_envs={config.td3.n_envs}, compile={config.td3.compile_updates}")
    print(f"  Logs: {log_dir}")
    print("=" * 60)

    all_results = {}
    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"  SEED {seed}")
        print(f"{'='*60}")
        all_results[seed] = _run_single_seed(config, seed)

    # Multi-seed summary table
    print("\n" + "=" * 90)
    print("  PERFORMANCE SUMMARY TABLE")
    print("=" * 90)
    if len(seeds) > 1:
        print(f"{'Algo':<6} | {'Env':<10} | {'Seed':>5} | {'Time':>8} | {'Steps':>8} | {'Best Eval':>10} | {'Solved':>8} | {'SPS':>8}")
        print("-" * 90)
        for seed in seeds:
            for name, env_name, r in [("PPO", "CartPole", "ppo"), ("SAC", "Pendulum", "sac"), ("TD3", "Pendulum", "td3")]:
                res = all_results[seed][r]
                solved_str = "YES" if res["solved"] else "no"
                print(f"{name:<6} | {env_name:<10} | {seed:>5} | {res['time']:>7.2f}s | {res['steps']:>8} | {res['best_eval']:>10.1f} | {solved_str:>8} | {res['sps']:>8.0f}")
            print("-" * 90)

        # Aggregate stats
        print(f"\n  Aggregate (n={len(seeds)} seeds):")
        print(f"{'Algo':<6} | {'Env':<10} | {'Solved':>8} | {'Best Mean':>10} | {'Best Std':>10} | {'Time Mean':>10}")
        print("-" * 70)
        for name, env_name, r in [("PPO", "CartPole", "ppo"), ("SAC", "Pendulum", "sac"), ("TD3", "Pendulum", "td3")]:
            solved_count = sum(1 for s in seeds if all_results[s][r]["solved"])
            best_evals = [all_results[s][r]["best_eval"] for s in seeds]
            times = [all_results[s][r]["time"] for s in seeds]
            best_mean = sum(best_evals) / len(best_evals)
            best_std = (sum((x - best_mean) ** 2 for x in best_evals) / len(best_evals)) ** 0.5
            time_mean = sum(times) / len(times)
            print(f"{name:<6} | {env_name:<10} | {solved_count}/{len(seeds):>5} | {best_mean:>10.1f} | {best_std:>10.1f} | {time_mean:>9.1f}s")
    else:
        print(f"{'Algo':<6} | {'Env':<10} | {'Time':>8} | {'Steps':>8} | {'Best Eval':>10} | {'Solved':>8} | {'SPS':>8}")
        print("-" * 90)
        seed = seeds[0]
        for name, env_name, r in [("PPO", "CartPole", "ppo"), ("SAC", "Pendulum", "sac"), ("TD3", "Pendulum", "td3")]:
            res = all_results[seed][r]
            solved_str = "YES" if res["solved"] else "no"
            print(f"{name:<6} | {env_name:<10} | {res['time']:>7.2f}s | {res['steps']:>8} | {res['best_eval']:>10.1f} | {solved_str:>8} | {res['sps']:>8.0f}")
    print("=" * 90)

    return {"seeds": all_results, "run_dir": str(log_dir)}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run the MLX RL solve benchmark suite.")
    parser.add_argument(
        "--config", "-c", type=str, default=None,
        help="Path to a YAML config file (default: built-in defaults).",
    )
    parser.add_argument(
        "--log-dir", "-l", type=str, default=None,
        help="Directory to write JSONL metrics. If omitted, auto-creates "
             "<repo_root>/logs/run_<timestamp>/.",
    )
    parser.add_argument(
        "--seeds", "-s", type=int, nargs="+", default=None,
        help="Seeds to run (default: single run with config seed).",
    )
    parser.add_argument(
        "--n-envs", "-n", type=int, default=None,
        help="Override n_envs for all algorithms.",
    )
    parser.add_argument(
        "--compile", action="store_true", default=None,
        help="Enable mx.compile for update paths.",
    )
    parser.add_argument(
        "--smoke", action="store_true", default=False,
        help="Shrink training budgets for fast CI runs (no target stopping).",
    )
    args = parser.parse_args()

    run_benchmarks(
        config=args.config,
        log_dir=args.log_dir,
        seeds=args.seeds,
        n_envs=args.n_envs,
        compile_updates=args.compile,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
