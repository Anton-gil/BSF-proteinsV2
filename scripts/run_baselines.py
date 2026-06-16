"""
scripts/run_baselines.py — Run all Step 2 baselines and write outputs.

Usage
-----
    # Fast demo run (20 Optuna trials):
    python scripts/run_baselines.py --n-trials 20

    # Full production run (200+ trials, recommended):
    python scripts/run_baselines.py --n-trials 200

    # Specify config paths (defaults to config/ in project root):
    python scripts/run_baselines.py --bio-cfg config/biology_params.yaml

Outputs
-------
    outputs/baselines/heuristic_eval.yaml     — heuristic mean/std return
    outputs/baselines/optuna_study.db         — full Optuna study (SQLite)
    outputs/baselines/optuna_best_params.yaml — best static schedule params
    outputs/baselines/optuna_eval.yaml        — held-out eval results with CI

Notes
-----
- Eval seeds are completely disjoint from train seeds.
- All runs are reproducible: same seeds → same results.
- The heuristic and Optuna eval use the same eval seed set so comparison is fair.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

# Ensure the src layout is importable when run from the project root
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from bsf_optimizer.baselines.heuristic import HeuristicPolicy, evaluate_heuristic
from bsf_optimizer.baselines.optuna_static import run_study

_ROOT = Path(__file__).parents[1]
_OUTPUTS_DIR = _ROOT / "outputs" / "baselines"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run BSF baselines (heuristic + Optuna static)")
    p.add_argument("--n-trials", type=int, default=200,
                   help="Number of Optuna trials (default: 200)")
    p.add_argument("--n-train-seeds", type=int, default=20,
                   help="Seeds used inside Optuna objective (default: 20)")
    p.add_argument("--n-eval-seeds", type=int, default=50,
                   help="Held-out seeds for final evaluation (default: 50)")
    p.add_argument("--bio-cfg", type=str, default=None,
                   help="Path to biology_params.yaml")
    p.add_argument("--env-cfg", type=str, default=None,
                   help="Path to env.yaml")
    p.add_argument("--study-name", type=str, default="bsf_static_v2",
                   help="Optuna study name (default: bsf_static_v2)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    bio_cfg = Path(args.bio_cfg) if args.bio_cfg else _ROOT / "config" / "biology_params.yaml"
    env_cfg = Path(args.env_cfg) if args.env_cfg else _ROOT / "config" / "env.yaml"

    # Non-overlapping seed ranges:
    #   train seeds: 0 .. n_train_seeds-1
    #   eval seeds:  10000 .. 10000+n_eval_seeds-1
    train_seed_offset = 0
    eval_seed_offset = 10_000
    eval_seeds = list(range(eval_seed_offset, eval_seed_offset + args.n_eval_seeds))

    _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Heuristic baseline
    # -------------------------------------------------------------------------
    print("=" * 60)
    print("Step 2a — Heuristic baseline")
    print("=" * 60)

    heuristic = HeuristicPolicy.from_config(bio_cfg, env_cfg)
    h_results = evaluate_heuristic(heuristic, bio_cfg, env_cfg, eval_seeds)

    h_ci95 = 1.96 * h_results["std_return"] / np.sqrt(len(h_results["returns"]))

    print(f"  Heuristic mean return: {h_results['mean_return']:.2f} "
          f"± {h_ci95:.2f} (95% CI, n={args.n_eval_seeds})")
    print(f"  Mean final biomass:    {h_results['mean_final_biomass_g']:.1f} g")
    print(f"  Mean survival:         {h_results['mean_survival_pct']:.1f}%")
    print(f"  Mean days to harvest:  {h_results['mean_days']:.1f}")

    heuristic_path = _OUTPUTS_DIR / "heuristic_eval.yaml"
    with open(heuristic_path, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "policy": "heuristic",
                "n_eval_seeds": args.n_eval_seeds,
                "eval_seed_offset": eval_seed_offset,
                "mean_return": h_results["mean_return"],
                "std_return": h_results["std_return"],
                "ci95": float(h_ci95),
                "mean_final_biomass_g": h_results["mean_final_biomass_g"],
                "mean_survival_pct": h_results["mean_survival_pct"],
                "mean_days": h_results["mean_days"],
                "returns": [float(r) for r in h_results["returns"]],
            },
            f,
            default_flow_style=False,
        )
    print(f"  Saved: {heuristic_path}")
    print()

    # -------------------------------------------------------------------------
    # 2. Optuna static baseline
    # -------------------------------------------------------------------------
    print("=" * 60)
    print("Step 2b — Optuna static baseline")
    print("=" * 60)

    o_results = run_study(
        n_trials=args.n_trials,
        n_train_seeds=args.n_train_seeds,
        train_seed_offset=train_seed_offset,
        n_eval_seeds=args.n_eval_seeds,
        eval_seed_offset=eval_seed_offset,
        bio_cfg_path=bio_cfg,
        env_cfg_path=env_cfg,
        study_name=args.study_name,
        verbose=True,
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("=" * 60)
    print("BASELINE SUMMARY")
    print("=" * 60)
    print(f"  {'Policy':<22}  {'Mean return':>12}  {'95% CI':>10}  {'Biomass (g)':>12}")
    print(f"  {'-'*22}  {'-'*12}  {'-'*10}  {'-'*12}")
    print(f"  {'Heuristic':<22}  {h_results['mean_return']:>12.2f}  "
          f"{h_ci95:>10.2f}  {h_results['mean_final_biomass_g']:>12.1f}")
    print(f"  {'Optuna static':<22}  {o_results['eval_mean_return']:>12.2f}  "
          f"{o_results['eval_ci95']:>10.2f}  {'n/a':>12}")
    print()
    print("All outputs written to:", _OUTPUTS_DIR)


if __name__ == "__main__":
    main()
