"""
optuna_static.py — Bayesian-optimized static schedule baseline.

WHAT THIS IS
------------
This is the "best non-adaptive policy" baseline. It uses Optuna to find
the fixed (open-loop) feeding schedule that maximizes mean episode return
over a set of training seeds. No online adaptation — the same parameters
are applied regardless of what the environment does each day.

WHY THIS IS THE REAL COMPARATOR
---------------------------------
Any competent human operator can follow a fixed schedule. The Optuna static
baseline finds the *optimal* fixed schedule (within the parameterization below),
which is the true bar the RL agent must clear. Beating a random policy means
nothing; beating this baseline means something.

STATIC SCHEDULE PARAMETERIZATION
----------------------------------
The static schedule has a small number of tunable parameters:

    neonate_feed_fraction    — feed per gram biomass per day (neonate phase)
    exponential_feed_fraction — feed per gram biomass per day (exponential phase)
    target_cn                — fixed C:N target for every day
    target_moisture_pct      — fixed moisture target for every day

These four numbers fully define a non-adaptive policy. Optuna searches over
the bounded space defined in SEARCH_SPACE below using TPE (Tree-structured
Parzen Estimator) — a principled Bayesian approach, not random grid search.

OUTPUT
------
- Optuna study object (SQLite DB at outputs/baselines/optuna_study.db)
- Best params written to outputs/baselines/optuna_best_params.yaml
- Mean returns over eval seeds written to outputs/baselines/optuna_eval.yaml
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import yaml

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parents[3]
_OUTPUTS_DIR = _ROOT / "outputs" / "baselines"

# ---------------------------------------------------------------------------
# Search space bounds
# ---------------------------------------------------------------------------
SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "neonate_feed_fraction": (0.1, 3.0),
    "exponential_feed_fraction": (0.5, 5.0),
    "target_cn": (10.0, 25.0),
    "target_moisture_pct": (60.0, 90.0),
}


@dataclass
class StaticScheduleParams:
    """
    Parameters of a fixed (non-adaptive) feeding schedule.

    These are the Optuna-optimized knobs. An RL policy implicitly has an
    infinite-dimensional version of this; the static schedule is the
    zero-dimensional (fixed) version.
    """

    neonate_feed_fraction: float
    exponential_feed_fraction: float
    target_cn: float
    target_moisture_pct: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StaticScheduleParams:
        return cls(**{k: float(v) for k, v in d.items()})


def _static_action(
    params: StaticScheduleParams,
    info: dict[str, Any],
    action_lo: np.ndarray,
    action_hi: np.ndarray,
    moisture_add_max_pct: float,
) -> np.ndarray:
    """
    Produce a static-schedule action from the current state info.

    Same normalization logic as HeuristicPolicy.predict().
    """
    phase = info.get("phase", 0)
    biomass_g = max(info.get("biomass_g", 1.0), 1e-6)
    current_moisture = info.get("moisture_pct", 75.0)

    # Feed
    if phase == 0:
        desired_feed_g = biomass_g * params.neonate_feed_fraction
    elif phase == 1:
        desired_feed_g = biomass_g * params.exponential_feed_fraction
    else:
        desired_feed_g = 0.0

    desired_feed_g = float(np.clip(desired_feed_g, action_lo[0], action_hi[0]))

    # Moisture
    moisture_deficit = max(0.0, params.target_moisture_pct - current_moisture)
    desired_moisture_increase = min(moisture_deficit + 2.0, moisture_add_max_pct)
    moisture_fraction = float(np.clip(desired_moisture_increase / moisture_add_max_pct, 0.0, 1.0))

    def _norm(v: float, lo: float, hi: float) -> float:
        if hi == lo:
            return 0.0
        return 2.0 * (v - lo) / (hi - lo) - 1.0

    return np.array(
        [
            np.clip(_norm(desired_feed_g, action_lo[0], action_hi[0]), -1.0, 1.0),
            np.clip(_norm(params.target_cn, action_lo[1], action_hi[1]), -1.0, 1.0),
            np.clip(2.0 * moisture_fraction - 1.0, -1.0, 1.0),
        ],
        dtype=np.float32,
    )


def _run_episode(
    params: StaticScheduleParams,
    bio_cfg_path: Path,
    env_cfg_path: Path,
    seed: int,
) -> float:
    """
    Run one episode with a static schedule and return the total return.

    This is the inner loop called thousands of times by Optuna; it must be fast.
    """
    from bsf_optimizer.env.bsf_env import BSFEnv  # local import — avoids circular

    env = BSFEnv(biology_cfg_path=bio_cfg_path, env_cfg_path=env_cfg_path)
    obs, info = env.reset(seed=seed)

    moisture_add_max = env._env_cfg["action_bounds"]["moisture_add_max_pct"]
    action_lo = env._action_lo
    action_hi = env._action_hi

    total_return = 0.0
    for _ in range(env._max_days + 5):
        action = _static_action(params, info, action_lo, action_hi, moisture_add_max)
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += reward
        if terminated or truncated:
            break

    return total_return


def _objective(
    trial: optuna.Trial,
    bio_cfg_path: Path,
    env_cfg_path: Path,
    train_seeds: list[int],
) -> float:
    """
    Optuna objective: mean episode return over training seeds.
    Higher is better (Optuna maximizes by default when direction='maximize').
    """
    params = StaticScheduleParams(
        neonate_feed_fraction=trial.suggest_float(
            "neonate_feed_fraction",
            SEARCH_SPACE["neonate_feed_fraction"][0],
            SEARCH_SPACE["neonate_feed_fraction"][1],
        ),
        exponential_feed_fraction=trial.suggest_float(
            "exponential_feed_fraction",
            SEARCH_SPACE["exponential_feed_fraction"][0],
            SEARCH_SPACE["exponential_feed_fraction"][1],
        ),
        target_cn=trial.suggest_float(
            "target_cn",
            SEARCH_SPACE["target_cn"][0],
            SEARCH_SPACE["target_cn"][1],
        ),
        target_moisture_pct=trial.suggest_float(
            "target_moisture_pct",
            SEARCH_SPACE["target_moisture_pct"][0],
            SEARCH_SPACE["target_moisture_pct"][1],
        ),
    )

    returns = [
        _run_episode(params, bio_cfg_path, env_cfg_path, seed)
        for seed in train_seeds
    ]
    return float(np.mean(returns))


def run_study(
    n_trials: int = 200,
    n_train_seeds: int = 20,
    train_seed_offset: int = 0,
    n_eval_seeds: int = 50,
    eval_seed_offset: int = 10_000,
    bio_cfg_path: Path | str | None = None,
    env_cfg_path: Path | str | None = None,
    study_name: str = "bsf_static_v2",
    storage_path: Path | str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Run the Optuna study and return a results dict.

    Parameters
    ----------
    n_trials : int
        Number of Optuna trials. 200+ recommended for good coverage.
    n_train_seeds : int
        Number of env seeds used during optimization. More = more robust
        but slower. 20 is a reasonable tradeoff.
    train_seed_offset : int
        Seeds used during training = range(train_seed_offset, train_seed_offset + n_train_seeds).
        Must NOT overlap with eval_seed_offset range.
    n_eval_seeds : int
        Seeds used for final evaluation of the best params (held-out).
    eval_seed_offset : int
        Eval seeds = range(eval_seed_offset, eval_seed_offset + n_eval_seeds).
    bio_cfg_path, env_cfg_path : Path | str | None
        Config paths. Default to config/ in project root.
    study_name : str
        Optuna study name (used in SQLite storage).
    storage_path : Path | str | None
        Path to SQLite DB. Defaults to outputs/baselines/optuna_study.db.
    verbose : bool
        Whether to print progress.

    Returns
    -------
    dict with keys: best_params, best_train_return, eval_mean_return,
                    eval_std_return, eval_returns, study, n_trials
    """
    _root = Path(__file__).parents[3]
    bio_path = Path(bio_cfg_path) if bio_cfg_path else _root / "config" / "biology_params.yaml"
    env_path = Path(env_cfg_path) if env_cfg_path else _root / "config" / "env.yaml"

    _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    db_path = Path(storage_path) if storage_path else _OUTPUTS_DIR / "optuna_study.db"
    storage_url = f"sqlite:///{db_path}"

    train_seeds = list(range(train_seed_offset, train_seed_offset + n_train_seeds))
    eval_seeds = list(range(eval_seed_offset, eval_seed_offset + n_eval_seeds))

    if verbose:
        print(f"Optuna study: {study_name}")
        print(f"  Trials:      {n_trials}")
        print(f"  Train seeds: {train_seeds[0]}..{train_seeds[-1]} (n={n_train_seeds})")
        print(f"  Eval seeds:  {eval_seeds[0]}..{eval_seeds[-1]} (n={n_eval_seeds})")
        print(f"  Storage:     {db_path}")
        print()

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        load_if_exists=True,
    )

    t0 = time.time()
    study.optimize(
        lambda trial: _objective(trial, bio_path, env_path, train_seeds),
        n_trials=n_trials,
        show_progress_bar=verbose,
    )
    elapsed = time.time() - t0

    best_trial = study.best_trial
    best_params = StaticScheduleParams.from_dict(best_trial.params)

    if verbose:
        print(f"\nOptimization complete in {elapsed:.1f}s")
        print(f"Best trial #{best_trial.number}: mean_train_return={best_trial.value:.2f}")
        print(f"Best params: {best_params}")
        print()

    # --- Evaluate best params on held-out eval seeds ---
    if verbose:
        print(f"Evaluating best params on {n_eval_seeds} held-out seeds...")

    eval_returns = [
        _run_episode(best_params, bio_path, env_path, seed)
        for seed in eval_seeds
    ]
    eval_arr = np.array(eval_returns)
    eval_mean = float(eval_arr.mean())
    eval_std = float(eval_arr.std())
    eval_ci95 = 1.96 * eval_std / np.sqrt(len(eval_returns))

    if verbose:
        print(f"  eval mean return: {eval_mean:.2f} ± {eval_ci95:.2f} (95% CI)")
        print()

    # --- Save outputs ---
    best_params_path = _OUTPUTS_DIR / "optuna_best_params.yaml"
    with open(best_params_path, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "study_name": study_name,
                "n_trials": n_trials,
                "best_trial": best_trial.number,
                "best_train_return": float(best_trial.value),
                "params": best_params.to_dict(),
            },
            f,
            default_flow_style=False,
        )

    eval_path = _OUTPUTS_DIR / "optuna_eval.yaml"
    with open(eval_path, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "study_name": study_name,
                "n_eval_seeds": n_eval_seeds,
                "eval_seed_offset": eval_seed_offset,
                "eval_mean_return": eval_mean,
                "eval_std_return": eval_std,
                "eval_ci95": float(eval_ci95),
                "eval_returns": [float(r) for r in eval_returns],
            },
            f,
            default_flow_style=False,
        )

    if verbose:
        print(f"Saved: {best_params_path}")
        print(f"Saved: {eval_path}")
        print(f"Study DB: {db_path}")

    return {
        "best_params": best_params,
        "best_train_return": float(best_trial.value),
        "eval_mean_return": eval_mean,
        "eval_std_return": eval_std,
        "eval_ci95": float(eval_ci95),
        "eval_returns": eval_returns,
        "study": study,
        "n_trials": n_trials,
        "best_params_path": best_params_path,
        "eval_path": eval_path,
    }


def evaluate_static(
    params: StaticScheduleParams,
    bio_cfg_path: Path | str,
    env_cfg_path: Path | str,
    seeds: list[int],
) -> dict[str, Any]:
    """
    Evaluate a StaticScheduleParams over a set of seeds.
    Returns the same schema as heuristic.evaluate_heuristic().
    """
    from bsf_optimizer.env.bsf_env import BSFEnv

    returns, biomasses, survivals, days_list = [], [], [], []

    for seed in seeds:
        env = BSFEnv(biology_cfg_path=bio_cfg_path, env_cfg_path=env_cfg_path)
        obs, info = env.reset(seed=seed)

        moisture_add_max = env._env_cfg["action_bounds"]["moisture_add_max_pct"]
        action_lo = env._action_lo
        action_hi = env._action_hi
        total_return = 0.0

        while True:
            action = _static_action(params, info, action_lo, action_hi, moisture_add_max)
            obs, reward, terminated, truncated, info = env.step(action)
            total_return += reward
            if terminated or truncated:
                break

        returns.append(total_return)
        biomasses.append(info["biomass_g"])
        surviving = info["larval_count"]
        initial = env._state.get("initial_larval_count", surviving)
        survivals.append(surviving / max(initial, 1) * 100.0)
        days_list.append(info["batch_day"])

    returns_arr = np.array(returns)
    return {
        "mean_return": float(returns_arr.mean()),
        "std_return": float(returns_arr.std()),
        "returns": returns,
        "mean_final_biomass_g": float(np.mean(biomasses)),
        "mean_survival_pct": float(np.mean(survivals)),
        "mean_days": float(np.mean(days_list)),
        "n_seeds": len(seeds),
    }
