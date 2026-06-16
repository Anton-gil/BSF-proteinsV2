"""
test_optuna_static.py — Tests for the Optuna static baseline.

WHAT WE'RE CHECKING
--------------------
1. _run_episode() returns a finite float for valid params.
2. StaticScheduleParams serializes/deserializes correctly.
3. _static_action() returns valid actions in [-1, 1].
4. evaluate_static() returns consistent results for same seeds (reproducibility).
5. evaluate_static() returns expected schema.
6. A short Optuna study (5 trials) completes and returns a best_params.
7. Short Optuna study: best_train_return is positive.
8. Optuna study produces better params than a deliberately bad schedule.

NOTE: We use only 5 Optuna trials in tests to keep the test suite fast.
The production run (scripts/run_baselines.py) uses 200+ trials.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bsf_optimizer.baselines.optuna_static import (
    StaticScheduleParams,
    _run_episode,
    _static_action,
    evaluate_static,
    run_study,
)
from bsf_optimizer.env.bsf_env import BSFEnv

_ROOT = Path(__file__).parents[2]
BIO_CFG = _ROOT / "config" / "biology_params.yaml"
ENV_CFG = _ROOT / "config" / "env.yaml"
SMALL_SEEDS = list(range(5))

# A reasonable default param set for testing (mid-range values)
GOOD_PARAMS = StaticScheduleParams(
    neonate_feed_fraction=0.5,
    exponential_feed_fraction=2.0,
    target_cn=16.0,
    target_moisture_pct=75.0,
)

BAD_PARAMS = StaticScheduleParams(
    neonate_feed_fraction=0.01,   # nearly no feed — kills growth
    exponential_feed_fraction=0.01,
    target_cn=50.0,               # way outside optimal C:N band
    target_moisture_pct=20.0,     # way outside optimal moisture band
)


class TestStaticScheduleParams:
    def test_to_dict_round_trips(self) -> None:
        d = GOOD_PARAMS.to_dict()
        restored = StaticScheduleParams.from_dict(d)
        assert restored.neonate_feed_fraction == pytest.approx(GOOD_PARAMS.neonate_feed_fraction)
        assert restored.exponential_feed_fraction == pytest.approx(GOOD_PARAMS.exponential_feed_fraction)
        assert restored.target_cn == pytest.approx(GOOD_PARAMS.target_cn)
        assert restored.target_moisture_pct == pytest.approx(GOOD_PARAMS.target_moisture_pct)

    def test_to_dict_keys(self) -> None:
        d = GOOD_PARAMS.to_dict()
        expected_keys = {"neonate_feed_fraction", "exponential_feed_fraction",
                         "target_cn", "target_moisture_pct"}
        assert set(d.keys()) == expected_keys


class TestStaticAction:
    def test_action_shape(self) -> None:
        env = BSFEnv(biology_cfg_path=BIO_CFG, env_cfg_path=ENV_CFG)
        env.reset(seed=0)
        info = {"phase": 1, "biomass_g": 200.0, "moisture_pct": 70.0}
        action = _static_action(
            GOOD_PARAMS, info, env._action_lo, env._action_hi,
            env._env_cfg["action_bounds"]["moisture_add_max_pct"],
        )
        assert action.shape == (3,)

    def test_action_in_bounds(self) -> None:
        env = BSFEnv(biology_cfg_path=BIO_CFG, env_cfg_path=ENV_CFG)
        env.reset(seed=0)
        moisture_max = env._env_cfg["action_bounds"]["moisture_add_max_pct"]
        for phase in [0, 1, 2]:
            info = {"phase": phase, "biomass_g": 300.0, "moisture_pct": 75.0}
            action = _static_action(GOOD_PARAMS, info, env._action_lo, env._action_hi, moisture_max)
            assert env.action_space.contains(action), \
                f"Action {action} out of bounds for phase={phase}"

    def test_prepupa_gives_minimum_feed(self) -> None:
        env = BSFEnv(biology_cfg_path=BIO_CFG, env_cfg_path=ENV_CFG)
        env.reset(seed=0)
        moisture_max = env._env_cfg["action_bounds"]["moisture_add_max_pct"]
        info = {"phase": 2, "biomass_g": 500.0, "moisture_pct": 75.0}
        action = _static_action(GOOD_PARAMS, info, env._action_lo, env._action_hi, moisture_max)
        assert action[0] == pytest.approx(-1.0), "Pre-pupa should give zero feed (action=-1)"


class TestRunEpisode:
    def test_run_episode_returns_finite_float(self) -> None:
        result = _run_episode(GOOD_PARAMS, BIO_CFG, ENV_CFG, seed=0)
        assert np.isfinite(result), f"Episode return is not finite: {result}"

    def test_run_episode_not_catastrophic_for_good_params(self) -> None:
        """Good params should give a bounded (not catastrophically negative) return."""
        result = _run_episode(GOOD_PARAMS, BIO_CFG, ENV_CFG, seed=0)
        assert result > -1000.0, f"Good params return too negative: {result:.2f}"

    def test_good_params_beat_bad_params(self) -> None:
        """Well-tuned params must clearly beat deliberately bad ones."""
        good = np.mean([_run_episode(GOOD_PARAMS, BIO_CFG, ENV_CFG, seed=s) for s in range(5)])
        bad = np.mean([_run_episode(BAD_PARAMS, BIO_CFG, ENV_CFG, seed=s) for s in range(5)])
        assert good > bad, \
            f"Good params ({good:.2f}) should beat bad params ({bad:.2f})"

    def test_run_episode_reproducible(self) -> None:
        """Same seed → same return."""
        r1 = _run_episode(GOOD_PARAMS, BIO_CFG, ENV_CFG, seed=42)
        r2 = _run_episode(GOOD_PARAMS, BIO_CFG, ENV_CFG, seed=42)
        assert r1 == pytest.approx(r2)


class TestEvaluateStatic:
    def test_returns_expected_schema(self) -> None:
        results = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=[0])
        for key in ["mean_return", "std_return", "returns",
                    "mean_final_biomass_g", "mean_survival_pct", "mean_days"]:
            assert key in results

    def test_reproducible(self) -> None:
        r1 = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=SMALL_SEEDS)
        r2 = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=SMALL_SEEDS)
        assert r1["mean_return"] == pytest.approx(r2["mean_return"])

    def test_n_returns_matches_n_seeds(self) -> None:
        results = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=SMALL_SEEDS)
        assert len(results["returns"]) == len(SMALL_SEEDS)

    def test_mean_return_not_catastrophic(self) -> None:
        """Good params should not produce catastrophically negative returns."""
        results = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=SMALL_SEEDS)
        assert results["mean_return"] > -1000.0

    def test_survival_in_range(self) -> None:
        results = evaluate_static(GOOD_PARAMS, BIO_CFG, ENV_CFG, seeds=SMALL_SEEDS)
        assert 0.0 <= results["mean_survival_pct"] <= 100.0


@pytest.mark.slow
class TestOptunaStudy:
    """
    Marked as slow — run with `pytest -m slow` for a quick sanity check
    during development. The full 200-trial run lives in scripts/run_baselines.py.
    """

    def test_short_study_completes(self, tmp_path: Path) -> None:
        """5-trial study must complete without error and produce a best_params."""
        result = run_study(
            n_trials=5,
            n_train_seeds=3,
            train_seed_offset=0,
            n_eval_seeds=5,
            eval_seed_offset=10_000,
            bio_cfg_path=BIO_CFG,
            env_cfg_path=ENV_CFG,
            study_name="test_study_short",
            storage_path=tmp_path / "test_study.db",
            verbose=False,
        )
        assert result["best_params"] is not None
        assert isinstance(result["best_params"], StaticScheduleParams)

    def test_short_study_best_return_positive(self, tmp_path: Path) -> None:
        result = run_study(
            n_trials=5,
            n_train_seeds=3,
            train_seed_offset=0,
            n_eval_seeds=5,
            eval_seed_offset=10_000,
            bio_cfg_path=BIO_CFG,
            env_cfg_path=ENV_CFG,
            study_name="test_study_positive",
            storage_path=tmp_path / "test_study2.db",
            verbose=False,
        )
        assert result["best_train_return"] > 0.0

    def test_short_study_saves_files(self, tmp_path: Path) -> None:
        """Study must write outputs to the expected paths."""
        result = run_study(
            n_trials=5,
            n_train_seeds=3,
            train_seed_offset=0,
            n_eval_seeds=5,
            eval_seed_offset=10_000,
            bio_cfg_path=BIO_CFG,
            env_cfg_path=ENV_CFG,
            study_name="test_study_files",
            storage_path=tmp_path / "test_study3.db",
            verbose=False,
        )
        assert result["best_params_path"].exists(), \
            f"best_params YAML not found: {result['best_params_path']}"
        assert result["eval_path"].exists(), \
            f"eval YAML not found: {result['eval_path']}"
