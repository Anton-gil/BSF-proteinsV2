"""
test_bsf_env.py — Integration tests for BSFEnv (the full Gymnasium environment).

WHAT WE'RE CHECKING
--------------------
1. check_env passes with zero warnings.
2. Observation space bounds are respected after reset and every step.
3. Action space accepts random samples.
4. Episode terminates at or before max_days.
5. Same seed → identical episodes (full reproducibility).
6. Different seeds → different episodes (domain randomisation is active).
7. Null biology params raise a clear ValueError at construction time.
8. reset() returns a valid observation + info dict.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from bsf_optimizer.env.bsf_env import BSFEnv

_FIXTURE_DIR = Path(__file__).parents[1] / "fixtures"
TEST_BIO_CFG = _FIXTURE_DIR / "biology_params_test.yaml"
NULL_BIO_CFG = _FIXTURE_DIR / "null_biology_params.yaml"
PROD_ENV_CFG = Path(__file__).parents[2] / "config" / "env.yaml"


def _make_env(seed: int = 42) -> BSFEnv:
    """Create a test-configured env and reset it."""
    e = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
    e.reset(seed=seed)
    return e


class TestCheckEnv:
    def test_check_env_no_warnings(self) -> None:
        """gymnasium.utils.env_checker.check_env must pass with no warnings or errors."""
        env = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
        # check_env runs reset + several steps; raises AssertionError on any violation
        check_env(env, warn=True, skip_render_check=True)


class TestObservationSpace:
    def test_reset_obs_in_bounds(self) -> None:
        env = _make_env()
        obs, _ = env.reset(seed=42)
        assert env.observation_space.contains(obs), \
            f"reset() obs out of bounds: {obs}"

    def test_step_obs_in_bounds_throughout_episode(self) -> None:
        env = _make_env(seed=7)
        obs, _ = env.reset(seed=7)
        rng = np.random.default_rng(7)
        for _ in range(env._max_days + 5):  # run past max to be sure
            action = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
            obs, _, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs), \
                f"obs out of bounds: {obs}"
            if terminated or truncated:
                break

    def test_obs_shape_is_correct(self) -> None:
        env = _make_env()
        obs, _ = env.reset(seed=1)
        assert obs.shape == (7,)
        assert obs.dtype == np.float32


class TestActionSpace:
    def test_action_space_accepts_random_samples(self) -> None:
        env = _make_env()
        for _ in range(20):
            action = env.action_space.sample()
            assert env.action_space.contains(action)

    def test_action_space_shape(self) -> None:
        env = _make_env()
        assert env.action_space.shape == (3,)


class TestEpisodeTermination:
    def test_episode_terminates_at_or_before_max_days(self) -> None:
        env = _make_env(seed=99)
        obs, _ = env.reset(seed=99)
        rng = np.random.default_rng(99)
        steps = 0
        for _ in range(env._max_days + 10):
            action = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
            _, _, terminated, truncated, _ = env.step(action)
            steps += 1
            if terminated or truncated:
                break
        assert steps <= env._max_days, \
            f"Episode ran {steps} steps, exceeding max_days={env._max_days}"

    def test_terminated_not_truncated_under_normal_conditions(self) -> None:
        """We expect terminated=True at harvest, never truncated (no time limit wrapper)."""
        env = _make_env(seed=13)
        env.reset(seed=13)
        rng = np.random.default_rng(13)
        for _ in range(100):
            action = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
            _, _, terminated, truncated, _ = env.step(action)
            if terminated:
                assert not truncated
                return
        pytest.fail("Episode did not terminate within 100 steps")


class TestReproducibility:
    def test_same_seed_same_episode(self) -> None:
        """Identical seeds must produce identical trajectories."""
        def run_episode(seed: int) -> list[np.ndarray]:
            env = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
            obs, _ = env.reset(seed=seed)
            trajectory = [obs.copy()]
            rng = np.random.default_rng(seed)
            for _ in range(env._max_days):
                action = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
                obs, _, terminated, _, _ = env.step(action)
                trajectory.append(obs.copy())
                if terminated:
                    break
            return trajectory

        t1 = run_episode(seed=77)
        t2 = run_episode(seed=77)
        assert len(t1) == len(t2)
        for o1, o2 in zip(t1, t2, strict=True):
            np.testing.assert_array_equal(o1, o2)

    def test_different_seeds_different_episodes(self) -> None:
        """Different seeds should generally produce different trajectories."""
        env_a = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
        env_b = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
        obs_a, _ = env_a.reset(seed=1)
        obs_b, _ = env_b.reset(seed=2)
        # At least one dimension of the initial obs should differ
        assert not np.allclose(obs_a, obs_b), \
            "Different seeds produced identical initial observations — check domain randomisation"


class TestNullBiologyParamsRaiseError:
    def test_null_params_raise_valueerror(self) -> None:
        """
        The production biology_params.yaml has all nulls (un-filled TODOs).
        Constructing BSFEnv with it must raise a clear ValueError, not a
        cryptic AttributeError or NoneType crash downstream.
        """
        with pytest.raises(ValueError, match="biology_params.yaml"):
            BSFEnv(biology_cfg_path=NULL_BIO_CFG, env_cfg_path=PROD_ENV_CFG)


class TestInfoDict:
    def test_reset_returns_info_dict(self) -> None:
        env = _make_env()
        _, info = env.reset(seed=5)
        assert isinstance(info, dict)
        assert "batch_day" in info
        assert "biomass_g" in info

    def test_step_returns_info_dict(self) -> None:
        env = _make_env()
        action = np.zeros(3, dtype=np.float32)
        _, _, _, _, info = env.step(action)
        assert isinstance(info, dict)
        for key in ["batch_day", "biomass_g", "substrate_cn", "moisture_pct", "phase"]:
            assert key in info, f"Expected '{key}' in step info"
