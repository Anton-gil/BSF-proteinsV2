"""
conftest.py — Shared test fixtures for bsf_optimizer.env tests.

All tests use the test biology fixture (tests/fixtures/biology_params_test.yaml),
which has clearly-labeled placeholder values. The production config is left
all-null (TODOs) — never touched by tests.
"""

from pathlib import Path

import pytest

from bsf_optimizer.env.bsf_env import BSFEnv

# Paths to fixture configs
_FIXTURE_DIR = Path(__file__).parents[1] / "fixtures"
TEST_BIO_CFG = _FIXTURE_DIR / "biology_params_test.yaml"
PROD_ENV_CFG = Path(__file__).parents[2] / "config" / "env.yaml"


@pytest.fixture
def env() -> BSFEnv:
    """
    A fresh BSFEnv using the test biology fixture.

    Uses a fixed seed (42) so every test that uses this fixture gets an
    identical episode unless it calls reset(seed=...) explicitly.
    """
    e = BSFEnv(
        biology_cfg_path=TEST_BIO_CFG,
        env_cfg_path=PROD_ENV_CFG,
        seed=42,
    )
    e.reset(seed=42)
    return e


@pytest.fixture
def unseeded_env() -> BSFEnv:
    """BSFEnv that has NOT been reset — useful for testing reset() behaviour."""
    return BSFEnv(
        biology_cfg_path=TEST_BIO_CFG,
        env_cfg_path=PROD_ENV_CFG,
    )
