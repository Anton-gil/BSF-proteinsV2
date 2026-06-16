"""
conftest.py — Shared fixtures for baseline tests.

Uses the PRODUCTION biology config (already filled) so these tests reflect
the real parameter values, not sanitized test placeholders.
"""

from pathlib import Path

import pytest

from bsf_optimizer.baselines.heuristic import HeuristicPolicy

_ROOT = Path(__file__).parents[2]
BIO_CFG = _ROOT / "config" / "biology_params.yaml"
ENV_CFG = _ROOT / "config" / "env.yaml"

# A small fixed seed set for fast baseline tests (not the full 50-seed eval set)
SMALL_SEEDS = list(range(10))


@pytest.fixture(scope="module")
def bio_cfg() -> Path:
    return BIO_CFG


@pytest.fixture(scope="module")
def env_cfg() -> Path:
    return ENV_CFG


@pytest.fixture(scope="module")
def heuristic(bio_cfg: Path, env_cfg: Path) -> HeuristicPolicy:
    """A fully-configured heuristic policy instance."""
    return HeuristicPolicy.from_config(bio_cfg, env_cfg)
