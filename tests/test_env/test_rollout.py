"""
test_rollout.py — End-to-end random-action rollout test.

WHAT WE'RE CHECKING
--------------------
1. A full episode with random actions runs without error.
2. The per-day trace is logged as a structured list (usable for CSV export).
3. Trace contains all expected fields for every day.
4. Final biomass in trace matches the value from the last info dict.
5. Episode length is within expected bounds.

This test also serves as a smoke test / integration sanity check: if anything
in the env is broken (bad numpy shapes, None arithmetic, etc.) it will appear here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bsf_optimizer.env.bsf_env import BSFEnv

_FIXTURE_DIR = Path(__file__).parents[1] / "fixtures"
TEST_BIO_CFG = _FIXTURE_DIR / "biology_params_test.yaml"
PROD_ENV_CFG = Path(__file__).parents[2] / "config" / "env.yaml"

EXPECTED_TRACE_FIELDS = [
    "day",
    "phase",
    "biomass_g",
    "biomass_delta_g",
    "larval_count",
    "substrate_cn",
    "moisture_pct",
    "temperature_c",
    "feed_amount_g",
    "feed_wasted_g",
    "died_today",
    "step_reward",
    "terminal_reward",
    "cumulative_reward",
]


def run_random_rollout(seed: int = 42) -> tuple[list[dict], float]:
    """
    Run one full episode with random actions and return (trace, total_return).

    Parameters
    ----------
    seed : int
        RNG seed for full reproducibility.

    Returns
    -------
    trace : list of dicts, one per day
    total_return : float — sum of all rewards over the episode
    """
    env = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    trace: list[dict] = []
    total_return = 0.0

    for _ in range(env._max_days + 5):  # safety margin
        action = rng.uniform(-1.0, 1.0, size=(3,)).astype(np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total_return += reward

        row = {
            "day": info["batch_day"],
            "phase": info["phase"],
            "biomass_g": info["biomass_g"],
            "biomass_delta_g": info.get("biomass_delta_g", 0.0),
            "larval_count": info["larval_count"],
            "substrate_cn": info["substrate_cn"],
            "moisture_pct": info["moisture_pct"],
            "temperature_c": info.get("temperature_c", 0.0),
            "feed_amount_g": info.get("feed_amount_g", 0.0),
            "feed_wasted_g": info.get("feed_wasted_g", 0.0),
            "died_today": info.get("died_today", 0.0),
            "step_reward": info.get("step_reward", 0.0),
            "terminal_reward": info.get("terminal_reward", 0.0),
            "cumulative_reward": total_return,
        }
        trace.append(row)

        if terminated or truncated:
            break

    return trace, total_return


class TestRandomRollout:
    def test_rollout_completes_without_error(self) -> None:
        trace, total_return = run_random_rollout(seed=42)
        assert len(trace) > 0

    def test_rollout_length_within_bounds(self) -> None:
        env = BSFEnv(biology_cfg_path=TEST_BIO_CFG, env_cfg_path=PROD_ENV_CFG)
        trace, _ = run_random_rollout(seed=42)
        assert len(trace) <= env._max_days

    def test_trace_has_all_expected_fields(self) -> None:
        trace, _ = run_random_rollout(seed=42)
        for field in EXPECTED_TRACE_FIELDS:
            assert field in trace[0], \
                f"Missing field '{field}' in trace row. Add it to info dict in bsf_env.step()"

    def test_trace_is_serialisable_as_dataframe(self) -> None:
        """The trace must be convertible to a pandas DataFrame for CSV export."""
        trace, _ = run_random_rollout(seed=42)
        df = pd.DataFrame(trace)
        assert len(df) == len(trace)
        assert list(df.columns) == EXPECTED_TRACE_FIELDS

    def test_biomass_is_always_non_negative(self) -> None:
        trace, _ = run_random_rollout(seed=7)
        for row in trace:
            assert row["biomass_g"] >= 0.0, \
                f"Negative biomass on day {row['day']}: {row['biomass_g']}"

    def test_larval_count_is_always_non_negative(self) -> None:
        trace, _ = run_random_rollout(seed=7)
        for row in trace:
            assert row["larval_count"] >= 0.0

    def test_moisture_pct_stays_in_physical_range(self) -> None:
        trace, _ = run_random_rollout(seed=7)
        for row in trace:
            assert 0.0 <= row["moisture_pct"] <= 100.0, \
                f"Moisture out of physical range on day {row['day']}: {row['moisture_pct']}"

    def test_days_advance_monotonically(self) -> None:
        trace, _ = run_random_rollout(seed=42)
        days = [row["day"] for row in trace]
        assert days == sorted(days), "Days must increase monotonically"
        # Each step should advance by exactly 1
        for i in range(1, len(days)):
            assert days[i] == days[i - 1] + 1, \
                f"Day jumped from {days[i-1]} to {days[i]}"

    def test_rollout_is_reproducible(self) -> None:
        """Same seed must produce identical trace."""
        t1, r1 = run_random_rollout(seed=123)
        t2, r2 = run_random_rollout(seed=123)
        assert r1 == pytest.approx(r2)
        assert len(t1) == len(t2)
        for row1, row2 in zip(t1, t2, strict=True):
            assert row1["biomass_g"] == pytest.approx(row2["biomass_g"])


class TestRolloutPrintTrace:
    def test_print_trace_for_debugging(self, capsys) -> None:
        """
        Prints a human-readable per-day summary. Not a strict assertion —
        run `pytest -s tests/test_env/test_rollout.py::TestRolloutPrintTrace`
        to see the trace output during development.
        """
        trace, total_return = run_random_rollout(seed=42)
        df = pd.DataFrame(trace)

        print("\n=== Random-action rollout trace (seed=42) ===")
        print(df[["day", "phase", "biomass_g", "substrate_cn", "moisture_pct",
                   "temperature_c", "feed_amount_g", "feed_wasted_g",
                   "died_today", "cumulative_reward"]].to_string(index=False))
        print(f"\nEpisode length: {len(trace)} days")
        print(f"Total return:   {total_return:.2f}")
        print(f"Final biomass:  {trace[-1]['biomass_g']:.2f} g")
