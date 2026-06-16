"""
test_mortality_model.py — Unit tests for bsf_optimizer.env.mortality_model.

WHAT WE'RE CHECKING
--------------------
1. At optimal temperature, only baseline mortality applies.
2. Cold stress increases daily mortality rate above baseline.
3. Heat stress increases daily mortality rate above baseline.
4. Daily mortality rate is clamped to [0, 1).
5. apply_daily_mortality returns: surviving + died = original count.
6. Temperature stress = 0 exactly at optimal band boundaries.
"""

import pytest

from bsf_optimizer.env.mortality_model import (
    MortalityParams,
    apply_daily_mortality,
    compute_daily_mortality_rate,
    compute_temperature_stress,
)

PARAMS = MortalityParams(
    baseline_daily_rate=0.003,
    temp_optimal_lo_c=27.0,
    temp_optimal_hi_c=32.0,
    temp_stress_mortality_coeff_per_degC=0.005,
)


class TestTemperatureStress:
    def test_no_stress_in_band(self) -> None:
        assert compute_temperature_stress(29.0, PARAMS) == pytest.approx(0.0)

    def test_no_stress_at_lo_boundary(self) -> None:
        assert compute_temperature_stress(27.0, PARAMS) == pytest.approx(0.0)

    def test_no_stress_at_hi_boundary(self) -> None:
        assert compute_temperature_stress(32.0, PARAMS) == pytest.approx(0.0)

    def test_cold_stress_is_positive(self) -> None:
        stress = compute_temperature_stress(20.0, PARAMS)  # 7°C below lo
        assert stress == pytest.approx(7.0)

    def test_heat_stress_is_positive(self) -> None:
        stress = compute_temperature_stress(40.0, PARAMS)  # 8°C above hi
        assert stress == pytest.approx(8.0)


class TestComputeDailyMortalityRate:
    def test_optimal_temp_gives_baseline_rate(self) -> None:
        rate = compute_daily_mortality_rate(29.0, PARAMS)
        assert rate == pytest.approx(PARAMS.baseline_daily_rate)

    def test_cold_stress_raises_rate(self) -> None:
        rate = compute_daily_mortality_rate(20.0, PARAMS)  # 7°C stress
        expected = PARAMS.baseline_daily_rate + 7.0 * PARAMS.temp_stress_mortality_coeff_per_degC
        assert rate == pytest.approx(expected)

    def test_heat_stress_raises_rate(self) -> None:
        rate = compute_daily_mortality_rate(40.0, PARAMS)  # 8°C stress
        expected = PARAMS.baseline_daily_rate + 8.0 * PARAMS.temp_stress_mortality_coeff_per_degC
        assert rate == pytest.approx(expected)

    def test_extreme_cold_clamps_below_one(self) -> None:
        rate = compute_daily_mortality_rate(-100.0, PARAMS)  # extreme cold
        assert 0.0 <= rate < 1.0

    def test_extreme_heat_clamps_below_one(self) -> None:
        rate = compute_daily_mortality_rate(200.0, PARAMS)  # extreme heat
        assert 0.0 <= rate < 1.0

    def test_rate_increases_monotonically_with_heat_stress(self) -> None:
        rates = [
            compute_daily_mortality_rate(t, PARAMS)
            for t in [32.0, 35.0, 38.0, 41.0]
        ]
        assert rates == sorted(rates), "Mortality rate should increase with temperature stress"

    def test_rate_increases_monotonically_with_cold_stress(self) -> None:
        rates = [
            compute_daily_mortality_rate(t, PARAMS)
            for t in [27.0, 22.0, 17.0, 12.0]
        ]
        assert rates == sorted(rates), "Mortality rate should increase as temperature falls below optimal"


class TestApplyDailyMortality:
    def test_conservation_surviving_plus_died_equals_original(self) -> None:
        count = 10000.0
        surviving, died = apply_daily_mortality(count, 29.0, PARAMS)
        assert surviving + died == pytest.approx(count)

    def test_optimal_temp_low_mortality(self) -> None:
        count = 10000.0
        surviving, died = apply_daily_mortality(count, 29.0, PARAMS)
        # At baseline 0.3%, 30 should die per 10000
        assert died == pytest.approx(count * PARAMS.baseline_daily_rate)

    def test_heat_stress_kills_more(self) -> None:
        count = 10000.0
        _, died_optimal = apply_daily_mortality(count, 29.0, PARAMS)
        _, died_stressed = apply_daily_mortality(count, 40.0, PARAMS)
        assert died_stressed > died_optimal

    def test_surviving_count_is_non_negative(self) -> None:
        surviving, _ = apply_daily_mortality(10.0, 200.0, PARAMS)
        assert surviving >= 0.0
