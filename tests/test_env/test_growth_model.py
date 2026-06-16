"""
test_growth_model.py — Unit tests for bsf_optimizer.env.growth_model.

WHAT WE'RE CHECKING
--------------------
1. Biomass increases when feed is provided under good conditions.
2. Biomass does NOT increase in pre-pupa phase (larvae stop feeding).
3. Feed waste is positive when overfeeding beyond what larvae can absorb.
4. C:N stress factor is 1.0 in-band, < 1.0 out-of-band.
5. Moisture stress factor is 1.0 in-band, < 1.0 out-of-band.
6. Phase assignment is correct at phase boundary days.
"""

import pytest

from bsf_optimizer.env.growth_model import (
    GrowthParams,
    compute_cn_stress_factor,
    compute_daily_biomass_delta,
    compute_moisture_stress_factor,
    get_phase,
)

# ---------------------------------------------------------------------------
# Shared test params (mirrors test fixture values for consistency)
# ---------------------------------------------------------------------------

PARAMS = GrowthParams(
    neonate_end_day=3,
    exponential_end_day=12,
    neonate_max_growth_rate_per_day=0.10,
    exponential_max_growth_rate_per_day=0.25,
    feed_conversion_efficiency=0.15,
    cn_optimal_lo=14.0,
    cn_optimal_hi=18.0,
    cn_stress_growth_penalty_per_unit=0.03,
    moisture_optimal_lo_pct=60.0,
    moisture_optimal_hi_pct=80.0,
    moisture_stress_growth_penalty_per_pct=0.01,
)


# ---------------------------------------------------------------------------
# Phase assignment
# ---------------------------------------------------------------------------


class TestGetPhase:
    def test_day_0_is_neonate(self) -> None:
        assert get_phase(0, PARAMS) == 0

    def test_neonate_end_day_is_still_neonate(self) -> None:
        assert get_phase(PARAMS.neonate_end_day, PARAMS) == 0

    def test_day_after_neonate_is_exponential(self) -> None:
        assert get_phase(PARAMS.neonate_end_day + 1, PARAMS) == 1

    def test_exponential_end_day_is_still_exponential(self) -> None:
        assert get_phase(PARAMS.exponential_end_day, PARAMS) == 1

    def test_day_after_exponential_is_prepupa(self) -> None:
        assert get_phase(PARAMS.exponential_end_day + 1, PARAMS) == 2

    def test_far_future_day_is_prepupa(self) -> None:
        assert get_phase(100, PARAMS) == 2


# ---------------------------------------------------------------------------
# C:N stress factor
# ---------------------------------------------------------------------------


class TestCNStressFactor:
    def test_optimal_cn_has_no_penalty(self) -> None:
        factor = compute_cn_stress_factor(16.0, PARAMS)  # mid-band
        assert factor == pytest.approx(1.0)

    def test_lo_band_edge_has_no_penalty(self) -> None:
        factor = compute_cn_stress_factor(14.0, PARAMS)
        assert factor == pytest.approx(1.0)

    def test_hi_band_edge_has_no_penalty(self) -> None:
        factor = compute_cn_stress_factor(18.0, PARAMS)
        assert factor == pytest.approx(1.0)

    def test_below_band_reduces_factor(self) -> None:
        # 10 is 4 units below lo=14; penalty = 4 * 0.03 = 0.12 → factor = 0.88
        factor = compute_cn_stress_factor(10.0, PARAMS)
        assert factor == pytest.approx(0.88)

    def test_above_band_reduces_factor(self) -> None:
        # 28 is 10 units above hi=18; penalty = 10 * 0.03 = 0.30 → factor = 0.70
        factor = compute_cn_stress_factor(28.0, PARAMS)
        assert factor == pytest.approx(0.70)

    def test_extreme_cn_clamps_to_zero(self) -> None:
        # Very extreme C:N — penalty would exceed 1.0, should clamp to 0
        factor = compute_cn_stress_factor(200.0, PARAMS)
        assert factor == 0.0


# ---------------------------------------------------------------------------
# Moisture stress factor
# ---------------------------------------------------------------------------


class TestMoistureStressFactor:
    def test_optimal_moisture_has_no_penalty(self) -> None:
        factor = compute_moisture_stress_factor(70.0, PARAMS)  # mid-band
        assert factor == pytest.approx(1.0)

    def test_lo_edge_has_no_penalty(self) -> None:
        factor = compute_moisture_stress_factor(60.0, PARAMS)
        assert factor == pytest.approx(1.0)

    def test_hi_edge_has_no_penalty(self) -> None:
        factor = compute_moisture_stress_factor(80.0, PARAMS)
        assert factor == pytest.approx(1.0)

    def test_below_optimal_reduces_factor(self) -> None:
        # 50% moisture is 10 pct-points below lo=60; penalty = 10 * 0.01 = 0.10
        factor = compute_moisture_stress_factor(50.0, PARAMS)
        assert factor == pytest.approx(0.90)

    def test_above_optimal_reduces_factor(self) -> None:
        # 95% is 15 pct-points above hi=80; penalty = 15 * 0.01 = 0.15
        factor = compute_moisture_stress_factor(95.0, PARAMS)
        assert factor == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# Daily biomass delta
# ---------------------------------------------------------------------------


class TestComputeDailyBiomassDelta:
    def test_good_conditions_produce_positive_growth(self) -> None:
        """Under optimal C:N, moisture, and ample feed, biomass should increase."""
        delta, wasted = compute_daily_biomass_delta(
            batch_day=5,  # exponential phase
            current_biomass_g=100.0,
            surviving_fraction=1.0,
            feed_amount_g=50.0,
            substrate_cn=16.0,  # optimal C:N
            moisture_pct=70.0,  # optimal moisture
            params=PARAMS,
        )
        assert delta > 0.0, "Biomass should increase under good conditions"

    def test_prepupa_phase_has_zero_growth(self) -> None:
        """Pre-pupa larvae do not feed; delta must be 0."""
        delta, wasted = compute_daily_biomass_delta(
            batch_day=PARAMS.exponential_end_day + 2,  # in pre-pupa
            current_biomass_g=500.0,
            surviving_fraction=1.0,
            feed_amount_g=100.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert delta == pytest.approx(0.0)

    def test_prepupa_all_feed_is_wasted(self) -> None:
        """In pre-pupa, all feed provided is wasted (larvae don't eat)."""
        _, wasted = compute_daily_biomass_delta(
            batch_day=PARAMS.exponential_end_day + 2,
            current_biomass_g=500.0,
            surviving_fraction=1.0,
            feed_amount_g=75.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert wasted == pytest.approx(75.0)

    def test_excess_feed_creates_waste(self) -> None:
        """When feed exceeds what larvae can absorb, the excess is wasted."""
        small_biomass = 1.0  # tiny batch — can't absorb much
        _, wasted = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=small_biomass,
            surviving_fraction=1.0,
            feed_amount_g=10000.0,  # massively overfeed a 1 g batch
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert wasted > 0.0

    def test_no_feed_produces_no_growth(self) -> None:
        """Zero feed → zero growth."""
        delta, wasted = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=200.0,
            surviving_fraction=1.0,
            feed_amount_g=0.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert delta == pytest.approx(0.0)

    def test_high_mortality_reduces_growth(self) -> None:
        """Low surviving fraction (heavy mortality) reduces biomass gain."""
        delta_full, _ = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=200.0,
            surviving_fraction=1.0,
            feed_amount_g=50.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        delta_half, _ = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=200.0,
            surviving_fraction=0.5,  # half the larvae dead
            feed_amount_g=50.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert delta_half < delta_full

    def test_poor_cn_reduces_growth(self) -> None:
        """Substrate far outside optimal C:N band should produce less growth."""
        delta_good, _ = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=200.0,
            surviving_fraction=1.0,
            feed_amount_g=50.0,
            substrate_cn=16.0,  # optimal
            moisture_pct=70.0,
            params=PARAMS,
        )
        delta_bad, _ = compute_daily_biomass_delta(
            batch_day=5,
            current_biomass_g=200.0,
            surviving_fraction=1.0,
            feed_amount_g=50.0,
            substrate_cn=60.0,  # way above optimal
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert delta_bad < delta_good

    def test_neonate_growth_rate_less_than_exponential(self) -> None:
        """Neonate phase max growth rate is lower than exponential phase."""
        # Both under identical optimal conditions
        delta_neo, _ = compute_daily_biomass_delta(
            batch_day=1,  # neonate
            current_biomass_g=100.0,
            surviving_fraction=1.0,
            feed_amount_g=500.0,  # ample feed
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        delta_exp, _ = compute_daily_biomass_delta(
            batch_day=5,  # exponential
            current_biomass_g=100.0,
            surviving_fraction=1.0,
            feed_amount_g=500.0,
            substrate_cn=16.0,
            moisture_pct=70.0,
            params=PARAMS,
        )
        assert delta_neo < delta_exp
