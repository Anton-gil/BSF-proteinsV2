"""
test_reward.py — Unit tests for bsf_optimizer.env.reward.

WHAT WE'RE CHECKING
--------------------
1. Step reward penalises feed waste (more waste → lower reward).
2. Step reward penalises mortality.
3. Step reward penalises out-of-band C:N.
4. Step reward penalises out-of-band moisture.
5. Step reward gives a shaping bonus for biomass gain.
6. In-band conditions produce higher reward than out-of-band.
7. Terminal reward is proportional to final biomass.
8. Terminal reward is non-negative.
"""

import pytest

from bsf_optimizer.env.reward import (
    OptimalBands,
    RewardWeights,
    compute_step_reward,
    compute_terminal_reward,
)

WEIGHTS = RewardWeights(
    terminal_biomass_weight=1.0,
    feed_waste_penalty_weight=0.005,
    mortality_penalty_weight=50.0,
    cn_out_of_band_penalty_weight=0.5,
    moisture_out_of_band_penalty_weight=0.3,
    daily_biomass_gain_bonus_weight=0.05,
)

BANDS = OptimalBands(
    cn_optimal_lo=14.0,
    cn_optimal_hi=18.0,
    moisture_optimal_lo_pct=60.0,
    moisture_optimal_hi_pct=80.0,
)


def _base_step(**overrides) -> float:
    """Return a step reward with default good conditions, optionally overridden."""
    kwargs = dict(
        biomass_delta_g=10.0,
        feed_wasted_g=0.0,
        daily_mortality_fraction=0.0,
        substrate_cn=16.0,
        moisture_pct=70.0,
        weights=WEIGHTS,
        bands=BANDS,
    )
    kwargs.update(overrides)
    return compute_step_reward(**kwargs)


class TestStepRewardPenalties:
    def test_feed_waste_lowers_reward(self) -> None:
        r_no_waste = _base_step(feed_wasted_g=0.0)
        r_waste = _base_step(feed_wasted_g=100.0)
        assert r_waste < r_no_waste

    def test_mortality_lowers_reward(self) -> None:
        r_no_mort = _base_step(daily_mortality_fraction=0.0)
        r_mort = _base_step(daily_mortality_fraction=0.05)
        assert r_mort < r_no_mort

    def test_cn_below_band_lowers_reward(self) -> None:
        r_in = _base_step(substrate_cn=16.0)
        r_out = _base_step(substrate_cn=5.0)
        assert r_out < r_in

    def test_cn_above_band_lowers_reward(self) -> None:
        r_in = _base_step(substrate_cn=16.0)
        r_out = _base_step(substrate_cn=40.0)
        assert r_out < r_in

    def test_moisture_below_band_lowers_reward(self) -> None:
        r_in = _base_step(moisture_pct=70.0)
        r_out = _base_step(moisture_pct=30.0)
        assert r_out < r_in

    def test_moisture_above_band_lowers_reward(self) -> None:
        r_in = _base_step(moisture_pct=70.0)
        r_out = _base_step(moisture_pct=95.0)
        assert r_out < r_in

    def test_biomass_gain_increases_reward(self) -> None:
        r_small = _base_step(biomass_delta_g=1.0)
        r_large = _base_step(biomass_delta_g=50.0)
        assert r_large > r_small

    def test_optimal_conditions_give_best_step_reward(self) -> None:
        r_good = _base_step()  # all defaults are good
        r_bad = _base_step(substrate_cn=50.0, moisture_pct=20.0, feed_wasted_g=200.0)
        assert r_good > r_bad

    def test_cn_penalty_is_proportional_to_deviation(self) -> None:
        """Reward should decrease linearly as C:N moves further from band."""
        cn_values = [18.0, 20.0, 25.0, 30.0]  # increasing deviation above hi=18
        rewards = [_base_step(substrate_cn=cn) for cn in cn_values]
        assert rewards == sorted(rewards, reverse=True), "More deviation → lower reward"

    def test_mortality_penalty_is_proportional(self) -> None:
        mortality_values = [0.0, 0.01, 0.05, 0.10]
        rewards = [_base_step(daily_mortality_fraction=m) for m in mortality_values]
        assert rewards == sorted(rewards, reverse=True), "More mortality → lower reward"


class TestTerminalReward:
    def test_terminal_reward_proportional_to_biomass(self) -> None:
        r1 = compute_terminal_reward(final_biomass_g=100.0, weights=WEIGHTS)
        r2 = compute_terminal_reward(final_biomass_g=200.0, weights=WEIGHTS)
        assert r2 == pytest.approx(2.0 * r1)

    def test_terminal_reward_zero_biomass(self) -> None:
        r = compute_terminal_reward(final_biomass_g=0.0, weights=WEIGHTS)
        assert r == pytest.approx(0.0)

    def test_terminal_reward_non_negative(self) -> None:
        for biomass in [0.0, 100.0, 1000.0]:
            assert compute_terminal_reward(final_biomass_g=biomass, weights=WEIGHTS) >= 0.0

    def test_terminal_reward_uses_weight(self) -> None:
        double_weights = RewardWeights(
            terminal_biomass_weight=2.0,
            feed_waste_penalty_weight=WEIGHTS.feed_waste_penalty_weight,
            mortality_penalty_weight=WEIGHTS.mortality_penalty_weight,
            cn_out_of_band_penalty_weight=WEIGHTS.cn_out_of_band_penalty_weight,
            moisture_out_of_band_penalty_weight=WEIGHTS.moisture_out_of_band_penalty_weight,
            daily_biomass_gain_bonus_weight=WEIGHTS.daily_biomass_gain_bonus_weight,
        )
        r1 = compute_terminal_reward(final_biomass_g=500.0, weights=WEIGHTS)
        r2 = compute_terminal_reward(final_biomass_g=500.0, weights=double_weights)
        assert r2 == pytest.approx(2.0 * r1)
