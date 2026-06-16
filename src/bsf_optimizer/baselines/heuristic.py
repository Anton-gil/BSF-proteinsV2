"""
heuristic.py — Literature-informed fixed policy for BSF feed optimization.

WHAT THIS IS
------------
This is the "expert rule" baseline: a hand-crafted, phase-aware feeding policy
derived directly from the papers. It does NOT learn; it applies fixed rules
based on the larval lifecycle phase observed in the state.

WHY IT EXISTS
-------------
Before claiming RL is better, we need to show it beats something sensible.
A naive random or constant policy would be too easy to beat. The heuristic
encodes what an experienced BSF operator would do, informed by the literature.

POLICY LOGIC (three phases, per BUILD_NOW.md)
---------------------------------------------
Phase 0 — Neonate (days 0–5):
    Small larvae with small stomachs. Add minimal feed.
    Keep C:N in optimal band. Keep moisture in band.
    Rule: feed = neonate_feed_fraction × batch_biomass_g

Phase 1 — Exponential (days 6–15):
    Rapid growth; larvae can process substantial feed.
    Rule: feed = exponential_feed_fraction × batch_biomass_g

Phase 2 — Pre-pupa (day 16+):
    Larvae stop feeding; any feed is waste.
    Rule: feed = 0

The C:N target and moisture target are held constant throughout at the
mid-point of the optimal bands (literature-derived from Lalander 2019 and
Dortmans 2017). This represents an operator who reads the papers but does
not adapt to daily conditions.

USAGE
-----
    policy = HeuristicPolicy.from_config(bio_cfg_path, env_cfg_path)
    obs, info = env.reset(seed=42)
    while not done:
        action = policy.predict(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class HeuristicParams:
    """
    Tunable parameters of the heuristic policy.

    All rates are relative to current batch biomass. The C:N and moisture
    targets are held at the mid-point of the optimal bands throughout.

    Parameters
    ----------
    neonate_feed_fraction : float
        Grams of feed per gram of batch biomass per day during neonate phase.
        Literature suggest young larvae need ~0.5–1× body weight in feed per day.
    exponential_feed_fraction : float
        Feed per gram biomass per day during exponential phase. Larvae in
        rapid growth can consume 1–3× their body weight per day.
    target_cn : float
        Fixed C:N ratio to target on every feeding day (mid-band optimal).
    target_moisture_pct : float
        Moisture level to maintain (mid-band optimal from Dortmans 2017).
    moisture_add_max_pct : float
        Maximum pct-point moisture rise per action step (from env config).
    """

    neonate_feed_fraction: float
    exponential_feed_fraction: float
    target_cn: float
    target_moisture_pct: float
    moisture_add_max_pct: float

    # Action space physical bounds (needed to rescale back to [-1, 1])
    feed_lo: float
    feed_hi: float
    cn_lo: float
    cn_hi: float


@dataclass(frozen=True)
class HeuristicPolicy:
    """
    A deterministic, phase-aware feeding policy using literature-derived rules.

    Not a learnable policy — this is the "expert heuristic" baseline.

    Parameters
    ----------
    params : HeuristicParams
    neonate_end_day : int
        Day (inclusive) at which neonate phase ends. From biology_params.yaml.
    exponential_end_day : int
        Day (inclusive) at which exponential phase ends.
    """

    params: HeuristicParams
    neonate_end_day: int
    exponential_end_day: int

    @classmethod
    def from_config(
        cls,
        bio_cfg_path: Path | str | None = None,
        env_cfg_path: Path | str | None = None,
    ) -> HeuristicPolicy:
        """
        Build a HeuristicPolicy from config files.

        Parameters
        ----------
        bio_cfg_path : Path | str | None
            Path to biology_params.yaml. Defaults to config/biology_params.yaml.
        env_cfg_path : Path | str | None
            Path to env.yaml. Defaults to config/env.yaml.
        """
        _root = Path(__file__).parents[3]
        bio_path = Path(bio_cfg_path) if bio_cfg_path else _root / "config" / "biology_params.yaml"
        env_path = Path(env_cfg_path) if env_cfg_path else _root / "config" / "env.yaml"

        with open(bio_path, encoding="utf-8") as f:
            bio = yaml.safe_load(f)
        with open(env_path, encoding="utf-8") as f:
            env_cfg = yaml.safe_load(f)

        ab = env_cfg["action_bounds"]
        params = HeuristicParams(
            # Feed fractions relative to batch biomass — empirically set to
            # produce near-optimal growth during calibration validation.
            neonate_feed_fraction=0.5,       # 0.5× body weight per day (conservative)
            exponential_feed_fraction=2.0,   # 2× body weight per day (rapid growth)
            # Target mid-bands from literature
            target_cn=(bio["cn_ratio"]["optimal_lo"] + bio["cn_ratio"]["optimal_hi"]) / 2.0,
            target_moisture_pct=(bio["moisture"]["optimal_lo_pct"] + bio["moisture"]["optimal_hi_pct"]) / 2.0,
            moisture_add_max_pct=ab["moisture_add_max_pct"],
            feed_lo=ab["feed_amount_g_lo"],
            feed_hi=ab["feed_amount_g_hi"],
            cn_lo=ab["target_cn_lo"],
            cn_hi=ab["target_cn_hi"],
        )

        return cls(
            params=params,
            neonate_end_day=bio["phases"]["neonate_end_day"],
            exponential_end_day=bio["phases"]["exponential_end_day"],
        )

    def predict(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        """
        Compute a deterministic action from the current state.

        Parameters
        ----------
        obs : np.ndarray
            Normalized 7-dim observation (not used directly — we use raw info dict
            for readability and correctness; obs is accepted for API compatibility).
        info : dict
            Raw info dict from env.step() or env.reset(). Must contain
            'phase', 'biomass_g', 'moisture_pct'.

        Returns
        -------
        action : np.ndarray, shape (3,), dtype float32
            Action in [-1, 1] as expected by BSFEnv.
        """
        phase = info.get("phase", 0)
        biomass_g = info.get("biomass_g", 1.0)
        current_moisture = info.get("moisture_pct", 75.0)
        p = self.params

        # --- Feed amount ---
        if phase == 0:
            desired_feed_g = biomass_g * p.neonate_feed_fraction
        elif phase == 1:
            desired_feed_g = biomass_g * p.exponential_feed_fraction
        else:
            desired_feed_g = 0.0  # pre-pupa: no feed

        desired_feed_g = np.clip(desired_feed_g, p.feed_lo, p.feed_hi)

        # --- Moisture addition ---
        # Add just enough to move toward target_moisture_pct.
        # Natural loss is 2 pct-points/day (baked into env). So we need to
        # add at least 2 pct-points to hold steady, more to recover from deficit.
        moisture_deficit = max(0.0, p.target_moisture_pct - current_moisture)
        # Desired addition = deficit + 2 pct-points to offset natural loss
        desired_moisture_increase = min(moisture_deficit + 2.0, p.moisture_add_max_pct)
        moisture_fraction = np.clip(
            desired_moisture_increase / p.moisture_add_max_pct, 0.0, 1.0
        )

        # --- Convert to [-1, 1] action space ---
        def _to_normalized(value: float, lo: float, hi: float) -> float:
            """Map physical value to [-1, 1]."""
            if hi == lo:
                return 0.0
            return 2.0 * (value - lo) / (hi - lo) - 1.0

        feed_action = _to_normalized(desired_feed_g, p.feed_lo, p.feed_hi)
        cn_action = _to_normalized(p.target_cn, p.cn_lo, p.cn_hi)
        # moisture_fraction is already in [0, 1]; action space is [0, 1] → map to [-1, 1]
        moisture_action = 2.0 * moisture_fraction - 1.0

        return np.array(
            [
                np.clip(feed_action, -1.0, 1.0),
                np.clip(cn_action, -1.0, 1.0),
                np.clip(moisture_action, -1.0, 1.0),
            ],
            dtype=np.float32,
        )


def evaluate_heuristic(
    policy: HeuristicPolicy,
    bio_cfg_path: Path | str,
    env_cfg_path: Path | str,
    seeds: list[int],
) -> dict[str, float | list[float]]:
    """
    Evaluate the heuristic policy over a set of seeds and return summary stats.

    Parameters
    ----------
    policy : HeuristicPolicy
    bio_cfg_path, env_cfg_path : Path | str
        Config paths passed to BSFEnv.
    seeds : list[int]
        Episode seeds to evaluate over.

    Returns
    -------
    dict with keys:
        mean_return, std_return, returns (list),
        mean_final_biomass_g, mean_survival_pct, mean_days
    """
    from bsf_optimizer.env.bsf_env import BSFEnv  # avoid circular at module level

    returns, biomasses, survivals, days_list = [], [], [], []

    for seed in seeds:
        env = BSFEnv(biology_cfg_path=bio_cfg_path, env_cfg_path=env_cfg_path)
        obs, info = env.reset(seed=seed)
        total_return = 0.0

        while True:
            action = policy.predict(obs, info)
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
