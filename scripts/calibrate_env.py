"""
scripts/calibrate_env.py — Calibration check for the BSF Gymnasium environment.

PURPOSE
-------
This script runs a single "ideal conditions" episode and reports whether the
simulated batch lands within the calibration targets defined in biology_params.yaml.
If it doesn't, it sweeps the two [CALIBRATE] growth-rate knobs to find a pair
that hits the targets, prints the winner, and shows a day-by-day trace.

WHAT WE'RE CHECKING (from calibration_targets in biology_params.yaml)
----------------------------------------------------------------------
  final_larva_fresh_weight_mg : 150–250 mg per larva at harvest
  survival_to_harvest_pct     : 85–95% of the initial cohort
  days_to_harvest             : 14–18 days

IDEAL CONDITIONS (used for calibration — not realistic operation)
-----------------------------------------------------------------
  temperature = 28.5 C (mid-band of optimal 27–30 C)
  C:N ratio   = 16.0   (mid-band of optimal 14–18)
  moisture    = 75%    (mid-band of optimal 70–80)
  seed        = 0      (fixed for reproducibility)
  feed        = generous — enough that larvae are never feed-limited

Usage
-----
    python scripts/calibrate_env.py

The script prints:
  1. Q1 answer: what unit growth_model.py expects for the growth-rate knobs.
  2. Whether the current config hits calibration targets.
  3. If not, a grid search over (neonate_rate, exponential_rate) and the
     best-found pair to paste into biology_params.yaml.
  4. A day-by-day trace for the best (or current) configuration.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Ensure the src layout is importable when run from the project root
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from bsf_optimizer.env.bsf_env import BSFEnv  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).parents[1]
BIO_CFG = _ROOT / "config" / "biology_params.yaml"
ENV_CFG = _ROOT / "config" / "env.yaml"

# ---------------------------------------------------------------------------
# Print Q1 answer immediately
# ---------------------------------------------------------------------------
Q1_EXPLANATION = """
============================================================
Q1 — What unit does growth_model.py expect for the [CALIBRATE] growth rates?
============================================================

In growth_model.py, the formula is:

    max_absorbable_g = current_biomass_g * max_rate * cn_factor * moisture_factor
    biomass_delta_g  = min(feed_available * efficiency, max_absorbable_g * efficiency)

So  max_rate  is a DIMENSIONLESS FRACTION (gain / current_biomass / day).

  max_rate = 1.0  →  larvae can grow UP TO 100% of their body weight per day
  max_rate = 0.5  →  up to 50% per day

The VALUE of efficiency is also critical:
    efficiency = 0.45  (gain/feed) ← this is 1/FCR; FCR ~2.2 → correct.

So the model DOES use efficiency (gain/feed), NOT FCR directly. ✅
Your biology_params.yaml value of 0.45 is in the right unit.

IMPORTANT: max_rate=25 in the current YAML would mean larvae can absorb
2500% of their body weight per day — that's physically impossible and will
blow up biomass. It's clearly a starting guess in mg/day units, not a
fraction. The calibration below will find the correct fractional values.
============================================================
"""
print(Q1_EXPLANATION)


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------

def _run_ideal_episode(
    neonate_rate: float,
    exponential_rate: float,
    seed: int = 0,
) -> dict:
    """
    Run one episode under ideal fixed conditions and return a summary dict.

    Overrides the [CALIBRATE] knobs without modifying the YAML, by patching
    the env config after construction.
    """
    env = BSFEnv(biology_cfg_path=BIO_CFG, env_cfg_path=ENV_CFG, seed=seed)

    # Patch growth rate knobs — these are the [CALIBRATE] values we're sweeping
    from dataclasses import replace
    patched_params = replace(
        env._growth_params,
        neonate_max_growth_rate_per_day=neonate_rate,
        exponential_max_growth_rate_per_day=exponential_rate,
    )
    env._growth_params = patched_params

    obs, info = env.reset(seed=seed)

    # Override domain randomisation by forcing ideal initial conditions.
    # We patch the state directly after reset so the RNG-drawn values don't matter.
    env._state["substrate_cn"] = 16.0     # mid-band optimal C:N
    env._state["moisture_pct"] = 75.0     # mid-band optimal moisture
    # Fix temperature trajectory to 28.5 C every day (middle of optimal band)
    env._temperature_trajectory = [28.5] * (env._max_days + 2)

    initial_larval_count = env._state["initial_larval_count"]

    trace_rows = []
    total_reward = 0.0

    for _day in range(env._max_days + 5):
        # Generous fixed feed: enough that feed is never the bottleneck.
        # Scale to batch size (500 g per 10k larvae per day = generous).
        generous_feed_g = (env._state["larval_count"] / 10000.0) * 500.0
        # Action: map generous_feed to action space
        # action[0] = feed, [1] = target C:N 16, [2] = moisture add fraction 0
        # Physical bounds from env config: feed_lo=0, feed_hi=500
        # Map 500g -> rescale back to [-1,1]: (x - lo) / (hi - lo) * 2 - 1
        feed_lo = env._action_lo[0]
        feed_hi = env._action_hi[0]
        cn_lo, cn_hi = env._action_lo[1], env._action_hi[1]

        feed_action = 2.0 * (generous_feed_g - feed_lo) / (feed_hi - feed_lo) - 1.0
        cn_action = 2.0 * (16.0 - cn_lo) / (cn_hi - cn_lo) - 1.0
        action = np.array([
            np.clip(feed_action, -1.0, 1.0),
            np.clip(cn_action, -1.0, 1.0),
            0.0,  # no extra moisture add (already at 75%, natural loss = 2 pct/day, add 0)
        ], dtype=np.float32)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        trace_rows.append({
            "day": info["batch_day"],
            "phase": info["phase"],
            "biomass_g": info["biomass_g"],
            "larval_count": info["larval_count"],
            "substrate_cn": info["substrate_cn"],
            "moisture_pct": info["moisture_pct"],
            "temperature_c": info.get("temperature_c", 28.5),
            "biomass_delta_g": info.get("biomass_delta_g", 0.0),
            "feed_wasted_g": info.get("feed_wasted_g", 0.0),
            "died_today": info.get("died_today", 0.0),
        })

        if terminated or truncated:
            break

    final = trace_rows[-1]
    surviving_count = final["larval_count"]
    final_biomass_g = final["biomass_g"]
    episode_days = final["day"]

    # Per-larva fresh weight in mg
    per_larva_mg = final_biomass_g / surviving_count * 1000.0 if surviving_count > 0 else 0.0

    survival_pct = (surviving_count / initial_larval_count) * 100.0

    return {
        "neonate_rate": neonate_rate,
        "exponential_rate": exponential_rate,
        "days": episode_days,
        "final_biomass_g": final_biomass_g,
        "per_larva_mg": per_larva_mg,
        "survival_pct": survival_pct,
        "total_reward": total_reward,
        "trace": pd.DataFrame(trace_rows),
    }


def _check_targets(result: dict, targets: dict) -> tuple[bool, str]:
    """Check if a result hits all calibration targets. Return (ok, message)."""
    w_lo, w_hi = targets["final_larva_fresh_weight_mg"]
    s_lo, s_hi = targets["survival_to_harvest_pct"]
    d_lo, d_hi = targets["days_to_harvest"]

    msgs = []
    ok = True

    w = result["per_larva_mg"]
    if w_lo <= w <= w_hi:
        msgs.append(f"  ✅ Weight: {w:.1f} mg  (target {w_lo}–{w_hi} mg)")
    else:
        ok = False
        flag = "⬆️" if w > w_hi else "⬇️"
        msgs.append(f"  {flag} Weight: {w:.1f} mg  (target {w_lo}–{w_hi} mg)  ← MISS")

    s = result["survival_pct"]
    if s_lo <= s <= s_hi:
        msgs.append(f"  ✅ Survival: {s:.1f}%  (target {s_lo}–{s_hi}%)")
    else:
        ok = False
        flag = "⬆️" if s > s_hi else "⬇️"
        msgs.append(f"  {flag} Survival: {s:.1f}%  (target {s_lo}–{s_hi}%)  ← MISS")

    d = result["days"]
    if d_lo <= d <= d_hi:
        msgs.append(f"  ✅ Days:     {d}       (target {d_lo}–{d_hi} days)")
    else:
        ok = False
        flag = "⬆️" if d > d_hi else "⬇️"
        msgs.append(f"  {flag} Days:     {d}       (target {d_lo}–{d_hi} days)  ← MISS")

    return ok, "\n".join(msgs)


def main() -> None:
    # Load targets from the YAML
    with open(BIO_CFG, encoding="utf-8") as f:
        bio = yaml.safe_load(f)

    targets = bio.get("calibration_targets", {})
    current_neo_rate = bio["phases"]["neonate_max_growth_rate_per_day"]
    current_exp_rate = bio["phases"]["exponential_max_growth_rate_per_day"]

    print("=" * 62)
    print("BSF Env Calibration Check")
    print("=" * 62)
    print(f"Config file : {BIO_CFG}")
    print(f"Current knobs: neonate_rate={current_neo_rate}, "
          f"exponential_rate={current_exp_rate}")
    print()

    # --- Run with current knobs ---
    print("Running ideal-conditions episode with CURRENT knobs...")
    result = _run_ideal_episode(current_neo_rate, current_exp_rate, seed=0)
    ok, msg = _check_targets(result, targets)

    print(f"\nResult (neonate_rate={current_neo_rate}, "
          f"exponential_rate={current_exp_rate}):")
    print(msg)
    print(f"  Total reward: {result['total_reward']:.1f}")

    if ok:
        print("\n🎉 Current knobs already hit ALL calibration targets!")
        best = result
    else:
        print("\n⚠️  Targets missed. Running grid search to find calibrated knobs...")
        print("   (sweeping neonate_rate × exponential_rate)")

        # Grid search: sweep neonate and exponential rates
        # neonate rate: small (larvae are tiny and slow)
        # exponential rate: the key lever for final weight
        neo_rates = [0.05, 0.10, 0.15, 0.20, 0.30]
        exp_rates = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00, 1.20]

        candidates = []
        for neo_r, exp_r in itertools.product(neo_rates, exp_rates):
            r = _run_ideal_episode(neo_r, exp_r, seed=0)
            ok_i, _ = _check_targets(r, targets)
            r["_ok"] = ok_i
            candidates.append(r)
            w = r["per_larva_mg"]
            s = r["survival_pct"]
            d = r["days"]
            tag = "✅" if ok_i else "  "
            print(f"  {tag} neo={neo_r:.2f}  exp={exp_r:.2f}  "
                  f"→  {w:6.1f} mg  {s:5.1f}%  {d:2d} days")

        # Among passing candidates, pick the one with weight closest to target midpoint
        passing = [c for c in candidates if c["_ok"]]
        if passing:
            w_mid = sum(targets["final_larva_fresh_weight_mg"]) / 2.0
            best = min(passing, key=lambda r: abs(r["per_larva_mg"] - w_mid))
            print("\n✅ Best calibrated knobs found:")
            print(f"   neonate_max_growth_rate_per_day:     {best['neonate_rate']}")
            print(f"   exponential_max_growth_rate_per_day: {best['exponential_rate']}")
            print("\nPaste these into config/biology_params.yaml to replace the [CALIBRATE] values.")
            ok_best, msg_best = _check_targets(best, targets)
            print("\nCalibrated result:")
            print(msg_best)
        else:
            # No exact pass — show closest miss
            w_mid = sum(targets["final_larva_fresh_weight_mg"]) / 2.0
            best = min(candidates, key=lambda r: abs(r["per_larva_mg"] - w_mid))
            print("\n⚠️  No exact pass found. Closest miss:")
            print(f"   neonate_rate={best['neonate_rate']}, "
                  f"exponential_rate={best['exponential_rate']}")
            ok_best, msg_best = _check_targets(best, targets)
            print(msg_best)
            print("\nExpand the grid or adjust stress penalties and retry.")

    # --- Print day-by-day trace for the best config ---
    print("\n" + "=" * 62)
    print(f"Day-by-day trace  (neo={best['neonate_rate']}, "
          f"exp={best['exponential_rate']})")
    print("=" * 62)
    trace = best["trace"]
    phase_names = {0: "neonate", 1: "exponential", 2: "pre-pupa"}
    display = trace.copy()
    display["phase_name"] = display["phase"].map(phase_names)
    display["per_larva_mg"] = (display["biomass_g"] / display["larval_count"].clip(lower=1)) * 1000
    cols = ["day", "phase_name", "biomass_g", "per_larva_mg",
            "larval_count", "substrate_cn", "moisture_pct"]
    print(display[cols].to_string(index=False, float_format="{:.2f}".format))
    print()


if __name__ == "__main__":
    main()
