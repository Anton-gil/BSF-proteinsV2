"""Debug script: single episode trace for heuristic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from bsf_optimizer.baselines.heuristic import HeuristicPolicy
from bsf_optimizer.env.bsf_env import BSFEnv

BIO = Path("config/biology_params.yaml")
ENV_CFG = Path("config/env.yaml")

policy = HeuristicPolicy.from_config(BIO, ENV_CFG)

for seed in [0, 1, 2]:
    env = BSFEnv(biology_cfg_path=BIO, env_cfg_path=ENV_CFG)
    obs, info = env.reset(seed=seed)
    print(f"\n=== Seed {seed} ===")
    print(f"Initial temps (first 3 days): {env._temperature_trajectory[:3]}")
    print(f"Initial state: {info}")

    total = 0.0
    for _ in range(25):
        action = policy.predict(obs, info)
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        print(
            f"  day={info['batch_day']:2d} phase={info['phase']} "
            f"biomass={info['biomass_g']:7.1f}g "
            f"temp={info.get('temperature_c', 0):.1f}C "
            f"mort={info.get('died_today', 0):.0f} "
            f"r={r:8.2f} cum={total:8.2f}"
        )
        if terminated or truncated:
            break
    print(f"Final return: {total:.2f}")
