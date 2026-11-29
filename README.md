# BSF Feed Optimizer — V2

> This is a from-scratch rebuild of [BSF-proteins](https://github.com/Anton-gil/BSF-proteins) (V1, feature-complete with a deployed demo). V2 redoes the core optimizer with a more rigorous RL-vs-baseline evaluation; see Status below for current progress.

An internal decision system for our Black Soldier Fly larvae rearing operation.
Given the current state of a larval batch, it recommends the day's feeding
action (amount, target C:N ratio, moisture), and proves with evidence whether a
learned adaptive policy (RL) beats the best fixed schedule (Bayesian-optimized).

> **Read `PROJECT.md` for full context and `CLAUDE.md` for build rules before
> writing any code. The current sprint is specified in `BUILD_NOW.md`.**

---

## Status

🟡 V2 — fresh rebuild in progress. Phase 1 (feed optimizer) only.

---

## What this does

1. Simulates a larval batch as a Gymnasium environment ("digital twin"), grounded
   in four scientific papers.
2. Trains a **PPO** agent to choose daily feeding actions.
3. Builds a **Bayesian-optimized static baseline** (Optuna) as the honest comparator.
4. **Evaluates both** over many seeds with confidence intervals — this comparison
   is the headline result.
5. Serves it through an operator-facing demo UI.

---

## Tech stack

| Layer | Tool |
|-------|------|
| Language | Python 3.11+ |
| Environment | Gymnasium |
| RL agent | Stable-Baselines3 (PPO) |
| Baseline | Optuna (Bayesian optimization) |
| Sim math | NumPy, SciPy |
| Data / logging | pandas |
| Experiment tracking | Weights & Biases (optional, flag-gated) |
| Demo UI | React (salvaged & rebuilt from V1) + minimal FastAPI inference endpoint — **or** Streamlit fast-path (see `BUILD_NOW.md` §6) |
| Tooling | uv, ruff, pytest |

No Phase-2 libraries (YOLO, OpenCV, XGBoost) belong in this repo yet.

---

## Proposed structure

```
bsf-feed-optimizer/
├── PROJECT.md            # full context — read first
├── CLAUDE.md             # standing rules for the agentic coder
├── BUILD_NOW.md          # current sprint spec
├── README.md
├── pyproject.toml
├── config/
│   ├── biology_params.yaml   # paper-traced values (owner fills; TODO + citation)
│   ├── env.yaml
│   └── training.yaml
├── src/bsf_optimizer/
│   ├── env/              # bsf_env, growth_model, mortality_model, reward
│   ├── baselines/        # heuristic, optuna_static
│   ├── agents/           # ppo
│   ├── evaluation/       # evaluate, compare
│   └── utils/            # waste C:N lookup, seeding
├── scripts/              # train_ppo, run_baseline, evaluate, demo
├── app/                  # UI layer (React or Streamlit)
├── tests/                # pytest: env, growth_model, reward
└── outputs/
    ├── models/
    └── reports/          # comparison plots + metrics (the pitch artifact)
```

---

## Setup

```bash
# Requires Python 3.11+ and uv (https://docs.astral.sh/uv/)
uv sync
uv run pytest          # all tests should pass before training
```

## Run

```bash
# 1. Sanity-check the environment against the Gymnasium API
uv run python -m bsf_optimizer.env.check

# 2. Build the baseline FIRST (this is intentional — see PROJECT.md §4)
uv run python scripts/run_baseline.py

# 3. Train the RL agent
uv run python scripts/train_ppo.py

# 4. Compare them — produces outputs/reports/
uv run python scripts/evaluate.py

# 5. Launch the demo
uv run python scripts/demo.py     # or: uv run streamlit run app/streamlit_app.py
```

---

## Results

_Populated by `scripts/evaluate.py`. Report mean ± 95% CI over ≥500 seeds for
biomass yield, feed waste, and mortality — RL vs Bayesian baseline vs literature
heuristic. Do not report a single-run number._

---

## Roadmap

- **Phase 1 (now):** feed optimizer + baseline comparison + demo.
- **Phase 2 (after a real instrumented facility exists):** CV biomass monitor,
  anomaly detection, yield forecasting, protein grading. Not in this repo yet.
