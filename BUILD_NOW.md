# BUILD_NOW.md — Sprint 1: The Feed Optimizer Core

> This is the only sprint that matters right now. Build it **in the order below**.
> Do not skip ahead to the UI before the ML core works. Do not build anything from
> the Phase-2 list in `PROJECT.md`. When a biological parameter is needed, put a
> `TODO` placeholder + paper citation in `config/biology_params.yaml` and **ask the
> owner** rather than inventing a value.

---

## Goal of this sprint

Produce a working simulator, a trained PPO agent, a Bayesian-optimized baseline,
and an honest head-to-head comparison — plus a demo to show it. By the end we can
answer, with evidence: **does RL beat the best fixed schedule, and by how much?**

---

## Build order (strict)

```
Step 1  Environment (the digital twin)          ── foundation, everything depends on it
Step 2  Baselines (heuristic + Optuna static)   ── BUILD BEFORE RL, on purpose
Step 3  PPO agent
Step 4  Evaluation & comparison report          ── the pitch artifact
Step 5  Demo UI (reuse V1 frontend)             ── only after Steps 1–4 pass
```

Rationale for baseline-before-RL: the baseline defines what "good" already is. If
we train RL first we'll have nothing honest to compare against and will be tempted
to cherry-pick a weak heuristic. The baseline is the result's credibility.

---

## Step 1 — Environment (`src/bsf_optimizer/env/`)

A Gymnasium environment simulating one larval batch (one **episode**), one **day**
per timestep, from Day 0 to harvest (~Day 14–18, configurable).

**Modules**
- `growth_model.py` — biomass dynamics as a function of feed, C:N, moisture, temp, phase.
- `mortality_model.py` — daily mortality as a function of temperature and conditions.
- `reward.py` — the reward function (below).
- `bsf_env.py` — the `gymnasium.Env` tying them together.

**Observation space** (`Box`, normalized for training):
- `batch_day` (1–max)
- `phase` (0 neonate / 1 exponential / 2 pre-pupa — derived from day)
- `biomass_g` (current estimated live biomass)
- `substrate_cn` (current C:N of the feed in the tray)
- `moisture_pct` (current substrate moisture)
- `temperature_c` (current tray temperature)
- `cumulative_mortality_pct`

**Action space** (`Box`, continuous, bounded to physical ranges):
- `feed_amount_g` (grams to add today)
- `target_cn` (C:N to blend toward today)
- `moisture_add` (water to add today)

**Reward** (weights live in config; all signs as below):
- `+` terminal biomass at harvest (dominant term)
- `−` feed wasted (substrate added but not converted)
- `−` mortality
- `−` per-day penalty when C:N is outside the optimal band
- `−` per-day penalty when moisture is outside the optimal band
- small `+` per-day biomass gain (shaping; keep small to avoid reward-hacking)

**Stochasticity / domain randomization** (critical — do not skip):
On `reset()`, randomize within configured ranges: incoming-waste C:N availability,
ambient temperature trajectory, initial larval count. This forces the policy to be
robust instead of memorizing one perfect trajectory, and makes the RL-vs-static
comparison meaningful.

**Hard requirements**
- Fully seedable; same seed → same episode. Reproducibility is non-negotiable.
- Passes `gymnasium.utils.env_checker.check_env` with no warnings.
- No magic numbers in code — all biology/economics constants come from
  `config/biology_params.yaml` (with citations) or `config/env.yaml`.

**Acceptance criteria**
- `check_env` clean.
- Unit tests in `tests/`: growth increases with feed within sane bounds; mortality
  rises at extreme temperature; reward penalizes out-of-band C:N/moisture; episode
  terminates at harvest day.
- A random-action rollout runs end-to-end and logs a per-day trace.

---

## Step 2 — Baselines (`src/bsf_optimizer/baselines/`)

Two baselines, both evaluated in the *same* environment:

1. `heuristic.py` — a literature-informed fixed policy (phase-based feed rates,
   target C:N held in the optimal band, moisture held in band). The "expert" rule.
2. `optuna_static.py` — **the real comparator.** Parameterize a fixed schedule
   (e.g., per-phase feed rate + fixed target C:N + fixed moisture) and use Optuna
   to maximize mean episode return over N seeds. ~200+ trials. This is the best a
   *non-adaptive* policy can do.

**Acceptance criteria**
- Both produce a reproducible mean return over a fixed seed set.
- Optuna study is saved; best static params written to `outputs/`.

---

## Step 3 — PPO agent (`src/bsf_optimizer/agents/ppo.py`, `scripts/train_ppo.py`)

- Stable-Baselines3 PPO on the env (continuous actions → Gaussian policy).
- Config-driven hyperparameters (`config/training.yaml`); seed set.
- `EvalCallback` saving the best model to `outputs/models/`.
- W&B logging behind a `--track` flag so training runs without an account.
- Start ~1–2M timesteps; expose as config.

**Acceptance criteria**
- Training completes, best model saved and reloadable for inference.
- Mean training return clearly exceeds a random policy.

---

## Step 4 — Evaluation & comparison (`src/bsf_optimizer/evaluation/`, `scripts/evaluate.py`)

The most important deliverable. Compare **PPO vs Optuna-static vs heuristic** over
**the same ≥500 evaluation seeds** (held out from training-time randomization).

- Metrics per policy: final biomass, feed waste, mortality, episode return.
- Report **mean ± 95% confidence interval** — never a single run.
- Output to `outputs/reports/`: a metrics table (CSV + Markdown) and comparison
  plots (bar charts with error bars; a sample day-by-day rollout overlay).

**Acceptance criteria**
- One command regenerates the full report.
- The report states plainly whether RL beat the static baseline and by how much,
  with CIs — including if it did **not**.

---

## Step 5 — Demo UI (`app/`)

Operator-facing. The operator enters the batch's current state; the system loads
the trained PPO policy and returns the recommended action + a simulated rollout,
alongside the PPO-vs-baseline comparison.

**UI is decided: reuse the V1 React look. Do not use Streamlit.**

The V1 frontend lives in the repo the owner provided
(`https://github.com/Anton-gil/BSF-proteins`, in the working directory). The
owner wants V2 to **keep the same visual theme** but is fine with the layout and
controls being rearranged.

- **Step 5a — extract the theme first.** Read the V1 frontend and pull out its
  exact design tokens into a short `app/THEME.md` (or a shared CSS/Tailwind config):
  color palette (hex values), fonts, spacing scale, border-radius, button styles,
  card styles, chart colors. This is your style contract for V2.
- **Match the look, rearrange the layout.** V2 must *look* like V1 — same colors,
  fonts, component styling — but you may reorganize panels, buttons, and screens to
  fit V2's operator flow. Same skin, new arrangement.
- **Rebuild clean underneath.** Do not wire V2 to V1's old API contracts or its
  farmer-facing "describe your waste in English" flow. V2's operator enters
  structured values (batch day, available waste, temperature). Reuse V1 *components*
  where they fit, but the data flow is new.
- **Backend:** a **minimal FastAPI endpoint** that loads the trained model and
  returns a recommended action for a posted state. Keep it thin.

If anything about the theme is ambiguous after reading the V1 code, ask the owner
with a screenshot or the specific values you found — don't guess the palette.

**Acceptance criteria**
- Operator can input a state and get a recommended feeding action.
- The PPO-vs-baseline comparison from Step 4 is visible in the UI.

---

## 6. UI is locked

React, reusing the V1 visual theme (same look, layout may be rearranged), backed
by a thin FastAPI inference endpoint. The ML core (Steps 1–4) stays UI-agnostic
and must not depend on this in any way.

---

## Coding standards

- Python 3.11+, type hints, docstrings on public functions.
- `ruff` clean; `pytest` green before moving between steps.
- Config-driven: no biology/training constants hardcoded in logic.
- Seed everything; log per-episode traces as structured data (pandas/CSV).
- Prefer clear, readable code over cleverness — the owner must understand every
  module to defend it in a pitch.

## Do NOT (this sprint)

- Do not invent biological parameter values — `TODO` + citation, then ask.
- Do not build any Phase-2 component (CV, anomaly detection, forecasting, grading).
- Do not import V1 Python logic, parameters, or architecture wholesale.
- Do not report a single-run improvement number as a result.
- Do not couple the ML core to the UI choice.

## Definition of done

A clean `pytest` run, a trained PPO model, a saved Optuna baseline, a regenerable
comparison report with CIs in `outputs/reports/`, and a demo that serves the
trained policy — with the report honestly stating whether RL earned its place.
