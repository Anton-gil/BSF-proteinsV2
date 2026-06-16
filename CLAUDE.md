# CLAUDE.md — Standing rules for the agentic coder

You are building **V2** of the BSF Feed Optimizer. Read `PROJECT.md` (context),
then `BUILD_NOW.md` (current sprint). These rules govern *how* you work.

## Prime directives

1. **This is a clean V2, not a continuation.** A previous iteration exists. You may
   read it for inspiration and salvage **frontend design/components only**
   (the `frontend/` folder in the working directory). Do **not** import the old
   Python logic, parameter values, or architecture. When in doubt, rebuild clean.

2. **Never invent biological parameters.** Growth rates, mortality curves, C:N
   bands, moisture/temperature thresholds — all of these must trace to one of the
   four papers in `PROJECT.md §5` and live in `config/biology_params.yaml` with a
   citation comment. Where you don't have the exact number, write a clearly marked
   `TODO(owner): value from <paper>, Table X` and **stop to ask** rather than
   guessing. Guessed parameters silently invalidate the entire result.

3. **Baseline before RL.** Build and evaluate the Optuna static baseline before
   training PPO. The comparison is the product; a missing or weak baseline makes
   any RL claim worthless.

4. **Honesty over impressiveness.** If RL does not beat the baseline, say so in the
   report. We would rather ship the simpler system than overclaim. Do not tune the
   baseline to lose.

5. **Phase 1 only.** Do not build computer vision, anomaly detection, yield
   forecasting, or quality grading. There is no real data to train them. If a task
   seems to need them, stop and confirm.

## How to work

- Work in the order in `BUILD_NOW.md`. Finish and test each step before the next.
- After each step, run `ruff` and `pytest`; keep them green.
- Keep modules small and readable — the owner is intermediate-level and must
  understand every file well enough to defend it in a pitch. Explain the *why* in
  docstrings, not just the *how*.
- Config-driven everything. No magic numbers in logic.
- Seed all randomness; reproducibility is a hard requirement.
- Prefer asking one sharp question over making a silent assumption on anything
  involving biology, parameter values, or the UI framework choice.

## When to stop and ask

- A biological parameter value is needed and not in config.
- A task would pull in Phase-2 scope.
- The UI framework choice (React+FastAPI vs Streamlit) — surface the tradeoff,
  let the owner decide.
- Any decision that would couple the ML core to the UI.

## Tone of the codebase

Clear, documented, defensible. This code will be read by judges and potential
investors, and explained by an intermediate developer. Optimize for "easy to
understand and trust," not "clever."
