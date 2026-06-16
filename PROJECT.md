# PROJECT.md — BSF Feed Optimizer (V2)

> Master context document. Read this first. It explains *what the startup is*,
> *where this software fits*, and *what V2 is and is not*. If anything you build
> contradicts this file, stop and ask.

---

## 1. The startup in one paragraph

We run a **Black Soldier Fly (BSF) larvae rearing operation**. We collect clean
pre-consumer organic waste (college canteens, restaurants, food markets), feed it
to BSF larvae in climate-managed trays, and harvest the larvae as a high-protein
input for **aquaculture and pet-food** (primary markets) and poultry (secondary).
Two byproducts come off the line: **frass** (larval castings) sold as fertilizer,
and a **breeding colony** that produces our own eggs. We are not selling software
to other farmers — **we are the operator**, and this software is our internal
"brain" for running the rearing stage well.

---

## 2. The value chain (context only — most of this is NOT software)

| Stage | Activity | Software role |
|-------|----------|---------------|
| 1–3 | Collect waste → transport → rearing facility (trays, climate) | None in V2 |
| **4** | **Rear larvae: decide what/how much/when to feed each day** | **THIS IS THE PRODUCT** |
| 5–8 | Harvest, process, sell; frass; breeding colony | None in V2 (Phase 2 later) |

Everything in this repo serves **Stage 4**: getting the daily feeding decision
right across a single larval batch.

---

## 3. What V2 is

V2 is a **clean, from-scratch rebuild** of the feed-optimization brain. It is a
**decision system** that, given the current state of a larval batch, recommends
the day's feeding action and proves — with evidence — that its policy beats a
strong non-adaptive baseline.

V2 is **not** a continuation of the previous codebase. The previous project
(a farmer-facing tool) may be used for **design inspiration and salvageable
frontend components only**. Do not import its Python logic, its parameter values,
or its architecture wholesale. See `CLAUDE.md`.

---

## 4. The core ML question V2 must answer

> Is the daily feeding decision *sequential enough* that a learned adaptive policy
> (RL) beats the best possible *fixed* schedule (Bayesian-optimized static policy)?

We do not assume RL wins. We **build both and compare them on the same simulator**,
over many seeds, with confidence intervals. The comparison itself is the result —
and the pitch artifact. Whichever wins ships.

- **RL (PPO):** learns a state→action policy; adapts when daily waste composition
  and conditions vary.
- **Bayesian-optimized static policy (Optuna):** the honest ceiling for a
  non-adaptive schedule. If RL can't beat this, we don't need RL.

This must be built **baseline-first** (see `BUILD_NOW.md`). A result that only
compares RL to a weak hand-written heuristic is not credible and must not be
presented as one.

---

## 5. Scientific grounding (the simulator is only as good as this)

The simulator (the "digital twin" of a larval batch) is built from four papers.
**Every biological parameter must trace to one of these**, and live in
`config/biology_params.yaml` with a citation comment — never hardcoded in logic,
never invented. The operator (project owner) fills the exact numbers from the
paper tables; the coder builds the *structure* and marks values `TODO`.

| Paper | Provides |
|-------|----------|
| Dortmans et al. (2017), *BSF Biowaste Processing*, Eawag | Moisture thresholds (~60–80%), temperature ranges, feeding guidelines |
| Tomberlin et al. (2009), *Env. Entomology* 38(3) | Temperature → development & mortality curves |
| Oonincx et al. (2015), *PLoS ONE* 10(12) | Age/phase feeding rates (neonate → exponential → pre-pupa) |
| Lalander et al. (2019), *Sci. Total Env.* 650 | Optimal C:N ratio range (~14–18:1) |

**Why this matters:** if parameters are guessed "by feel," the RL agent learns to
exploit our *assumptions*, not larval biology, and any improvement number is
meaningless. Paper-traced parameters are the difference between a demo and a
defensible prototype.

---

## 6. Phase 1 (now) vs Phase 2 (later)

**Phase 1 — build now (this repo, this sprint):**
- Feed-mix optimizer: Gymnasium simulator + PPO agent + Optuna baseline + rigorous
  evaluation + an operator-facing demo UI.

**Phase 2 — do NOT build now (needs a real, instrumented facility + real data):**
- Computer-vision larvae/biomass monitor (YOLO/OpenCV)
- Anomaly/early-failure detection (sensor + vision)
- Yield forecasting (Random Forest / XGBoost)
- Protein-quality grading (regression / NIR)

If a task drifts toward Phase 2, stop and confirm. Phase 2 has no training data yet,
so building it now produces fiction.

---

## 7. Glossary

- **BSF** — Black Soldier Fly (*Hermetia illucens*).
- **Instar / phase** — larval life stage. We model three: neonate, exponential, pre-pupa.
- **Pre-pupa** — final larval stage; stops feeding; the harvest point.
- **C:N ratio** — carbon-to-nitrogen ratio of the feed substrate; a key growth lever.
- **Frass** — larval castings + residual substrate; a fertilizer byproduct.
- **Batch** — one cohort of larvae reared together from egg to harvest (~14–18 days).
- **Episode** (RL) — one simulated batch from start to harvest.
