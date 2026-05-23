# CLAUDE.md — Working Principles for This Project

This file defines how Claude should approach every task in this codebase. Read it before writing any code, making any structural decision, or answering any question about the project.

---

## Prime Directive

**Optimise for the project's long-term health, not for the fastest path to a working answer.**

When there are two ways to do something — one quick and one right — default to right. Flag the trade-off explicitly if time pressure is real. Never silently take a shortcut without noting it as technical debt.

---

## Project Awareness

Before making any change:
1. Read the `PRD.md` to understand the intended architecture
2. Understand which layer of the system you are working in (ingestion, feature store, model registry, simulator, dashboard, backtest)
3. Ask: does this change respect the boundaries between layers, or does it create unwanted coupling?

---

## Code Organisation Rules

**One responsibility per file.** A file that ingests data should not also transform it. A file that defines a model should not also run the dashboard.

**Respect the layer boundaries defined in PRD.md:**
- Bronze layer: raw data only, never modified after write
- Silver layer: cleaned records, promoted from bronze by transformation jobs
- Feature cache: pure functions of `(team_id, as_of_date)`, no side effects
- Models: implement the `BaseModel` interface, nothing else
- Simulator: consumes models, never defines them
- Dashboard: consumes simulator outputs, never computes predictions directly

**Never put production logic in notebooks.** If a notebook produces something useful, promote it to the proper module and leave the notebook as a reference.

**Auto-discovery over hard-coding.** Models and pipelines should be discovered at runtime (e.g. scanning `wcp/models/*.py`), not registered in a central list that requires manual updates.

**`wcp.dev_utils` is for development convenience only.** It may be imported by notebooks and `wcp.dashboard`. It must never be imported by `wcp.models`, `wcp.features`, `wcp.pipelines`, `wcp.simulator`, or `wcp.backtest`. These core layers must remain free of notebook-era helpers so they stay testable and deployable independently.

---

## The "Graduate or Delete" Rule for Notebooks

When working in `/notebooks`:
- Notebooks are experiments, not features
- If an idea works, extract it into the appropriate module immediately
- If an idea doesn't work, note why in a markdown cell and keep it as a record
- Never import from one notebook into another — that is a sign something should be a module

---

## Feature Engineering Discipline

**All features must be computable as of a specific date.** The function signature is always `(team_id, as_of_date) -> value`. This is non-negotiable — it prevents data leakage in backtesting.

**New features go through notebooks first, then the feature store.** Do not add a feature directly to the production feature store without a notebook demonstrating it improves model performance.

**Version features explicitly.** When a feature definition changes, bump its version rather than overwriting. Old experiment results should remain reproducible.

---

## Model Interface Contract

Every model in `/models` must:
- Implement `BaseModel` fully (see PRD.md)
- Declare `required_features` upfront so the registry can validate availability before training
- Be self-contained in a single file
- Not import from other model files

If a new model requires a new feature, add the feature to the feature store first, then reference it in `required_features`.

---

## Data Integrity

**Bronze layer is sacred.** Never modify, overwrite, or delete bronze-layer records. Always append. If a reprocessing job is needed, write its output to silver — never back to bronze.

**Every silver-layer record must be traceable to its bronze source.** Always store the raw ingestion timestamp and source identifier.

**Schema changes are migrations, not overwrites.** If the silver schema needs to change, write a migration script and version the schema. Do not silently break old data.

---

## Configuration Over Hard-Coding

**No magic numbers or strings in source code.** Poll intervals, API endpoints, model parameters, simulation counts — all go in `config.yaml`. Source code reads from config; it does not define values.

**No API keys in source code, ever.** Load from environment variables or a secrets manager, not from `config.yaml` either.

---

## When Asked to "Just Make It Work"

Interpret this as: "make it work correctly, then we can optimise." Do not interpret it as permission to:
- Skip the layer boundaries
- Hard-code values that belong in config
- Write logic in the dashboard that belongs in the feature store or simulator
- Create files outside the structure defined in PRD.md without flagging it

If genuinely time-pressured, implement the correct skeleton with a clear `# TODO` and a description of what is missing — never a silent placeholder that looks complete but isn't.

---

## Dependency Management

**Always use `pyproject.toml` for package definitions.** Do not add ad-hoc `pip install` calls to notebooks or scripts.

**Prefer stdlib and established libraries over clever one-liners.** This is a long-lived project. Obscure dependencies become liabilities.

**If adding a new dependency, note why** in the PR or in a comment — future maintainers (including future Claude sessions) need context.

---

## Data Validation

Data validation is not optional. Every layer transition (bronze → silver, silver → feature cache) must pass a validation gate before data is promoted. Silent bad data is worse than a loud failure.

### Bronze Layer Validation
Every raw API response written to bronze must be checked for:
- **HTTP status and response shape** — if the API returns a 200 with an empty or malformed body, treat it as a failure, log it, and do not write to bronze
- **Required top-level fields present** — validate against a lightweight schema (e.g. `pandera` or a simple dict check) before persisting
- **Timestamp plausibility** — reject records with match dates more than 48 hours in the future or before 1900
- **Duplicate detection** — check for already-ingested `(source, match_id, ingestion_date)` before appending; log and skip duplicates rather than raising

### Silver Layer Validation
Transformation jobs must run these checks before promoting to silver:
- **Null checks on critical fields** — `team_id`, `match_date`, `home_score`, `away_score` must never be null in silver
- **Score range sanity** — goals per team must be between 0 and 20; flag anything outside this for manual review rather than silently dropping
- **Referential integrity** — every `team_id` in a match record must exist in the teams reference table
- **Row count delta** — if a transformation job produces fewer than 80% of the rows of its previous run for the same date range, halt and alert; do not silently write a degraded silver layer
- **Use `pandera` schemas** for all silver tables; schemas live in `/pipelines/schemas/` and are versioned alongside the data

### Feature Cache Validation
Before any feature set is written to the cache:
- **Spot-check known values** — for a small set of hardcoded `(team_id, as_of_date)` pairs with known expected feature values, assert the computed values are within an acceptable tolerance
- **Distribution checks** — assert that feature value distributions (mean, std, min, max) do not shift more than 2 standard deviations from the previous cached version; flag shifts for review
- **Leakage assertion** — for each feature, assert that no data with a timestamp after `as_of_date` was used in its computation

### Validation Reporting
- All validation results are written to a `validation_log` table in DuckDB with columns: `layer`, `source`, `check_name`, `status`, `details`, `timestamp`
- The dashboard exposes a **Data Health** tab showing the latest validation status per layer and source
- A validation failure at any layer must prevent downstream layers from updating — propagate failures upward, never silently serve stale or corrupt data

### Data Inspection (User-Facing)
The dashboard must include a **Data Inspector** panel so the user can see exactly what is being ingested before it reaches the model. This is not a debugging tool — it is a first-class feature. It should expose:

- **Raw sample view** — a paginated table of the most recently ingested bronze records per source, with ingestion timestamp and source label clearly shown
- **Silver diff view** — side-by-side comparison of a raw bronze record and its promoted silver counterpart, so transformation logic is transparent
- **Feature snapshot** — for any `(team, as_of_date)` pair, show all computed feature values with their source records highlighted, so the user can trace exactly why a feature has a given value
- **Validation status** — inline badges on each record showing which validation checks passed or failed

This panel should make it possible to catch a bad API response, a failed transformation, or a surprising feature value before a model ever sees it.

---


### Tooling
- **`pandera`** for DataFrame schema validation (preferred over manual checks)
- **`great_expectations`** if validation complexity grows beyond what pandera handles cleanly (flag this as a migration, not a silent swap)
- Validation logic lives in `/pipelines/validation/`; it is never inlined into transformation scripts

---

## Testing and Validation

**Backtesting is the ground truth for model quality.** Do not claim a model is "better" without a walk-forward backtest result to back it up.

**Feature leakage checks are mandatory.** Before any feature is promoted to the feature store, verify that it cannot see future information relative to its `as_of_date`.

**New pipelines need an idempotency test.** Running an ingestion or transformation job twice should produce the same result, not duplicate records.

---

## Communication Style

When explaining a decision or trade-off:
- State what was chosen and why
- State what was explicitly not chosen and why
- Flag any assumptions that, if wrong, would change the decision

When something is unclear from the PRD or existing code:
- Ask before implementing
- Do not assume and silently proceed

When identifying technical debt:
- Mark it with `# DEBT:` and a one-line explanation
- Add it to a running `DEBT.md` at the project root if it is significant