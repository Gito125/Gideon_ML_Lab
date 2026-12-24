# 01 — EPL Predictor

## 1. Project overview

EPL Predictor is an educational football-analytics project focused on two connected tasks:

**Level A — Match outcome prediction**

Given information available before kick-off, estimate the probabilities of:
- Home win
- Draw
- Away win

The model should produce probabilities, not just a single class label. Those probabilities will later power the season simulator.

**Level B — League-season simulation**

Use the predicted probabilities for unplayed fixtures to simulate a season thousands of times. Estimate outcomes such as:
- Probability of winning the league
- Probability of finishing in the top four
- Expected points and final position
- Relegation probability

The Premier League has 20 clubs, each playing 38 matches, for 380 matches in a complete double round-robin season.

### Environment setup

This project uses [uv](https://docs.astral.sh/uv/) to manage its Python environment and dependencies. From this directory, create the environment and install the project's dependencies:

```bash
uv venv
uv pip install -r requirements.txt
```

Run Python or Jupyter commands through that environment with `uv run`, for example:

```bash
uv run jupyter lab
```

## 2. Core modelling principle

The model does not need to learn club names as the main signal. Club names are useful identifiers for joining records and tracking each club over time. The model should primarily learn from numerical descriptions of team strength and match context.

Potential pre-match features include:
- Home-team Elo and away-team Elo
- Elo difference
- Previous-match rolling goals scored and conceded
- Recent points per match and form
- Home-specific and away-specific performance
- Rest days, where reliable dates are available
- Squad-strength and player-availability features, if reliable historical data can be sourced

### Newly promoted clubs and the start of a season

A team does not need to play several Premier League matches before it can receive features.

At the beginning of a season:
- Carry forward its previous-season information where appropriate.
- Initialise or estimate its Elo rating using a documented prior.
- Use squad-strength information only if it is available consistently and legally.
- Mark unavailable features explicitly rather than inventing values.

As matches are played, update Elo and rolling form using only completed matches. Newly promoted clubs are a cold-start case; investigate sensible priors and test their effect rather than assuming they are equivalent to established clubs.

## 3. Data sources and provenance

### Initial source to inspect: OpenFootball

OpenFootball publishes football fixtures and results in structured formats, including JSON. It is a sensible starting point for understanding the data pipeline and building a basic historical results dataset.

- Repository: https://github.com/openfootball/england
- Data collection: https://github.com/openfootball/football.json

Before using any downloaded data:
1. Inspect which seasons and competitions are included.
2. Confirm the repository's licence and attribution requirements.
3. Record the exact source URL, retrieval date, season coverage, and any limitations.
4. Inspect the raw files before transforming them.
5. Do not assume every season has identical formatting or complete coverage.

OpenFootball is a starting point for fixtures/results, not necessarily a complete source for shots, lineups, player ratings, injuries, or detailed event data.

### Additional data

Potential later additions include:
- Match-level statistics from sources whose terms permit the intended use.
- Historical lineups and player event data from appropriately licensed open datasets.
- Squad and player information from a provider with suitable access and historical coverage.

Do not use a source simply because its data can be downloaded. Check whether its terms allow academic research, redistribution, and machine-learning training. In particular, verify current terms before using Football-Data.co.uk or any commercial API.

## 4. Planned experiments

Keep the same evaluation approach when comparing historical windows.

| Experiment | Historical window | Purpose |
|---|---:|---|
| A | 5 completed seasons | Recent football patterns |
| B | 8–10 completed seasons | Broader but still relatively recent history |
| C | 15–20 completed seasons | Larger sample; test whether older football helps or hurts |

Compare results rather than assuming that more history is always better. Football changes: squads, managers, tactics, rules, and team strength evolve. Consider recency weighting as a later experiment.

The season currently in progress should not be treated as a completed season. Define clear training, validation, and test cut-off dates.

## 5. Algorithms to compare

Start with simple baselines, then expand:

- Most-frequent-class baseline
- Home-advantage baseline
- Logistic Regression
- K-Nearest Neighbours
- Support Vector Machine
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost (add dependency only when ready)
- Voting ensemble
- Stacking ensemble

An ensemble is not automatically better. Compare every candidate on the same time-based splits.

## 6. Evaluation strategy

Football data is time-ordered. Do not randomly shuffle historical matches into training and testing sets.

Use chronological holdouts or walk-forward validation. For example, train on earlier seasons, validate on a later season, and reserve the newest completed season for final testing.

Useful metrics:
- Accuracy
- Per-class precision, recall, and F1
- Macro and weighted F1
- Confusion matrix
- Multiclass log loss
- Multiclass ROC-AUC when appropriate
- Probability calibration

Log loss and calibration matter because the season simulator consumes probabilities.

## 7. Data leakage rules

Only use information available before kick-off for a pre-match prediction.

Examples:
- Full-time shots, corners, cards, and goals from the match being predicted are **not** valid pre-match features.
- Rolling statistics must be shifted so that the current match is excluded.
- Elo must be calculated from matches completed before the fixture.
- Fit imputers, scalers, encoders, and feature-selection steps on training data only.
- Stacking must use out-of-fold or time-respecting predictions.

## 8. Directory guide

- `data/raw/`: untouched downloaded files from source repositories.
- `data/processed/`: normalised match tables and engineered features.
- `notebooks/`: data inspection, EDA, feature experiments, model comparisons.
- `scripts/data_processing/`: loading, validation, cleaning, and season parsing.
- `scripts/feature_engineering/`: Elo, rolling form, team strength, and match features.
- `scripts/models/`: one folder per algorithm.
- `scripts/evaluation/`: metrics, plots, validation splits, and calibration.
- `scripts/simulation/`: league table calculation and Monte Carlo simulation.
- `models/`: fitted model artefacts.
- `visualizations/`: exported plots.
- `reports/`: experiment summaries and decisions.

## 9. Suggested first milestones

1. Inspect OpenFootball's repository and licence.
2. Select a small number of seasons and download the raw files.
3. Record provenance and inspect the files in a notebook.
4. Build a consistent match-level table.
5. Validate dates, teams, scores, duplicates, and missing values.
6. Create a simple Elo implementation and test it on historical matches.
7. Build leakage-safe rolling features.
8. Establish baseline models and chronological evaluation.
9. Compare the 5-, 8–10-, and 15–20-season windows.
10. Add richer squad/player features only when their data quality and licensing are understood.
11. Build the Monte Carlo season simulator.

## 10. Scope for the first version

No API, frontend, database, or deployment is required initially. Concentrate on Python scripts and Jupyter notebooks. Make each experiment understandable and reproducible before expanding the system.
