# Gideon ML Lab

A practical machine-learning workspace for learning, experimenting, comparing models, and building useful prediction systems.

## Projects

| Project | Focus | Initial learning objective |
|---|---|---|
| `01_EPL_Predictor` | Football analytics | Predict Premier League match outcomes and simulate season outcomes |
| `02_HealthML` | Health-risk classification | Explore carefully scoped health-related classification tasks using suitable public datasets |
| `03_ShopML` | E-commerce recommendations | Build and evaluate recommendation approaches using customer/product interaction data |

## Working principles

1. **Understand the data before modelling.** Inspect provenance, licensing, schema, missing values, duplicates, and potential bias.
2. **Create reproducible experiments.** Keep notebooks for exploration and scripts for reusable workflows.
3. **Prevent data leakage.** Features must only use information that would genuinely have been available at prediction time.
4. **Establish baselines.** Compare more complex models against simple, meaningful baselines.
5. **Evaluate honestly.** Use metrics suited to the task, appropriate validation strategies, and clear experiment notes.
6. **Keep projects independent.** Each project has its own README, data folders, scripts, notebooks, models, visualizations, and reports.

## Suggested environment

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for Python and dependency management
- JupyterLab or Jupyter Notebook
- NumPy, Pandas, Matplotlib, scikit-learn, and Joblib
- Add specialized libraries only when a project needs them

Create a virtual environment in the project you want to work on. For example:

```bash
cd 01_EPL_Predictor
uv venv
uv pip install -r requirements.txt
```

Run tools in that environment with `uv run`, for example:

```bash
uv run jupyter lab
```

Repeat these commands from `02_HealthML` or `03_ShopML` to create an independent environment for another project. Keep each project's dependencies in its `requirements.txt` and install them with `uv pip install -r requirements.txt`.

## Folder conventions

- `data/raw/`: original downloaded data; do not edit these files.
- `data/processed/`: cleaned, transformed, or feature-engineered data.
- `notebooks/`: exploratory work, visual explanations, and experiments.
- `scripts/`: reusable Python modules and command-line workflows.
- `models/`: saved model artefacts. Do not commit large or sensitive artefacts without considering repository policy.
- `visualizations/`: exported charts.
- `reports/`: experiment summaries, findings, and decisions.

## Important data and ethics note

Only use datasets whose licences and terms permit the intended research and use. Keep source links, download dates, licence notes, and transformation steps documented. HealthML must not be treated as a diagnostic or clinical decision system. All projects are educational until separately validated for real-world use.
