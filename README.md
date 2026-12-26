# Gideon ML Lab

A practical machine-learning workspace for learning, experimenting, comparing models, and building useful prediction systems.

## Projects

| Project | Focus | Initial learning objective |
|---|---|---|
| `01_EPL_Predictor` | Football analytics | Predict Premier League match outcomes and simulate season outcomes |
| `02_HealthML` | Health-risk classification | Explore carefully scoped health-related classification tasks using suitable public datasets |
| `03_ShopML` | E-commerce recommendations | Build and evaluate recommendation approaches using customer/product interaction data |

## Working principles

1. Inspect the data before modelling: check provenance, licensing, schema, missingness, and duplicates.
2. Keep experiments reproducible with notebooks for exploration and scripts for repeatable runs.
3. Prevent data leakage by restricting features to information available at prediction time.
4. Compare complex models against simple domain baselines.
5. Evaluate with task-appropriate metrics and honest validation splits.
6. Keep each project independent with its own README, virtual environment, data, models, charts, and reports.

## Visual and editorial standards

All projects (`01_EPL_Predictor`, `02_HealthML`, `03_ShopML`) follow a shared publication standard:

- Use the shared editorial palette (`#1E3A5F` deep navy, `#B83A2D` muted crimson, `#2A6F68` slate teal, `#B7791F` warm ochre, `#64748B` stone gray) with `#E2E8F0` hairline gridlines. Avoid high-saturation default palettes.
- Do not use em dashes, decorative emojis, Unicode directional arrows, or raw Markdown backticks in chart titles, axis labels, CLI banners, or generated reports.
- Label chart axes with plain domain terms instead of raw `snake_case` column names.
- Merge sparse tail bins on calibration plots and keep legends clear of plotted data.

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
