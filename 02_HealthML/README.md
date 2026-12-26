# 02 — HealthML

## 1. Project overview

HealthML is a learning project for exploring machine-learning classification on carefully selected, publicly available health-related datasets.

The broad goal is to understand how data can be used to estimate the presence of a defined risk category or outcome. Each dataset and prediction task must be specified precisely; "health risk" is not one universal target.

This is an educational research project, **not a medical device, diagnostic system, treatment recommender, or substitute for a qualified healthcare professional.**

## 2. Possible learning modules

Treat these as separate experiments, not one model that predicts every health condition:

- Binary classification on a clearly defined public dataset.
- Multiclass classification where the labels and class definitions are documented.
- Risk-factor exploration and feature relationships.
- Model interpretability and error analysis.
- Comparison of baseline models with tree-based and linear approaches.

Choose a specific dataset and target only after reviewing its documentation, provenance, licence, population, and limitations.

## 3. Data requirements

For every dataset, document:
- Original publisher and source URL.
- Licence and permitted use.
- Population represented and collection period.
- Meaning and units of every feature.
- Definition of the target label.
- Missing-data handling and known limitations.
- Whether the data is anonymised and whether it contains sensitive information.

Prefer reputable public research repositories and official public-health sources. Do not upload identifiable patient information or private medical records into this project.

## 4. Candidate modelling methods

Depending on the selected task:
- Majority-class baseline
- Logistic Regression
- K-Nearest Neighbours
- Support Vector Machine
- Decision Tree
- Random Forest
- Gradient Boosting
- Carefully evaluated ensembles

Use stratified splits where appropriate, but also consider temporal or external validation when the dataset has time or site structure.

## 5. Evaluation

Accuracy alone can be misleading, especially when classes are imbalanced.

Consider:
- Sensitivity/recall
- Specificity
- Precision
- F1 score
- Confusion matrix
- ROC-AUC and precision-recall AUC where appropriate
- Calibration and decision-threshold analysis

Explain false positives and false negatives in the context of the specific task. Do not present model scores as evidence of clinical usefulness.

## 6. Responsible-use checklist

- Do not claim that a model diagnoses a person.
- Do not recommend medication or treatment based on model output.
- Do not infer that correlations are causal.
- Investigate dataset bias and performance across relevant subgroups when the data supports it and doing so is ethical.
- Protect sensitive data and follow the dataset's licence and applicable rules.
- Clearly state that results are educational and require independent clinical validation before any real-world use.

## 7. Directory guide

- `data/raw/`: original, permitted public datasets.
- `data/processed/`: cleaned and transformed research data.
- `notebooks/`: data understanding, visualisation, and experiments.
- `scripts/data_processing/`: validation and cleaning.
- `scripts/feature_engineering/`: documented feature transformations.
- `scripts/models/`: model implementations and training workflows.
- `scripts/evaluation/`: metrics, calibration, and error analysis.
- `models/`: saved experimental artefacts.
- `visualizations/`: charts.
- `reports/`: experiment notes, limitations, and conclusions.

## 8. First milestones

1. Select one well-documented public dataset(s).
2. Read its data dictionary and licence.
3. Define one narrow prediction target.
4. Perform EDA and check missingness, class balance, and possible leakage.
5. Establish a baseline.
6. Train and evaluate a small set of models.
7. Write a limitations section before drawing conclusions.
