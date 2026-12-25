# Changelog

## 0.1.0

First release: XGBoost 3.5 in TypeScript.

- Training with the `hist`, `approx` and `exact` tree methods, DART, linear models, random forests and
  trees with vector leaves
- All objectives and metrics for regression, classification, ranking and survival analysis
- `QuantileDMatrix` for the bins of large tables, also read in batches from files or databases
- Categorical features, missing values, monotone and interaction constraints
- `train`, `cv`, callbacks and estimators with `fit` and `predict`, also asynchronous
- SHAP values, interaction values, feature importance, text, JSON and Graphviz dumps
- Model files in JSON and UBJSON, shared with XGBoost in every other language
- Several threads for training, metrics, predictions and SHAP values in Node and Bun, with the same results for every number
