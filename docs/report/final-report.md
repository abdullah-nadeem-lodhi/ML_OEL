# ML Predictive Analytics — Technical Report

## Abstract

This project implements an object-oriented predictive analytics workflow for regression,
classification, and unsupervised clustering. It combines dataset validation, leakage-aware
preprocessing, classical estimators, genuine multilayer perceptron neural networks, evaluation,
visualization, artifact persistence, a FastAPI service, and a browser frontend.

## Requirements and scope

The workspace did not contain an assignment PDF at the time of this execution. Therefore,
this report does not claim to reproduce course-specific rubric requirements. The delivered
scope follows the explicit project request and the requirements evidenced by the repository:
Wine Quality regression, Breast Cancer classification, Iris clustering, custom CSV workflows,
model persistence, API and UI workflows, tests, and deployment documentation. No notebook was
required by any available assignment source, so no notebook is represented as required.

## Architecture and OOP strategy

`DataHandler` owns dataset acquisition, validation, metadata, and splitting. `FeatureEngineer`
encapsulates the fitted transformation pipeline. `ModelTrainer` owns estimator selection,
training, evaluation helpers, and model persistence. `Evaluator` ranks models and writes
reports; `Visualizer` creates EDA and evaluation graphics. `MLPipeline` coordinates these
classes for the predefined dataset experiments. `api/main.py` exposes the custom and
predefined workflows; the static frontend communicates with these routes using same-origin
JSON and multipart requests.

The architecture uses composition: the pipeline owns the component instances and delegates
their single responsibilities rather than duplicating their logic. Scikit-learn estimators
and transformers provide the model and preprocessing interfaces; the project classes wrap
their lifecycle and domain-specific error handling. The class, use-case, sequence, and
workflow diagrams are in [diagrams.md](../diagrams/diagrams.md).

## Method and leakage prevention

For supervised tasks, rows are split before preprocessing. Numeric median imputation,
categorical mode imputation, clipping bounds, encoding, scaling, and optional feature
selection are fitted only from training data. The held-out test data is passed through the
fitted transformation and used for final metrics. The API persists preprocessing state with
the exact split so evaluation and custom prediction use the matching estimator and
transformer. The Iris clustering experiment excludes species labels from feature fitting and
uses the label-free silhouette score.

## Neural-network implementation

The neural network is scikit-learn's `MLPRegressor` or `MLPClassifier`, with a genuine
fully-connected hidden layer, ReLU activation, Adam optimization, and early stopping from an
internal 10% validation split. The trainer retains the estimator's training `loss_curve_` and
validation scores; the API returns these values and the UI plots the loss curve. An actual
save/reload check reproduced predictions for both MLP tasks. See the exact measured epoch,
loss, validation, and held-out metrics in [experiment-results.md](../experiment-results.md).

## Results

With random state 42 and an 80/20 split, the Random Forest regressor achieved Wine Quality
R² `0.496097`; Logistic Regression and SVM achieved Breast Cancer accuracy/F1 `0.982456`;
and K-Means obtained held-out Iris silhouette `0.462088`. Full results for all supported
classification and regression estimators are in [experiment-results.md](../experiment-results.md).

## API, exception handling, and verification

FastAPI routes validate dataset and model identifiers, request task types, columns, file size,
class/sample constraints, and algorithm compatibility. Expected invalid inputs return 4xx
responses; unexpected failures are logged. Project-specific exception types are defined in
`src/exceptions.py` for data, preprocessing, model, evaluation, visualization, persistence,
pipeline, and API error categories.

The pytest suite includes unit tests for data handling, preprocessing, training, evaluation,
and pipeline coordination, plus API tests that exercise upload/preview, EDA, preprocessing,
training, comparison, evaluation, prediction, artifact downloads, and invalid requests.
The exact final test count and run output are documented in [testing.md](../testing.md).

## Refactoring and engineering decisions

The audit corrected frontend-to-API field naming, algorithm names, missing navigation/data
containers, inaccessible EDA controls, and placeholder visualization loading. EDA and
comparison exports now use real generated files and metrics. API preprocessing prevents
target leakage through selected/excluded feature columns. Clustering scores now predict
labels for the evaluation rows. MLP training records validation and loss history; API
startup no longer suppresses a corrupt persisted pipeline behind a silent retraining
fallback. The changes preserve the existing vanilla frontend and Python package layout.

## Limitations

Reported scores are from one fixed split, not repeated cross-validation or external
validation. Uploaded data and model artifacts are local filesystem state, so production
requires persistent volumes. No cloud credentials or live deployment target were available;
deployment status and the remaining manual step are documented in [deployment.md](../deployment.md).
