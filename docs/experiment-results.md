# Verified ML Experiment Results

## Protocol

- Fixed random seed: `42`.
- Supervised tasks: 80/20 train/test split. Classification is stratified.
- Imputation, outlier clipping, scaling, and feature selection are fitted on training data
  only; the held-out test data is transformed by the fitted transformer.
- Dataset records: Wine Quality (red and white) 6,497 rows, Breast Cancer Wisconsin 569 rows,
  Iris 150 rows. The target is excluded from all predictor columns.
- K-Means is fitted on 120 Iris training rows and evaluated using predictions on the 30-row
  held-out partition. The Iris species label is not used to fit or choose the clusters.
- No hyperparameter search was enabled for these baseline experiments.

## Regression — Wine Quality

| Estimator | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 0.563710 | 0.539557 | 0.734545 | 0.269434 |
| Decision Tree Regressor | 0.510000 | 0.739231 | 0.859785 | -0.000926 |
| Random Forest Regressor | **0.438185** | **0.372156** | **0.610046** | **0.496097** |
| MLP Regressor | 0.539034 | 0.477953 | 0.691342 | 0.352847 |

Random Forest had the strongest held-out R² and lowest MSE among the tested regression
estimators. The MLP used 125 epochs, reached training loss `0.220381`, and had best internal
validation score `0.395379`. A serialized/reloaded MLP produced identical predictions on the
checked test rows.

## Classification — Breast Cancer Wisconsin

| Estimator | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.982456** | **0.982456** | **0.982456** | **0.982456** | 0.995701 |
| KNN | 0.947368 | 0.947368 | 0.947368 | 0.947368 | 0.990079 |
| Decision Tree | 0.912281 | 0.916072 | 0.912281 | 0.913021 | 0.915675 |
| Random Forest | 0.956140 | 0.956073 | 0.956140 | 0.956027 | 0.994213 |
| SVM | **0.982456** | **0.982456** | **0.982456** | **0.982456** | **0.996362** |
| Naive Bayes | 0.929825 | 0.929825 | 0.929825 | 0.929825 | 0.987434 |
| MLP Classifier | 0.938596 | 0.938435 | 0.938596 | 0.938438 | 0.994048 |

The MLP Classifier used 36 epochs, training loss `0.080334`, and best internal validation
score `1.000000`. Its held-out accuracy is reported separately from the internal validation
score. Model save/load prediction equivalence was checked.

## Clustering — Iris

K-Means (`k=3`, seed `42`) was fit on the 120-row training partition. On the 30 held-out rows,
the silhouette score was `0.462088`. The model's training inertia was `112.133101`; held-out
cluster assignments had sizes 7, 10, and 13. Cluster IDs are arbitrary and are not species
labels.

## Interpretation and limits

The metrics are measurements from one fixed split and are not a statistical guarantee.
Decision-tree regression is weaker than the baselines on this split. The MLP models train and
validate, but are not the best classifier or regression model in this experiment. Silhouette
measures geometric separation, not agreement with Iris species.
