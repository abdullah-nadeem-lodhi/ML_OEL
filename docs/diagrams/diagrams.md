# System Diagrams

## Object-oriented class diagram

```mermaid
classDiagram
    class MLPipeline {
      +run_wine_quality_pipeline()
      +run_breast_cancer_pipeline()
      +run_iris_pipeline()
      +predict()
      +save_pipeline()
      +load_pipeline()
    }
    class DataHandler {
      +load_wine_quality()
      +load_breast_cancer()
      +load_iris()
      +split_dataset()
      +load_custom_csv()
    }
    class FeatureEngineer {
      +fit()
      +transform()
      +fit_transform()
      +save()
      +load()
    }
    class ModelTrainer {
      +initialize_model()
      +train()
      +tune_hyperparameters()
      +predict()
      +evaluate_regression()
      +evaluate_classification()
      +evaluate_clustering()
      +save_model()
      +load_model()
    }
    class Evaluator {
      +evaluate_regression()
      +evaluate_classification()
      +compare_regression_models()
      +compare_classification_models()
      +compare_clustering_models()
      +generate_report()
    }
    class Visualizer {
      +plot_distributions()
      +plot_correlation_heatmap()
      +plot_confusion_matrix()
      +plot_clusters()
    }
    MLPipeline *-- DataHandler
    MLPipeline *-- FeatureEngineer
    MLPipeline *-- ModelTrainer
    MLPipeline *-- Evaluator
    MLPipeline *-- Visualizer
```

## Use-case diagram

```mermaid
flowchart LR
    user([Student / Analyst])
    user --> U1[Browse predefined datasets]
    user --> U2[Upload and inspect CSV]
    user --> U3[Configure preprocessing]
    user --> U4[Select algorithms and train]
    user --> U5[Compare and evaluate models]
    user --> U6[Predict from feature rows]
    user --> U7[Export models and reports]
    U1 --> api[(FastAPI)]
    U2 --> api
    U3 --> api
    U4 --> api
    U5 --> api
    U6 --> api
    U7 --> api
```

## Training sequence

```mermaid
sequenceDiagram
    actor Analyst
    participant UI as Frontend
    participant API as FastAPI
    participant FE as FeatureEngineer
    participant Trainer as ModelTrainer
    participant Store as Artifact store
    Analyst->>UI: Select dataset, target, settings, models
    UI->>API: POST /preprocess
    API->>FE: Fit on training partition
    FE-->>API: Transform train and test partitions
    API->>Store: Save fitted transformer and split state
    UI->>API: POST /train
    API->>Trainer: Fit selected algorithms
    Trainer-->>API: Metrics and MLP loss/validation history
    API->>Store: Save estimators and comparison/report
    API-->>UI: Best model, metrics, training history
    UI-->>Analyst: Render results and export controls
```

## ML workflow and leakage boundaries

```mermaid
flowchart TD
    raw[Raw dataset] --> validate[Validate schema and target]
    validate --> split[Train/test split]
    split --> fit[Fit imputer, clipping, encoder, scaler on train only]
    fit --> trainx[Transform train features]
    fit --> testx[Transform held-out test features]
    trainx --> model[Train selected model]
    model --> pred[Predict held-out test rows]
    testx --> pred
    pred --> eval[Task metrics and comparison]
    eval --> artifacts[Persist model, transformer, report]
    artifacts --> serving[Transform new rows then predict]
```
