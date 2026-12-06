"""ML Predictive Analytics Package."""

from .data_handler import DataHandler, DatasetInfo
from .feature_engineer import FeatureEngineer, FeatureEngineerConfig
from .model_trainer import ModelTrainer, ModelConfig
from .evaluator import Evaluator, RegressionMetrics, ClassificationMetrics, ClusteringMetrics
from .visualizer import Visualizer
from .ml_pipeline import MLPipeline, PipelineConfig, PipelineResults
from .exceptions import (
    MLProjectError, DatasetError, DatasetNotFoundError, InvalidFileFormatError,
    MissingColumnError, InvalidDataTypeError, InvalidTargetError, EmptyDatasetError,
    PreprocessingError, ScalingError, EncodingError, FeatureSelectionError, DataLeakageError,
    ModelError, ModelTrainingError, ModelPredictionError, ModelNotFoundError, HyperparameterError,
    EvaluationError, MetricCalculationError, VisualizationError, SerializationError,
    ModelSaveError, ModelLoadError, PipelineError, ConfigurationError, APIError, ValidationError
)

__version__ = "1.0.0"
__author__ = "ML Predictive Analytics Team"

__all__ = [
    "DataHandler", "DatasetInfo",
    "FeatureEngineer", "FeatureEngineerConfig",
    "ModelTrainer", "ModelConfig",
    "Evaluator", "RegressionMetrics", "ClassificationMetrics", "ClusteringMetrics",
    "Visualizer",
    "MLPipeline", "PipelineConfig", "PipelineResults",
    "MLProjectError", "DatasetError", "DatasetNotFoundError", "InvalidFileFormatError",
    "MissingColumnError", "InvalidDataTypeError", "InvalidTargetError", "EmptyDatasetError",
    "PreprocessingError", "ScalingError", "EncodingError", "FeatureSelectionError", "DataLeakageError",
    "ModelError", "ModelTrainingError", "ModelPredictionError", "ModelNotFoundError", "HyperparameterError",
    "EvaluationError", "MetricCalculationError", "VisualizationError", "SerializationError",
    "ModelSaveError", "ModelLoadError", "PipelineError", "ConfigurationError", "APIError", "ValidationError",
]