"""Custom exceptions for the ML Predictive Analytics project."""


class MLProjectError(Exception):
    """Base exception for all ML project errors."""
    pass


class DatasetError(MLProjectError):
    """Raised when dataset operations fail."""
    pass


class DatasetNotFoundError(DatasetError):
    """Raised when a dataset file is not found."""
    pass


class InvalidFileFormatError(DatasetError):
    """Raised when a dataset file has an invalid format."""
    pass


class MissingColumnError(DatasetError):
    """Raised when required columns are missing from dataset."""
    pass


class InvalidDataTypeError(DatasetError):
    """Raised when data types don't match expectations."""
    pass


class InvalidTargetError(DatasetError):
    """Raised when target variable is invalid or missing."""
    pass


class EmptyDatasetError(DatasetError):
    """Raised when dataset is empty."""
    pass


class PreprocessingError(MLProjectError):
    """Raised when preprocessing operations fail."""
    pass


class ScalingError(PreprocessingError):
    """Raised when feature scaling fails."""
    pass


class EncodingError(PreprocessingError):
    """Raised when categorical encoding fails."""
    pass


class FeatureSelectionError(PreprocessingError):
    """Raised when feature selection fails."""
    pass


class DataLeakageError(PreprocessingError):
    """Raised when data leakage is detected."""
    pass


class ModelError(MLProjectError):
    """Raised when model operations fail."""
    pass


class ModelTrainingError(ModelError):
    """Raised when model training fails."""
    pass


class ModelPredictionError(ModelError):
    """Raised when model prediction fails."""
    pass


class ModelNotFoundError(ModelError):
    """Raised when a trained model is not found."""
    pass


class HyperparameterError(ModelError):
    """Raised when hyperparameter tuning fails."""
    pass


class EvaluationError(MLProjectError):
    """Raised when model evaluation fails."""
    pass


class MetricCalculationError(EvaluationError):
    """Raised when metric calculation fails."""
    pass


class VisualizationError(MLProjectError):
    """Raised when visualization generation fails."""
    pass


class SerializationError(MLProjectError):
    """Raised when model serialization/deserialization fails."""
    pass


class ModelSaveError(SerializationError):
    """Raised when saving a model fails."""
    pass


class ModelLoadError(SerializationError):
    """Raised when loading a model fails."""
    pass


class PipelineError(MLProjectError):
    """Raised when pipeline execution fails."""
    pass


class ConfigurationError(MLProjectError):
    """Raised when configuration is invalid."""
    pass


class APIError(MLProjectError):
    """Raised when API operations fail."""
    pass


class ValidationError(APIError):
    """Raised when input validation fails."""
    pass