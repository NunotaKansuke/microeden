"""Public API for the microeden microlensing toolkit."""

from .contracts import LightCurveExample, PreprocessingConfig
from .image import ImageExample
from .image_training import ImageTrainingConfig
from .tasks import ClassificationGroup, TaskSpec, load_task_spec
from .toolkit import (
    ClassifierArtifact,
    LabeledImage,
    LabeledLightCurve,
    LightCurveModel,
    MicroEdenToolkit,
    TrainedClassifier,
    default_image_training_config,
    default_light_curve_training_config,
    fit_image_classifier,
    fit_light_curve_classifier,
    load_classifier,
)
from .training import TrainingConfig

__version__ = "0.1.0a0"

__all__ = [
    "ClassifierArtifact",
    "ClassificationGroup",
    "ImageExample",
    "ImageTrainingConfig",
    "LabeledImage",
    "LabeledLightCurve",
    "LightCurveExample",
    "LightCurveModel",
    "MicroEdenToolkit",
    "PreprocessingConfig",
    "TaskSpec",
    "TrainingConfig",
    "TrainedClassifier",
    "fit_image_classifier",
    "fit_light_curve_classifier",
    "load_classifier",
    "load_task_spec",
    "default_image_training_config",
    "default_light_curve_training_config",
]
