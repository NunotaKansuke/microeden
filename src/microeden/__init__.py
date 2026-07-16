"""Machine-learning tools for microlensing discovery and classification."""

from .toolkit import (
    ClassifierArtifact,
    LabeledImage,
    LabeledLightCurve,
    MicroEdenToolkit,
    TrainedClassifier,
    default_image_training_config,
    default_light_curve_training_config,
    fit_image_classifier,
    fit_light_curve_classifier,
    load_classifier,
)

__version__ = "0.1.0a0"

__all__ = [
    "ClassifierArtifact",
    "LabeledImage",
    "LabeledLightCurve",
    "MicroEdenToolkit",
    "TrainedClassifier",
    "fit_image_classifier",
    "fit_light_curve_classifier",
    "load_classifier",
    "default_image_training_config",
    "default_light_curve_training_config",
]
