import microeden


def test_package_version_is_available():
    assert microeden.__version__ == "0.1.0a0"


def test_supported_public_api_is_importable():
    expected = {
        "ClassificationGroup",
        "ImageExample",
        "ImageTrainingConfig",
        "LabeledImage",
        "LabeledLightCurve",
        "LightCurveExample",
        "MicroEdenToolkit",
        "PreprocessingConfig",
        "TaskSpec",
        "TrainingConfig",
        "load_classifier",
        "load_task_spec",
    }
    assert expected.issubset(set(microeden.__all__))
    assert all(hasattr(microeden, name) for name in expected)
