"""
PantryPal — ML Package
======================

Provides image validation/preprocessing, multi-label ingredient
classification (MobileNetV2 / EfficientNet-B0 with temperature scaling),
training/calibration/Grad-CAM/ONNX utilities, and runtime inference
with automatic deterministic mock fallback when no trained weights exist.
"""

from ml.inference import IngredientPredictor
from ml.model import IngredientClassifier
from ml.preprocessing import (
    detect_image_format,
    preprocess_image,
    preprocess_pil_image,
    validate_image,
)

__all__ = [
    "IngredientClassifier",
    "IngredientPredictor",
    "detect_image_format",
    "preprocess_image",
    "preprocess_pil_image",
    "validate_image",
]
