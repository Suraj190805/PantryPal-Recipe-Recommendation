"""Tests for the ML model architecture, calibration, and Grad-CAM."""

from __future__ import annotations

import numpy as np
import torch

import config
from ml.model import IngredientClassifier, OTHER_CLASS_NAME
from ml.train import GradCAM, compute_ece, coverage_accuracy_curve


def test_model_instantiation_mobilenet_and_efficientnet():
    m1 = IngredientClassifier(backbone="mobilenet_v2", pretrained=False)
    m2 = IngredientClassifier(backbone="efficientnet_b0", pretrained=False)

    assert m1.num_classes == len(config.INGREDIENT_CLASSES) + 1
    assert m1.all_classes[-1] == OTHER_CLASS_NAME

    x = torch.randn(2, 3, 224, 224)
    out1 = m1(x)
    out2 = m2(x)
    assert out1.shape == (2, m1.num_classes)
    assert out2.shape == (2, m2.num_classes)


def test_model_predict_output_format():
    model = IngredientClassifier(backbone="mobilenet_v2", pretrained=False)
    x = torch.randn(1, 3, 224, 224)
    preds = model.predict(x, threshold_override=0.0, top_k=3)

    assert len(preds) == 3
    for p in preds:
        assert p["ingredient"] in config.INGREDIENT_CLASSES
        assert 0.0 <= p["confidence"] <= 1.0
        assert p["confidence_label"] in {"High", "Medium", "Low"}


def test_temperature_scaling_and_ece():
    model = IngredientClassifier(backbone="mobilenet_v2", pretrained=False, temperature=2.0)
    assert abs(float(model.temperature.item()) - 2.0) < 1e-4

    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    targets = np.array([[1.0, 0.0], [0.0, 1.0]])
    ece = compute_ece(probs, targets, n_bins=5)
    assert 0.0 <= ece <= 1.0

    curve = coverage_accuracy_curve(probs, targets, thresholds=[0.5, 0.85])
    assert len(curve) == 2
    assert curve[0]["coverage"] == 1.0
    assert curve[0]["accuracy"] == 1.0


def test_gradcam_heatmap_shape():
    model = IngredientClassifier(backbone="mobilenet_v2", pretrained=False)
    cam = GradCAM(model)
    try:
        x = torch.randn(1, 3, 224, 224)
        heatmap = cam.generate(x, class_idx=0)
        assert heatmap.shape == (224, 224)
        assert float(heatmap.min()) >= 0.0
        assert float(heatmap.max()) <= 1.0 + 1e-6
    finally:
        cam.close()
