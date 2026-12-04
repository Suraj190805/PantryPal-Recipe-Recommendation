"""
PantryPal — Runtime Ingredient Inference Engine
===============================================

Supports four inference backends in priority order:
1. ONNX Runtime (``models/ingredient_classifier.onnx``) for trained CPU serving
2. PyTorch checkpoint (``.pt`` / ``.pth``) for trained checkpoints
3. Zero-Shot CLIP (``ViT-B-32`` + OpenCV region proposals) for real-world
   multi-ingredient recognition when custom weights are not yet trained
4. Deterministic Mock Mode fallback for offline/unit-test execution
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

import config
from ml.model import IngredientClassifier, OTHER_CLASS_NAME
from ml.preprocessing import load_clean_pil_image, pil_to_tensor, preprocess_pil_image

try:
    import onnxruntime as ort

    ONNX_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - optional runtime dependency
    ort = None  # type: ignore[assignment]
    ONNX_AVAILABLE = False

try:
    import cv2

    CV2_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - optional runtime dependency
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False

try:
    _CLIP_CACHE_DIR = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K"
    )
    if _CLIP_CACHE_DIR.exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import open_clip

    OPEN_CLIP_AVAILABLE: bool = True
except ImportError:  # pragma: no cover - optional runtime dependency
    open_clip = None  # type: ignore[assignment]
    OPEN_CLIP_AVAILABLE = False

logger = logging.getLogger(__name__)


# Descriptive prompt ensembles for zero-shot CLIP ingredient recognition
_CLIP_PROMPTS: dict[str, list[str]] = {
    "onion": [
        "a photo of a red onion or purple onion",
        "a photo of raw yellow or white onions",
        "whole onion bulbs",
    ],
    "tomato": [
        "a photo of fresh red tomatoes",
        "a ripe red tomato",
    ],
    "potato": [
        "a photo of raw brown potatoes",
        "a fresh potato tuber",
    ],
    "green_chilli": [
        "a photo of fresh green chili peppers",
        "green chillies or jalapeno peppers",
    ],
    "ginger": [
        "a photo of fresh ginger root",
        "raw ginger rhizome",
    ],
    "garlic": [
        "a photo of a white garlic bulb",
        "fresh garlic cloves",
    ],
    "coriander": [
        "a photo of fresh coriander cilantro leaves",
        "a bunch of fresh cilantro or coriander stems",
        "fresh green herbs or parsley leaves",
    ],
    "brinjal": [
        "a photo of a purple eggplant brinjal",
        "fresh aubergine vegetable",
    ],
    "okra": [
        "a photo of green okra pods bhindi",
        "fresh ladyfinger vegetable",
    ],
    "paneer": [
        "a photo of white paneer cubes",
        "cubed indian cottage cheese block",
    ],
    "egg": [
        "a photo of whole chicken eggs",
        "raw brown or white eggs",
    ],
    "rice": [
        "a photo of uncooked white rice grains",
        "a bowl of basmati rice",
    ],
    "bread": [
        "a photo of sliced bread loaf",
        "toast bread or sandwich bread",
    ],
    "bell_pepper": [
        "a photo of a red, orange, or yellow bell pepper",
        "a fresh sweet capsicum pepper",
    ],
    "banana": [
        "a photo of yellow bananas",
        "a ripe banana",
    ],
    "lemon": [
        "a photo of a fresh yellow lemon",
        "sliced or whole citrus lemon",
    ],
    "carrot": [
        "a photo of fresh orange carrots",
        "raw carrot vegetable",
    ],
    "cucumber": [
        "a photo of a fresh green cucumber",
        "sliced or whole cucumber",
    ],
    "spinach": [
        "a photo of fresh spinach leaves",
        "dark green leafy spinach",
    ],
    "mushroom": [
        "a photo of fresh button mushrooms",
        "raw mushrooms",
    ],
    "cauliflower": [
        "a photo of fresh white cauliflower head",
        "raw cauliflower florets",
    ],
    "cabbage": [
        "a photo of green or purple cabbage",
        "whole fresh cabbage head",
    ],
    "peas": [
        "a photo of fresh green peas or pea pods",
        "shelled green peas",
    ],
    "corn": [
        "a photo of yellow sweet corn on the cob",
        "yellow sweet corn kernels",
    ],
    "broccoli": [
        "a photo of fresh green broccoli",
        "broccoli florets",
    ],
    "beetroot": [
        "a photo of deep red beetroot",
        "fresh raw beets",
    ],
    "radish": [
        "a photo of fresh white or red radishes",
        "daikon radish or mooli",
    ],
    "pumpkin": [
        "a photo of orange pumpkin or squash",
        "cut pumpkin wedges",
    ],
    "bitter_gourd": [
        "a photo of green bumpy bitter gourd karela",
        "bitter melon vegetable",
    ],
    "bottle_gourd": [
        "a photo of pale green elongated bottle gourd lauki",
        "calabash gourd vegetable",
    ],
    "sweet_potato": [
        "a photo of orange or purple sweet potatoes",
        "raw sweet potato tubers",
    ],
    "coconut": [
        "a photo of brown coconut or white coconut halves",
        "fresh grated or halved coconut",
    ],
    "apple": [
        "a photo of fresh red or green apples",
        "whole crisp apple fruit",
    ],
    "mango": [
        "a photo of ripe yellow or orange mangoes",
        "whole mango fruit",
    ],
    "avocado": [
        "a photo of ripe green avocado",
        "halved avocado with pit",
    ],
    "chickpeas": [
        "a photo of dry or cooked chickpeas chana",
        "a bowl of chickpeas or garbanzo beans",
    ],
    "lentils": [
        "a photo of dry red, yellow, or green lentils dal",
        "raw lentils in a bowl",
    ],
    "pasta": [
        "a photo of dry penne, spaghetti, or fusilli pasta",
        "uncooked pasta noodles",
    ],
    "chicken": [
        "a photo of raw chicken breast or chicken pieces",
        "fresh uncooked poultry meat",
    ],
    "oats": [
        "a photo of rolled oats or oatmeal flakes",
        "dry oat grains",
    ],
    "grapes": [
        "a photo of fresh green or red grapes",
        "a bunch of grapes",
    ],
    "kiwi": [
        "a photo of fresh brown kiwi fruit",
        "halved green kiwi fruit",
    ],
    "lettuce": [
        "a photo of fresh green lettuce leaves",
        "crisp lettuce head",
    ],
    "orange": [
        "a photo of fresh orange citrus fruit",
        "whole or sliced oranges",
    ],
    "pear": [
        "a photo of fresh green or yellow pears",
        "whole pear fruit",
    ],
    "pineapple": [
        "a photo of a whole fresh pineapple",
        "sliced yellow pineapple",
    ],
    "pomegranate": [
        "a photo of a red pomegranate fruit",
        "halved pomegranate with ruby seeds",
    ],
    "soy_beans": [
        "a photo of soy beans or edamame",
        "dry soybeans",
    ],
    "turnip": [
        "a photo of white and purple turnip vegetable",
        "fresh raw turnips",
    ],
    "watermelon": [
        "a photo of a fresh watermelon",
        "sliced red watermelon",
    ],
    OTHER_CLASS_NAME: [
        "an empty white or checkerboard background",
        "a blank table or kitchen counter surface",
        "black peppercorns or dried whole spice seeds",
        "a non-food object, bowl, plate, or text",
    ],
}


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _softmax_np(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -50.0, 50.0))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)


def extract_candidate_crops(pil_img: Any) -> list[Any]:
    """Generate multi-scale + foreground-object crops for multi-item photos."""
    w, h = pil_img.size
    crops: list[Any] = [pil_img]

    # Center 65% crop helps isolate a central subject against messy backgrounds
    crops.append(
        pil_img.crop((int(w * 0.175), int(h * 0.175), int(w * 0.825), int(h * 0.825)))
    )

    seen_boxes: list[tuple[int, int, int, int]] = [(0, 0, w, h)]

    # OpenCV contour / saturation foreground proposals isolate individual items cleanly
    # (medianBlur + HSV saturation handles both counter photos and checkerboard PNGs)
    if CV2_AVAILABLE and w >= 64 and h >= 64:
        rgb = np.asarray(pil_img)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        _, sat_mask = cv2.threshold(hsv[:, :, 1], 28, 255, cv2.THRESH_BINARY)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k_blur = max(5, (min(w, h) // 45) | 1)
        blurred = cv2.medianBlur(gray, min(k_blur, 11))
        edges = cv2.Canny(blurred, 30, 95)
        combined = cv2.bitwise_or(sat_mask, edges)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        img_area = float(w * h)
        candidates: list[tuple[int, tuple[int, int, int, int]]] = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < 0.008 * img_area or area > 0.72 * img_area:
                continue
            pad_x = int(bw * 0.12)
            pad_y = int(bh * 0.12)
            box = (
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(w, x + bw + pad_x),
                min(h, y + bh + pad_y),
            )
            candidates.append((area, box))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, box in candidates:
            if len(crops) >= 14:
                break
            if all(_box_iou(box, existing) < 0.60 for existing in seen_boxes):
                seen_boxes.append(box)
                crops.append(pil_img.crop(box))

    # Add 2x2 and 3x3 tiles so dense counter scenes without crisp edges are covered
    for grid in (2, 3):
        for r in range(grid):
            for c in range(grid):
                box = (
                    int(c * w / grid),
                    int(r * h / grid),
                    int((c + 1) * w / grid),
                    int((r + 1) * h / grid),
                )
                if all(_box_iou(box, existing) < 0.75 for existing in seen_boxes):
                    seen_boxes.append(box)
                    crops.append(pil_img.crop(box))

    return crops


class ZeroShotCLIPPredictor:
    """Zero-shot multi-region ingredient detector backed by OpenCLIP ViT-B-32."""

    def __init__(
        self,
        classes: list[str] | None = None,
        threshold: float = config.CONFIDENCE_THRESHOLD,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        logit_scale: float = 58.0,
    ) -> None:
        if not OPEN_CLIP_AVAILABLE:
            raise RuntimeError("open_clip is not installed")

        self.classes = list(classes or config.INGREDIENT_CLASSES)
        self.all_classes = [*self.classes, OTHER_CLASS_NAME]
        self.threshold = float(threshold)
        self.logit_scale = float(logit_scale)

        # Use local HuggingFace cache offline when already downloaded to avoid slow HEAD checks
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        hf_cache = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K"
        )
        if pretrained == "laion2b_s34b_b79k" and hf_cache.exists():
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        self.model.eval()
        tokenizer = open_clip.get_tokenizer(model_name)

        text_embeddings: list[torch.Tensor] = []
        with torch.inference_mode():
            for cls_name in self.all_classes:
                prompts = _CLIP_PROMPTS.get(
                    cls_name, [f"a photo of {cls_name.replace('_', ' ')}"]
                )
                tokens = tokenizer(prompts)
                emb = self.model.encode_text(tokens)
                emb = emb / emb.norm(dim=-1, keepdim=True)
                mean_emb = emb.mean(dim=0)
                mean_emb = mean_emb / mean_emb.norm()
                text_embeddings.append(mean_emb)
            self.text_matrix = torch.stack(text_embeddings, dim=0)  # (C, D)

    @torch.inference_mode()
    def score_crops(
        self,
        crops: list[Any],
        *,
        allowed_classes: set[str] | None = None,
    ) -> dict[str, float]:
        """Compute best per-class confidence across candidate image crops."""
        batch = torch.stack([self.preprocess(c) for c in crops])
        img_embs = self.model.encode_image(batch)
        img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)

        logits = (img_embs @ self.text_matrix.T) * self.logit_scale
        probs = torch.softmax(logits, dim=-1).cpu().numpy()  # (N_crops, C)

        other_idx = len(self.all_classes) - 1
        best_scores: dict[str, float] = {}

        for row in probs:
            top_idx = int(np.argmax(row))
            # Skip crops dominated by non-food / empty background / spices
            if top_idx == other_idx or float(row[other_idx]) >= 0.45:
                continue

            for idx, cls_name in enumerate(self.classes):
                if allowed_classes is not None and cls_name not in allowed_classes:
                    continue
                score = float(row[idx])
                if score > best_scores.get(cls_name, 0.0):
                    best_scores[cls_name] = score

        return best_scores

    @torch.inference_mode()
    def predict_from_pil(
        self,
        pil_img: Any,
        *,
        top_k: int = 8,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Detect ingredients across full image and candidate object regions."""
        eff_threshold = float(threshold if threshold is not None else self.threshold)
        crops = extract_candidate_crops(pil_img)
        best_scores = self.score_crops(crops)

        results: list[dict[str, Any]] = []
        for cls_name, score in best_scores.items():
            if score >= eff_threshold:
                results.append(
                    {
                        "ingredient": cls_name,
                        "confidence": round(score, 4),
                        "confidence_label": config.confidence_label(score),
                    }
                )

        results.sort(key=lambda item: item["confidence"], reverse=True)
        return results[:top_k]


class MockPredictor:
    """Deterministic demo predictor using image color cues + content hash.

    Used in offline test runs or when neither trained weights nor OpenCLIP
    are available.
    """

    def __init__(
        self,
        classes: list[str] | None = None,
        threshold: float = config.CONFIDENCE_THRESHOLD,
    ) -> None:
        self.classes = list(classes or config.INGREDIENT_CLASSES)
        self.threshold = threshold

    def predict_from_pil(
        self,
        pil_img: Any,
        *,
        top_k: int = 8,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Analyze RGB statistics & hash of a preprocessed 224x224 PIL image."""
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        mean_r, mean_g, mean_b = arr.mean(axis=(0, 1)).tolist()

        digest = hashlib.sha256(arr[::8, ::8].tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))

        candidates: list[str] = []
        if mean_g > mean_r + 0.05 and mean_g > mean_b:
            candidates.extend(["coriander", "green_chilli", "okra", "spinach", "cucumber"])
        elif mean_r > mean_g + 0.08 and mean_r > mean_b + 0.08:
            candidates.extend(["tomato", "onion", "carrot", "bell_pepper"])
        elif mean_r > 0.65 and mean_g > 0.60 and mean_b > 0.45:
            candidates.extend(["paneer", "garlic", "rice", "egg", "potato"])
        elif mean_r > 0.50 and mean_g > 0.45 and mean_b < 0.38:
            candidates.extend(["potato", "ginger", "banana", "lemon", "bread"])
        else:
            candidates.extend(["onion", "tomato", "potato", "garlic", "ginger"])

        remaining = [c for c in self.classes if c not in candidates]
        rng.shuffle(remaining)
        pool = candidates + remaining[:3]

        num_preds = int(rng.integers(2, 5))
        chosen = list(dict.fromkeys(pool[:num_preds]))

        eff_threshold = float(threshold if threshold is not None else self.threshold)
        results: list[dict[str, Any]] = []
        for idx, ing in enumerate(chosen):
            if idx == 0:
                score = float(rng.uniform(0.83, 0.96))
            elif idx == 1:
                score = float(rng.uniform(0.72, 0.88))
            else:
                score = float(rng.uniform(0.55, 0.78))

            if score >= eff_threshold or idx < 2:
                score = max(score, eff_threshold if idx < 2 else score)
                results.append(
                    {
                        "ingredient": ing,
                        "confidence": round(score, 4),
                        "confidence_label": config.confidence_label(score),
                    }
                )

        results.sort(key=lambda item: item["confidence"], reverse=True)
        return results[:top_k]


class IngredientPredictor:
    """Unified inference interface supporting ONNX, PyTorch, CLIP, and Mock mode."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        threshold: float = config.CONFIDENCE_THRESHOLD,
        mock: bool | None = None,
    ) -> None:
        self.model_path = Path(model_path or config.MODEL_PATH)
        self.threshold = float(threshold)
        self.classes: list[str] = list(config.INGREDIENT_CLASSES)
        self.all_classes: list[str] = [*self.classes, OTHER_CLASS_NAME]

        self._ort_session: Any = None
        self._torch_model: IngredientClassifier | None = None
        self._clip_predictor: ZeroShotCLIPPredictor | None = None
        self._mock_predictor: MockPredictor | None = None
        self.trained_classes: set[str] = set(self.classes)
        self.untrained_classes: set[str] = set()
        self.mode: str = "mock"

        force_mock = (
            mock
            if mock is not None
            else os.environ.get("PANTRYPAL_USE_MOCK", "0") == "1"
        )

        if force_mock:
            self._init_mock()
        elif self.model_path.exists():
            self._load_model(self.model_path)
        elif OPEN_CLIP_AVAILABLE:
            try:
                self._clip_predictor = ZeroShotCLIPPredictor(
                    classes=self.classes, threshold=self.threshold
                )
                self.mode = "clip"
                logger.info("Initialized ZeroShotCLIPPredictor (ViT-B-32)")
            except Exception as exc:
                logger.warning(
                    "Could not initialize ZeroShotCLIPPredictor (%s) — falling back to mock mode.",
                    exc,
                )
                self._init_mock()
        else:
            logger.info(
                "No trained model at %s and open_clip unavailable — using mock mode.",
                self.model_path,
            )
            self._init_mock()

    def _init_mock(self) -> None:
        self._mock_predictor = MockPredictor(
            classes=self.classes, threshold=self.threshold
        )
        self.mode = "mock"

    def _init_hybrid_clip(self, trained_classes: list[str] | None) -> None:
        """Initialize CLIP fallback for classes with zero training samples."""
        if not trained_classes:
            self.trained_classes = set(self.classes)
            self.untrained_classes = set()
            return
        trained_set = set(trained_classes)
        self.trained_classes = trained_set & set(self.classes)
        self.untrained_classes = set(self.classes) - self.trained_classes
        if self.untrained_classes and OPEN_CLIP_AVAILABLE:
            try:
                self._clip_predictor = ZeroShotCLIPPredictor(
                    classes=self.classes, threshold=self.threshold
                )
                logger.info(
                    "Enabled hybrid CLIP fallback for %d untrained class(es): %s",
                    len(self.untrained_classes),
                    sorted(self.untrained_classes),
                )
            except Exception as exc:
                logger.warning("Could not initialize hybrid CLIP fallback: %s", exc)

    def _load_model(self, path: Path) -> None:
        suffix = path.suffix.lower()
        if suffix == ".onnx" and ONNX_AVAILABLE:
            self._ort_session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            self.mode = "onnx"
            report_path = path.parent / "training_report.json"
            trained_classes: list[str] | None = None
            if report_path.exists():
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    trained_classes = report.get("trained_classes")
                except (OSError, ValueError) as exc:
                    logger.warning("Could not read %s: %s", report_path, exc)
            self._init_hybrid_clip(trained_classes)
            logger.info("Loaded ONNX ingredient model from %s", path)
            return

        if suffix in {".pt", ".pth"}:
            ckpt = torch.load(path, map_location="cpu")
            backbone = ckpt.get("backbone", "mobilenet_v2")
            classes = ckpt.get("classes", self.classes)
            model = IngredientClassifier(
                classes=classes, backbone=backbone, pretrained=False
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._torch_model = model
            self.classes = list(classes)
            self.all_classes = [*self.classes, OTHER_CLASS_NAME]
            self._init_hybrid_clip(ckpt.get("trained_classes"))
            self.mode = "pytorch"
            logger.info("Loaded PyTorch ingredient model from %s", path)
            return

        logger.warning(
            "Unable to load model '%s' (ONNX available=%s) — falling back to mock mode.",
            path,
            ONNX_AVAILABLE,
        )
        self._init_mock()

    @property
    def is_mock(self) -> bool:
        return self.mode == "mock"

    def predict(
        self,
        image_source: bytes | bytearray | Path | str | BinaryIO,
        *,
        top_k: int = 8,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Predict ingredients from raw image bytes, path, or stream."""
        eff_threshold = float(threshold if threshold is not None else self.threshold)

        if self.mode == "clip":
            assert self._clip_predictor is not None
            clean_img = load_clean_pil_image(image_source, max_side=1024)
            return self._clip_predictor.predict_from_pil(
                clean_img, top_k=top_k, threshold=eff_threshold
            )

        if self.mode == "mock":
            assert self._mock_predictor is not None
            pil_img = preprocess_pil_image(image_source)
            return self._mock_predictor.predict_from_pil(
                pil_img, top_k=top_k, threshold=eff_threshold
            )

        if self.mode in {"onnx", "pytorch"}:
            clean_img = load_clean_pil_image(image_source, max_side=1024)
            crops = extract_candidate_crops(clean_img)
            batch_tensor = torch.stack([pil_to_tensor(c) for c in crops])

            if self.mode == "onnx" and self._ort_session is not None:
                input_name = self._ort_session.get_inputs()[0].name
                logits = self._ort_session.run(
                    None, {input_name: batch_tensor.numpy()}
                )[0]
                probs = _softmax_np(logits)
            elif self.mode == "pytorch" and self._torch_model is not None:
                with torch.inference_mode():
                    logits = self._torch_model(batch_tensor)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
            else:
                raise RuntimeError(f"Invalid predictor state: mode={self.mode}")

            other_idx = len(self.all_classes) - 1
            best_scores: dict[str, float] = {}
            for row in probs:
                top_idx = int(np.argmax(row))
                if top_idx == other_idx or float(row[other_idx]) >= 0.45:
                    continue
                for idx, cls_name in enumerate(self.classes):
                    if cls_name not in self.trained_classes:
                        continue
                    score = float(row[idx])
                    if score > best_scores.get(cls_name, 0.0):
                        best_scores[cls_name] = score

            if self.untrained_classes and self._clip_predictor is not None:
                clip_scores = self._clip_predictor.score_crops(
                    crops, allowed_classes=self.untrained_classes
                )
                clip_min_conf = max(eff_threshold, 0.75)
                for cls_name, score in clip_scores.items():
                    if score >= clip_min_conf and score > best_scores.get(cls_name, 0.0):
                        best_scores[cls_name] = score

            results: list[dict[str, Any]] = []
            for cls_name, score in best_scores.items():
                if score >= eff_threshold:
                    results.append(
                        {
                            "ingredient": cls_name,
                            "confidence": round(score, 4),
                            "confidence_label": config.confidence_label(score),
                        }
                    )
            results.sort(key=lambda item: item["confidence"], reverse=True)
            return results[:top_k]

        raise RuntimeError(f"Invalid predictor state: mode={self.mode}")

    def predict_batch(
        self,
        image_sources: list[bytes | bytearray | Path | str | BinaryIO],
        *,
        top_k: int = 8,
        threshold: float | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Run predictions across a list of image inputs."""
        return [
            self.predict(src, top_k=top_k, threshold=threshold)
            for src in image_sources
        ]

    def _format_probs(
        self,
        probs: np.ndarray,
        *,
        top_k: int,
        threshold: float,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for idx, cls_name in enumerate(self.classes):
            score = float(probs[idx])
            if score >= threshold:
                results.append(
                    {
                        "ingredient": cls_name,
                        "confidence": round(score, 4),
                        "confidence_label": config.confidence_label(score),
                    }
                )
        results.sort(key=lambda item: item["confidence"], reverse=True)
        return results[:top_k]
