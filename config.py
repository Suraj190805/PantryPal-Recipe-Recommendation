"""
PantryPal — application configuration.

All tuneable knobs live here so the rest of the codebase stays
free of magic numbers and hard-coded paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# ── Paths ───────────────────────────────────────────────────────────
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
MODEL_PATH: Final[Path] = BASE_DIR / "models" / "ingredient_classifier.onnx"
UPLOAD_FOLDER: Final[Path] = BASE_DIR / "uploads"
DATA_DIR: Final[Path] = BASE_DIR / "data"

# ── Upload constraints ──────────────────────────────────────────────
MAX_CONTENT_LENGTH: Final[int] = 10 * 1024 * 1024  # 10 MB

# Validated by magic-bytes, *not* file extension.
ALLOWED_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {"jpg", "jpeg", "png", "webp", "heic", "heif"}
)

ALLOWED_MIME_TYPES: Final[frozenset[str]] = frozenset(
    {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/heic",
        "image/heif",
    }
)

# ── ML / Inference ──────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: Final[float] = 0.6

# 50 target ingredient classes  (+  "other/not_food" appended at index 50)
INGREDIENT_CLASSES: Final[list[str]] = [
    "onion",
    "tomato",
    "potato",
    "green_chilli",
    "ginger",
    "garlic",
    "coriander",
    "brinjal",
    "okra",
    "paneer",
    "egg",
    "rice",
    "bread",
    "bell_pepper",
    "banana",
    "lemon",
    "carrot",
    "cucumber",
    "spinach",
    "mushroom",
    "cauliflower",
    "cabbage",
    "peas",
    "corn",
    "broccoli",
    "beetroot",
    "radish",
    "pumpkin",
    "bitter_gourd",
    "bottle_gourd",
    "sweet_potato",
    "coconut",
    "apple",
    "mango",
    "avocado",
    "chickpeas",
    "lentils",
    "pasta",
    "chicken",
    "oats",
    "grapes",
    "kiwi",
    "lettuce",
    "orange",
    "pear",
    "pineapple",
    "pomegranate",
    "soy_beans",
    "turnip",
    "watermelon",
]

NUM_CLASSES: Final[int] = len(INGREDIENT_CLASSES) + 1  # +1 for "other/not_food"

# Human-readable confidence bands
CONFIDENCE_LABELS: Final[dict[str, tuple[float, float]]] = {
    "High": (0.8, 1.0),
    "Medium": (CONFIDENCE_THRESHOLD, 0.8),
    "Low": (0.0, CONFIDENCE_THRESHOLD),
}


def confidence_label(score: float) -> str:
    """Return a human-friendly word for a confidence score."""
    if score >= 0.8:
        return "High"
    if score >= CONFIDENCE_THRESHOLD:
        return "Medium"
    return "Low"


# ── Pantry staples (excluded from "required" ingredient matching) ───
PANTRY_STAPLES: Final[list[str]] = [
    "salt",
    "oil",
    "water",
    "pepper",
    "sugar",
    "butter",
]

# ── Ingredient substitution map ─────────────────────────────────────
# Each key maps to a list of acceptable stand-ins.  The relationship
# is intentionally *not* symmetric — add both directions explicitly
# when a swap works equally well either way.
SUBSTITUTION_MAP: Final[dict[str, list[str]]] = {
    "lemon": ["lime", "vinegar"],
    "lime": ["lemon", "vinegar"],
    "tomato": ["canned_tomato", "tomato_paste"],
    "coriander": ["parsley"],
    "parsley": ["coriander"],
    "spinach": ["kale", "mustard_greens"],
    "bell_pepper": ["capsicum"],
    "capsicum": ["bell_pepper"],
    "paneer": ["tofu", "cottage_cheese"],
    "tofu": ["paneer"],
    "butter": ["ghee", "oil"],
    "ghee": ["butter", "oil"],
    "green_chilli": ["serrano_pepper", "jalapeño"],
    "mushroom": ["button_mushroom", "shiitake"],
    "bread": ["pav", "naan", "roti"],
    "rice": ["basmati_rice", "brown_rice"],
    "cauliflower": ["broccoli", "cabbage"],
    "broccoli": ["cauliflower", "spinach"],
    "cabbage": ["lettuce", "cauliflower"],
    "peas": ["corn", "edamame"],
    "chickpeas": ["lentils", "kidney_beans"],
    "lentils": ["chickpeas", "split_peas"],
    "sweet_potato": ["potato", "pumpkin"],
    "potato": ["sweet_potato"],
    "chicken": ["paneer", "tofu"],
    "pasta": ["noodles", "rice"],
    "oats": ["quinoa", "rice"],
    "avocado": ["cucumber", "paneer"],
}

# ── Recipe matching tuning ──────────────────────────────────────────
MAX_MISSING_INGREDIENTS: Final[int] = 2  # for "near match" results

# ── Flask / server settings ─────────────────────────────────────────
SECRET_KEY: Final[str] = os.environ.get("SECRET_KEY", "dev-secret-change-me")
DEBUG: Final[bool] = os.environ.get("FLASK_DEBUG", "0") == "1"
