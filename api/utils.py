"""
PantryPal — API Utilities & Shared Service Singletons
====================================================
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from http import HTTPStatus
from pathlib import Path
from typing import Any

from flask import jsonify
from PIL import Image

import config
from matching import RecipeMatcher
from ml.inference import IngredientPredictor
from ml.preprocessing import strip_metadata_and_orient

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_predictor() -> IngredientPredictor:
    """Return a cached ``IngredientPredictor`` instance."""
    return IngredientPredictor(
        model_path=config.MODEL_PATH,
        threshold=config.CONFIDENCE_THRESHOLD,
    )


@lru_cache(maxsize=1)
def get_matcher() -> RecipeMatcher:
    """Return a cached ``RecipeMatcher`` instance."""
    return RecipeMatcher(
        recipes_path=config.DATA_DIR / "recipes.json",
        staples=config.PANTRY_STAPLES,
        substitution_map=config.SUBSTITUTION_MAP,
        max_missing=config.MAX_MISSING_INGREDIENTS,
    )


def json_error(message: str, status: HTTPStatus | int = HTTPStatus.BAD_REQUEST):
    """Build a consistent JSON error response."""
    code = int(status)
    return jsonify({"error": HTTPStatus(code).phrase, "message": message}), code


def save_sanitized_upload(
    image_bytes: bytes,
    upload_folder: str | Path = config.UPLOAD_FOLDER,
) -> str:
    """Save an EXIF-oriented, metadata-stripped copy and return its ``image_id``.

    Storing only the re-encoded clean image guarantees no GPS or camera
    metadata from user uploads is ever persisted to disk.
    """
    import io

    folder = Path(upload_folder)
    folder.mkdir(parents=True, exist_ok=True)
    image_id = uuid.uuid4().hex
    out_path = folder / f"{image_id}.jpg"

    with Image.open(io.BytesIO(image_bytes)) as raw:
        clean = strip_metadata_and_orient(raw)
        clean.save(out_path, format="JPEG", quality=90)

    return image_id


def format_match_response(raw_result: dict[str, Any]) -> dict[str, Any]:
    """Normalize ``RecipeMatcher.match()`` output to the API contract."""
    exact = raw_result.get("exact", [])
    near = raw_result.get("near", [])
    return {
        "exact_matches": exact,
        "near_matches": near,
        "total_exact": len(exact),
        "total_near": len(near),
        "stats": raw_result.get("stats", {}),
    }
