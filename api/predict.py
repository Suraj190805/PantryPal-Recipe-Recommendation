"""
PantryPal — Prediction & Health API Blueprint
=============================================
"""

from __future__ import annotations

import logging
from http import HTTPStatus

from flask import Blueprint, current_app, jsonify, request

from api.utils import (
    format_match_response,
    get_matcher,
    get_predictor,
    json_error,
    save_sanitized_upload,
)
from ml.preprocessing import validate_image

logger = logging.getLogger(__name__)

bp = Blueprint("predict", __name__)


def _extract_upload_bytes():
    """Extract and validate the uploaded image file from ``request.files``."""
    file_storage = request.files.get("image") or request.files.get("file")
    if file_storage is None or file_storage.filename == "":
        return None, json_error(
            "No image file provided. Send multipart/form-data with field 'image'.",
            HTTPStatus.BAD_REQUEST,
        )

    raw_bytes = file_storage.read()
    max_bytes = current_app.config.get("MAX_CONTENT_LENGTH")
    if max_bytes is not None:
        is_valid, detail = validate_image(raw_bytes, max_bytes=int(max_bytes))
    else:
        is_valid, detail = validate_image(raw_bytes)

    if not is_valid:
        return None, json_error(detail, HTTPStatus.BAD_REQUEST)

    return raw_bytes, None


@bp.route("/health", methods=["GET"])
def api_health():
    """API-scoped health check reporting model and recipe database status."""
    predictor = get_predictor()
    matcher = get_matcher()
    return (
        jsonify(
            {
                "status": "ok",
                "model_mode": predictor.mode,
                "recipes_loaded": matcher.recipe_count,
            }
        ),
        HTTPStatus.OK,
    )


@bp.route("/predict", methods=["POST"])
def predict_ingredients():
    """Predict food ingredients from an uploaded photo."""
    raw_bytes, err_response = _extract_upload_bytes()
    if err_response is not None:
        return err_response

    try:
        predictor = get_predictor()
        predictions = predictor.predict(raw_bytes)
        image_id = save_sanitized_upload(
            raw_bytes,
            upload_folder=current_app.config.get("UPLOAD_FOLDER", "uploads"),
        )
    except ValueError as exc:
        return json_error(str(exc), HTTPStatus.BAD_REQUEST)
    except Exception:
        logger.exception("Prediction failed unexpectedly")
        return json_error(
            "Failed to process image for prediction.",
            HTTPStatus.INTERNAL_SERVER_ERROR,
        )

    logger.info(
        "Predicted %d ingredient(s) for image_id=%s (mode=%s)",
        len(predictions),
        image_id,
        predictor.mode,
    )
    return (
        jsonify(
            {
                "predictions": predictions,
                "image_id": image_id,
                "mode": predictor.mode,
            }
        ),
        HTTPStatus.OK,
    )


@bp.route("/predict-and-match", methods=["POST"])
def predict_and_match():
    """Upload a photo, detect ingredients, and return matching recipes."""
    raw_bytes, err_response = _extract_upload_bytes()
    if err_response is not None:
        return err_response

    try:
        predictor = get_predictor()
        predictions = predictor.predict(raw_bytes)
        image_id = save_sanitized_upload(
            raw_bytes,
            upload_folder=current_app.config.get("UPLOAD_FOLDER", "uploads"),
        )
        detected = [p["ingredient"] for p in predictions]
        matcher = get_matcher()
        match_payload = format_match_response(matcher.match(detected))
    except ValueError as exc:
        return json_error(str(exc), HTTPStatus.BAD_REQUEST)
    except Exception:
        logger.exception("Predict-and-match failed unexpectedly")
        return json_error(
            "Failed to analyze image and match recipes.",
            HTTPStatus.INTERNAL_SERVER_ERROR,
        )

    return (
        jsonify(
            {
                "predictions": predictions,
                "image_id": image_id,
                "mode": predictor.mode,
                **match_payload,
            }
        ),
        HTTPStatus.OK,
    )
