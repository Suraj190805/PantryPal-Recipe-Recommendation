"""
PantryPal — Recipes & Matching API Blueprint
============================================
"""

from __future__ import annotations

import logging
from http import HTTPStatus

from flask import Blueprint, jsonify, request

from api.utils import format_match_response, get_matcher, json_error
from matching import _public_recipe

logger = logging.getLogger(__name__)

bp = Blueprint("recipes", __name__)


@bp.route("/recipes/match", methods=["POST"])
def match_recipes():
    """Match recipes against a user-confirmed list of ingredients."""
    if not request.is_json:
        return json_error(
            "Request body must be valid application/json.",
            HTTPStatus.BAD_REQUEST,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "ingredients" not in payload:
        return json_error(
            "JSON body must contain an 'ingredients' list.",
            HTTPStatus.BAD_REQUEST,
        )

    ingredients = payload["ingredients"]
    if not isinstance(ingredients, list) or not all(
        isinstance(item, str) for item in ingredients
    ):
        return json_error(
            "'ingredients' must be a list of strings.",
            HTTPStatus.BAD_REQUEST,
        )

    cleaned = [item.strip() for item in ingredients if item.strip()]
    matcher = get_matcher()
    result = format_match_response(matcher.match(cleaned))
    logger.info(
        "Matched %d exact and %d near recipes for %d ingredient(s)",
        result["total_exact"],
        result["total_near"],
        len(cleaned),
    )
    return jsonify(result), HTTPStatus.OK


@bp.route("/recipes", methods=["GET"])
def list_recipes():
    """List recipes with optional filtering and pagination."""
    matcher = get_matcher()
    recipes = [_public_recipe(r) for r in matcher.recipes]

    difficulty = request.args.get("difficulty", "").strip().lower()
    if difficulty:
        recipes = [
            r for r in recipes if str(r.get("difficulty", "")).lower() == difficulty
        ]

    veg_param = request.args.get("vegetarian", "").strip().lower()
    if veg_param in {"true", "1", "yes"}:
        recipes = [r for r in recipes if r.get("vegetarian") is True]
    elif veg_param in {"false", "0", "no"}:
        recipes = [r for r in recipes if r.get("vegetarian") is False]

    max_time_raw = request.args.get("max_time", "").strip()
    if max_time_raw:
        try:
            max_time = int(max_time_raw)
        except ValueError:
            return json_error(
                "'max_time' query parameter must be an integer.",
                HTTPStatus.BAD_REQUEST,
            )
        recipes = [
            r for r in recipes if int(r.get("time_minutes", 0)) <= max_time
        ]

    try:
        page = max(int(request.args.get("page", 1)), 1)
        per_page = min(max(int(request.args.get("per_page", 20)), 1), 100)
    except ValueError:
        return json_error(
            "'page' and 'per_page' must be integers.",
            HTTPStatus.BAD_REQUEST,
        )

    total = len(recipes)
    start = (page - 1) * per_page
    end = start + per_page

    return (
        jsonify(
            {
                "recipes": recipes[start:end],
                "total": total,
                "page": page,
                "per_page": per_page,
                "total_pages": (total + per_page - 1) // per_page if total else 0,
            }
        ),
        HTTPStatus.OK,
    )
