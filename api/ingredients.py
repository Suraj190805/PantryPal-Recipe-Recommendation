"""
PantryPal — Ingredients API Blueprint
=====================================
"""

from __future__ import annotations

from http import HTTPStatus

from flask import Blueprint, jsonify

import config

bp = Blueprint("ingredients", __name__)


@bp.route("/ingredients", methods=["GET"])
def list_ingredients():
    """Return all supported ingredient classes, pantry staples, and substitutions."""
    return (
        jsonify(
            {
                "ingredients": list(config.INGREDIENT_CLASSES),
                "count": len(config.INGREDIENT_CLASSES),
                "staples": list(config.PANTRY_STAPLES),
                "substitutions": config.SUBSTITUTION_MAP,
            }
        ),
        HTTPStatus.OK,
    )
