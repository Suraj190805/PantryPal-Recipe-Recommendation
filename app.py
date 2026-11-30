"""
PantryPal — Flask application factory.

Run locally:
    flask run --debug

Production:
    gunicorn "app:create_app()"
"""

from __future__ import annotations

import logging
import os
from http import HTTPStatus
from pathlib import Path

from flask import Flask, jsonify, render_template
from flask_cors import CORS

import config


# ── Logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ── Application factory ────────────────────────────────────────────
def create_app() -> Flask:
    """Create and configure the Flask application."""

    app = Flask(
        __name__,
        static_folder="static",
        template_folder="templates",
    )

    # --- Core configuration -------------------------------------------------
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["UPLOAD_FOLDER"] = str(config.UPLOAD_FOLDER)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["DEBUG"] = config.DEBUG

    # --- CORS ---------------------------------------------------------------
    CORS(
        app,
        resources={r"/api/*": {"origins": "*"}},
        supports_credentials=False,
    )

    # --- Ensure runtime directories exist -----------------------------------
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Register blueprints ------------------------------------------------
    _register_blueprints(app)

    # --- Error handlers -----------------------------------------------------
    _register_error_handlers(app)

    # --- Frontend & Health-check --------------------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify(status="ok"), HTTPStatus.OK

    logger.info("PantryPal app created successfully")
    return app


# ── Blueprint registration ─────────────────────────────────────────
def _register_blueprints(app: Flask) -> None:
    """Import and register all API blueprints.

    Each blueprint lives under ``api/<name>.py`` and exposes a
    ``bp`` object created with ``Blueprint(...)``.
    """
    try:
        from api.predict import bp as predict_bp

        app.register_blueprint(predict_bp, url_prefix="/api")
        logger.info("Registered blueprint: predict")
    except ImportError:
        logger.warning("predict blueprint not found — skipping")

    try:
        from api.ingredients import bp as ingredients_bp

        app.register_blueprint(ingredients_bp, url_prefix="/api")
        logger.info("Registered blueprint: ingredients")
    except ImportError:
        logger.warning("ingredients blueprint not found — skipping")

    try:
        from api.recipes import bp as recipes_bp

        app.register_blueprint(recipes_bp, url_prefix="/api")
        logger.info("Registered blueprint: recipes")
    except ImportError:
        logger.warning("recipes blueprint not found — skipping")


# ── Error handlers ─────────────────────────────────────────────────
def _register_error_handlers(app: Flask) -> None:
    """Attach JSON error responses for common HTTP error codes."""

    @app.errorhandler(HTTPStatus.BAD_REQUEST)
    def bad_request(exc):
        return (
            jsonify(error="Bad Request", message=str(exc)),
            HTTPStatus.BAD_REQUEST,
        )

    @app.errorhandler(HTTPStatus.NOT_FOUND)
    def not_found(exc):
        return (
            jsonify(error="Not Found", message=str(exc)),
            HTTPStatus.NOT_FOUND,
        )

    @app.errorhandler(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    def payload_too_large(exc):
        return (
            jsonify(
                error="Payload Too Large",
                message=f"File exceeds the {config.MAX_CONTENT_LENGTH // (1024 * 1024)} MB limit.",
            ),
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        )

    @app.errorhandler(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
    def unsupported_media(exc):
        return (
            jsonify(error="Unsupported Media Type", message=str(exc)),
            HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
        )

    @app.errorhandler(HTTPStatus.INTERNAL_SERVER_ERROR)
    def internal_error(exc):
        logger.exception("Unhandled server error")
        return (
            jsonify(error="Internal Server Error", message="Something went wrong."),
            HTTPStatus.INTERNAL_SERVER_ERROR,
        )


# ── Convenience entry-point ────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    create_app().run(host="0.0.0.0", port=port, debug=True)
