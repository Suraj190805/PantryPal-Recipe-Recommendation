"""Shared pytest fixtures for PantryPal tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app import create_app


def make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (320, 240), color=(210, 80, 60)) -> bytes:
    """Create valid in-memory image bytes in the requested Pillow format."""
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def jpeg_bytes() -> bytes:
    return make_image_bytes("JPEG")


@pytest.fixture
def png_bytes() -> bytes:
    return make_image_bytes("PNG", color=(60, 180, 90))


@pytest.fixture
def webp_bytes() -> bytes:
    return make_image_bytes("WEBP", color=(240, 220, 180))


@pytest.fixture
def sample_recipes_file(tmp_path: Path) -> Path:
    """Write a small deterministic recipe dataset for unit testing."""
    data = {
        "recipes": [
            {
                "id": "t001",
                "title": "Aloo Onion Fry",
                "description": "Quick potato and onion stir-fry.",
                "servings": 2,
                "time_minutes": 15,
                "difficulty": "easy",
                "cuisine": "Indian",
                "vegetarian": True,
                "required": ["potato", "onion"],
                "optional": ["coriander"],
                "staples": ["salt", "oil"],
                "steps": ["Chop", "Fry"],
                "source": "original",
            },
            {
                "id": "t002",
                "title": "Tomato Omelette",
                "description": "Savory egg omelette with tomato and onion.",
                "servings": 1,
                "time_minutes": 10,
                "difficulty": "easy",
                "cuisine": "Indian",
                "vegetarian": False,
                "required": ["egg", "tomato", "onion"],
                "optional": ["green_chilli"],
                "staples": ["salt", "oil", "pepper"],
                "steps": ["Whisk", "Cook"],
                "source": "original",
            },
            {
                "id": "t003",
                "title": "Lemon Paneer Salad",
                "description": "Fresh salad with paneer, tomato, and lemon.",
                "servings": 2,
                "time_minutes": 10,
                "difficulty": "easy",
                "cuisine": "Indian",
                "vegetarian": True,
                "required": ["paneer", "tomato", "lemon"],
                "optional": ["coriander"],
                "staples": ["salt", "pepper"],
                "steps": ["Cube", "Toss"],
                "source": "original",
            },
            {
                "id": "t004",
                "title": "Garlic Mushroom Rice",
                "description": "Aromatic garlic mushroom rice.",
                "servings": 2,
                "time_minutes": 25,
                "difficulty": "medium",
                "cuisine": "Indian",
                "vegetarian": True,
                "required": ["rice", "mushroom", "garlic", "onion"],
                "optional": [],
                "staples": ["salt", "butter"],
                "steps": ["Saute", "Simmer"],
                "source": "original",
            },
        ]
    }
    path = tmp_path / "recipes.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Flask test client with isolated uploads and fast deterministic mock predictor."""
    from api.utils import get_predictor

    monkeypatch.setenv("PANTRYPAL_USE_MOCK", "1")
    get_predictor.cache_clear()

    flask_app = create_app()
    flask_app.config["TESTING"] = True
    flask_app.config["UPLOAD_FOLDER"] = str(tmp_path / "uploads")
    with flask_app.test_client() as test_client:
        yield test_client

    get_predictor.cache_clear()
