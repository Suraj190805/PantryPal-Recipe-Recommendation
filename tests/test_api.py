"""Integration tests for PantryPal Flask API endpoints."""

from __future__ import annotations

import io

import config


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.get_json()["status"] == "ok"


def test_api_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["recipes_loaded"] > 0
    assert data["model_mode"] in {"mock", "clip", "onnx", "pytorch"}


def test_index_page(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"PantryPal" in res.data


def test_get_ingredients(client):
    res = client.get("/api/ingredients")
    assert res.status_code == 200
    data = res.get_json()
    assert data["ingredients"] == config.INGREDIENT_CLASSES
    assert data["count"] == len(config.INGREDIENT_CLASSES)
    assert "staples" in data


def test_get_recipes(client):
    res = client.get("/api/recipes?difficulty=easy&vegetarian=true&per_page=10")
    assert res.status_code == 200
    data = res.get_json()
    assert "recipes" in data
    assert len(data["recipes"]) <= 10
    for r in data["recipes"]:
        assert r["difficulty"] == "easy"
        assert r["vegetarian"] is True


def test_predict_no_file(client):
    res = client.post("/api/predict")
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_predict_invalid_file(client):
    res = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not an image at all"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400


def test_predict_valid_jpeg(client, jpeg_bytes):
    res = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(jpeg_bytes), "counter.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "image_id" in data
    assert isinstance(data["predictions"], list)
    assert len(data["predictions"]) >= 1
    first = data["predictions"][0]
    assert {"ingredient", "confidence", "confidence_label"} <= set(first.keys())
    assert first["confidence_label"] in {"High", "Medium", "Low"}


def test_predict_and_match(client, jpeg_bytes):
    res = client.post(
        "/api/predict-and-match",
        data={"image": (io.BytesIO(jpeg_bytes), "basket.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "predictions" in data
    assert "exact_matches" in data
    assert "near_matches" in data


def test_match_recipes(client):
    res = client.post(
        "/api/recipes/match",
        json={"ingredients": ["onion", "tomato", "potato"]},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["total_exact"] >= 1
    assert isinstance(data["exact_matches"], list)
    assert isinstance(data["near_matches"], list)


def test_match_recipes_empty(client):
    res = client.post("/api/recipes/match", json={"ingredients": []})
    assert res.status_code == 200
    data = res.get_json()
    assert data["total_exact"] == 0
    assert data["exact_matches"] == []


def test_match_recipes_invalid_json(client):
    res = client.post(
        "/api/recipes/match",
        data="not-json",
        content_type="text/plain",
    )
    assert res.status_code == 400

    res2 = client.post("/api/recipes/match", json={"wrong_key": []})
    assert res2.status_code == 400
