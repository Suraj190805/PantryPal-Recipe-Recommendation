# 🍳 PantryPal — Smart Recipe Finder

> **Snap ingredients. Confirm your basket. Cook something great.**

PantryPal is a mobile-friendly web application that identifies cooking ingredients from photos using transfer-learning computer vision and matches them against a curated Indian-cuisine recipe database using transparent, rule-based logic.

---

## Overview

Home cooks often wonder what they can make with the ingredients currently in their kitchen without typing out long lists or getting hallucinated AI recipes. PantryPal bridges that gap:

1. **Photograph or Upload** ingredients (supports JPEG, PNG, WEBP, and iPhone HEIC).
2. **ML Ingredient Detection** identifies items with calibrated confidence scores (**High / Medium / Low** + percentage).
3. **User Confirmation** lets you quickly toggle detected items or add/remove ingredients manually before searching.
4. **Rule-Based Recipe Matching** returns **Exact Matches** (ready to cook) and **Near Matches** (missing 1–2 ingredients, ranked by coverage with substitution hints).

---

## Features

- 📸 **Multi-Label Ingredient Recognition** — MobileNetV2 (baseline) & EfficientNet-B0 architectures with a sigmoid output head and an explicit `other/not_food` class.
- 🎯 **Calibrated Confidence Scoring** — Post-hoc temperature scaling, Expected Calibration Error (ECE) reporting, and accessible High / Medium / Low labels.
- 🔒 **Privacy-First Image Handling** — Validates uploads by magic bytes (not file extension), enforces 10 MB size limits, auto-fixes EXIF rotation, decodes iPhone HEIC via `pillow-heif`, and strips all EXIF/GPS metadata.
- 🍽️ **Smart Rule-Based Recipe Matching** — Excludes global pantry staples (`salt`, `oil`, `water`, `pepper`, `sugar`, `butter`) from required ingredients so common basics never block matches.
- 🔄 **Substitution Suggestions** — Suggests practical stand-ins (e.g., `lemon` → `lime` / `vinegar`, `paneer` → `tofu` / `cottage_cheese`) on near matches.
- 📱 **Mobile-First UI** — Responsive design with drag-and-drop upload, direct mobile still-photo camera capture (`capture="environment"`), vegetarian filter, and full recipe step modal.
- 🧪 **Mock Mode for Instant Demos** — Gracefully runs deterministic color/content-aware predictions when trained ONNX/PyTorch weights are not yet present.

---

## Tech Stack

- **Backend:** Flask 3.x, Python 3.10+
- **ML / Vision:** PyTorch, Torchvision (`MobileNetV2` / `EfficientNet-B0`), ONNX Runtime
- **Image Processing:** Pillow, `pillow-heif`, NumPy
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (Fetch API, accessible ARIA semantics)
- **Testing:** `pytest`

---

## Architecture

```text
+--------------------+     POST /api/predict      +------------------------+
|  Mobile / Desktop  | -------------------------> |  Flask API Blueprints  |
|  Browser Frontend  |                            |  - Magic-byte check    |
|  (Camera / Upload) | <------------------------- |  - HEIC + EXIF strip   |
+--------------------+   Predictions + Conf.      +-----------+------------+
         |                                                    |
         | User confirms / edits basket                       v
         |                                        +------------------------+
         | POST /api/recipes/match                |  IngredientPredictor   |
         +--------------------------------------> |  ONNX / PyTorch / Mock |
         |                                        +------------------------+
         |                                                    |
         v                                                    v
+--------------------+                            +------------------------+
|  Exact & Near      | <------------------------- |     RecipeMatcher      |
|  Recipe Cards UI   |     Coverage + Subs        |  (data/recipes.json)   |
+--------------------+                            +------------------------+
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- `pip`

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Application

```bash
python app.py
```

Open `http://127.0.0.1:5001` in your browser (override with `PORT=8000 python app.py`).

### Running the Matching Engine Demo

```bash
python matching.py
```

### Running Tests

```bash
pytest tests/ -v
```

---

## API Documentation

### `GET /api/health`
Returns server status, active predictor mode (`mock`, `onnx`, or `pytorch`), and loaded recipe count.

```json
{
  "status": "ok",
  "model_mode": "onnx",
  "recipes_loaded": 100
}
```

### `GET /api/ingredients`
Returns the 40 supported target ingredients, global pantry staples, and substitution map.

### `POST /api/predict`
Accepts `multipart/form-data` with field `image`.

```json
{
  "image_id": "a1b2c3d4...",
  "mode": "mock",
  "predictions": [
    {
      "ingredient": "tomato",
      "confidence": 0.9124,
      "confidence_label": "High"
    }
  ]
}
```

### `POST /api/recipes/match`
Accepts JSON `{"ingredients": ["onion", "tomato", "potato"]}` and returns ranked `exact_matches`, `near_matches`, and `stats`.

### `POST /api/predict-and-match`
Convenience endpoint combining image prediction and recipe matching in one call.

### `GET /api/recipes`
Paginated recipe catalog supporting optional query filters: `difficulty`, `vegetarian`, `max_time`, `page`, `per_page`.

---

## ML Pipeline & Training

Supported target classes (40 ingredients + `other/not_food`):
`onion`, `tomato`, `potato`, `green_chilli`, `ginger`, `garlic`, `coriander`, `brinjal`, `okra`, `paneer`, `egg`, `rice`, `bread`, `bell_pepper`, `banana`, `lemon`, `carrot`, `cucumber`, `spinach`, `mushroom`, `cauliflower`, `cabbage`, `peas`, `corn`, `broccoli`, `beetroot`, `radish`, `pumpkin`, `bitter_gourd`, `bottle_gourd`, `sweet_potato`, `coconut`, `apple`, `mango`, `avocado`, `chickpeas`, `lentils`, `pasta`, `chicken`, `oats`.

To train on a custom dataset structured as `data_dir/{train,val}/<class_name>/*.jpg`:

```bash
python -m ml.train --data-dir path/to/dataset --backbone mobilenet_v2 --epochs-head 5 --epochs-finetune 10
```

The training script runs:
1. Frozen-backbone head training + full fine-tuning with realism augmentations (blur, jitter, rotation, random erasing).
2. Post-hoc temperature scaling fitted on validation logits + ECE evaluation.
3. ONNX export to `models/ingredient_classifier.onnx`.

---

## Recipe Database

Curated recipes live in [`data/recipes.json`](data/recipes.json) (100 recipes with 2–5 required ingredients each and 100% ingredient vocabulary coverage).

Schema:

```json
{
  "id": "r001",
  "title": "Aloo Bhujia",
  "description": "Simple spiced potato stir-fry.",
  "servings": 2,
  "time_minutes": 20,
  "difficulty": "easy",
  "cuisine": "Indian",
  "vegetarian": true,
  "required": ["potato", "onion"],
  "optional": ["green_chilli", "coriander"],
  "staples": ["salt", "oil", "turmeric", "cumin"],
  "steps": ["..."],
  "source": "original"
}
```

---

## Project Structure

```text
PantryPal/
├── app.py                  # Flask application factory & UI route
├── config.py               # Paths, thresholds, classes, staples, substitutions
├── matching.py             # Rule-based RecipeMatcher & coverage analytics
├── requirements.txt        # Python dependencies
├── pytest.ini              # Test configuration
├── api/
│   ├── __init__.py
│   ├── ingredients.py      # GET /api/ingredients
│   ├── predict.py          # POST /api/predict, /api/predict-and-match, GET /api/health
│   ├── recipes.py          # POST /api/recipes/match, GET /api/recipes
│   └── utils.py            # Shared singletons & sanitized upload storage
├── ml/
│   ├── __init__.py
│   ├── inference.py        # Hybrid ONNX / PyTorch / CLIP / MockPredictor
│   ├── model.py            # MobileNetV2 & EfficientNet-B0 multi-label classifier
│   ├── preprocessing.py    # Magic-byte validation, HEIC, EXIF orient & strip, 224x224
│   └── train.py            # Training, temperature scaling, ECE, Grad-CAM, ONNX export
├── data/
│   └── recipes.json        # 100 curated recipes
├── templates/
│   └── index.html          # Mobile-first single-page UI
├── static/
│   ├── css/style.css       # Responsive warm-palette styles
│   └── js/app.js           # Upload, camera capture, basket & recipe modal logic
└── tests/
    ├── conftest.py
    ├── test_api.py
    ├── test_matching.py
    ├── test_model.py
    └── test_preprocessing.py
```

---

## Evaluation Plan (from PRD)

- **Model Metrics:** Top-1 / Top-3 accuracy, Expected Calibration Error (ECE), coverage-accuracy curve, and Grad-CAM attribution maps.
- **Baselines:** Small CNN from scratch vs. frozen MobileNetV2 vs. fine-tuned MobileNetV2 vs. EfficientNet-B0.
- **Domain Shift & Robustness:** Evaluate on a real-world phone-photo test set (varied lighting, blur, clutter) alongside public datasets, with near-duplicate leakage checks.
- **End-to-End & Usability:** Exact set accuracy, Jaccard similarity, corrections needed per session, and System Usability Scale (SUS) with 5–10 users.
