"""Unit tests for PantryPal's rule-based recipe matching engine."""

from __future__ import annotations

import config
from matching import RecipeMatcher, check_substitutions


def test_exact_match(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(["potato", "onion"])

    titles = [m["recipe"]["title"] for m in result["exact"]]
    assert titles == ["Aloo Onion Fry"]
    assert result["exact"][0]["missing_ingredients"] == []
    assert result["exact"][0]["match_score"] == 1.0


def test_near_match(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(["egg", "tomato"])

    near_titles = {m["recipe"]["title"]: m for m in result["near"]}
    assert "Tomato Omelette" in near_titles
    assert near_titles["Tomato Omelette"]["missing_ingredients"] == ["onion"]


def test_no_match(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(["banana"])

    assert result["exact"] == []
    assert result["near"] == []


def test_empty_ingredients(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match([])

    assert result["exact"] == []
    assert result["near"] == []
    assert result["stats"]["exact_count"] == 0
    assert result["stats"]["near_count"] == 0
    assert result["stats"]["ingredients_used"] == []


def test_duplicate_ingredients(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(["potato", "POTATO", " onion ", "onion"])

    assert len(result["exact"]) == 1
    assert result["exact"][0]["recipe"]["title"] == "Aloo Onion Fry"
    assert result["stats"]["ingredients_used"] == ["onion", "potato"]


def test_superset(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(
        ["potato", "onion", "egg", "tomato", "coriander", "green_chilli"]
    )

    exact_titles = [m["recipe"]["title"] for m in result["exact"]]
    # Exact matches sorted by descending required count: 3-item before 2-item
    assert exact_titles == ["Tomato Omelette", "Aloo Onion Fry"]


def test_near_match_ordering(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    # Tomato Omelette: has tomato, onion -> 2/3 (0.6667)
    # Garlic Mushroom Rice: has rice, onion -> 2/4 (0.50)
    result = matcher.match(["tomato", "onion", "rice"])

    near_titles = [m["recipe"]["title"] for m in result["near"]]
    assert near_titles.index("Tomato Omelette") < near_titles.index("Garlic Mushroom Rice")


def test_staples_excluded(sample_recipes_file):
    # Even if a recipe lists a staple in required, it should be stripped
    matcher = RecipeMatcher(
        recipes_path=sample_recipes_file,
        staples=["salt", "oil", "onion"],
    )
    # Now Aloo Onion Fry only effectively requires "potato"
    result = matcher.match(["potato"])
    exact_titles = [m["recipe"]["title"] for m in result["exact"]]
    assert "Aloo Onion Fry" in exact_titles


def test_substitution_suggestions(sample_recipes_file):
    matcher = RecipeMatcher(recipes_path=sample_recipes_file)
    result = matcher.match(["paneer", "tomato"])

    lemon_salad = next(
        m for m in result["near"] if m["recipe"]["title"] == "Lemon Paneer Salad"
    )
    assert lemon_salad["missing_ingredients"] == ["lemon"]
    subs = lemon_salad["substitution_suggestions"]
    assert len(subs) == 1
    assert subs[0]["missing_ingredient"] == "lemon"
    assert "lime" in subs[0]["substitutes"]

    direct = check_substitutions(["paneer"], config.SUBSTITUTION_MAP)
    assert direct[0].substitutes == ["tofu", "cottage_cheese"]


def test_all_ingredients_coverage():
    """Every supported ingredient class in config must appear in recipes.json."""
    matcher = RecipeMatcher()
    stats = matcher.get_coverage_stats(config.INGREDIENT_CLASSES)

    uncovered = [
        ing
        for ing, s in stats.items()
        if (s["required_in"] + s["optional_in"]) == 0
    ]
    assert uncovered == [], f"Ingredients with zero recipe coverage: {uncovered}"
