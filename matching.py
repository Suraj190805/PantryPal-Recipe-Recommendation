"""
PantryPal — Recipe Matching Engine
===================================

Rule-based recipe matcher that pairs user-available ingredients against a
recipe database (``data/recipes.json``) and returns **exact** and **near**
matches ranked by a composite coverage score.

Designed to work with the ML ingredient-identification pipeline: the user
photographs food items, the classifier outputs ingredient labels, and this
module finds what they can cook.

Key features
------------
* **Exact matches** – every required ingredient is available.
* **Near matches** – at most ``max_missing`` (default 2) required ingredients
  are missing; substitution suggestions are attached when possible.
* **Coverage score** – ``required_hits / required_total``, with a small bonus
  for each available *optional* ingredient (capped so it never dominates).
* **Pantry-staple exclusion** – common staples (salt, oil, water …) are
  stripped from required sets before matching so they never count as "missing".
* **Substitution hints** – for every missing ingredient the caller is told
  which substitutes they could use, drawn from an explicit substitution map.
* **Coverage analytics** – which ingredients unlock the most recipes, and
  which 2-/3-ingredient combos give the widest coverage.

Usage
-----
Import as a library::

    from matching import RecipeMatcher
    matcher = RecipeMatcher()
    results = matcher.match(["onion", "tomato", "potato"])

Or run directly for a quick demo::

    python matching.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from itertools import combinations
from pathlib import Path
from typing import Any, Final

# ── Project-level configuration ─────────────────────────────────────
# Imported when PantryPal is installed; falls back to sensible defaults
# when this file is executed stand-alone (e.g. ``python matching.py``).
try:
    from config import (
        DATA_DIR,
        MAX_MISSING_INGREDIENTS,
        PANTRY_STAPLES,
        SUBSTITUTION_MAP,
    )
except ImportError:  # pragma: no cover – standalone execution
    DATA_DIR: Path = Path(__file__).resolve().parent / "data"  # type: ignore[no-redef]
    MAX_MISSING_INGREDIENTS: int = 2  # type: ignore[no-redef]
    PANTRY_STAPLES: list[str] = ["salt", "oil", "water", "pepper", "sugar", "butter"]  # type: ignore[no-redef]
    SUBSTITUTION_MAP: dict[str, list[str]] = {  # type: ignore[no-redef]
        "lemon": ["lime", "vinegar"],
        "tomato": ["canned_tomato", "tomato_paste"],
        "coriander": ["parsley"],
        "spinach": ["kale", "mustard_greens"],
        "bell_pepper": ["capsicum"],
        "paneer": ["tofu", "cottage_cheese"],
        "green_chilli": ["serrano_pepper", "jalapeño"],
        "bread": ["pav", "naan", "roti"],
        "rice": ["basmati_rice", "brown_rice"],
    }

# ── Constants ────────────────────────────────────────────────────────
_DEFAULT_RECIPES_PATH: Final[Path] = Path(DATA_DIR) / "recipes.json"
_OPTIONAL_BONUS_WEIGHT: Final[float] = 0.05  # per optional ingredient hit
_MAX_OPTIONAL_BONUS: Final[float] = 0.15     # cap so bonus stays marginal

# ── Data-classes for structured results ──────────────────────────────

@dataclass
class SubstitutionSuggestion:
    """A single missing-ingredient → possible-substitutes mapping."""

    missing_ingredient: str
    substitutes: list[str]


@dataclass
class RecipeMatch:
    """One matched recipe with metadata for the caller / API layer.

    Attributes
    ----------
    recipe : dict
        The raw recipe dict straight from *recipes.json*.
    match_type : str
        ``"exact"`` or ``"near"``.
    match_score : float
        Coverage ratio (0.0–1.0+ε for optional bonus).
    missing_ingredients : list[str]
        Required ingredients the user is missing (empty for exact).
    substitution_suggestions : list[SubstitutionSuggestion]
        Substitution hints for each missing ingredient.
    optional_hits : list[str]
        Optional ingredients the user *does* have.
    """

    recipe: dict
    match_type: str
    match_score: float
    missing_ingredients: list[str] = field(default_factory=list)
    substitution_suggestions: list[SubstitutionSuggestion] = field(
        default_factory=list
    )
    optional_hits: list[str] = field(default_factory=list)

    # Convenience ──────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict (for API responses)."""
        d = asdict(self)
        # Flatten SubstitutionSuggestion objects → plain dicts
        d["substitution_suggestions"] = [
            {"missing_ingredient": s.missing_ingredient, "substitutes": s.substitutes}
            for s in self.substitution_suggestions
        ]
        return d


@dataclass
class MatchStats:
    """Aggregate statistics for a match run.

    Attributes
    ----------
    total_recipes : int
        Size of the recipe database that was searched.
    exact_count : int
        Number of exact-match results.
    near_count : int
        Number of near-match results.
    ingredients_used : list[str]
        The ingredient list supplied by the caller.
    recipes_checked : int
        How many recipes were evaluated (always equals *total_recipes*).
    """

    total_recipes: int
    exact_count: int
    near_count: int
    ingredients_used: list[str]
    recipes_checked: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatchResult:
    """Top-level return value of :pymethod:`RecipeMatcher.match`.

    Attributes
    ----------
    exact : list[RecipeMatch]
        Recipes where every required ingredient is available.
    near : list[RecipeMatch]
        Recipes missing ≤ ``max_missing`` required ingredients.
    stats : MatchStats
        Summary statistics.
    """

    exact: list[RecipeMatch]
    near: list[RecipeMatch]
    stats: MatchStats

    def to_dict(self) -> dict[str, Any]:
        """Serialise the whole result tree to a JSON-friendly dict."""
        return {
            "exact": [m.to_dict() for m in self.exact],
            "near": [m.to_dict() for m in self.near],
            "stats": self.stats.to_dict(),
        }


# ── Helpers ──────────────────────────────────────────────────────────

def _normalise(ingredient: str) -> str:
    """Lower-case and strip whitespace from an ingredient label."""
    return ingredient.strip().lower()


def check_substitutions(
    missing: set[str] | list[str],
    substitution_map: dict[str, list[str]],
) -> list[SubstitutionSuggestion]:
    """Suggest substitutes for every ingredient in *missing*.

    Parameters
    ----------
    missing : set or list of str
        Ingredients the user does not have.
    substitution_map : dict
        ``{ingredient: [substitute, …]}`` lookup table.

    Returns
    -------
    list[SubstitutionSuggestion]
        One entry per missing ingredient that has at least one known
        substitute.  Missing ingredients with no known substitute are
        silently omitted.

    Examples
    --------
    >>> check_substitutions({"paneer", "lemon"}, SUBSTITUTION_MAP)
    [SubstitutionSuggestion(missing_ingredient='lemon', substitutes=['lime', 'vinegar']),
     SubstitutionSuggestion(missing_ingredient='paneer', substitutes=['tofu', 'cottage_cheese'])]
    """
    suggestions: list[SubstitutionSuggestion] = []
    for ingredient in sorted(missing):
        subs = substitution_map.get(ingredient, [])
        if subs:
            suggestions.append(
                SubstitutionSuggestion(
                    missing_ingredient=ingredient,
                    substitutes=list(subs),
                )
            )
    return suggestions


# ── Core matcher ─────────────────────────────────────────────────────

class RecipeMatcher:
    """Match user ingredients against a recipe database.

    Parameters
    ----------
    recipes_path : str or Path or None
        Path to the JSON recipe file.  Defaults to
        ``data/recipes.json`` relative to the project root.
    staples : list[str] or None
        Pantry staples to exclude from required-ingredient checks.
        Defaults to ``config.PANTRY_STAPLES``.
    substitution_map : dict[str, list[str]] or None
        ``{ingredient: [substitute, …]}`` lookup.
        Defaults to ``config.SUBSTITUTION_MAP``.
    max_missing : int
        Maximum number of missing required ingredients for a recipe to
        qualify as a *near* match.  Defaults to
        ``config.MAX_MISSING_INGREDIENTS`` (2).

    Raises
    ------
    FileNotFoundError
        If the recipes JSON file does not exist.
    json.JSONDecodeError
        If the file is not valid JSON.
    KeyError
        If the JSON lacks the expected ``"recipes"`` top-level key.
    """

    def __init__(
        self,
        recipes_path: str | Path | None = None,
        staples: list[str] | None = None,
        substitution_map: dict[str, list[str]] | None = None,
        max_missing: int = MAX_MISSING_INGREDIENTS,
    ) -> None:
        self._recipes_path = Path(recipes_path or _DEFAULT_RECIPES_PATH)
        self._staples: set[str] = {_normalise(s) for s in (staples or PANTRY_STAPLES)}
        self._substitution_map: dict[str, list[str]] = (
            substitution_map if substitution_map is not None else dict(SUBSTITUTION_MAP)
        )
        self._max_missing: int = max_missing

        # Load & validate ─────────────────────────────────────────────
        with open(self._recipes_path, encoding="utf-8") as fh:
            data = json.load(fh)

        if "recipes" not in data:
            raise KeyError(
                f"Expected top-level 'recipes' key in {self._recipes_path}"
            )

        self._recipes: list[dict[str, Any]] = data["recipes"]

        # Pre-compute the normalised required & optional sets per recipe
        # so we don't redo this on every ``match()`` call.
        for recipe in self._recipes:
            recipe["_req_set"] = {
                _normalise(i) for i in recipe.get("required", [])
            } - self._staples
            recipe["_opt_set"] = {
                _normalise(i) for i in recipe.get("optional", [])
            } - self._staples

    # ── Public API ───────────────────────────────────────────────────

    @property
    def recipes(self) -> list[dict[str, Any]]:
        """Return the loaded recipe list (read-only copy)."""
        return list(self._recipes)

    @property
    def recipe_count(self) -> int:
        """Number of recipes in the database."""
        return len(self._recipes)

    # ── match ────────────────────────────────────────────────────────

    def match(self, available_ingredients: list[str]) -> dict[str, Any]:
        """Find recipes the user can make with *available_ingredients*.

        Parameters
        ----------
        available_ingredients : list[str]
            Ingredient labels (e.g. from the ML classifier) the user has.

        Returns
        -------
        dict
            Serialisable dict with three keys:

            * ``"exact"`` – list of :class:`RecipeMatch` dicts for recipes
              where every required ingredient is available, sorted by
              descending number of required ingredients (complexity), then
              alphabetically by title.
            * ``"near"`` – list of :class:`RecipeMatch` dicts for recipes
              missing ≤ ``max_missing`` required ingredients, sorted by
              descending coverage score, then alphabetically by title.
            * ``"stats"`` – summary statistics as a :class:`MatchStats` dict.

        Notes
        -----
        Pantry staples are stripped from each recipe's required set
        *before* matching, so the user never needs to photograph salt.

        Optional ingredients contribute a small bonus to the score so
        that — among recipes with identical required-coverage — the one
        where the user also has optional extras ranks higher.
        """
        avail: set[str] = {_normalise(i) for i in available_ingredients}

        exact: list[RecipeMatch] = []
        near: list[RecipeMatch] = []

        for recipe in self._recipes:
            req: set[str] = recipe["_req_set"]
            opt: set[str] = recipe["_opt_set"]

            if not req:
                # Safety: skip recipes with an empty required set.
                continue

            missing: set[str] = req - avail
            required_score: float = len(req & avail) / len(req)

            # Optional bonus (small uplift, capped)
            optional_hits: list[str] = sorted(opt & avail)
            optional_bonus: float = min(
                len(optional_hits) * _OPTIONAL_BONUS_WEIGHT,
                _MAX_OPTIONAL_BONUS,
            )
            composite_score: float = round(required_score + optional_bonus, 4)

            if not missing:
                exact.append(
                    RecipeMatch(
                        recipe=_public_recipe(recipe),
                        match_type="exact",
                        match_score=composite_score,
                        missing_ingredients=[],
                        substitution_suggestions=[],
                        optional_hits=optional_hits,
                    )
                )
            elif 0 < len(missing) <= self._max_missing and (req & avail):
                subs = check_substitutions(missing, self._substitution_map)
                near.append(
                    RecipeMatch(
                        recipe=_public_recipe(recipe),
                        match_type="near",
                        match_score=composite_score,
                        missing_ingredients=sorted(missing),
                        substitution_suggestions=subs,
                        optional_hits=optional_hits,
                    )
                )

        # Sort: exact → most complex first (more ingredients = more
        # "impressive"), tiebreak alphabetically.
        exact.sort(key=lambda m: (-len(m.recipe.get("required", [])), m.recipe["title"]))

        # Sort: near → highest score first, tiebreak alphabetically.
        near.sort(key=lambda m: (-m.match_score, m.recipe["title"]))

        stats = MatchStats(
            total_recipes=len(self._recipes),
            exact_count=len(exact),
            near_count=len(near),
            ingredients_used=sorted(avail),
            recipes_checked=len(self._recipes),
        )

        result = MatchResult(exact=exact, near=near, stats=stats)
        return result.to_dict()

    # ── get_all_ingredients ──────────────────────────────────────────

    def get_all_ingredients(self) -> list[str]:
        """Return a sorted list of every unique ingredient across all recipes.

        This covers *required*, *optional*, and *staples* fields,
        giving a complete view of the recipe database's vocabulary.

        Returns
        -------
        list[str]
            Deduplicated, sorted ingredient labels.
        """
        seen: set[str] = set()
        for recipe in self._recipes:
            for key in ("required", "optional", "staples"):
                for ing in recipe.get(key, []):
                    seen.add(_normalise(ing))
        return sorted(seen)

    # ── get_coverage_stats ───────────────────────────────────────────

    def get_coverage_stats(
        self,
        ingredients: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return per-ingredient coverage analytics.

        Parameters
        ----------
        ingredients : list[str] or None
            If given, only report coverage for these ingredients.
            If ``None``, report for every ingredient found across all
            recipes.

        Returns
        -------
        dict
            ``{ ingredient: { "required_in": int, "optional_in": int,
            "total_recipes": int } }`` for each queried ingredient.

        Example
        -------
        >>> matcher.get_coverage_stats(["onion", "tomato"])
        {'onion': {'required_in': 25, 'optional_in': 5, 'total_recipes': 47},
         'tomato': {'required_in': 20, 'optional_in': 2, 'total_recipes': 47}}
        """
        targets: list[str]
        if ingredients is not None:
            targets = [_normalise(i) for i in ingredients]
        else:
            targets = self.get_all_ingredients()

        stats: dict[str, dict[str, int]] = {}
        for ing in targets:
            req_count = sum(
                1 for r in self._recipes if ing in r["_req_set"]
            )
            opt_count = sum(
                1 for r in self._recipes if ing in r["_opt_set"]
            )
            stats[ing] = {
                "required_in": req_count,
                "optional_in": opt_count,
                "total_recipes": len(self._recipes),
            }
        return stats

    # ── coverage_report ──────────────────────────────────────────────

    def coverage_report(self, *, top_n: int = 10) -> str:
        """Generate a human-readable coverage report.

        The report includes:

        1. **Per-ingredient reach** – how many recipes each ingredient
           unlocks (required + optional), sorted descending.
        2. **Top 2-ingredient combos** – pairs that appear together in
           the most recipes' required lists.
        3. **Top 3-ingredient combos** – triples that co-occur most
           frequently.

        Parameters
        ----------
        top_n : int
            Number of entries to show in each section (default 10).

        Returns
        -------
        str
            Formatted multi-line report string.
        """
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("PantryPal — Ingredient Coverage Report")
        lines.append("=" * 60)

        # 1. Per-ingredient reach
        lines.append(f"\n{'Ingredient':<20} {'Required in':>12} {'Optional in':>12}")
        lines.append("-" * 46)
        all_stats = self.get_coverage_stats()
        ranked = sorted(
            all_stats.items(),
            key=lambda kv: -(kv[1]["required_in"] + kv[1]["optional_in"]),
        )
        for ing, s in ranked[:top_n]:
            lines.append(
                f"{ing:<20} {s['required_in']:>12} {s['optional_in']:>12}"
            )

        # 2. Top 2-ingredient combos (by co-occurrence in required)
        lines.append(f"\n{'Top 2-ingredient combos':=^46}")
        pair_counts: Counter[tuple[str, str]] = Counter()
        for r in self._recipes:
            req_sorted = sorted(r["_req_set"] - self._staples)
            for combo in combinations(req_sorted, 2):
                pair_counts[combo] += 1
        for combo, count in pair_counts.most_common(top_n):
            lines.append(f"  {' + '.join(combo):<36} {count:>4} recipes")

        # 3. Top 3-ingredient combos
        lines.append(f"\n{'Top 3-ingredient combos':=^46}")
        triple_counts: Counter[tuple[str, ...]] = Counter()
        for r in self._recipes:
            req_sorted = sorted(r["_req_set"] - self._staples)
            for combo in combinations(req_sorted, 3):
                triple_counts[combo] += 1
        for combo, count in triple_counts.most_common(top_n):
            lines.append(f"  {' + '.join(combo):<36} {count:>4} recipes")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)


# ── Private helpers ──────────────────────────────────────────────────

def _public_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Strip internal keys (``_req_set``, ``_opt_set``) before returning.

    Returns a shallow copy so the original in-memory recipe list is
    not mutated.
    """
    return {k: v for k, v in recipe.items() if not k.startswith("_")}


# ── CLI demo ─────────────────────────────────────────────────────────

def _demo() -> None:
    """Run a quick interactive demo when executed as ``python matching.py``.

    Demonstrates exact/near matching, substitution suggestions, coverage
    stats, and the full coverage report.
    """
    print("=" * 60)
    print("  PantryPal — Recipe Matching Engine Demo")
    print("=" * 60)

    matcher = RecipeMatcher()
    print(f"\nLoaded {matcher.recipe_count} recipes from {_DEFAULT_RECIPES_PATH}")
    print(f"Known ingredients: {len(matcher.get_all_ingredients())}")

    # ── Demo 1: simple match ─────────────────────────────────────────
    demo_ingredients = ["onion", "tomato", "potato", "ginger", "garlic"]
    print(f"\n--- Demo 1: match({demo_ingredients}) ---")
    result = matcher.match(demo_ingredients)

    print(f"\n  Exact matches: {result['stats']['exact_count']}")
    for m in result["exact"]:
        print(f"    ✅ {m['recipe']['title']:<30} score={m['match_score']:.2f}")
        if m["optional_hits"]:
            print(f"       optional hits: {', '.join(m['optional_hits'])}")

    print(f"\n  Near matches:  {result['stats']['near_count']}")
    for m in result["near"][:5]:  # show top 5
        print(f"    🔸 {m['recipe']['title']:<30} score={m['match_score']:.2f}")
        print(f"       missing: {', '.join(m['missing_ingredients'])}")
        for sub in m["substitution_suggestions"]:
            print(
                f"       💡 {sub['missing_ingredient']} → "
                f"{', '.join(sub['substitutes'])}"
            )

    # ── Demo 2: minimal ingredients ──────────────────────────────────
    demo2 = ["egg", "bread"]
    print(f"\n--- Demo 2: match({demo2}) ---")
    result2 = matcher.match(demo2)
    print(f"  Exact: {result2['stats']['exact_count']}  |  "
          f"Near: {result2['stats']['near_count']}")
    for m in result2["exact"]:
        print(f"    ✅ {m['recipe']['title']}")
    for m in result2["near"][:3]:
        print(f"    🔸 {m['recipe']['title']:<30} missing: "
              f"{', '.join(m['missing_ingredients'])}")

    # ── Demo 3: coverage report ──────────────────────────────────────
    print(f"\n--- Demo 3: Coverage Report ---")
    print(matcher.coverage_report(top_n=8))


if __name__ == "__main__":
    try:
        _demo()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("Make sure data/recipes.json exists.", file=sys.stderr)
        sys.exit(1)
