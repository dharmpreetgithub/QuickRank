"""Curated general knowledge the catalogue does not contain: which product types make up a meal or a recipe.

This is not product data. It names product *types*; the products, prices and stock always come from the
catalogue through the tools. Items a recipe needs that the simulated catalogue does not stock are listed
as `missing`, so the assistant can say so instead of substituting something else.
"""
from __future__ import annotations

# type_key -> priority (lower = more essential), used when a budget forces items out
MEALS: dict[str, dict] = {
    "breakfast": {"types": [("bread", 1), ("milk", 1), ("eggs", 2), ("butter", 2), ("banana", 3), ("tea", 3)],
                  "veg_swap": {"eggs": "cornflakes"}, "missing": []},
    "snacks for a party": {"types": [("chips", 1), ("namkeen", 1), ("soft_drink", 1), ("biscuits", 2), ("popcorn", 3)],
                           "veg_swap": {}, "missing": []},
    "evening tea": {"types": [("tea", 1), ("milk", 1), ("biscuits", 1), ("sugar", 2), ("namkeen", 3)],
                    "veg_swap": {}, "missing": []},
}

RECIPES: dict[str, dict] = {
    "paneer butter masala": {"types": ["paneer", "butter", "tomato", "onion", "garlic", "ginger", "green_chilli",
                                       "coriander", "cooking_oil"],
                             "missing": ["fresh cream", "cashews", "garam masala", "kasuri methi", "red chilli powder"]},
    "dal tadka": {"types": ["toor_dal", "onion", "tomato", "garlic", "ginger", "green_chilli", "cumin", "turmeric",
                            "ghee", "coriander"],
                  "missing": ["red chilli powder", "hing"]},
    "aloo paratha": {"types": ["atta", "potato", "onion", "green_chilli", "coriander", "butter", "salt"],
                     "missing": ["ajwain"]},
    "egg curry": {"types": ["eggs", "onion", "tomato", "garlic", "ginger", "green_chilli", "turmeric", "cooking_oil",
                            "coriander"],
                  "missing": ["garam masala", "red chilli powder"]},
    "masala chai": {"types": ["tea", "milk", "sugar", "ginger"], "missing": ["cardamom"]},
    "khichdi": {"types": ["rice", "moong_dal", "turmeric", "ghee", "cumin", "salt"], "missing": []},
}

# Requests the catalogue can't answer: no nutrition, ingredient, health, rating or review data exists.
UNSUPPORTED_ATTRIBUTES = ("protein", "calorie", "calories", "healthy", "healthier", "healthiest", "weight loss",
                          "diabetic", "diabetes", "best rated", "top rated", "rated", "nutrition", "nutritious",
                          "sugar free", "sugar-free", "low sugar", "gluten", "keto", "organic", "vitamin", "fibre",
                          "fiber", "ingredients list", "rating", "ratings", "review", "reviews", "allergen",
                          "vegan", "jain", "halal", "lactose", "dairy free", "dairy-free")
DIET_ATTRIBUTES = ("vegan", "jain", "halal", "lactose", "dairy free", "dairy-free")
