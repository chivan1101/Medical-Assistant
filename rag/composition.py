"""Parse active ingredients out of composition bullets.

Leaflets list a combination like:

    • Paracetamol 500 mg
    • Caffeine 30 mg

Knowing the ingredient list lets the prompt treat a combination as a combination —
asking how the components relate — instead of answering as if a single molecule
were involved.
"""

from __future__ import annotations

import re

# "• Name 500 mg" / "- Name 0.35 mg" / "• Vitamin C 50 mg"
BULLET = re.compile(
    r"[•·\-*]\s*([A-Z][A-Za-z0-9'’\- ]{2,40}?)\s+(\d+(?:[.,]\d+)?\s*(?:mg|mcg|g|IU|ml|%))"
)


def extract_ingredients(passage_texts: list[str]) -> list[dict]:
    """Distinct (name, strength) pairs, in the order the passages list them."""
    found: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for text in passage_texts:
        for name, strength in BULLET.findall(text):
            clean_name = " ".join(name.split())
            clean_strength = " ".join(strength.split())
            key = (clean_name.lower(), clean_strength.lower())
            if key in seen:
                continue
            seen.add(key)
            found.append({"name": clean_name, "strength": clean_strength})
    return found


def is_combination(ingredients: list[dict]) -> bool:
    return len({i["name"].lower() for i in ingredients}) >= 2


# Vocabulary that would indicate a passage explains how components combine.
RELATIONSHIP = re.compile(
    r"synerg|additive|enhanc|potentiat|in combination|combined with|together with|"
    r"interact|adjuvant|complement",
    re.IGNORECASE,
)


def states_relationship(passage_texts: list[str]) -> bool:
    """Does any passage describe how the ingredients relate?"""
    return any(RELATIONSHIP.search(text) for text in passage_texts)
