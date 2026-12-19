"""Text normalisation shared by indexing and query time.

The same function must run on both sides, otherwise index and query tokens
silently diverge. Everything here is deterministic and allocation-light
because it sits on the request path.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_UNIT_ALIASES = {
    "litre": "l", "litres": "l", "liter": "l", "liters": "l", "ltr": "l", "ltrs": "l", "lt": "l",
    "ml": "ml", "mls": "ml", "millilitre": "ml",
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilogram": "kg",
    "g": "g", "gm": "g", "gms": "g", "gram": "g", "grams": "g", "gr": "g",
    "pc": "pc", "pcs": "pc", "piece": "pc", "pieces": "pc", "pack": "pc",
}
_UNITS = set(_UNIT_ALIASES.values())
# "500ml" -> "500 ml", "1.5l" -> "1.5 l"
_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*([a-z]+)")
_NON_ALNUM = re.compile(r"[^a-z0-9.& ]+")
_SPACES = re.compile(r"\s+")

# Canonical base unit and multiplier, so "1 l" and "1000 ml" compare equal.
_BASE = {"ml": ("ml", 1.0), "l": ("ml", 1000.0), "g": ("g", 1.0), "kg": ("g", 1000.0), "pc": ("pc", 1.0)}


def normalize(text: str) -> str:
    """Lower-case, strip punctuation and canonicalise unit spellings."""
    t = text.lower().replace("&", " & ")
    t = _NON_ALNUM.sub(" ", t)

    def _unit(m: re.Match) -> str:
        num, unit = m.group(1), m.group(2)
        canon = _UNIT_ALIASES.get(unit)
        return f"{num} {canon}" if canon else f"{num} {unit}"

    t = _NUM_UNIT.sub(_unit, t)
    toks = [(_UNIT_ALIASES.get(w, w)) for w in _SPACES.split(t.strip()) if w and w != "."]
    return " ".join(toks)


def stem(tok: str) -> str:
    """Very light plural stemming; enough for grocery vocabulary."""
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and not tok[:-1].isdigit():
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in normalize(text).split() if t != "&"]


@dataclass(frozen=True)
class Size:
    value: float
    unit: str  # canonical base unit: ml | g | pc

    @staticmethod
    def of(value: float, unit: str) -> "Size":
        base, mult = _BASE[unit]
        return Size(round(float(value) * mult, 3), base)


def extract_size(norm_text: str) -> tuple[Size | None, str]:
    """Pull the first "<number> <unit>" out of normalised text.

    Returns the parsed size (in base units) and the remaining text.
    """
    toks = norm_text.split()
    for i in range(len(toks) - 1):
        if toks[i + 1] in _UNITS:
            try:
                val = float(toks[i])
            except ValueError:
                continue
            rest = toks[:i] + toks[i + 2:]
            return Size.of(val, toks[i + 1]), " ".join(rest)
    return None, norm_text
