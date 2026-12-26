"""Pack-size pricing for the simulated catalogue, with explicit unit conversion.

A product type lists its pack sizes in CATALOG_SPEC with the base price of the first size. A larger pack
costs base_price * ratio ** PACK_EXPONENT (a mild volume discount), where ratio compares the two packs
in the same physical measure.

The bug this module fixes (present in release artifacts-v2): the simulator computed ratio as
size.value / first.value even when the units differed, so "1 kg" against "4 pc" gave 1000 / 4 = 250 and
an apple pack cost Rs 11,636-27,267, while "6 pc" against "1 kg" gave 0.006 and mangoes cost Rs 1-2.
Now pieces are converted with the type's declared piece size (PIECE_SIZE in catalog_spec), and comparing
two different measures without one raises UnitMismatch instead of producing a price.
"""
from __future__ import annotations

from quickrank.text.normalize import Size

PACK_EXPONENT = 0.9


class UnitMismatch(ValueError):
    """Two pack sizes are in different measures and the type declares no conversion between them."""


def measure(size: Size, piece: Size | None = None) -> Size:
    """A pack size in grams or millilitres when a piece size is given, else unchanged (g | ml | pc)."""
    if size.unit == "pc" and piece is not None:
        if piece.unit == "pc":
            raise ValueError("a piece size must be in g or ml")
        return Size(round(size.value * piece.value, 3), piece.unit)
    return size


def pack_ratio(size: Size, first: Size, piece: Size | None = None) -> float:
    """How many times larger `size` is than `first`, in one physical measure."""
    a, b = measure(size, piece), measure(first, piece)
    if a.unit != b.unit:
        raise UnitMismatch(f"cannot compare {size.value:g} {size.unit} with {first.value:g} {first.unit}"
                           " without a piece size")
    if a.value <= 0 or b.value <= 0:
        raise ValueError("pack sizes must be positive")
    return a.value / b.value


def pack_price(base_price: float, size: Size, first: Size, piece: Size | None = None,
               premium: float = 1.0, variant_factor: float = 1.0) -> float:
    """Simulated shelf price of a pack, before rounding to whole rupees."""
    return base_price * pack_ratio(size, first, piece) ** PACK_EXPONENT * premium * variant_factor
