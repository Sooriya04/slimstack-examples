"""Unit conversion tools using SlimStack's @tool decorator."""

from __future__ import annotations

import math

from slimstack import Tool, tool

# Factor to multiply by to convert into the category's base unit.
_LINEAR_CATEGORIES: dict[str, tuple[str, dict[str, float]]] = {
    "length": (
        "m",
        {
            "mm": 0.001,
            "cm": 0.01,
            "m": 1.0,
            "km": 1000.0,
            "in": 0.0254,
            "ft": 0.3048,
            "yd": 0.9144,
            "mi": 1609.344,
        },
    ),
    "weight": (
        "g",
        {
            "mg": 0.001,
            "g": 1.0,
            "kg": 1000.0,
            "t": 1_000_000.0,
            "oz": 28.349523125,
            "lb": 453.59237,
        },
    ),
    "volume": (
        "l",
        {
            "ml": 0.001,
            "l": 1.0,
            "cup": 0.2365882365,
            "pt": 0.473176473,
            "qt": 0.946352946,
            "gal": 3.785411784,
            "floz": 0.0295735295625,
        },
    ),
    "speed": (
        "mps",
        {
            "mps": 1.0,
            "kmh": 1000.0 / 3600.0,
            "mph": 1609.344 / 3600.0,
            "kn": 1852.0 / 3600.0,
        },
    ),
    "time": (
        "s",
        {
            "ms": 0.001,
            "s": 1.0,
            "min": 60.0,
            "h": 3600.0,
            "d": 86400.0,
        },
    ),
    "data": (
        "b",
        {
            "b": 1.0,
            "kb": 1024.0,
            "mb": 1024.0**2,
            "gb": 1024.0**3,
            "tb": 1024.0**4,
        },
    ),
}

_ALIASES: dict[str, str] = {
    # length
    "millimeter": "mm",
    "millimeters": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "inch": "in",
    "inches": "in",
    "foot": "ft",
    "feet": "ft",
    "yard": "yd",
    "yards": "yd",
    "mile": "mi",
    "miles": "mi",
    # weight
    "milligram": "mg",
    "milligrams": "mg",
    "gram": "g",
    "grams": "g",
    "kilogram": "kg",
    "kilograms": "kg",
    "ton": "t",
    "tons": "t",
    "tonne": "t",
    "tonnes": "t",
    "ounce": "oz",
    "ounces": "oz",
    "pound": "lb",
    "pounds": "lb",
    "lbs": "lb",
    # temperature
    "celsius": "c",
    "degc": "c",
    "°c": "c",
    "fahrenheit": "f",
    "degf": "f",
    "°f": "f",
    "kelvin": "k",
    # volume
    "milliliter": "ml",
    "milliliters": "ml",
    "liter": "l",
    "liters": "l",
    "litre": "l",
    "litres": "l",
    "cups": "cup",
    "pint": "pt",
    "pints": "pt",
    "quart": "qt",
    "quarts": "qt",
    "gallon": "gal",
    "gallons": "gal",
    "fl_oz": "floz",
    # speed
    "m/s": "mps",
    "km/h": "kmh",
    "kph": "kmh",
    "mi/h": "mph",
    "knot": "kn",
    "knots": "kn",
    # time
    "millisecond": "ms",
    "milliseconds": "ms",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "minute": "min",
    "minutes": "min",
    "hr": "h",
    "hrs": "h",
    "hour": "h",
    "hours": "h",
    "day": "d",
    "days": "d",
    # data (binary 1024-based)
    "byte": "b",
    "bytes": "b",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "megabyte": "mb",
    "megabytes": "mb",
    "gigabyte": "gb",
    "gigabytes": "gb",
    "terabyte": "tb",
    "terabytes": "tb",
}

_UNIT_TO_CATEGORY: dict[str, str] = {
    unit: category
    for category, (_, units) in _LINEAR_CATEGORIES.items()
    for unit in units
}
_UNIT_TO_CATEGORY.update({"c": "temperature", "f": "temperature", "k": "temperature"})


def _normalize_unit(unit: str) -> str:
    cleaned = unit.strip().lower()
    if not cleaned:
        raise ValueError("Unit must not be empty.")
    return _ALIASES.get(cleaned, cleaned)


def _format_number(value: float) -> str:
    if value == 0:
        return "0"
    rounded = round(value, 6)
    return f"{rounded:.6f}".rstrip("0").rstrip(".")


def _convert_temperature(value: float, src: str, dst: str) -> float:
    if src == "c":
        celsius = value
    elif src == "f":
        celsius = (value - 32.0) * 5.0 / 9.0
    else:
        celsius = value - 273.15

    if celsius < -273.15 - 1e-9:
        raise ValueError("Temperature cannot be below absolute zero (-273.15 °C / 0 K).")

    if dst == "c":
        return celsius
    if dst == "f":
        return celsius * 9.0 / 5.0 + 32.0
    return celsius + 273.15


@tool
def convert_unit(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a numeric value between compatible units (data uses binary 1024-based units).

    Args:
        value: Numeric value to convert.
        from_unit: Source unit (e.g., 'km', 'lb', 'c', 'mph', 'gb').
        to_unit: Target unit in the same category (e.g., 'mi', 'kg', 'f', 'kmh', 'mb').
    """
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"value must be a finite number, got {value!r}.")

    src = _normalize_unit(from_unit)
    dst = _normalize_unit(to_unit)

    src_cat = _UNIT_TO_CATEGORY.get(src)
    dst_cat = _UNIT_TO_CATEGORY.get(dst)
    if src_cat is None:
        raise ValueError(f"Unsupported unit: {from_unit!r}.")
    if dst_cat is None:
        raise ValueError(f"Unsupported unit: {to_unit!r}.")
    if src_cat != dst_cat:
        raise ValueError(
            f"Cannot convert between incompatible units {from_unit!r} ({src_cat}) "
            f"and {to_unit!r} ({dst_cat})."
        )

    if src == dst:
        converted = float(value)
    elif src_cat == "temperature":
        converted = _convert_temperature(float(value), src, dst)
    else:
        _, factors = _LINEAR_CATEGORIES[src_cat]
        converted = float(value) * factors[src] / factors[dst]

    return f"{_format_number(float(value))} {src} = {_format_number(converted)} {dst}"


@tool
def list_supported_units() -> str:
    """List all supported unit conversion categories and canonical unit codes."""
    lines = [
        f"{cat}: {', '.join(units.keys())}"
        for cat, (_, units) in _LINEAR_CATEGORIES.items()
    ]
    lines.append("temperature: c, f, k")
    return "\n".join(lines)


UNIT_TOOLS: list[Tool] = [
    convert_unit,
    list_supported_units,
]
