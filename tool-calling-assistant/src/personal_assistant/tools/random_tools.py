"""Random number and password generation tools using stdlib secrets."""

from __future__ import annotations

import secrets
import string

from slimstack import Tool, tool

_MIN_PASSWORD_LENGTH = 4
_MAX_PASSWORD_LENGTH = 128
_SYMBOLS = "!@#$%^&*()-_=+[]{}|;:,.<>?"
_SYS_RNG = secrets.SystemRandom()


@tool
def generate_random_number(min_value: int = 1, max_value: int = 100) -> str:
    """Generate a random integer between min_value and max_value (inclusive).

    Args:
        min_value: Lower bound (inclusive).
        max_value: Upper bound (inclusive).
    """
    if isinstance(min_value, bool) or isinstance(max_value, bool):
        raise ValueError("min_value and max_value must be integers, not booleans.")
    if min_value > max_value:
        raise ValueError(
            f"min_value ({min_value}) must be less than or equal to max_value ({max_value})."
        )
    value = min_value + secrets.randbelow(max_value - min_value + 1)
    return str(value)


@tool
def generate_password(
    length: int = 16,
    include_uppercase: bool = True,
    include_digits: bool = True,
    include_symbols: bool = True,
) -> str:
    """Generate a cryptographically strong random password.

    Args:
        length: Password length between 4 and 128 characters.
        include_uppercase: Include uppercase letters (A-Z).
        include_digits: Include digits (0-9).
        include_symbols: Include punctuation symbols.
    """
    if isinstance(length, bool) or not isinstance(length, int):
        raise ValueError("length must be an integer.")
    if length < _MIN_PASSWORD_LENGTH or length > _MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"length must be between {_MIN_PASSWORD_LENGTH} and {_MAX_PASSWORD_LENGTH}."
        )

    pools: list[str] = [string.ascii_lowercase]
    if include_uppercase:
        pools.append(string.ascii_uppercase)
    if include_digits:
        pools.append(string.digits)
    if include_symbols:
        pools.append(_SYMBOLS)

    alphabet = "".join(pools)
    chars = [secrets.choice(pool) for pool in pools]
    chars.extend(secrets.choice(alphabet) for _ in range(length - len(chars)))
    _SYS_RNG.shuffle(chars)
    return "".join(chars)


RANDOM_TOOLS: list[Tool] = [
    generate_random_number,
    generate_password,
]
