"""Deterministic high-precision decimal arithmetic layer.

All financial math in the engine runs under a fixed decimal Context rather than
binary IEEE-754 floats so calculations are reproducible and free of rounding drift.
"""

from __future__ import annotations

from decimal import (
    Context,
    Decimal,
    InvalidOperation,
    ROUND_HALF_EVEN,
    localcontext,
)
from typing import Union

DecimalInput = Union[Decimal, int, str]

DEFAULT_PRECISION = 34
ENGINE_CONTEXT = Context(prec=DEFAULT_PRECISION, rounding=ROUND_HALF_EVEN)

ZERO = Decimal("0")
ONE = Decimal("1")
TWO = Decimal("2")
HUNDRED = Decimal("100")
BPS_DIVISOR = Decimal("10000")
MONEY_QUANTUM = Decimal("0.01")
RATE_QUANTUM = Decimal("0.00000001")


def to_decimal(
    value: Decimal | int | str | float,
    *,
    field_name: str = "value",
    allow_float: bool = False,
) -> Decimal:
    """Convert an exact numeric input into a finite Decimal.

    Binary floats are rejected by default to prevent IEEE-754 representation drift
    from entering the pricing pipeline.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a numeric value, not bool")

    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be empty")
        try:
            result = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} is not a valid decimal: {value!r}") from exc
    elif isinstance(value, float):
        if not allow_float:
            raise TypeError(
                f"{field_name} received float {value!r}; pass Decimal, int, or str instead"
            )
        result = Decimal(str(value))
    else:
        raise TypeError(
            f"{field_name} has unsupported type {type(value).__name__}; expected Decimal, int, or str"
        )

    if not result.is_finite():
        raise ValueError(f"{field_name} must be finite, got {result}")
    return result


def dec_add(a: DecimalInput, b: DecimalInput) -> Decimal:
    """Add two values under ENGINE_CONTEXT."""
    da, db = to_decimal(a), to_decimal(b)
    with localcontext(ENGINE_CONTEXT):
        return da + db


def dec_sub(a: DecimalInput, b: DecimalInput) -> Decimal:
    """Subtract b from a under ENGINE_CONTEXT."""
    da, db = to_decimal(a), to_decimal(b)
    with localcontext(ENGINE_CONTEXT):
        return da - db


def dec_mul(a: DecimalInput, b: DecimalInput) -> Decimal:
    """Multiply two values under ENGINE_CONTEXT."""
    da, db = to_decimal(a), to_decimal(b)
    with localcontext(ENGINE_CONTEXT):
        return da * db


def dec_div(a: DecimalInput, b: DecimalInput) -> Decimal:
    """Divide a by b under ENGINE_CONTEXT, rejecting division by zero."""
    da, db = to_decimal(a), to_decimal(b)
    if db == ZERO:
        raise ZeroDivisionError("Division by zero in decimal arithmetic")
    with localcontext(ENGINE_CONTEXT):
        return da / db


def dec_pow(base: DecimalInput, exponent: Decimal | int | str) -> Decimal:
    """Compute base ** exponent under ENGINE_CONTEXT."""
    dbase = to_decimal(base, field_name="base")
    if isinstance(exponent, int) and not isinstance(exponent, bool):
        with localcontext(ENGINE_CONTEXT):
            return dbase ** exponent

    dexp = to_decimal(exponent, field_name="exponent")
    if dexp == dexp.to_integral_value():
        with localcontext(ENGINE_CONTEXT):
            return dbase ** int(dexp)

    if dbase <= ZERO:
        raise ValueError(
            f"Base must be strictly positive for fractional exponentiation, got {dbase}"
        )
    with localcontext(ENGINE_CONTEXT):
        return dbase ** dexp


def dec_exp(value: DecimalInput) -> Decimal:
    """Compute e ** value under ENGINE_CONTEXT."""
    dval = to_decimal(value, field_name="value")
    with localcontext(ENGINE_CONTEXT):
        return dval.exp()


def dec_ln(value: DecimalInput) -> Decimal:
    """Compute natural logarithm of a strictly positive value under ENGINE_CONTEXT."""
    dval = to_decimal(value, field_name="value")
    if dval <= ZERO:
        raise ValueError(f"Logarithm requires strictly positive input, got {dval}")
    with localcontext(ENGINE_CONTEXT):
        return dval.ln()


def quantize(
    value: DecimalInput,
    quantum: Decimal = MONEY_QUANTUM,
    rounding: str = ROUND_HALF_EVEN,
) -> Decimal:
    """Round a Decimal to the specified quantum."""
    dval = to_decimal(value)
    with localcontext(ENGINE_CONTEXT) as ctx:
        ctx.rounding = rounding
        return dval.quantize(quantum)


def quantize_money(value: DecimalInput, places: int = 2) -> Decimal:
    """Round a monetary value to `places` decimal places using half-even rounding."""
    if places < 0:
        raise ValueError(f"places must be non-negative, got {places}")
    quantum = Decimal(1).scaleb(-places)
    return quantize(value, quantum=quantum, rounding=ROUND_HALF_EVEN)


def approx_equal(
    a: DecimalInput,
    b: DecimalInput,
    tolerance: DecimalInput = Decimal("1e-9"),
) -> bool:
    """Return True if |a - b| <= tolerance."""
    da = to_decimal(a, field_name="a")
    db = to_decimal(b, field_name="b")
    dtol = to_decimal(tolerance, field_name="tolerance")
    if dtol < ZERO:
        raise ValueError(f"tolerance must be non-negative, got {dtol}")
    with localcontext(ENGINE_CONTEXT):
        return abs(da - db) <= dtol
