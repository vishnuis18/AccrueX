"""Safeguarded Yield-to-Maturity (YTM) root-finder using Newton-Raphson with bisection fallback."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from bond_engine.decimal_math import (
    ONE,
    TWO,
    ZERO,
    dec_add,
    dec_div,
    dec_mul,
    dec_pow,
    dec_sub,
    to_decimal,
)
from bond_engine.io.validator import validate_bond
from bond_engine.models.bond import Bond, BondValidationError
from bond_engine.pricing.pricer import compute_accrued_interest
from bond_engine.schedule.generator import BondSchedule, build_schedule


@dataclass(frozen=True)
class YieldSolveResult:
    """Diagnostics and converged yield output from the YTM root-finder."""

    bond_id: str
    target_price: Decimal
    price_type: str
    target_dirty_price: Decimal
    yield_rate: Decimal
    implied_dirty_price: Decimal
    implied_clean_price: Decimal
    residual: Decimal
    iterations: int
    newton_steps: int
    bisection_steps: int
    converged: bool


def _price_and_derivative(
    schedule: BondSchedule,
    yield_rate: Decimal,
    frequency: int,
) -> tuple[Decimal, Decimal]:
    """Evaluate dirty price P(y) and exact first derivative dP/dy at yield_rate."""
    effective_freq = Decimal(max(frequency, 1))
    per_period_base = dec_add(ONE, dec_div(yield_rate, effective_freq))
    if per_period_base <= ZERO:
        raise ValueError(
            f"Yield {yield_rate} violates domain constraint 1 + y / {effective_freq} > 0"
        )

    price = ZERO
    weighted_pv_sum = ZERO

    for cf in schedule.cash_flows:
        exponent = dec_mul(effective_freq, cf.time_years)
        df = dec_div(ONE, dec_pow(per_period_base, exponent))
        pv = dec_mul(cf.total_amount, df)
        price = dec_add(price, pv)
        weighted_pv_sum = dec_add(weighted_pv_sum, dec_mul(cf.time_years, pv))

    derivative = -dec_div(weighted_pv_sum, per_period_base)
    return price, derivative


def _bracket_yield(
    schedule: BondSchedule,
    target_dirty: Decimal,
    frequency: int,
    initial_guess: Decimal,
) -> tuple[Decimal, Decimal]:
    """Find [y_low, y_high] inside (-freq, +inf) with P(y_low) >= target >= P(y_high)."""
    domain_floor = -Decimal(max(frequency, 1))
    y_low = max(initial_guess, dec_add(domain_floor, Decimal("0.01")))
    y_high = max(initial_guess, Decimal("0.10"))

    if y_low >= y_high:
        y_high = dec_add(y_low, Decimal("0.10"))

    # Expand lower bound toward domain_floor until P(y_low) >= target_dirty
    for _ in range(120):
        p_low, _ = _price_and_derivative(schedule, y_low, frequency)
        if p_low >= target_dirty:
            break
        y_low = dec_div(dec_add(y_low, domain_floor), TWO)
    else:
        raise ValueError("Unable to bracket lower YTM bound within valid yield domain")

    # Expand upper bound upward until P(y_high) <= target_dirty
    step = Decimal("0.10")
    for _ in range(120):
        p_high, _ = _price_and_derivative(schedule, y_high, frequency)
        if p_high <= target_dirty:
            break
        y_low = y_high
        y_high = dec_add(y_high, step)
        step = dec_mul(step, Decimal("4"))
    else:
        raise ValueError("Unable to bracket upper YTM bound for target price")

    return y_low, y_high


def solve_ytm(
    bond: Bond,
    *,
    target_price: Decimal | int | str | None = None,
    price_type: str = "dirty",
    initial_guess: Decimal | int | str | None = None,
    tolerance: Decimal | str = Decimal("1e-15"),
    max_iterations: int = 150,
) -> YieldSolveResult:
    """Solve implied Yield-to-Maturity for a Bond using safeguarded Newton-Bisection.

    Maintains a strict monotonic bracket [y_low, y_high] inside the valid yield domain
    (-effective_freq, +inf) and takes Newton-Raphson steps when they remain strictly
    interior and contract rapidly, falling back to bisection otherwise.
    """
    validated = validate_bond(bond)
    normalized_type = price_type.strip().lower()
    if normalized_type not in {"dirty", "clean"}:
        raise ValueError(f"price_type must be 'dirty' or 'clean', got {price_type!r}")

    raw_target = target_price if target_price is not None else validated.market_price
    if raw_target is None:
        raise BondValidationError(
            f"Bond {validated.bond_id!r} requires target_price or market_price to solve YTM"
        )
    target = to_decimal(raw_target, field_name="target_price")
    if target <= ZERO and normalized_type == "dirty":
        raise BondValidationError(f"target dirty price must be strictly positive, got {target}")

    tol = to_decimal(tolerance, field_name="tolerance")
    if tol <= ZERO:
        raise ValueError(f"tolerance must be strictly positive, got {tol}")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")

    schedule = build_schedule(validated)
    accrued = compute_accrued_interest(schedule)
    target_dirty = target if normalized_type == "dirty" else dec_add(target, accrued)

    if target_dirty <= ZERO:
        raise BondValidationError(
            f"Implied dirty price (clean + accrued = {target_dirty}) must be strictly positive"
        )

    guess_source = (
        initial_guess
        if initial_guess is not None
        else (validated.yield_rate if validated.yield_rate is not None else validated.coupon_rate)
    )
    guess = to_decimal(guess_source, field_name="initial_guess")

    y_low, y_high = _bracket_yield(schedule, target_dirty, validated.frequency, guess)

    # Check exact bracket boundary hit before iterating
    p_low, _ = _price_and_derivative(schedule, y_low, validated.frequency)
    price_tol = dec_mul(tol, max(ONE, target_dirty))
    if abs(dec_sub(p_low, target_dirty)) <= price_tol:
        return YieldSolveResult(
            bond_id=validated.bond_id,
            target_price=target,
            price_type=normalized_type,
            target_dirty_price=target_dirty,
            yield_rate=y_low,
            implied_dirty_price=p_low,
            implied_clean_price=dec_sub(p_low, accrued),
            residual=dec_sub(p_low, target_dirty),
            iterations=0,
            newton_steps=0,
            bisection_steps=0,
            converged=True,
        )

    p_high, _ = _price_and_derivative(schedule, y_high, validated.frequency)
    if abs(dec_sub(p_high, target_dirty)) <= price_tol:
        return YieldSolveResult(
            bond_id=validated.bond_id,
            target_price=target,
            price_type=normalized_type,
            target_dirty_price=target_dirty,
            yield_rate=y_high,
            implied_dirty_price=p_high,
            implied_clean_price=dec_sub(p_high, accrued),
            residual=dec_sub(p_high, target_dirty),
            iterations=0,
            newton_steps=0,
            bisection_steps=0,
            converged=True,
        )

    # Start strictly inside bracket
    if y_low < guess < y_high:
        y = guess
    else:
        y = dec_div(dec_add(y_low, y_high), TWO)

    prev_step = dec_sub(y_high, y_low)
    newton_steps = 0
    bisection_steps = 0
    converged = False
    price = ZERO
    residual = ZERO

    for iteration in range(1, max_iterations + 1):
        price, deriv = _price_and_derivative(schedule, y, validated.frequency)
        residual = dec_sub(price, target_dirty)

        if abs(residual) <= price_tol or dec_sub(y_high, y_low) <= tol:
            converged = True
            return YieldSolveResult(
                bond_id=validated.bond_id,
                target_price=target,
                price_type=normalized_type,
                target_dirty_price=target_dirty,
                yield_rate=y,
                implied_dirty_price=price,
                implied_clean_price=dec_sub(price, accrued),
                residual=residual,
                iterations=iteration,
                newton_steps=newton_steps,
                bisection_steps=bisection_steps,
                converged=True,
            )

        # Tighten monotonic bracket: P(y) is strictly decreasing in y
        if residual > ZERO:
            y_low = y
        else:
            y_high = y

        # Attempt Newton step if slope is non-zero and step remains strictly inside bracket
        candidate: Decimal | None = None
        if deriv != ZERO:
            newton_delta = dec_div(residual, deriv)
            proposed = dec_sub(y, newton_delta)
            if y_low < proposed < y_high and abs(newton_delta) < dec_mul(Decimal("2"), prev_step):
                candidate = proposed

        if candidate is not None:
            prev_step = abs(dec_sub(candidate, y))
            y = candidate
            newton_steps += 1
        else:
            midpoint = dec_div(dec_add(y_low, y_high), TWO)
            prev_step = abs(dec_sub(midpoint, y))
            y = midpoint
            bisection_steps += 1

    price, _ = _price_and_derivative(schedule, y, validated.frequency)
    residual = dec_sub(price, target_dirty)
    return YieldSolveResult(
        bond_id=validated.bond_id,
        target_price=target,
        price_type=normalized_type,
        target_dirty_price=target_dirty,
        yield_rate=y,
        implied_dirty_price=price,
        implied_clean_price=dec_sub(price, accrued),
        residual=residual,
        iterations=max_iterations,
        newton_steps=newton_steps,
        bisection_steps=bisection_steps,
        converged=converged,
    )
