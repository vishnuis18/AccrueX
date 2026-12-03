"""Core fixed-income pricing engine: curve interpolation, discounting, accrued interest, and clean/dirty prices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bond_engine.decimal_math import (
    ONE,
    ZERO,
    dec_add,
    dec_div,
    dec_mul,
    dec_pow,
    dec_sub,
    quantize_money,
    to_decimal,
)
from bond_engine.io.validator import validate_bond
from bond_engine.models.bond import Bond, BondValidationError, CurvePoint
from bond_engine.schedule.generator import BondSchedule, CashFlow, build_schedule


@dataclass(frozen=True)
class CashFlowValuation:
    """Discounted valuation details for a single future cash flow."""

    cash_flow: CashFlow
    discount_rate: Decimal
    discount_factor: Decimal
    present_value: Decimal


@dataclass(frozen=True)
class PricingResult:
    """Complete valuation output for a bond at settlement."""

    bond_id: str
    settlement_date: date
    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price: Decimal
    pricing_mode: str
    yield_rate: Decimal | None
    schedule: BondSchedule
    cash_flow_valuations: tuple[CashFlowValuation, ...]

    @property
    def dirty_price_money(self) -> Decimal:
        """Dirty price rounded to 2 decimal places for display."""
        return quantize_money(self.dirty_price)

    @property
    def clean_price_money(self) -> Decimal:
        """Clean price rounded to 2 decimal places for display."""
        return quantize_money(self.clean_price)

    @property
    def accrued_interest_money(self) -> Decimal:
        """Accrued interest rounded to 2 decimal places for display."""
        return quantize_money(self.accrued_interest)


def _validate_curve(curve: Sequence[CurvePoint]) -> tuple[CurvePoint, ...]:
    points = tuple(curve)
    if not points:
        raise BondValidationError("discount_curve must contain at least one point")

    prev_tenor: Decimal | None = None
    for idx, point in enumerate(points):
        if not point.tenor_years.is_finite() or point.tenor_years <= ZERO:
            raise BondValidationError(
                f"discount_curve[{idx}].tenor_years must be positive, got {point.tenor_years}"
            )
        if prev_tenor is not None and point.tenor_years <= prev_tenor:
            raise BondValidationError(
                f"discount_curve tenors must be strictly increasing ({point.tenor_years} <= {prev_tenor})"
            )
        if not point.zero_rate.is_finite() or point.zero_rate <= -ONE:
            raise BondValidationError(
                f"discount_curve[{idx}].zero_rate must be > -1, got {point.zero_rate}"
            )
        prev_tenor = point.tenor_years
    return points


def _interpolate_validated_curve(points: tuple[CurvePoint, ...], t: Decimal) -> Decimal:
    if t <= points[0].tenor_years:
        return points[0].zero_rate
    if t >= points[-1].tenor_years:
        return points[-1].zero_rate

    for left, right in zip(points, points[1:]):
        if left.tenor_years <= t <= right.tenor_years:
            if t == left.tenor_years:
                return left.zero_rate
            if t == right.tenor_years:
                return right.zero_rate
            weight = dec_div(
                dec_sub(t, left.tenor_years),
                dec_sub(right.tenor_years, left.tenor_years),
            )
            slope_diff = dec_sub(right.zero_rate, left.zero_rate)
            return dec_add(left.zero_rate, dec_mul(weight, slope_diff))

    return points[-1].zero_rate


def interpolate_zero_rate(curve: Sequence[CurvePoint], tenor_years: Decimal) -> Decimal:
    """Piecewise-linear zero-rate interpolation with flat extrapolation at boundaries."""
    points = _validate_curve(curve)
    t = to_decimal(tenor_years, field_name="tenor_years")
    return _interpolate_validated_curve(points, t)


def discount_factor(rate: Decimal, time_years: Decimal, frequency: int) -> Decimal:
    """Compute exact periodic discount factor 1 / (1 + rate / f)^(f * t)."""
    effective_freq = Decimal(max(frequency, 1))
    r = to_decimal(rate, field_name="rate")
    t = to_decimal(time_years, field_name="time_years")

    per_period_base = dec_add(ONE, dec_div(r, effective_freq))
    if per_period_base <= ZERO:
        raise ValueError(
            f"Discount base (1 + rate / frequency) must be positive, got {per_period_base}"
        )

    exponent = dec_mul(effective_freq, t)
    growth_factor = dec_pow(per_period_base, exponent)
    return dec_div(ONE, growth_factor)


def compute_accrued_interest(schedule: BondSchedule) -> Decimal:
    """Compute exact accrued interest from a prebuilt BondSchedule."""
    return dec_mul(schedule.accrued_coupon_base, schedule.accrual_ratio)


def price_schedule(
    bond: Bond,
    schedule: BondSchedule,
    *,
    yield_rate: Decimal | int | str | None = None,
    discount_curve: Sequence[CurvePoint] | None = None,
) -> PricingResult:
    """Price a bond using a prebuilt BondSchedule (fast path for solvers and risk)."""
    if discount_curve is not None and yield_rate is not None:
        raise ValueError("Provide either yield_rate or discount_curve, not both")

    active_curve: tuple[CurvePoint, ...] | None = None
    active_yield: Decimal | None = None

    if discount_curve is not None:
        active_curve = _validate_curve(discount_curve)
        pricing_mode = "discount_curve"
    elif yield_rate is not None:
        active_yield = to_decimal(yield_rate, field_name="yield_rate")
        effective_freq = Decimal(max(bond.frequency, 1))
        if active_yield <= -effective_freq:
            raise BondValidationError(
                f"yield_rate ({active_yield}) must be greater than -{effective_freq}"
            )
        pricing_mode = "flat_yield"
    elif bond.discount_curve is not None:
        active_curve = _validate_curve(bond.discount_curve)
        pricing_mode = "discount_curve"
    elif bond.yield_rate is not None:
        active_yield = bond.yield_rate
        pricing_mode = "flat_yield"
    else:
        raise BondValidationError(
            f"Bond {bond.bond_id!r} requires either yield_rate or discount_curve to compute price"
        )

    valuations: list[CashFlowValuation] = []
    dirty_price = ZERO

    for cf in schedule.cash_flows:
        if active_curve is not None:
            rate = _interpolate_validated_curve(active_curve, cf.time_years)
        else:
            assert active_yield is not None
            rate = active_yield

        df = discount_factor(rate, cf.time_years, bond.frequency)
        pv = dec_mul(cf.total_amount, df)
        dirty_price = dec_add(dirty_price, pv)
        valuations.append(
            CashFlowValuation(
                cash_flow=cf,
                discount_rate=rate,
                discount_factor=df,
                present_value=pv,
            )
        )

    accrued = compute_accrued_interest(schedule)
    clean_price = dec_sub(dirty_price, accrued)

    return PricingResult(
        bond_id=bond.bond_id,
        settlement_date=schedule.settlement_date,
        dirty_price=dirty_price,
        accrued_interest=accrued,
        clean_price=clean_price,
        pricing_mode=pricing_mode,
        yield_rate=active_yield,
        schedule=schedule,
        cash_flow_valuations=tuple(valuations),
    )


def price_bond(
    bond: Bond,
    *,
    yield_rate: Decimal | int | str | None = None,
    discount_curve: Sequence[CurvePoint] | None = None,
) -> PricingResult:
    """Validate a Bond, generate its schedule, and compute dirty/clean price and accrued interest."""
    validated = validate_bond(bond)
    schedule = build_schedule(validated)
    return price_schedule(
        validated,
        schedule,
        yield_rate=yield_rate,
        discount_curve=discount_curve,
    )
