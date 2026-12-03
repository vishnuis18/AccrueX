"""Cash-flow and coupon payment schedule generator."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from bond_engine.daycount.conventions import accrual_fraction, day_count, year_fraction
from bond_engine.decimal_math import ZERO, dec_add, dec_div, dec_mul
from bond_engine.io.validator import validate_bond
from bond_engine.models.bond import Bond


@dataclass(frozen=True)
class CashFlow:
    """Single future payment in a bond's cash-flow schedule."""

    period_index: int
    period_start: date
    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    time_years: Decimal
    period_fraction: Decimal


@dataclass(frozen=True)
class BondSchedule:
    """Complete future cash-flow schedule and current accrual state for a bond."""

    bond_id: str
    settlement_date: date
    coupon_dates: tuple[date, ...]
    cash_flows: tuple[CashFlow, ...]
    current_period_start: date
    current_period_end: date
    accrual_ratio: Decimal
    accrued_coupon_base: Decimal


def _subtract_months(anchor: date, months: int) -> date:
    """Subtract `months` from `anchor` while clamping day to month length."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) - months
    year, zero_based_month = divmod(total_months, 12)
    month = zero_based_month + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(anchor.day, max_day))


def _generate_coupon_periods(
    issue_date: date,
    maturity_date: date,
    frequency: int,
) -> list[tuple[date, date, date]]:
    """Build chronological (period_start, period_end, nominal_period_start) tuples.

    Stepping backward from maturity_date preserves end-of-month anchors and isolates
    any irregular first stub period at the start of the bond's life.
    """
    step_months = 12 // frequency
    periods_rev: list[tuple[date, date, date]] = []

    period_end = maturity_date
    step = 1
    while period_end > issue_date:
        nominal_start = _subtract_months(maturity_date, step * step_months)
        period_start = max(nominal_start, issue_date)
        periods_rev.append((period_start, period_end, nominal_start))
        period_end = nominal_start
        step += 1

    periods_rev.reverse()
    return periods_rev


def build_schedule(bond: Bond) -> BondSchedule:
    """Generate remaining future cash flows and accrual metadata from a validated Bond."""
    validated = validate_bond(bond)
    settle = validated.settlement_date

    if validated.is_zero_coupon:
        future_cf = CashFlow(
            period_index=1,
            period_start=validated.issue_date,
            payment_date=validated.maturity_date,
            coupon_amount=ZERO,
            principal_amount=validated.face_value,
            total_amount=validated.face_value,
            time_years=year_fraction(settle, validated.maturity_date, validated.day_count),
            period_fraction=year_fraction(
                validated.issue_date,
                validated.maturity_date,
                validated.day_count,
            ),
        )
        return BondSchedule(
            bond_id=validated.bond_id,
            settlement_date=settle,
            coupon_dates=(),
            cash_flows=(future_cf,),
            current_period_start=validated.issue_date,
            current_period_end=validated.maturity_date,
            accrual_ratio=ZERO,
            accrued_coupon_base=ZERO,
        )

    raw_periods = _generate_coupon_periods(
        validated.issue_date,
        validated.maturity_date,
        validated.frequency,
    )
    regular_coupon = validated.period_coupon

    coupon_dates: list[date] = []
    future_flows: list[CashFlow] = []
    current_start: date | None = None
    current_end: date | None = None
    accrual_ratio = ZERO
    accrued_coupon_base = regular_coupon

    for period_start, period_end, nominal_start in raw_periods:
        coupon_dates.append(period_end)

        if nominal_start < validated.issue_date:
            # Prorate irregular first stub coupon by convention day count
            actual_stub_days = Decimal(day_count(period_start, period_end, validated.day_count))
            full_period_days = Decimal(day_count(nominal_start, period_end, validated.day_count))
            if full_period_days == ZERO:
                coupon_amt = regular_coupon
            else:
                coupon_amt = dec_mul(regular_coupon, dec_div(actual_stub_days, full_period_days))
        else:
            coupon_amt = regular_coupon

        if period_start <= settle < period_end:
            current_start = period_start
            current_end = period_end
            accrued_coupon_base = coupon_amt
            if settle == period_start:
                accrual_ratio = ZERO
            else:
                accrual_ratio = accrual_fraction(
                    period_start,
                    settle,
                    period_end,
                    validated.day_count,
                )

        if period_end > settle:
            principal_amt = (
                validated.face_value if period_end == validated.maturity_date else ZERO
            )
            future_flows.append(
                CashFlow(
                    period_index=len(future_flows) + 1,
                    period_start=period_start,
                    payment_date=period_end,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=dec_add(coupon_amt, principal_amt),
                    time_years=year_fraction(settle, period_end, validated.day_count),
                    period_fraction=year_fraction(
                        period_start,
                        period_end,
                        validated.day_count,
                    ),
                )
            )

    if current_start is None or current_end is None:
        raise RuntimeError(
            f"Unable to locate active coupon period for settlement_date {settle}"
        )

    return BondSchedule(
        bond_id=validated.bond_id,
        settlement_date=settle,
        coupon_dates=tuple(coupon_dates),
        cash_flows=tuple(future_flows),
        current_period_start=current_start,
        current_period_end=current_end,
        accrual_ratio=accrual_ratio,
        accrued_coupon_base=accrued_coupon_base,
    )
