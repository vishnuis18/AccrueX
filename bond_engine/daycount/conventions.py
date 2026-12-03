"""Market day-count conventions (30/360, ACT/360, ACT/365, ACT/ACT) using exact Decimal math."""

from __future__ import annotations

import calendar
from datetime import date, datetime
from decimal import Decimal

from bond_engine.decimal_math import ONE, ZERO, dec_add, dec_div
from bond_engine.models.bond import DayCountConvention

DAYS_360 = Decimal("360")
DAYS_365 = Decimal("365")
DAYS_366 = Decimal("366")


def _validate_date(value: date, name: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{name} must be a datetime.date instance, got {type(value).__name__}")
    return value


def _validate_date_range(start_date: date, end_date: date) -> tuple[date, date]:
    start = _validate_date(start_date, "start_date")
    end = _validate_date(end_date, "end_date")
    if end < start:
        raise ValueError(f"end_date ({end}) must not be before start_date ({start})")
    return start, end


def _normalize_convention(convention: DayCountConvention | str) -> DayCountConvention:
    if isinstance(convention, DayCountConvention):
        return convention
    return DayCountConvention.from_str(convention)


def _days_30_360(start_date: date, end_date: date) -> int:
    """Compute day count under US Bond Basis (30U/360) convention."""
    d1 = min(start_date.day, 30)
    d2 = 30 if (end_date.day == 31 and d1 == 30) else end_date.day
    return (
        360 * (end_date.year - start_date.year)
        + 30 * (end_date.month - start_date.month)
        + (d2 - d1)
    )


def _days_in_year(year: int) -> Decimal:
    return DAYS_366 if calendar.isleap(year) else DAYS_365


def _year_fraction_act_act_isda(start_date: date, end_date: date) -> Decimal:
    """Compute ACT/ACT (ISDA) year fraction split across calendar years."""
    if start_date == end_date:
        return ZERO

    if start_date.year == end_date.year:
        actual_days = Decimal((end_date - start_date).days)
        return dec_div(actual_days, _days_in_year(start_date.year))

    total = ZERO

    # Remainder of start_date's calendar year
    start_year_end = date(start_date.year + 1, 1, 1)
    first_days = Decimal((start_year_end - start_date).days)
    total = dec_add(total, dec_div(first_days, _days_in_year(start_date.year)))

    # Complete intervening calendar years contribute exactly 1 year each
    full_years = end_date.year - start_date.year - 1
    if full_years > 0:
        total = dec_add(total, Decimal(full_years))

    # Elapsed portion of end_date's calendar year
    end_year_start = date(end_date.year, 1, 1)
    last_days = Decimal((end_date - end_year_start).days)
    if last_days > ZERO:
        total = dec_add(total, dec_div(last_days, _days_in_year(end_date.year)))

    return total


def day_count(
    start_date: date,
    end_date: date,
    convention: DayCountConvention | str,
) -> int:
    """Return numerator days between start_date and end_date under the convention."""
    start, end = _validate_date_range(start_date, end_date)
    conv = _normalize_convention(convention)

    if start == end:
        return 0

    if conv == DayCountConvention.THIRTY_360:
        return _days_30_360(start, end)

    return (end - start).days


def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention | str,
) -> Decimal:
    """Compute the exact Decimal year fraction between start_date and end_date."""
    start, end = _validate_date_range(start_date, end_date)
    conv = _normalize_convention(convention)

    if start == end:
        return ZERO

    if conv == DayCountConvention.THIRTY_360:
        return dec_div(Decimal(_days_30_360(start, end)), DAYS_360)

    if conv == DayCountConvention.ACT_360:
        return dec_div(Decimal((end - start).days), DAYS_360)

    if conv == DayCountConvention.ACT_365:
        return dec_div(Decimal((end - start).days), DAYS_365)

    if conv == DayCountConvention.ACT_ACT:
        return _year_fraction_act_act_isda(start, end)

    raise ValueError(f"Unsupported day-count convention: {conv}")


def accrual_fraction(
    last_coupon_date: date,
    settlement_date: date,
    next_coupon_date: date,
    convention: DayCountConvention | str,
) -> Decimal:
    """Compute fraction of the coupon period elapsed from last_coupon_date to settlement_date.

    Implements: days_since_last_payment / days_in_period under the selected convention.
    """
    last_dt = _validate_date(last_coupon_date, "last_coupon_date")
    settle_dt = _validate_date(settlement_date, "settlement_date")
    next_dt = _validate_date(next_coupon_date, "next_coupon_date")
    conv = _normalize_convention(convention)

    if next_dt <= last_dt:
        raise ValueError(
            f"next_coupon_date ({next_dt}) must be after last_coupon_date ({last_dt})"
        )
    if settle_dt < last_dt or settle_dt > next_dt:
        raise ValueError(
            f"settlement_date ({settle_dt}) must fall within [{last_dt}, {next_dt}]"
        )

    period_days = Decimal(day_count(last_dt, next_dt, conv))
    if period_days == ZERO:
        raise ValueError(
            f"Coupon period [{last_dt}, {next_dt}] has zero days under {conv.value}"
        )

    if settle_dt == last_dt:
        return ZERO
    if settle_dt == next_dt:
        return ONE

    elapsed_days = Decimal(day_count(last_dt, settle_dt, conv))
    return dec_div(elapsed_days, period_days)
