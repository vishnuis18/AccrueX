"""Validation and typed coercion for bond term sheets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
import json
from typing import Any

from bond_engine.decimal_math import ONE, ZERO, to_decimal
from bond_engine.models.bond import (
    Bond,
    BondValidationError,
    CurvePoint,
    DayCountConvention,
    DemandElasticity,
    SUPPORTED_FREQUENCIES,
    ValidationIssue,
)

REQUIRED_FIELDS = (
    "face_value",
    "coupon_rate",
    "frequency",
    "issue_date",
    "maturity_date",
)


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _parse_date(value: Any, field_name: str) -> date:
    if isinstance(value, datetime):
        raise ValueError(f"{field_name} must be a YYYY-MM-DD date, not datetime")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return date.fromisoformat(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid ISO date YYYY-MM-DD, got {value!r}") from exc
    raise ValueError(f"{field_name} must be a date or ISO date string, got {type(value).__name__}")


def _parse_frequency(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("frequency must be an integer, not bool")
    if isinstance(value, int):
        freq = value
    elif isinstance(value, Decimal):
        if not value.is_finite() or value != value.to_integral_value():
            raise ValueError(f"frequency must be an integer, got {value}")
        freq = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        try:
            freq = int(stripped)
        except ValueError as exc:
            raise ValueError(f"frequency must be an integer, got {value!r}") from exc
    else:
        raise ValueError(f"frequency must be an integer, got {type(value).__name__}")

    if freq not in SUPPORTED_FREQUENCIES:
        allowed = ", ".join(str(f) for f in sorted(SUPPORTED_FREQUENCIES))
        raise ValueError(f"frequency must be one of {{{allowed}}}, got {freq}")
    return freq


def _parse_curve_points(raw: Any) -> tuple[CurvePoint, ...]:
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            try:
                raw = json.loads(stripped, parse_float=Decimal)
            except json.JSONDecodeError as exc:
                raise ValueError(f"discount_curve contains invalid JSON: {exc}") from exc
        else:
            pairs = [item.strip() for item in stripped.split(";") if item.strip()]
            parsed_pairs: list[dict[str, str]] = []
            for pair in pairs:
                if ":" not in pair:
                    raise ValueError(
                        f"discount_curve entry {pair!r} must use 'tenor:rate' format"
                    )
                tenor_str, rate_str = pair.split(":", 1)
                parsed_pairs.append({"tenor_years": tenor_str, "zero_rate": rate_str})
            raw = parsed_pairs

    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("discount_curve must be a list of curve points")

    points: list[CurvePoint] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, CurvePoint):
            points.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"discount_curve[{idx}] must be an object with tenor_years and zero_rate")

        tenor_raw = entry.get("tenor_years", entry.get("tenor"))
        rate_raw = entry.get("zero_rate", entry.get("rate"))
        if _is_missing(tenor_raw) or _is_missing(rate_raw):
            raise ValueError(
                f"discount_curve[{idx}] requires both tenor_years (or tenor) and zero_rate (or rate)"
            )
        tenor = to_decimal(tenor_raw, field_name=f"discount_curve[{idx}].tenor_years")
        rate = to_decimal(rate_raw, field_name=f"discount_curve[{idx}].zero_rate")
        points.append(CurvePoint(tenor_years=tenor, zero_rate=rate))

    return tuple(points)


def _parse_elasticity(raw_record: Mapping[str, Any]) -> DemandElasticity | None:
    nested = raw_record.get("demand_elasticity")
    flat_keys = ("base_demand", "reference_price", "elasticity_coefficient")
    has_flat = any(not _is_missing(raw_record.get(k)) for k in flat_keys)

    if _is_missing(nested) and not has_flat:
        return None

    if not _is_missing(nested) and has_flat:
        raise ValueError(
            "Provide either nested demand_elasticity or flat elasticity columns, not both"
        )

    if not _is_missing(nested):
        if isinstance(nested, DemandElasticity):
            return nested
        if isinstance(nested, str):
            try:
                nested = json.loads(nested, parse_float=Decimal)
            except json.JSONDecodeError as exc:
                raise ValueError(f"demand_elasticity contains invalid JSON: {exc}") from exc
        if not isinstance(nested, Mapping):
            raise ValueError("demand_elasticity must be an object")
        source: Mapping[str, Any] = nested
    else:
        source = raw_record

    missing = [k for k in flat_keys if _is_missing(source.get(k))]
    if missing:
        raise ValueError(
            f"demand_elasticity is missing required fields: {', '.join(missing)}"
        )

    return DemandElasticity(
        base_demand=to_decimal(source["base_demand"], field_name="base_demand"),
        reference_price=to_decimal(source["reference_price"], field_name="reference_price"),
        elasticity_coefficient=to_decimal(
            source["elasticity_coefficient"],
            field_name="elasticity_coefficient",
        ),
    )


def validate_bond(bond: Bond, *, record_index: int | None = None) -> Bond:
    """Validate all domain invariants on a typed Bond instance."""
    issues: list[ValidationIssue] = []

    def add_issue(field: str, message: str) -> None:
        issues.append(ValidationIssue(field=field, message=message, record_index=record_index))

    if not bond.face_value.is_finite() or bond.face_value <= ZERO:
        add_issue("face_value", f"must be strictly positive, got {bond.face_value}")

    if not bond.coupon_rate.is_finite() or bond.coupon_rate < ZERO:
        add_issue("coupon_rate", f"must be non-negative, got {bond.coupon_rate}")

    if bond.frequency not in SUPPORTED_FREQUENCIES:
        allowed = ", ".join(str(f) for f in sorted(SUPPORTED_FREQUENCIES))
        add_issue("frequency", f"must be one of {{{allowed}}}, got {bond.frequency}")
    elif bond.frequency == 0 and bond.coupon_rate != ZERO:
        add_issue("frequency", "frequency=0 is only valid for zero-coupon bonds (coupon_rate=0)")

    if bond.maturity_date <= bond.issue_date:
        add_issue(
            "maturity_date",
            f"maturity_date ({bond.maturity_date}) must be after issue_date ({bond.issue_date})",
        )

    if bond.settlement_date < bond.issue_date:
        add_issue(
            "settlement_date",
            f"settlement_date ({bond.settlement_date}) cannot be before issue_date ({bond.issue_date})",
        )
    elif bond.settlement_date >= bond.maturity_date:
        add_issue(
            "settlement_date",
            f"settlement_date ({bond.settlement_date}) must be strictly before maturity_date ({bond.maturity_date})",
        )

    if bond.yield_rate is not None:
        if not bond.yield_rate.is_finite():
            add_issue("yield_rate", "must be finite")
        else:
            effective_freq = Decimal(max(bond.frequency, 1))
            if bond.yield_rate <= -effective_freq:
                add_issue(
                    "yield_rate",
                    f"yield_rate ({bond.yield_rate}) must be greater than -{effective_freq}",
                )

    if bond.market_price is not None:
        if not bond.market_price.is_finite() or bond.market_price <= ZERO:
            add_issue("market_price", f"must be strictly positive, got {bond.market_price}")

    if bond.discount_curve is not None:
        if len(bond.discount_curve) == 0:
            add_issue("discount_curve", "must contain at least one curve point when provided")
        else:
            prev_tenor: Decimal | None = None
            for idx, point in enumerate(bond.discount_curve):
                if not point.tenor_years.is_finite() or point.tenor_years <= ZERO:
                    add_issue(
                        f"discount_curve[{idx}].tenor_years",
                        f"must be strictly positive, got {point.tenor_years}",
                    )
                elif prev_tenor is not None and point.tenor_years <= prev_tenor:
                    add_issue(
                        f"discount_curve[{idx}].tenor_years",
                        f"tenors must be strictly increasing ({point.tenor_years} <= {prev_tenor})",
                    )
                prev_tenor = point.tenor_years

                if not point.zero_rate.is_finite() or point.zero_rate <= -ONE:
                    add_issue(
                        f"discount_curve[{idx}].zero_rate",
                        f"must be finite and greater than -1, got {point.zero_rate}",
                    )

    if bond.demand_elasticity is not None:
        el = bond.demand_elasticity
        if not el.base_demand.is_finite() or el.base_demand < ZERO:
            add_issue("demand_elasticity.base_demand", f"must be non-negative, got {el.base_demand}")
        if not el.reference_price.is_finite() or el.reference_price <= ZERO:
            add_issue(
                "demand_elasticity.reference_price",
                f"must be strictly positive, got {el.reference_price}",
            )
        if not el.elasticity_coefficient.is_finite():
            add_issue("demand_elasticity.elasticity_coefficient", "must be finite")

    if issues:
        raise BondValidationError(issues)
    return bond


def build_and_validate_bond(
    raw: Mapping[str, Any],
    *,
    record_index: int | None = None,
) -> Bond:
    """Parse raw dictionary/CSV row values into a validated Bond object."""
    if not isinstance(raw, Mapping):
        raise BondValidationError(
            [ValidationIssue("record", "each bond entry must be a key/value mapping", record_index)]
        )

    issues: list[ValidationIssue] = []

    def add_issue(field: str, message: str) -> None:
        issues.append(ValidationIssue(field=field, message=message, record_index=record_index))

    for req in REQUIRED_FIELDS:
        if _is_missing(raw.get(req)):
            add_issue(req, "is required")

    raw_id = raw.get("bond_id")
    if _is_missing(raw_id):
        default_num = (record_index + 1) if record_index is not None else 1
        bond_id = f"BOND-{default_num}"
    else:
        bond_id = str(raw_id).strip()

    face_value = coupon_rate = None
    frequency = None
    issue_date = maturity_date = settlement_date = None
    day_count = DayCountConvention.ACT_365
    yield_rate = market_price = None
    discount_curve = None
    demand_elasticity = None

    if not _is_missing(raw.get("face_value")):
        try:
            face_value = to_decimal(raw["face_value"], field_name="face_value")
        except (TypeError, ValueError) as exc:
            add_issue("face_value", str(exc))

    if not _is_missing(raw.get("coupon_rate")):
        try:
            coupon_rate = to_decimal(raw["coupon_rate"], field_name="coupon_rate")
        except (TypeError, ValueError) as exc:
            add_issue("coupon_rate", str(exc))

    if not _is_missing(raw.get("frequency")):
        try:
            frequency = _parse_frequency(raw["frequency"])
        except ValueError as exc:
            add_issue("frequency", str(exc))

    if not _is_missing(raw.get("issue_date")):
        try:
            issue_date = _parse_date(raw["issue_date"], "issue_date")
        except ValueError as exc:
            add_issue("issue_date", str(exc))

    if not _is_missing(raw.get("maturity_date")):
        try:
            maturity_date = _parse_date(raw["maturity_date"], "maturity_date")
        except ValueError as exc:
            add_issue("maturity_date", str(exc))

    if not _is_missing(raw.get("settlement_date")):
        try:
            settlement_date = _parse_date(raw["settlement_date"], "settlement_date")
        except ValueError as exc:
            add_issue("settlement_date", str(exc))
    else:
        settlement_date = issue_date

    if not _is_missing(raw.get("day_count")):
        raw_dc = raw["day_count"]
        if isinstance(raw_dc, DayCountConvention):
            day_count = raw_dc
        else:
            try:
                day_count = DayCountConvention.from_str(raw_dc)
            except ValueError as exc:
                add_issue("day_count", str(exc))

    if not _is_missing(raw.get("yield_rate")):
        try:
            yield_rate = to_decimal(raw["yield_rate"], field_name="yield_rate")
        except (TypeError, ValueError) as exc:
            add_issue("yield_rate", str(exc))

    if not _is_missing(raw.get("market_price")):
        try:
            market_price = to_decimal(raw["market_price"], field_name="market_price")
        except (TypeError, ValueError) as exc:
            add_issue("market_price", str(exc))

    if not _is_missing(raw.get("discount_curve")):
        try:
            discount_curve = _parse_curve_points(raw["discount_curve"])
        except (TypeError, ValueError) as exc:
            add_issue("discount_curve", str(exc))

    try:
        demand_elasticity = _parse_elasticity(raw)
    except (TypeError, ValueError) as exc:
        add_issue("demand_elasticity", str(exc))

    if issues:
        raise BondValidationError(issues)

    bond = Bond(
        bond_id=bond_id,
        face_value=face_value,  # type: ignore[arg-type]
        coupon_rate=coupon_rate,  # type: ignore[arg-type]
        frequency=frequency,  # type: ignore[arg-type]
        issue_date=issue_date,  # type: ignore[arg-type]
        maturity_date=maturity_date,  # type: ignore[arg-type]
        settlement_date=settlement_date,  # type: ignore[arg-type]
        day_count=day_count,
        yield_rate=yield_rate,
        market_price=market_price,
        discount_curve=discount_curve,
        demand_elasticity=demand_elasticity,
    )
    return validate_bond(bond, record_index=record_index)
