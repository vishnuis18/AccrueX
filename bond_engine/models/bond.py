"""Domain models representing bond term sheets, curves, and elasticity inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum

from bond_engine.decimal_math import ZERO, dec_div, dec_mul

SUPPORTED_FREQUENCIES = frozenset({0, 1, 2, 4, 12})


class DayCountConvention(str, Enum):
    """Market day-count conventions supported by the pricing engine."""

    THIRTY_360 = "30/360"
    ACT_360 = "ACT/360"
    ACT_365 = "ACT/365"
    ACT_ACT = "ACT/ACT"

    @classmethod
    def from_str(cls, raw: str) -> "DayCountConvention":
        """Parse a convention name or common alias into a DayCountConvention."""
        if not isinstance(raw, str):
            raise ValueError(f"day_count must be a string, got {type(raw).__name__}")

        normalized = raw.strip().upper().replace("_", "/").replace("-", "/")
        aliases = {
            "30/360": cls.THIRTY_360,
            "THIRTY/360": cls.THIRTY_360,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/365": cls.ACT_365,
            "ACTUAL/365": cls.ACT_365,
            "ACT/ACT": cls.ACT_ACT,
            "ACTUAL/ACTUAL": cls.ACT_ACT,
        }
        if normalized not in aliases:
            supported = ", ".join(c.value for c in cls)
            raise ValueError(
                f"Unsupported day_count convention {raw!r}; expected one of: {supported}"
            )
        return aliases[normalized]


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation failure for a bond field or cross-field rule."""

    field: str
    message: str
    record_index: int | None = None

    def format(self) -> str:
        """Render a human-readable diagnostic message."""
        prefix = f"record[{self.record_index}] " if self.record_index is not None else ""
        return f"{prefix}{self.field}: {self.message}"


class BondValidationError(ValueError):
    """Raised when a bond term sheet or input batch fails validation."""

    def __init__(self, issues: list[ValidationIssue] | tuple[ValidationIssue, ...] | str) -> None:
        if isinstance(issues, str):
            self.issues = (ValidationIssue(field="input", message=issues),)
        else:
            self.issues = tuple(issues)
        summary = "; ".join(issue.format() for issue in self.issues)
        super().__init__(summary)


@dataclass(frozen=True)
class CurvePoint:
    """Single point on a zero-coupon yield curve."""

    tenor_years: Decimal
    zero_rate: Decimal


@dataclass(frozen=True)
class DemandElasticity:
    """Parameters describing price elasticity of demand around a reference price."""

    base_demand: Decimal
    reference_price: Decimal
    elasticity_coefficient: Decimal


@dataclass(frozen=True)
class Bond:
    """Immutable fixed-income bond term sheet with optional market and elasticity data."""

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    frequency: int
    issue_date: date
    maturity_date: date
    settlement_date: date
    day_count: DayCountConvention = DayCountConvention.ACT_365
    yield_rate: Decimal | None = None
    market_price: Decimal | None = None
    discount_curve: tuple[CurvePoint, ...] | None = None
    demand_elasticity: DemandElasticity | None = None

    @property
    def is_zero_coupon(self) -> bool:
        """Return True if the bond pays no periodic coupons."""
        return self.coupon_rate == ZERO or self.frequency == 0

    @property
    def period_coupon(self) -> Decimal:
        """Cash coupon paid per scheduled coupon period."""
        if self.is_zero_coupon:
            return ZERO
        return dec_div(dec_mul(self.face_value, self.coupon_rate), self.frequency)
