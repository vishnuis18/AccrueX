"""Fixed-income risk sensitivities (Duration, Convexity, DV01) and demand elasticity metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from bond_engine.decimal_math import (
    BPS_DIVISOR,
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
from bond_engine.models.bond import Bond, CurvePoint, DemandElasticity
from bond_engine.pricing.pricer import PricingResult, price_bond, price_schedule


@dataclass(frozen=True)
class DemandElasticityMetrics:
    """Demand response and yield semi-elasticity metrics around a bond's evaluated price."""

    evaluated_price: Decimal
    price_basis: str
    base_demand: Decimal
    reference_price: Decimal
    elasticity_coefficient: Decimal
    price_change_pct: Decimal
    iso_elastic_demand: Decimal
    linear_demand: Decimal
    demand_change_pct_iso: Decimal
    demand_change_pct_linear: Decimal
    yield_semi_elasticity_of_demand: Decimal
    demand_change_per_1bp_yield: Decimal
    projected_notional_volume: Decimal


@dataclass(frozen=True)
class RiskMetrics:
    """First- and second-order interest rate risk sensitivities plus optional elasticity."""

    bond_id: str
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    pricing_mode: str
    yield_rate: Decimal | None
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    elasticity: DemandElasticityMetrics | None = None


def compute_demand_elasticity(
    evaluated_price: Decimal | int | str,
    elasticity_params: DemandElasticity,
    modified_duration: Decimal | int | str,
    *,
    price_basis: str = "dirty",
) -> DemandElasticityMetrics:
    """Evaluate price elasticity of demand and yield-induced demand sensitivity."""
    normalized_basis = price_basis.strip().lower()
    if normalized_basis not in {"dirty", "clean"}:
        raise ValueError(f"price_basis must be 'dirty' or 'clean', got {price_basis!r}")

    price = to_decimal(evaluated_price, field_name="evaluated_price")
    if price <= ZERO:
        raise ValueError(f"evaluated_price must be strictly positive, got {price}")

    d_mod = to_decimal(modified_duration, field_name="modified_duration")
    p0 = elasticity_params.reference_price
    q0 = elasticity_params.base_demand
    ed = elasticity_params.elasticity_coefficient

    price_ratio = dec_div(price, p0)
    price_change_pct = dec_sub(price_ratio, ONE)

    # Constant-elasticity demand Q(P) = Q0 * (P / P0)^Ed
    iso_factor = dec_pow(price_ratio, ed)
    iso_demand = dec_mul(q0, iso_factor)
    demand_change_pct_iso = dec_sub(iso_factor, ONE)

    # First-order linear approximation clamped at zero quantity demanded
    demand_change_pct_linear = dec_mul(ed, price_change_pct)
    linear_demand = max(ZERO, dec_mul(q0, dec_add(ONE, demand_change_pct_linear)))

    # Chain rule: (1/Q) dQ/dy = Ed * (-D_mod)
    yield_semi_elasticity = -dec_mul(ed, d_mod)
    one_bp = dec_div(ONE, BPS_DIVISOR)
    demand_change_1bp = dec_mul(iso_demand, dec_mul(yield_semi_elasticity, one_bp))
    projected_notional = dec_mul(iso_demand, price)

    return DemandElasticityMetrics(
        evaluated_price=price,
        price_basis=normalized_basis,
        base_demand=q0,
        reference_price=p0,
        elasticity_coefficient=ed,
        price_change_pct=price_change_pct,
        iso_elastic_demand=iso_demand,
        linear_demand=linear_demand,
        demand_change_pct_iso=demand_change_pct_iso,
        demand_change_pct_linear=demand_change_pct_linear,
        yield_semi_elasticity_of_demand=yield_semi_elasticity,
        demand_change_per_1bp_yield=demand_change_1bp,
        projected_notional_volume=projected_notional,
    )


def _analytic_flat_yield_sensitivities(
    pricing_result: PricingResult,
    frequency: int,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compute exact analytic Macaulay duration, modified duration, convexity, and DV01."""
    dirty = pricing_result.dirty_price
    if dirty <= ZERO:
        raise ValueError(f"dirty_price must be strictly positive, got {dirty}")

    assert pricing_result.yield_rate is not None
    y = pricing_result.yield_rate
    eff_freq = Decimal(max(frequency, 1))
    one_over_f = dec_div(ONE, eff_freq)
    per_period_base = dec_add(ONE, dec_div(y, eff_freq))

    weighted_t_pv = ZERO
    weighted_conv_pv = ZERO

    for valuation in pricing_result.cash_flow_valuations:
        t = valuation.cash_flow.time_years
        pv = valuation.present_value
        weighted_t_pv = dec_add(weighted_t_pv, dec_mul(t, pv))
        conv_weight = dec_mul(t, dec_add(t, one_over_f))
        weighted_conv_pv = dec_add(weighted_conv_pv, dec_mul(conv_weight, pv))

    macaulay_duration = dec_div(weighted_t_pv, dirty)
    modified_duration = dec_div(macaulay_duration, per_period_base)
    convexity = dec_div(
        weighted_conv_pv,
        dec_mul(dirty, dec_pow(per_period_base, 2)),
    )
    one_bp = dec_div(ONE, BPS_DIVISOR)
    dv01 = dec_mul(dec_mul(dirty, modified_duration), one_bp)
    return macaulay_duration, modified_duration, convexity, dv01


def _shift_curve(curve: Sequence[CurvePoint], delta: Decimal) -> tuple[CurvePoint, ...]:
    return tuple(
        CurvePoint(tenor_years=pt.tenor_years, zero_rate=dec_add(pt.zero_rate, delta))
        for pt in curve
    )


def _effective_curve_sensitivities(
    bond: Bond,
    pricing_result: PricingResult,
    curve: Sequence[CurvePoint],
    shock_bps: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compute effective duration, convexity, and DV01 via parallel curve shifts."""
    dirty = pricing_result.dirty_price
    if dirty <= ZERO:
        raise ValueError(f"dirty_price must be strictly positive, got {dirty}")

    dy = dec_div(shock_bps, BPS_DIVISOR)
    if dy <= ZERO:
        raise ValueError(f"shock_bps must be strictly positive, got {shock_bps}")

    # Ensure downward shift stays strictly above -1 across all curve tenors
    min_rate = min(pt.zero_rate for pt in curve)
    while dec_sub(min_rate, dy) <= -ONE:
        dy = dec_div(dy, TWO)

    effective_bps = dec_mul(dy, BPS_DIVISOR)
    up_price = price_schedule(
        bond,
        pricing_result.schedule,
        discount_curve=_shift_curve(curve, dy),
    ).dirty_price
    down_price = price_schedule(
        bond,
        pricing_result.schedule,
        discount_curve=_shift_curve(curve, -dy),
    ).dirty_price

    weighted_t_pv = ZERO
    for valuation in pricing_result.cash_flow_valuations:
        weighted_t_pv = dec_add(
            weighted_t_pv,
            dec_mul(valuation.cash_flow.time_years, valuation.present_value),
        )
    macaulay_duration = dec_div(weighted_t_pv, dirty)

    price_diff = dec_sub(down_price, up_price)
    modified_duration = dec_div(price_diff, dec_mul(TWO, dec_mul(dirty, dy)))
    second_diff = dec_sub(dec_add(up_price, down_price), dec_mul(TWO, dirty))
    convexity = dec_div(second_diff, dec_mul(dirty, dec_pow(dy, 2)))
    dv01 = dec_div(price_diff, dec_mul(TWO, effective_bps))
    return macaulay_duration, modified_duration, convexity, dv01


def compute_risk_metrics(
    bond: Bond,
    pricing_result: PricingResult | None = None,
    *,
    yield_rate: Decimal | int | str | None = None,
    discount_curve: Sequence[CurvePoint] | None = None,
    shock_bps: Decimal | int | str = Decimal("1"),
    elasticity: DemandElasticity | None = None,
    elasticity_price_basis: str = "dirty",
) -> RiskMetrics:
    """Compute Duration, Convexity, DV01, and optional Demand Elasticity for a bond."""
    validated = validate_bond(bond)
    result = (
        pricing_result
        if pricing_result is not None
        else price_bond(validated, yield_rate=yield_rate, discount_curve=discount_curve)
    )

    if result.pricing_mode == "flat_yield":
        macaulay, modified, convexity, dv01 = _analytic_flat_yield_sensitivities(
            result,
            validated.frequency,
        )
    elif result.pricing_mode == "discount_curve":
        active_curve = discount_curve if discount_curve is not None else validated.discount_curve
        if active_curve is None:
            raise ValueError(
                "discount_curve must be provided when computing risk for a curve-priced result"
            )
        shock = to_decimal(shock_bps, field_name="shock_bps")
        macaulay, modified, convexity, dv01 = _effective_curve_sensitivities(
            validated,
            result,
            active_curve,
            shock,
        )
    else:
        raise ValueError(f"Unsupported pricing_mode: {result.pricing_mode!r}")

    active_elasticity = elasticity if elasticity is not None else validated.demand_elasticity
    elasticity_metrics: DemandElasticityMetrics | None = None
    if active_elasticity is not None:
        basis = elasticity_price_basis.strip().lower()
        if basis not in {"dirty", "clean"}:
            raise ValueError(
                f"elasticity_price_basis must be 'dirty' or 'clean', got {elasticity_price_basis!r}"
            )
        eval_price = result.dirty_price if basis == "dirty" else result.clean_price
        elasticity_metrics = compute_demand_elasticity(
            eval_price,
            active_elasticity,
            modified,
            price_basis=basis,
        )

    return RiskMetrics(
        bond_id=validated.bond_id,
        dirty_price=result.dirty_price,
        clean_price=result.clean_price,
        accrued_interest=result.accrued_interest,
        pricing_mode=result.pricing_mode,
        yield_rate=result.yield_rate,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
        elasticity=elasticity_metrics,
    )
